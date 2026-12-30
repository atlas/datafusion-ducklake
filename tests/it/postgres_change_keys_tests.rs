#![cfg(feature = "write-postgres")]
//! The keys one snapshot changed in a table ([`DuckLakeTable::changed_keys`]), on the
//! single-catalog Postgres writer: in key order after a key, as far as a limit reaches,
//! within a budget of work.

use std::sync::Arc;

use arrow::array::{
    ArrayRef, FixedSizeBinaryArray, Float64Array, Int64Array, RecordBatch, StringArray,
};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::catalog::{CatalogProvider, TableProvider};
use datafusion::common::ScalarValue;
use datafusion::prelude::*;
use object_store::local::LocalFileSystem;
use sqlx::postgres::PgPool;
use tempfile::TempDir;
use testcontainers::ContainerAsync;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::postgres::Postgres;

use datafusion_ducklake::metadata_writer::{DeleteFileEntry, MetadataWriter, WriteMode};
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeError, DuckLakeTable, DuckLakeTableWriter, DuckLakeWriteOptions,
    LakePool, MetadataProvider, PostgresMetadataProvider, PostgresSingleCatalogMetadataWriter,
};

const LAKE: &str = "lake";

/// A budget no test here reaches.
const ROOMY: u64 = 1_000_000;

async fn database() -> anyhow::Result<(PgPool, ContainerAsync<Postgres>)> {
    let container = Postgres::default().start().await?;
    let port = container.get_host_port_ipv4(5432).await?;
    let pool = LakePool::connect(
        &format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres"),
        4,
    )
    .await?;
    Ok((pool, container))
}

/// The writer for the lake in [`LAKE`], its data under `data`.
async fn lake_writer(pool: &PgPool, data: &TempDir) -> Arc<PostgresSingleCatalogMetadataWriter> {
    let writer =
        PostgresSingleCatalogMetadataWriter::from_lake(LakePool::in_schema(pool.clone(), LAKE))
            .await
            .unwrap();
    let path = format!("{}/", data.path().display());
    let writer = tokio::task::spawn_blocking(move || {
        writer.initialize_schema().unwrap();
        writer.set_data_path(&path).unwrap();
        writer
    })
    .await
    .unwrap();
    Arc::new(writer)
}

/// The writer for the lake in [`LAKE`], inlining no rows from here on.
async fn writer(pool: &PgPool, data: &TempDir) -> Arc<PostgresSingleCatalogMetadataWriter> {
    let writer = lake_writer(pool, data).await;
    set(&writer, "data_inlining_row_limit", "0").await;
    writer
}

/// Sets the lake's global setting `key` to `value`.
async fn set(writer: &Arc<PostgresSingleCatalogMetadataWriter>, key: &str, value: &str) {
    let (writer, key, value) = (writer.clone(), key.to_string(), value.to_string());
    tokio::task::spawn_blocking(move || writer.set_global_setting(&key, &value).unwrap())
        .await
        .unwrap();
}

fn provider(pool: &PgPool) -> PostgresMetadataProvider {
    PostgresMetadataProvider::from_lake(LakePool::in_schema(pool.clone(), LAKE))
}

async fn head(pool: &PgPool) -> i64 {
    sqlx::query_scalar("SELECT MAX(snapshot_id) FROM lake.ducklake_snapshot")
        .fetch_one(pool)
        .await
        .unwrap()
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]))
}

/// Appends `ids` to `main.t` as one snapshot, in row groups of 64 rows and files of a
/// few row groups each; returns the snapshot.
async fn append(pool: &PgPool, data: &TempDir, ids: &[i64]) -> i64 {
    let mut options = DuckLakeWriteOptions::default();
    options.max_row_group_rows = Some(64);
    let mut session =
        DuckLakeTableWriter::new(writer(pool, data).await, Arc::new(LocalFileSystem::new()))
            .unwrap()
            .with_target_file_size(4 * 1024)
            .with_options(&options)
            .begin_write("main", "t", &schema(), WriteMode::Append)
            .unwrap();
    for chunk in ids.chunks(100) {
        let batch = RecordBatch::try_new(
            schema(),
            vec![
                Arc::new(Int64Array::from(chunk.to_vec())),
                Arc::new(StringArray::from_iter_values(
                    chunk.iter().map(|id| format!("row {id}")),
                )),
            ],
        )
        .unwrap();
        session.write_batch(&batch).unwrap();
    }
    session.finish().await.unwrap().snapshot_id
}

/// Writes `main.<table>` as `key` holding `values`, as one snapshot; returns it.
async fn write_table(pool: &PgPool, data: &TempDir, table: &str, values: ArrayRef) -> i64 {
    let field = Field::new("key", values.data_type().clone(), true);
    let batch = RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![values]).unwrap();
    DuckLakeTableWriter::new(writer(pool, data).await, Arc::new(LocalFileSystem::new()))
        .unwrap()
        .write_table("main", table, &[batch])
        .await
        .unwrap()
        .snapshot_id
}

/// The number of data files snapshot `snapshot` added.
async fn files_added(pool: &PgPool, snapshot: i64) -> i64 {
    sqlx::query_scalar("SELECT COUNT(*) FROM lake.ducklake_data_file WHERE begin_snapshot = $1")
        .bind(snapshot)
        .fetch_one(pool)
        .await
        .unwrap()
}

/// A session that can write the lake as `lake`, inlining no rows.
async fn session(pool: &PgPool, data: &TempDir) -> (SessionContext, Arc<DuckLakeCatalog>) {
    let catalog = Arc::new(
        DuckLakeCatalog::with_writer(Arc::new(provider(pool)), writer(pool, data).await).unwrap(),
    );
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", catalog.clone());
    (ctx, catalog)
}

async fn run(ctx: &SessionContext, sql: &str) {
    ctx.sql(sql).await.unwrap().collect().await.unwrap();
}

/// `main.<table>` read at `snapshot`.
async fn table_at(pool: &PgPool, snapshot: i64, table: &str) -> Arc<dyn TableProvider> {
    let provider: Arc<dyn MetadataProvider> = Arc::new(provider(pool));
    let catalog = tokio::task::spawn_blocking(move || {
        DuckLakeCatalog::with_snapshot(provider, snapshot).unwrap()
    })
    .await
    .unwrap();
    catalog
        .schema("main")
        .unwrap()
        .table(table)
        .await
        .unwrap()
        .unwrap()
}

/// The catalog id of `main.<table>`.
async fn table_id(pool: &PgPool, table: &str) -> i64 {
    sqlx::query_scalar(
        "SELECT table_id FROM lake.ducklake_table WHERE table_name = $1 AND end_snapshot IS NULL",
    )
    .bind(table)
    .fetch_one(pool)
    .await
    .unwrap()
}

/// A new snapshot whose ledger entry is `changes`, made by the writer with nothing in it,
/// for a test to fill in the catalog as a writer that makes such snapshots would.
async fn snapshot_of(pool: &PgPool, data: &TempDir, changes: &str) -> i64 {
    let writer = lake_writer(pool, data).await;
    let snapshot = tokio::task::spawn_blocking(move || writer.create_snapshot().unwrap())
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO lake.ducklake_snapshot_changes (snapshot_id, changes_made) VALUES ($1, $2)
         ON CONFLICT (snapshot_id) DO UPDATE SET changes_made = EXCLUDED.changes_made",
    )
    .bind(snapshot)
    .bind(changes)
    .execute(pool)
    .await
    .unwrap();
    snapshot
}

/// Inserts `ids` into `main.t` inlined in the catalog, as one snapshot, the way a writer
/// that inlines inserts lays them out; returns the snapshot. The single-catalog writer
/// keeps every insert in data files.
async fn inline(pool: &PgPool, data: &TempDir, ids: impl IntoIterator<Item = i64>) -> i64 {
    let table = table_id(pool, "t").await;
    let snapshot = snapshot_of(pool, data, &format!("inlined_insert:{table}")).await;
    let schema_version: i64 = sqlx::query_scalar(
        "SELECT schema_version FROM lake.ducklake_snapshot WHERE snapshot_id = $1",
    )
    .bind(snapshot)
    .fetch_one(pool)
    .await
    .unwrap();
    let next_row_id: i64 =
        sqlx::query_scalar("SELECT next_row_id FROM lake.ducklake_table_stats WHERE table_id = $1")
            .bind(table)
            .fetch_one(pool)
            .await
            .unwrap();
    let ids = ids.into_iter().collect::<Vec<_>>();
    let rows = ids
        .iter()
        .zip(next_row_id..)
        .map(|(id, row_id)| {
            format!("({row_id}, {snapshot}, NULL, {id}, convert_to('row {id}', 'UTF8'))")
        })
        .collect::<Vec<_>>()
        .join(", ");
    let inlined = format!("ducklake_inlined_data_{table}_{schema_version}");
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "CREATE TABLE IF NOT EXISTS lake.{inlined} (
             row_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, id BIGINT, name BYTEA);
         INSERT INTO lake.ducklake_inlined_data_tables (table_id, table_name, schema_version)
             SELECT {table}, '{inlined}', {schema_version}
             WHERE NOT EXISTS (
                 SELECT 1 FROM lake.ducklake_inlined_data_tables WHERE table_name = '{inlined}');
         INSERT INTO lake.{inlined} VALUES {rows};
         UPDATE lake.ducklake_table_stats
             SET next_row_id = next_row_id + {count}, record_count = record_count + {count}
             WHERE table_id = {table};",
        count = ids.len(),
    )))
    .execute(pool)
    .await
    .unwrap();
    snapshot
}

/// What a snapshot did to a key.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Did {
    Wrote,
    Removed,
    Both,
}

/// The values of `column` that `table`'s snapshot changed after `after`.
async fn keys_of(
    table: &Arc<dyn TableProvider>,
    column: &str,
    after: Option<ScalarValue>,
    limit: usize,
    budget: u64,
) -> Result<Vec<(ScalarValue, Did)>, DuckLakeError> {
    let table = table.downcast_ref::<DuckLakeTable>().unwrap();
    let keys = table
        .changed_keys(
            &SessionContext::new().state(),
            column,
            after.as_ref(),
            limit,
            budget,
        )
        .await?;
    Ok(keys
        .into_iter()
        .map(|key| {
            let did = match (key.written, key.removed) {
                (true, true) => Did::Both,
                (true, false) => Did::Wrote,
                (false, true) => Did::Removed,
                (false, false) => panic!("{key:?} names no change"),
            };
            (key.key, did)
        })
        .collect())
}

/// The ids of `main.t` that `snapshot` changed after `after`.
async fn changed(
    pool: &PgPool,
    snapshot: i64,
    after: Option<i64>,
    limit: usize,
    budget: u64,
) -> Result<Vec<(i64, Did)>, DuckLakeError> {
    let table = table_at(pool, snapshot, "t").await;
    let keys = keys_of(
        &table,
        "id",
        after.map(|id| ScalarValue::Int64(Some(id))),
        limit,
        budget,
    )
    .await?;
    Ok(keys
        .into_iter()
        .map(|(key, did)| match key {
            ScalarValue::Int64(Some(id)) => (id, did),
            other => panic!("an id read as {other:?}"),
        })
        .collect())
}

fn wrote(ids: impl IntoIterator<Item = i64>) -> Vec<(i64, Did)> {
    ids.into_iter().map(|id| (id, Did::Wrote)).collect()
}

fn removed(ids: impl IntoIterator<Item = i64>) -> Vec<(i64, Did)> {
    ids.into_iter().map(|id| (id, Did::Removed)).collect()
}

/// Files written in key order read only the pages around the keys asked for: a budget
/// far below the snapshot's rows is enough.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn keys_after_a_key_come_in_order_across_sorted_files() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let snapshot = append(&pool, &data, &(1..=3000).collect::<Vec<_>>()).await;
    assert!(files_added(&pool, snapshot).await > 1);

    assert_eq!(
        changed(&pool, snapshot, Some(1000), 5, 400).await.unwrap(),
        wrote(1001..=1005)
    );
    assert_eq!(
        changed(&pool, snapshot, None, 3, 400).await.unwrap(),
        wrote(1..=3)
    );
    assert_eq!(
        changed(&pool, snapshot, Some(2998), 5, 400).await.unwrap(),
        wrote(2999..=3000)
    );
    assert_eq!(
        changed(&pool, snapshot, Some(3000), 5, 400).await.unwrap(),
        Vec::<(i64, Did)>::new()
    );
    assert_eq!(
        changed(&pool, snapshot, None, 0, 0).await.unwrap(),
        Vec::<(i64, Did)>::new()
    );
}

/// Without the catalog's bounds every file is opened, and the result is the same.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn files_without_column_stats_are_read_alike() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let snapshot = append(&pool, &data, &(1..=3000).collect::<Vec<_>>()).await;
    sqlx::query("DELETE FROM lake.ducklake_file_column_stats")
        .execute(&pool)
        .await
        .unwrap();

    assert_eq!(
        changed(&pool, snapshot, Some(1000), 5, ROOMY)
            .await
            .unwrap(),
        wrote(1001..=1005)
    );
}

/// Files whose keys overlap are each read whole, and the result is the same.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn keys_after_a_key_come_in_order_across_unsorted_overlapping_files() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let ids = (0..3000)
        .map(|i| (i * 7919) % 3000 + 1)
        .collect::<Vec<i64>>();
    let snapshot = append(&pool, &data, &ids).await;
    assert!(files_added(&pool, snapshot).await > 1);

    assert_eq!(
        changed(&pool, snapshot, Some(1000), 5, ROOMY)
            .await
            .unwrap(),
        wrote(1001..=1005)
    );
    assert_eq!(
        changed(&pool, snapshot, None, 5000, ROOMY).await.unwrap(),
        wrote(1..=3000)
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_read_past_its_budget_is_refused() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let ids = (0..3000)
        .map(|i| (i * 7919) % 3000 + 1)
        .collect::<Vec<i64>>();
    let snapshot = append(&pool, &data, &ids).await;

    let refused = changed(&pool, snapshot, Some(1000), 5, 500).await;
    assert!(
        matches!(
            refused,
            Err(DuckLakeError::ChangedKeysPastBudget { snapshot_id, budget: 500 })
                if snapshot_id == snapshot
        ),
        "{refused:?}"
    );
}

/// An update is one key both removed and written, so a limit cannot split it; a delete
/// into a data file that has a delete file already is read from the file that rewrites
/// it, and the earlier delete still reads as it did.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_update_is_a_removal_and_a_write_of_its_key() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    append(&pool, &data, &[1, 2, 3, 4]).await;
    let (ctx, _catalog) = session(&pool, &data).await;

    run(&ctx, "UPDATE lake.main.t SET name = 'two' WHERE id = 2").await;
    let updated = head(&pool).await;
    run(&ctx, "DELETE FROM lake.main.t WHERE id = 3").await;
    let deleted = head(&pool).await;
    run(&ctx, "DELETE FROM lake.main.t WHERE id = 4").await;
    let deleted_again = head(&pool).await;

    assert_eq!(
        changed(&pool, updated, None, 10, ROOMY).await.unwrap(),
        [(2, Did::Both)]
    );
    assert_eq!(
        changed(&pool, updated, Some(1), 1, ROOMY).await.unwrap(),
        [(2, Did::Both)]
    );
    assert_eq!(
        changed(&pool, updated, Some(2), 1, ROOMY).await.unwrap(),
        Vec::<(i64, Did)>::new()
    );
    assert_eq!(
        changed(&pool, deleted, None, 10, ROOMY).await.unwrap(),
        removed([3])
    );
    assert_eq!(
        changed(&pool, deleted_again, None, 10, ROOMY)
            .await
            .unwrap(),
        removed([4])
    );
}

/// A delete of every row lists those the file still held, not those deleted before.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_file_emptied_at_the_snapshot_lists_only_the_rows_it_still_held() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    append(&pool, &data, &[1, 2, 3, 4]).await;
    let (ctx, _catalog) = session(&pool, &data).await;

    run(&ctx, "DELETE FROM lake.main.t WHERE id = 3").await;
    let deleted = head(&pool).await;
    run(&ctx, "DELETE FROM lake.main.t").await;
    let emptied = head(&pool).await;

    assert_eq!(
        changed(&pool, deleted, None, 10, ROOMY).await.unwrap(),
        removed([3])
    );
    assert_eq!(
        changed(&pool, emptied, None, 10, ROOMY).await.unwrap(),
        removed([1, 2, 4])
    );
}

/// A delete file that records no deletion's snapshot, as a keyed write commits it, holds
/// every position deleted through it: its own are those the one before it lacks.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_delete_file_without_snapshots_is_read_against_the_one_before_it() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    append(&pool, &data, &[1, 2, 3, 4]).await;
    let (data_file_id, path): (i64, String) = sqlx::query_as(
        "SELECT data_file_id, path FROM lake.ducklake_data_file WHERE end_snapshot IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    let delete = async |positions: &[i64]| -> i64 {
        let previous: Option<i64> = sqlx::query_scalar(
            "SELECT delete_file_id FROM lake.ducklake_delete_file WHERE end_snapshot IS NULL",
        )
        .fetch_optional(&pool)
        .await
        .unwrap();
        let tables =
            DuckLakeTableWriter::new(writer(&pool, &data).await, Arc::new(LocalFileSystem::new()))
                .unwrap();
        let delete = tables
            .write_delete_file("main", "t", &path, positions)
            .await
            .unwrap();
        let mut transaction = tables.transaction();
        transaction
            .stage_deletes(
                "main",
                "t",
                &schema(),
                &[DeleteFileEntry {
                    data_file_id,
                    expected_prev_delete_file: previous,
                    delete,
                }],
                &[],
            )
            .unwrap();
        transaction.commit().await.unwrap();
        head(&pool).await
    };
    let first = delete(&[0]).await;
    let second = delete(&[0, 1]).await;

    assert_eq!(
        changed(&pool, first, None, 10, ROOMY).await.unwrap(),
        removed([1])
    );
    assert_eq!(
        changed(&pool, second, None, 10, ROOMY).await.unwrap(),
        removed([2])
    );
}

/// Rows inserted, updated and deleted while inlined, and file rows whose deletion is kept
/// inlined, are read from the catalog; a flush of them changes no key, and the snapshots
/// that made them read the same from where it moved them, the update's deletion from a
/// delete file that begins at the earlier deletion.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn inlined_inserts_and_deletions_are_read_and_a_flush_changes_none() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    append(&pool, &data, &[1, 2, 3, 4]).await;
    let (ctx, catalog) = session(&pool, &data).await;
    set(
        &lake_writer(&pool, &data).await,
        "data_inlining_row_limit",
        "10",
    )
    .await;

    let inserted = inline(&pool, &data, [8, 7, 9]).await;
    run(&ctx, "DELETE FROM lake.main.t WHERE id IN (2, 7)").await;
    let deleted = head(&pool).await;
    run(&ctx, "UPDATE lake.main.t SET name = 'NINE' WHERE id = 9").await;
    let updated = head(&pool).await;
    let delete_files: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM lake.ducklake_delete_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(delete_files, 0, "the deletions are kept inlined");

    let read = async || {
        (
            changed(&pool, inserted, None, 10, ROOMY).await.unwrap(),
            changed(&pool, deleted, None, 10, ROOMY).await.unwrap(),
            changed(&pool, updated, None, 10, ROOMY).await.unwrap(),
        )
    };
    let inlined = read().await;
    assert_eq!(
        inlined,
        (wrote([7, 8, 9]), removed([2, 7]), vec![(9, Did::Both)])
    );

    catalog
        .flush_inlined_data(&ctx.state(), None, None)
        .await
        .unwrap();
    let flushed = head(&pool).await;
    assert!(flushed > updated);
    assert!(
        files_added(&pool, inserted).await > 0,
        "the flush moved the inlined rows into a file"
    );
    assert_eq!(
        changed(&pool, flushed, None, 10, ROOMY).await.unwrap(),
        Vec::<(i64, Did)>::new()
    );
    assert_eq!(read().await, inlined);
}

/// A flushed file holds the rows of several snapshots; reading one of them decodes only
/// the row groups whose embedded snapshots can hold it.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_flushed_file_is_read_only_where_it_holds_the_snapshot() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    append(&pool, &data, &[100_000]).await;
    let (ctx, catalog) = session(&pool, &data).await;
    let lake = lake_writer(&pool, &data).await;
    set(&lake, "data_inlining_row_limit", "1000").await;
    set(&lake, "parquet_row_group_size", "64").await;

    let first = inline(&pool, &data, 1..=600).await;
    let second = inline(&pool, &data, 601..=603).await;
    catalog
        .flush_inlined_data(&ctx.state(), None, None)
        .await
        .unwrap();
    let flushed = head(&pool).await;
    let spanning: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM lake.ducklake_data_file
         WHERE begin_snapshot = $1 AND partial_max = $2",
    )
    .bind(first)
    .bind(second)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(spanning, 1, "one flushed file spans both snapshots");

    assert_eq!(
        changed(&pool, second, None, 10, 150).await.unwrap(),
        wrote(601..=603)
    );
    assert_eq!(
        changed(&pool, first, None, 1000, ROOMY).await.unwrap(),
        wrote(1..=600)
    );
    assert_eq!(
        changed(&pool, flushed, None, 10, ROOMY).await.unwrap(),
        Vec::<(i64, Did)>::new()
    );
}

/// A merge of files lists nothing, and the snapshots that wrote them read the same from
/// the file it wrote. The single-catalog writer does not merge, so the merge is laid out
/// as `merge_adjacent_files` commits one: a file holding each row with its row id and
/// the snapshot that wrote it, visible from the first of them, in place of the files.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_merge_lists_nothing_and_earlier_snapshots_read_alike() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let first = append(&pool, &data, &[1, 2]).await;
    let second = append(&pool, &data, &[3, 4]).await;
    let table = table_id(&pool, "t").await;
    let column_ids: Vec<i64> = sqlx::query_scalar(
        "SELECT column_id FROM lake.ducklake_column
         WHERE table_id = $1 AND end_snapshot IS NULL ORDER BY column_order",
    )
    .bind(table)
    .fetch_all(&pool)
    .await
    .unwrap();
    let rows = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("rowid", DataType::Int64, false),
        Field::new("snapshot", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        rows,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(StringArray::from_iter_values(
                (1..=4).map(|id| format!("row {id}")),
            )),
            Arc::new(Int64Array::from(vec![0, 1, 2, 3])),
            Arc::new(Int64Array::from(vec![first, first, second, second])),
        ],
    )
    .unwrap();
    let file =
        DuckLakeTableWriter::new(writer(&pool, &data).await, Arc::new(LocalFileSystem::new()))
            .unwrap()
            .write_compacted_file(
                "main",
                "t",
                &schema(),
                &column_ids,
                &column_ids,
                &[batch],
                true,
                None,
            )
            .await
            .unwrap();
    let merge = snapshot_of(&pool, &data, &format!("merge_adjacent:{table}")).await;
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "DELETE FROM lake.ducklake_file_column_stats WHERE table_id = {table};
         DELETE FROM lake.ducklake_data_file WHERE table_id = {table};"
    )))
    .execute(&pool)
    .await
    .unwrap();
    // The file's id is made by a function that names the lake's tables without its schema.
    let mut in_lake = LakePool::in_schema(pool.clone(), LAKE)
        .acquire()
        .await
        .unwrap();
    sqlx::query(
        "INSERT INTO lake.ducklake_data_file
             (table_id, path, path_is_relative, file_size_bytes, footer_size, record_count,
              row_id_start, begin_snapshot, partial_max)
         VALUES ($1, $2, $3, $4, $5, $6, NULL, $7, $8)",
    )
    .bind(table)
    .bind(&file.path)
    .bind(file.path_is_relative)
    .bind(file.file_size_bytes)
    .bind(file.footer_size)
    .bind(file.record_count)
    .bind(first)
    .bind(second)
    .execute(&mut *in_lake)
    .await
    .unwrap();

    assert_eq!(
        changed(&pool, merge, None, 10, ROOMY).await.unwrap(),
        Vec::<(i64, Did)>::new()
    );
    assert_eq!(
        changed(&pool, first, None, 10, ROOMY).await.unwrap(),
        wrote([1, 2])
    );
    assert_eq!(
        changed(&pool, second, None, 10, ROOMY).await.unwrap(),
        wrote([3, 4])
    );
}

/// Strings are ordered by their UTF-8 bytes, UUIDs by their bytes unsigned, and rows
/// whose key is null are not listed.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn string_and_uuid_keys_come_in_byte_order_and_null_keys_are_left_out() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let strings = write_table(
        &pool,
        &data,
        "s",
        Arc::new(StringArray::from(vec![
            Some("b"),
            Some("é"),
            None,
            Some("a"),
            Some("日本"),
            Some("z"),
        ])),
    )
    .await;
    let uuid = |first: u8| {
        let mut bytes = [first; 16];
        bytes[15] = 1;
        bytes.to_vec()
    };
    let uuids = write_table(
        &pool,
        &data,
        "u",
        Arc::new(
            FixedSizeBinaryArray::try_from_sparse_iter_with_size(
                [Some(uuid(0x80)), Some(uuid(0x00)), None, Some(uuid(0x7f))].into_iter(),
                16,
            )
            .unwrap(),
        ),
    )
    .await;

    let string = |value: &str| ScalarValue::Utf8View(Some(value.to_string()));
    let strings_table = table_at(&pool, strings, "s").await;
    assert_eq!(
        keys_of(&strings_table, "key", Some(string("b")), 2, ROOMY)
            .await
            .unwrap(),
        [(string("z"), Did::Wrote), (string("é"), Did::Wrote)]
    );
    assert_eq!(
        keys_of(&strings_table, "key", Some(string("é")), 10, ROOMY)
            .await
            .unwrap(),
        [(string("日本"), Did::Wrote)]
    );
    assert_eq!(
        keys_of(&strings_table, "key", None, 10, ROOMY)
            .await
            .unwrap()
            .len(),
        5
    );

    let key = |first: u8| ScalarValue::FixedSizeBinary(16, Some(uuid(first)));
    let uuids_table = table_at(&pool, uuids, "u").await;
    assert_eq!(
        keys_of(&uuids_table, "key", None, 10, ROOMY).await.unwrap(),
        [(key(0x00), Did::Wrote), (key(0x7f), Did::Wrote), (key(0x80), Did::Wrote)]
    );
    assert_eq!(
        keys_of(&uuids_table, "key", Some(key(0x7f)), 10, ROOMY)
            .await
            .unwrap(),
        [(key(0x80), Did::Wrote)]
    );
}

/// A key whose bounds do not keep its order is refused, and so is a null to read after.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_float_key_and_a_null_after_are_refused() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let floats = write_table(
        &pool,
        &data,
        "f",
        Arc::new(Float64Array::from(vec![-0.0, 0.0, 1.5])),
    )
    .await;
    let refused = keys_of(&table_at(&pool, floats, "f").await, "key", None, 10, ROOMY).await;
    assert!(
        matches!(refused, Err(DuckLakeError::Unsupported(_))),
        "{refused:?}"
    );

    let ids = append(&pool, &data, &[1, 2]).await;
    let refused = keys_of(
        &table_at(&pool, ids, "t").await,
        "id",
        Some(ScalarValue::Int64(None)),
        10,
        ROOMY,
    )
    .await;
    assert!(
        matches!(refused, Err(DuckLakeError::InvalidConfig(_))),
        "{refused:?}"
    );
    let missing = keys_of(&table_at(&pool, ids, "t").await, "nothing", None, 10, ROOMY).await;
    assert!(
        matches!(missing, Err(DuckLakeError::InvalidConfig(_))),
        "{missing:?}"
    );
}

/// A snapshot the catalog no longer keeps is refused as every read of a window is.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_expired_snapshot_is_refused() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let snapshot = append(&pool, &data, &[1, 2]).await;
    append(&pool, &data, &[3]).await;
    let table = table_at(&pool, snapshot, "t").await;
    sqlx::query("DELETE FROM lake.ducklake_snapshot WHERE snapshot_id = $1")
        .bind(snapshot)
        .execute(&pool)
        .await
        .unwrap();

    let refused = keys_of(&table, "id", None, 10, ROOMY).await;
    assert!(
        matches!(refused, Err(DuckLakeError::InvalidSnapshot(_))),
        "{refused:?}"
    );
}
