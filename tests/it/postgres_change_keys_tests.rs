#![cfg(feature = "write-postgres")]
//! The keys one snapshot changed in a table ([`DuckLakeTable::changed_keys`]), on the
//! single-catalog Postgres writer: in key order after a key, as far as a limit reaches,
//! within a budget of key values read.

use std::sync::Arc;

use arrow::array::{Int64Array, RecordBatch, StringArray};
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

use datafusion_ducklake::metadata_writer::{MetadataWriter, WriteMode};
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeError, DuckLakeTable, DuckLakeTableWriter, DuckLakeWriteOptions,
    LakePool, MetadataProvider, PostgresMetadataProvider, PostgresSingleCatalogMetadataWriter,
};

const LAKE: &str = "lake";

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

/// The writer for the lake in [`LAKE`], its data under `data`, inlining no rows.
async fn writer(pool: &PgPool, data: &TempDir) -> Arc<PostgresSingleCatalogMetadataWriter> {
    let writer =
        PostgresSingleCatalogMetadataWriter::from_lake(LakePool::in_schema(pool.clone(), LAKE))
            .await
            .unwrap();
    let path = format!("{}/", data.path().display());
    let writer = tokio::task::spawn_blocking(move || {
        writer.initialize_schema().unwrap();
        writer.set_data_path(&path).unwrap();
        writer
            .set_global_setting("data_inlining_row_limit", "0")
            .unwrap();
        writer
    })
    .await
    .unwrap();
    Arc::new(writer)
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

/// The number of data files snapshot `snapshot` added.
async fn files_added(pool: &PgPool, snapshot: i64) -> i64 {
    sqlx::query_scalar("SELECT COUNT(*) FROM lake.ducklake_data_file WHERE begin_snapshot = $1")
        .bind(snapshot)
        .fetch_one(pool)
        .await
        .unwrap()
}

/// A session that can write the lake as `lake`.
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

/// `main.t` read at `snapshot`.
async fn table_at(pool: &PgPool, snapshot: i64) -> Arc<dyn TableProvider> {
    let provider: Arc<dyn MetadataProvider> = Arc::new(provider(pool));
    let catalog = tokio::task::spawn_blocking(move || {
        DuckLakeCatalog::with_snapshot(provider, snapshot).unwrap()
    })
    .await
    .unwrap();
    catalog
        .schema("main")
        .unwrap()
        .table("t")
        .await
        .unwrap()
        .unwrap()
}

/// The ids `snapshot` changed after `after`, each with whether it wrote the row.
async fn changed_ids(
    table: &Arc<dyn TableProvider>,
    after: Option<i64>,
    limit: usize,
    budget: u64,
) -> Result<Vec<(i64, bool)>, DuckLakeError> {
    let table = table.downcast_ref::<DuckLakeTable>().unwrap();
    let after = after.map(|id| ScalarValue::Int64(Some(id)));
    let keys = table
        .changed_keys(
            &SessionContext::new().state(),
            "id",
            after.as_ref(),
            limit,
            budget,
        )
        .await?;
    Ok(keys
        .into_iter()
        .map(|key| match key.key {
            ScalarValue::Int64(Some(id)) => (id, key.written),
            other => panic!("an id read as {other:?}"),
        })
        .collect())
}

async fn changed(
    pool: &PgPool,
    snapshot: i64,
    after: Option<i64>,
    limit: usize,
    budget: u64,
) -> Result<Vec<(i64, bool)>, DuckLakeError> {
    changed_ids(&table_at(pool, snapshot).await, after, limit, budget).await
}

fn written(ids: impl IntoIterator<Item = i64>) -> Vec<(i64, bool)> {
    ids.into_iter().map(|id| (id, true)).collect()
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
        written(1001..=1005)
    );
    assert_eq!(
        changed(&pool, snapshot, None, 3, 400).await.unwrap(),
        written(1..=3)
    );
    assert_eq!(
        changed(&pool, snapshot, Some(2998), 5, 400).await.unwrap(),
        written(2999..=3000)
    );
    assert_eq!(
        changed(&pool, snapshot, Some(3000), 5, 400).await.unwrap(),
        Vec::<(i64, bool)>::new()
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
        changed(&pool, snapshot, Some(1000), 5, 10_000)
            .await
            .unwrap(),
        written(1001..=1005)
    );
    assert_eq!(
        changed(&pool, snapshot, None, 5000, 10_000).await.unwrap(),
        written(1..=3000)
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

/// An update is a removal and a write of its key; a delete into a data file that has a
/// delete file already is read from the file that rewrites it, and the earlier delete
/// still reads as it did.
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
        changed(&pool, updated, None, 10, 100).await.unwrap(),
        [(2, false), (2, true)]
    );
    assert_eq!(
        changed(&pool, updated, Some(1), 1, 100).await.unwrap(),
        [(2, false)]
    );
    assert_eq!(
        changed(&pool, deleted, None, 10, 100).await.unwrap(),
        [(3, false)]
    );
    assert_eq!(
        changed(&pool, deleted_again, None, 10, 100).await.unwrap(),
        [(4, false)]
    );
}

/// Rows inserted and deleted while inlined, and file rows whose deletion is kept inlined,
/// are read from the catalog; a flush of them changes no key, and the snapshots that made
/// them read the same from where it moved them.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn inlined_inserts_and_deletions_are_read_and_a_flush_changes_none() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    append(&pool, &data, &[1, 2, 3, 4]).await;
    let (ctx, catalog) = session(&pool, &data).await;
    let writer = writer(&pool, &data).await;
    tokio::task::spawn_blocking(move || {
        writer
            .set_global_setting("data_inlining_row_limit", "10")
            .unwrap()
    })
    .await
    .unwrap();

    run(
        &ctx,
        "INSERT INTO lake.main.t VALUES (8, 'eight'), (7, 'seven')",
    )
    .await;
    let inserted = head(&pool).await;
    run(&ctx, "DELETE FROM lake.main.t WHERE id IN (2, 7)").await;
    let deleted = head(&pool).await;
    let delete_files: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM lake.ducklake_delete_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    assert_eq!(delete_files, 0, "the deletions are kept inlined");
    assert_eq!(
        files_added(&pool, inserted).await,
        0,
        "the rows are inlined"
    );

    assert_eq!(
        changed(&pool, inserted, None, 10, 100).await.unwrap(),
        written([7, 8])
    );
    assert_eq!(
        changed(&pool, deleted, None, 10, 100).await.unwrap(),
        [(2, false), (7, false)]
    );

    catalog
        .flush_inlined_data(&ctx.state(), None, None)
        .await
        .unwrap();
    let flushed = head(&pool).await;
    assert!(flushed > deleted);
    assert_eq!(
        changed(&pool, flushed, None, 10, 100).await.unwrap(),
        Vec::<(i64, bool)>::new()
    );
    assert_eq!(
        changed(&pool, inserted, None, 10, 100).await.unwrap(),
        written([7, 8])
    );
    assert_eq!(
        changed(&pool, deleted, None, 10, 100).await.unwrap(),
        [(2, false), (7, false)]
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
    let table = table_at(&pool, snapshot).await;
    sqlx::query("DELETE FROM lake.ducklake_snapshot WHERE snapshot_id = $1")
        .bind(snapshot)
        .execute(&pool)
        .await
        .unwrap();

    let refused = changed_ids(&table, None, 10, 100).await;
    assert!(
        matches!(refused, Err(DuckLakeError::InvalidSnapshot(_))),
        "{refused:?}"
    );
}
