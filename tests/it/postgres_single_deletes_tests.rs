#![cfg(feature = "write-postgres")]
//! `DELETE` and `UPDATE` on the single-catalog Postgres writer, against a lake in a
//! Postgres schema of its own. Each statement is one snapshot that supersedes the
//! delete file of every data file it touches, readable by us and by DuckDB.

use std::sync::Arc;

use arrow::array::{Array, Int64Array, RecordBatch, StringArray, StringViewArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion::prelude::*;
use object_store::local::LocalFileSystem;
use sqlx::postgres::PgPool;
use tempfile::TempDir;
use testcontainers::runners::AsyncRunner;
use testcontainers::{ContainerAsync, ImageExt};
use testcontainers_modules::postgres::Postgres;

use datafusion::catalog::CatalogProvider;
use datafusion::common::DFSchema;
use datafusion_ducklake::metadata_provider::MetadataProvider;
use datafusion_ducklake::metadata_writer::{
    DeleteFileEntry, DeleteFileInfo, MetadataWriter, WriteMode,
};
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeError, DuckLakeTable, DuckLakeTableWriter, LakePool,
    PostgresMetadataProvider, PostgresSingleCatalogMetadataWriter, RewrittenFile, RowsWithin,
    TableLock, TableWriteOptions, register_ducklake_functions,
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

/// The writer for the lake in [`LAKE`], its data under `data`.
async fn writer(pool: &PgPool, data: &TempDir) -> Arc<PostgresSingleCatalogMetadataWriter> {
    let writer =
        PostgresSingleCatalogMetadataWriter::from_lake(LakePool::in_schema(pool.clone(), LAKE))
            .await
            .unwrap();
    let path = format!("{}/", data.path().display());
    let writer = tokio::task::spawn_blocking(move || {
        writer.initialize_schema().unwrap();
        writer.set_data_path(&path).unwrap();
        // These tests are about delete files, which an inlined deletion would
        // take the place of.
        writer
            .set_global_setting("data_inlining_row_limit", "0")
            .unwrap();
        writer
    })
    .await
    .unwrap();
    Arc::new(writer)
}

/// The columns of `main.t`.
fn schema() -> Schema {
    Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ])
}

/// Writes `main.t (id, name)` with ids 1 to 4, as one data file.
async fn seed(pool: &PgPool, data: &TempDir) {
    let batch = RecordBatch::try_new(
        Arc::new(schema()),
        vec![
            Arc::new(Int64Array::from_iter_values(1..=4)),
            Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
        ],
    )
    .unwrap();
    DuckLakeTableWriter::new(writer(pool, data).await, Arc::new(LocalFileSystem::new()))
        .unwrap()
        .write_table("main", "t", &[batch])
        .await
        .unwrap();
}

fn provider(pool: &PgPool) -> PostgresMetadataProvider {
    PostgresMetadataProvider::from_lake(LakePool::in_schema(pool.clone(), LAKE))
}

/// A session that can write the lake as `lake`, with the DuckLake table functions.
async fn session(pool: &PgPool, data: &TempDir) -> SessionContext {
    let catalog =
        DuckLakeCatalog::with_writer(Arc::new(provider(pool)), writer(pool, data).await).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog));
    register_ducklake_functions(&ctx, Arc::new(provider(pool)));
    ctx
}

/// The rows affected by a `DELETE` or `UPDATE`.
async fn affected(ctx: &SessionContext, sql: &str) -> u64 {
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<UInt64Array>()
        .unwrap()
        .value(0)
}

/// `(id, name)` rows of `sql`, whose first two columns they are.
async fn rows(ctx: &SessionContext, sql: &str) -> Vec<(i64, String)> {
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    batches
        .iter()
        .flat_map(|batch| {
            let id = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .clone();
            let name = arrow::compute::cast(batch.column(1), &DataType::Utf8).unwrap();
            let name = name.as_any().downcast_ref::<StringArray>().unwrap().clone();
            (0..batch.num_rows())
                .map(move |i| (id.value(i), name.value(i).to_string()))
                .collect::<Vec<_>>()
        })
        .collect()
}

async fn head(pool: &PgPool) -> i64 {
    sqlx::query_scalar("SELECT MAX(snapshot_id) FROM lake.ducklake_snapshot")
        .fetch_one(pool)
        .await
        .unwrap()
}

/// `(delete_count, end_snapshot)` of every delete file, oldest first.
async fn delete_files(pool: &PgPool) -> Vec<(i64, Option<i64>)> {
    sqlx::query_as(
        "SELECT delete_count, end_snapshot FROM lake.ducklake_delete_file
         ORDER BY delete_file_id",
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn delete_and_update_are_one_snapshot_each() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let seeded = head(&pool).await;
    let ctx = session(&pool, &data).await;

    assert_eq!(
        affected(&ctx, "DELETE FROM lake.main.t WHERE id = 1").await,
        1
    );
    let deleted = head(&pool).await;
    assert_eq!(deleted, seeded + 1);
    assert_eq!(delete_files(&pool).await, [(1, None)]);

    assert_eq!(
        affected(&ctx, "UPDATE lake.main.t SET name = 'B' WHERE id = 2").await,
        1
    );
    let updated = head(&pool).await;
    assert_eq!(updated, deleted + 1);
    // The update's delete file carries both deleted positions, each with the
    // snapshot it was deleted in, and takes the first one's place, as official
    // DuckLake rewrites a data file's delete file.
    assert_eq!(delete_files(&pool).await, [(2, None)]);

    assert_eq!(
        rows(&ctx, "SELECT id, name FROM lake.main.t ORDER BY id").await,
        [(2, "B".into()), (3, "c".into()), (4, "d".into())]
    );
    let changes = format!(
        "SELECT id, change_type FROM ducklake_table_changes('main.t', {updated}, {updated})
         ORDER BY change_type"
    );
    assert_eq!(
        rows(&ctx, &changes).await,
        [(2, "update_postimage".into()), (2, "update_preimage".into())]
    );
    let before =
        format!("SELECT id, name FROM ducklake_table_at('main', 't', {seeded}) ORDER BY id");
    assert_eq!(
        rows(&ctx, &before).await,
        [(1, "a".into()), (2, "b".into()), (3, "c".into()), (4, "d".into())]
    );
    // The rewritten delete file still reads the first deletion alone at its own
    // snapshot.
    let between =
        format!("SELECT id, name FROM ducklake_table_at('main', 't', {deleted}) ORDER BY id");
    assert_eq!(
        rows(&ctx, &between).await,
        [(2, "b".into()), (3, "c".into()), (4, "d".into())]
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_delete_read_against_a_superseded_delete_file_conflicts() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let base = head(&pool).await;
    let ctx = session(&pool, &data).await;
    // Another writer deletes from the file after `base`.
    affected(&ctx, "DELETE FROM lake.main.t WHERE id = 1").await;

    let data_file_id: i64 = sqlx::query_scalar("SELECT data_file_id FROM lake.ducklake_data_file")
        .fetch_one(&pool)
        .await
        .unwrap();
    let writer =
        DuckLakeTableWriter::new(writer(&pool, &data).await, Arc::new(LocalFileSystem::new()))
            .unwrap();
    // A delete staged as if the file had no delete file yet.
    let stale = DeleteFileEntry {
        data_file_id,
        expected_prev_delete_file: None,
        delete: DeleteFileInfo::new("never-written.parquet", 1, 1),
    };
    let mut transaction = writer
        .transaction()
        .with_options(&TableWriteOptions::default().with_expected_base_snapshot_id(base));
    transaction
        .stage_deletes("main", "t", &schema(), &[stale], &[])
        .unwrap();
    let committed = transaction.commit().await;

    assert!(
        matches!(committed, Err(DuckLakeError::Conflict(_))),
        "{committed:?}"
    );
    assert_eq!(
        head(&pool).await,
        base + 1,
        "the refused delete left a snapshot"
    );
    assert_eq!(delete_files(&pool).await, [(1, None)]);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_keyed_update_commits_in_one_snapshot() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let seeded = head(&pool).await;
    let ctx = session(&pool, &data).await;
    let provider = ctx.table_provider("lake.main.t").await.unwrap();
    let table = (provider.as_ref() as &dyn std::any::Any)
        .downcast_ref::<DuckLakeTable>()
        .unwrap();
    let staged = RecordBatch::try_new(
        Arc::new(schema()),
        vec![Arc::new(Int64Array::from(vec![2, 9])), Arc::new(StringArray::from(vec!["B", "z"]))],
    )
    .unwrap();

    table
        .keyed_mutation(&["id"])
        .update_by_keys(&ctx.state(), vec![staged])
        .await
        .unwrap();

    assert_eq!(head(&pool).await, seeded + 1);
    assert_eq!(
        rows(&ctx, "SELECT id, name FROM lake.main.t ORDER BY id").await,
        [(1, "a".into()), (2, "B".into()), (3, "c".into()), (4, "d".into())]
    );
}

/// `main.t` as the lake has it now, read only.
async fn table(pool: &PgPool) -> Arc<dyn datafusion::catalog::TableProvider> {
    let provider = provider(pool);
    let catalog = tokio::task::spawn_blocking(move || DuckLakeCatalog::new(provider).unwrap())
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

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_keyed_write_reads_the_live_rows_it_names_and_commits_once() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let ctx = session(&pool, &data).await;
    affected(&ctx, "DELETE FROM lake.main.t WHERE id = 3").await;
    let base = head(&pool).await;

    let provider = table(&pool).await;
    let table = provider.downcast_ref::<DuckLakeTable>().unwrap();
    assert_eq!(table.snapshot(), base);
    let schema = DFSchema::try_from(table.data_schema().as_ref().clone()).unwrap();
    let predicate = ctx
        .state()
        .create_physical_expr(
            col("id").in_list(vec![lit(2_i64), lit(3_i64), lit(9_i64)], false),
            &schema,
        )
        .unwrap();
    let matched = table.matching_rows(&ctx.state(), &predicate).await.unwrap();

    // Row 3 is deleted and 9 was never written, so only row 2, at position 1.
    let [file] = matched.as_slice() else {
        panic!("{matched:?}");
    };
    assert_eq!(file.positions, [1]);
    assert_eq!(file.deleted, [2].into());
    let ids = file
        .rows
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(ids.values().as_ref(), [2]);

    // Replace row 2 and add row 9 in one snapshot, against the snapshot read.
    let writer =
        DuckLakeTableWriter::new(writer(&pool, &data).await, Arc::new(LocalFileSystem::new()))
            .unwrap();
    let batch = |ids: Vec<i64>, names: Vec<&str>| {
        RecordBatch::try_new(
            table.data_schema(),
            vec![Arc::new(Int64Array::from(ids)), Arc::new(StringViewArray::from(names))],
        )
        .unwrap()
    };
    let delete = writer
        .write_delete_file("main", "t", &file.data_file_path, &[1, 2])
        .await
        .unwrap();
    let entry = DeleteFileEntry {
        data_file_id: file.data_file_id,
        expected_prev_delete_file: file.delete_file_id,
        delete,
    };
    let at_base = TableWriteOptions::new().with_expected_base_snapshot_id(base);
    let mut transaction = writer.transaction().with_options(&at_base);
    transaction
        .stage_write_with_deletes(
            "main",
            "t",
            &table.data_schema(),
            WriteMode::Append,
            &[batch(vec![2, 9], vec!["B", "i"])],
            &[entry],
            &[],
        )
        .await
        .unwrap();
    let committed = transaction.commit().await.unwrap();
    assert_eq!(committed[0].snapshot_id, base + 1);
    assert_eq!(
        rows(&ctx, "SELECT id, name FROM lake.main.t ORDER BY id").await,
        [(1, "a".into()), (2, "B".into()), (4, "d".into()), (9, "i".into())]
    );

    // A second write read at the same snapshot finds the table moved on.
    let mut stale = writer.transaction().with_options(&at_base);
    stale
        .stage_write(
            "main",
            "t",
            &table.data_schema(),
            WriteMode::Append,
            &[batch(vec![10], vec!["j"])],
        )
        .await
        .unwrap();
    let refused = stale.commit().await;
    assert!(
        matches!(refused, Err(DuckLakeError::Conflict(_))),
        "{refused:?}"
    );
    assert_eq!(head(&pool).await, base + 1);
}

/// `predicate` over `table`'s data columns, planned in `ctx`.
fn planned(
    ctx: &SessionContext,
    table: &DuckLakeTable,
    predicate: Expr,
) -> Arc<dyn datafusion::physical_expr::PhysicalExpr> {
    let schema = DFSchema::try_from(table.data_schema().as_ref().clone()).unwrap();
    ctx.state()
        .create_physical_expr(predicate, &schema)
        .unwrap()
}

/// What a bounded read answers within `max_bytes`: `None` when too large, else
/// each file's id, positions and rows and the bytes the read held.
async fn within(
    ctx: &SessionContext,
    table: &DuckLakeTable,
    predicate: &Arc<dyn datafusion::physical_expr::PhysicalExpr>,
    max_bytes: usize,
) -> Option<(Vec<(i64, Vec<i64>, RecordBatch)>, usize)> {
    match table
        .matching_rows_within(&ctx.state(), predicate, max_bytes)
        .await
        .unwrap()
    {
        RowsWithin::Rows {
            files,
            bytes,
        } => Some((summary(&files), bytes)),
        RowsWithin::TooLarge => None,
    }
}

fn summary(matched: &[datafusion_ducklake::MatchedRows]) -> Vec<(i64, Vec<i64>, RecordBatch)> {
    matched
        .iter()
        .map(|file| (file.data_file_id, file.positions.clone(), file.rows.clone()))
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_bounded_read_stops_at_its_budget_before_the_files_after_it() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let ctx = session(&pool, &data).await;
    // Small files after the first, one row each.
    for id in 5..15 {
        affected(&ctx, &format!("INSERT INTO lake.main.t VALUES ({id}, 'e')")).await;
    }

    let provider = table(&pool).await;
    let table = provider.downcast_ref::<DuckLakeTable>().unwrap();
    let predicate = planned(&ctx, table, col("id").gt(lit(0_i64)));
    let all = table.matching_rows(&ctx.state(), &predicate).await.unwrap();
    assert_eq!(all.len(), 11);

    // Within the budget, the bounded read answers as the unbounded one, holding
    // what its rows' buffers take, a few KiB a file of a few rows.
    let (files, bytes) = within(&ctx, table, &predicate, usize::MAX).await.unwrap();
    assert_eq!(files, summary(&all));
    assert!(bytes < all.len() * (8 << 10), "{bytes}");
    // The budget is what it held at most: exactly that fits, a byte less does not.
    assert_eq!(
        within(&ctx, table, &predicate, bytes).await.unwrap().1,
        bytes
    );
    assert!(within(&ctx, table, &predicate, bytes - 1).await.is_none());

    // With the last file gone, a read that reaches it fails, and a read whose
    // budget the first file passes stops before it.
    let name = std::path::Path::new(&all[10].data_file_path)
        .file_name()
        .unwrap();
    std::fs::remove_file(file_named(data.path(), name).unwrap()).unwrap();
    assert!(table.matching_rows(&ctx.state(), &predicate).await.is_err());
    assert!(within(&ctx, table, &predicate, 1).await.is_none());
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_bounded_read_counts_a_dictionary_its_batches_share_once() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    // 64 rows of one 64 KiB value, which the file stores once, in its dictionary.
    let value = "x".repeat(64 << 10);
    let batch = RecordBatch::try_new(
        Arc::new(schema()),
        vec![
            Arc::new(Int64Array::from_iter_values(1..=64)),
            Arc::new(StringArray::from(vec![value.as_str(); 64])),
        ],
    )
    .unwrap();
    DuckLakeTableWriter::new(writer(&pool, &data).await, Arc::new(LocalFileSystem::new()))
        .unwrap()
        .write_table("main", "t", &[batch])
        .await
        .unwrap();
    // Read in batches of 4 rows, each sharing the dictionary.
    let catalog =
        DuckLakeCatalog::with_writer(Arc::new(provider(&pool)), writer(&pool, &data).await)
            .unwrap();
    let ctx = SessionContext::new_with_config(SessionConfig::new().with_batch_size(4));
    ctx.register_catalog("lake", Arc::new(catalog));

    let provider = table(&pool).await;
    let table = provider.downcast_ref::<DuckLakeTable>().unwrap();
    let predicate = planned(&ctx, table, col("id").gt(lit(0_i64)));
    let (files, bytes) = within(&ctx, table, &predicate, usize::MAX).await.unwrap();
    assert_eq!(
        files,
        summary(&table.matching_rows(&ctx.state(), &predicate).await.unwrap())
    );
    // Sixteen batches, charged a dictionary each, would hold at least 1 MiB.
    assert!(bytes < 4 * (64 << 10), "{bytes}");
    assert!(within(&ctx, table, &predicate, bytes).await.is_some());
}

/// The file called `name` under `dir`, however deep.
fn file_named(dir: &std::path::Path, name: &std::ffi::OsStr) -> Option<std::path::PathBuf> {
    std::fs::read_dir(dir).unwrap().find_map(|entry| {
        let path = entry.unwrap().path();
        if path.is_dir() {
            file_named(&path, name)
        } else {
            (path.file_name() == Some(name)).then_some(path)
        }
    })
}

/// Every file under `dir`, however deep.
fn files_under(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| {
            if path.is_dir() {
                files_under(&path)
            } else {
                1
            }
        })
        .sum()
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_delete_file_handed_to_a_stage_that_fails_is_removed() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let files = files_under(data.path());
    let writer =
        DuckLakeTableWriter::new(writer(&pool, &data).await, Arc::new(LocalFileSystem::new()))
            .unwrap();
    let data_file: (i64, String) =
        sqlx::query_as("SELECT data_file_id, path FROM lake.ducklake_data_file")
            .fetch_one(&pool)
            .await
            .unwrap();
    let delete = writer
        .write_delete_file("main", "t", &data_file.1, &[0])
        .await
        .unwrap();
    assert_eq!(files_under(data.path()), files + 1);

    // A null id, which the table does not allow, fails the stage.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, true),
        Field::new("name", DataType::Utf8View, true),
    ]));
    let rows = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from(vec![None::<i64>])),
            Arc::new(StringViewArray::from(vec!["x"])),
        ],
    )
    .unwrap();
    let entry = DeleteFileEntry {
        data_file_id: data_file.0,
        expected_prev_delete_file: None,
        delete,
    };
    let mut transaction = writer.transaction();
    let staged = transaction
        .stage_write_with_deletes(
            "main",
            "t",
            &schema,
            WriteMode::Append,
            &[rows],
            &[entry],
            &[],
        )
        .await;
    assert!(staged.is_err(), "{staged:?}");
    assert_eq!(files_under(data.path()), files, "the delete file was left");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_table_lock_holds_the_tables_other_writers_off() {
    let (pool, _container) = database().await.unwrap();
    let lake = LakePool::in_schema(pool.clone(), LAKE);
    let other_lake = LakePool::in_schema(pool.clone(), "other");
    let wait = std::time::Duration::from_millis(300);

    let held = lake.lock_tables(["main.t"]).await.unwrap();
    // Another table, and the same table in another lake, are not held.
    lake.lock_tables(["main.u"])
        .await
        .unwrap()
        .release()
        .await
        .unwrap();
    other_lake
        .lock_tables(["main.t"])
        .await
        .unwrap()
        .release()
        .await
        .unwrap();
    assert!(
        tokio::time::timeout(wait, lake.lock_tables(["main.t"]))
            .await
            .is_err(),
        "a second holder took a held lock"
    );

    held.release().await.unwrap();
    tokio::time::timeout(wait, lake.lock_tables(["main.t"]))
        .await
        .expect("the released lock is free")
        .unwrap();

    // A dropped lock is released as well.
    drop(lake.lock_tables(["main.v"]).await.unwrap());
    tokio::time::timeout(
        std::time::Duration::from_secs(5),
        lake.lock_tables(["main.v"]),
    )
    .await
    .expect("the dropped lock is free")
    .unwrap();
}

/// The advisory lock requests `pool`'s database holds waiting.
async fn waiting_locks(pool: &PgPool) -> i64 {
    sqlx::query_scalar("SELECT COUNT(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted")
        .fetch_one(pool)
        .await
        .unwrap()
}

/// A lock pool's connections ask the server to notice a peer that went away, also while an answer
/// to it is unacknowledged where the server can.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_lock_pools_connections_ask_the_server_to_notice_a_dead_peer() {
    for (tag, unacknowledged) in [("11-alpine", None), ("16-alpine", Some("30000"))] {
        let container = Postgres::default().with_tag(tag).start().await.unwrap();
        let port = container.get_host_port_ipv4(5432).await.unwrap();
        let pool = LakePool::connect_for_locks(
            &format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres"),
            1,
        )
        .await
        .unwrap();
        let asked: (String, String, String, Option<String>) = sqlx::query_as(
            "SELECT current_setting('tcp_keepalives_idle'), \
             current_setting('tcp_keepalives_interval'), \
             current_setting('tcp_keepalives_count'), current_setting('tcp_user_timeout', true)",
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        let unacknowledged = unacknowledged.map(str::to_owned);
        assert_eq!(
            asked,
            ("15".into(), "5".into(), "3".into(), unacknowledged),
            "{tag}"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_bounded_wait_for_a_table_lock_is_ended_by_the_server() {
    let (pool, container) = database().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    // The locks' own pool, of two connections, so what waits on it is counted beside it.
    let small = LakePool::connect_for_locks(
        &format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres"),
        2,
    )
    .await
    .unwrap();
    let lake = LakePool::in_schema(small, LAKE);
    let bound = std::time::Duration::from_secs(2);
    let moment = std::time::Duration::from_millis(200);
    let holder = LakePool::in_schema(pool.clone(), LAKE);
    let held = holder.lock_tables(["main.t"]).await.unwrap();

    // Waited out, it is refused as PostgreSQL refuses it, for all its keys together.
    let started = std::time::Instant::now();
    let refused = lake
        .lock_tables_within(["main.s", "main.t"], bound)
        .await
        .unwrap_err();
    assert_eq!(
        refused
            .as_database_error()
            .and_then(|error| error.code())
            .as_deref(),
        Some("55P03"),
        "{refused:?}"
    );
    assert!(started.elapsed() < 2 * bound, "{:?}", started.elapsed());
    assert!(TableLock::waited_out(&refused));
    lake.lock_tables_within(["main.s"], bound)
        .await
        .expect("a refused caller holds no key it had")
        .release()
        .await
        .unwrap();

    // Two callers that gave up leave their requests, which fill the pool.
    for _ in 0..2 {
        assert!(
            tokio::time::timeout(moment, lake.lock_tables_within(["main.t"], bound))
                .await
                .is_err()
        );
    }
    assert_eq!(waiting_locks(&pool).await, 2);
    // One that gives up before it has a connection takes none and asks for nothing.
    assert!(
        tokio::time::timeout(moment, lake.lock_tables_within(["main.t"], 5 * bound))
            .await
            .is_err()
    );
    // One whose time passes first is told that it had no connection.
    let unconnected = lake
        .lock_tables_within(["main.u"], moment)
        .await
        .unwrap_err();
    assert!(
        matches!(unconnected, sqlx::Error::PoolTimedOut),
        "{unconnected:?}"
    );
    assert!(TableLock::waited_out(&unconnected));
    // The server ends both requests though the table is held on, and the pool is free.
    tokio::time::sleep(bound).await;
    assert_eq!(waiting_locks(&pool).await, 0);
    let other = lake.lock_tables_within(["main.u"], bound).await.unwrap();
    other.release().await.unwrap();
    held.release().await.unwrap();
    lake.lock_tables_within(["main.t"], bound)
        .await
        .unwrap()
        .release()
        .await
        .unwrap();
    // A wait longer than the clock can count is one without a bound, not a panic.
    lake.lock_tables_within(["main.t"], std::time::Duration::MAX)
        .await
        .unwrap()
        .release()
        .await
        .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn lock_tables_takes_each_key_once_in_order() {
    let (pool, _container) = database().await.unwrap();
    let lake = LakePool::in_schema(pool.clone(), LAKE);
    let names = ["main.u", "main.t", "main.w", "main.t", "main.u"];
    let mut expected: Vec<(i32, i32)> =
        sqlx::query_as("SELECT hashtext($1), hashtext(name) FROM unnest($2::text[]) name")
            .bind(lake.schema().unwrap())
            .bind(&names[..])
            .fetch_all(&pool)
            .await
            .unwrap();
    expected.sort_unstable();
    expected.dedup();
    assert_eq!(expected.len(), 3, "three tables");

    let held = lake.lock_tables(names).await.unwrap();
    assert_eq!(held.keys(), expected, "each key once, by the key itself");
    let advisory: i64 =
        sqlx::query_scalar("SELECT COUNT(*) FROM pg_locks WHERE locktype = 'advisory' AND granted")
            .fetch_one(&pool)
            .await
            .unwrap();
    assert_eq!(advisory, 3, "one lock per key");
    held.release().await.unwrap();

    // Lockers of overlapping tables named in opposite orders take them in one
    // order, so none waits on another in a cycle; PostgreSQL would refuse one.
    let forward = ["main.a", "main.b", "main.c"];
    let backward = ["main.c", "main.b", "main.a"];
    let rounds = (0..20).map(|round| {
        let lake = lake.clone();
        async move {
            let names = if round % 2 == 0 {
                forward
            } else {
                backward
            };
            let lock = lake.lock_tables(names).await?;
            tokio::task::yield_now().await;
            lock.release().await
        }
    });
    let finished = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        futures::future::join_all(rounds),
    )
    .await
    .expect("every locker finished");
    for round in finished {
        round.unwrap();
    }
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_login_that_may_only_change_rows_commits_to_a_lake() {
    let (pool, container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    // A login with the lake's rows and sequences, but no right to create anything.
    sqlx::raw_sql(
        "CREATE ROLE rows_only LOGIN PASSWORD 'rows_only';
         GRANT USAGE ON SCHEMA lake TO rows_only;
         GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA lake TO rows_only;
         GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA lake TO rows_only;",
    )
    .execute(&pool)
    .await
    .unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let rows_only = LakePool::connect(
        &format!("postgresql://rows_only:rows_only@127.0.0.1:{port}/postgres"),
        4,
    )
    .await
    .unwrap();
    let writer = Arc::new(
        PostgresSingleCatalogMetadataWriter::from_lake(LakePool::in_schema(
            rows_only.clone(),
            LAKE,
        ))
        .await
        .unwrap(),
    );
    let catalog = DuckLakeCatalog::with_writer(
        Arc::new(PostgresMetadataProvider::from_lake(LakePool::in_schema(
            rows_only, LAKE,
        ))),
        writer.clone(),
    )
    .unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog));

    assert_eq!(
        affected(&ctx, "DELETE FROM lake.main.t WHERE id = 1").await,
        1
    );
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8View, true),
        ])),
        vec![Arc::new(Int64Array::from(vec![5])), Arc::new(StringViewArray::from(vec!["e"]))],
    )
    .unwrap();
    let writer = DuckLakeTableWriter::new(writer, Arc::new(LocalFileSystem::new())).unwrap();
    let mut transaction = writer.transaction();
    transaction
        .stage_write("main", "t", &batch.schema(), WriteMode::Append, &[batch])
        .await
        .unwrap();
    transaction.commit().await.unwrap();
    assert_eq!(
        rows(&ctx, "SELECT id, name FROM lake.main.t ORDER BY id").await,
        [(2, "b".into()), (3, "c".into()), (4, "d".into()), (5, "e".into())]
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_lakes_data_path_is_none_until_it_is_created() {
    let (pool, _container) = database().await.unwrap();
    let lake = PostgresSingleCatalogMetadataWriter::from_lake(LakePool::in_schema(
        pool.clone(),
        "not_yet",
    ))
    .await
    .unwrap();
    assert_eq!(lake.data_path().await.unwrap(), None);
    let lake = tokio::task::spawn_blocking(move || {
        lake.initialize_schema().unwrap();
        lake
    })
    .await
    .unwrap();
    assert_eq!(
        lake.data_path().await.unwrap(),
        None,
        "created, but given no path"
    );
    let lake = tokio::task::spawn_blocking(move || {
        lake.set_data_path("s3://bucket/lake/").unwrap();
        lake
    })
    .await
    .unwrap();
    assert_eq!(
        lake.data_path().await.unwrap().as_deref(),
        Some("s3://bucket/lake/")
    );
}

#[cfg(feature = "metadata-duckdb")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn duckdb_reads_our_deletes_and_updates() {
    let (pool, container) = database().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let ctx = session(&pool, &data).await;
    affected(&ctx, "DELETE FROM lake.main.t WHERE id = 1").await;
    affected(&ctx, "UPDATE lake.main.t SET name = 'B' WHERE id = 2").await;

    crate::common::ensure_ducklake_installed();
    let duckdb = duckdb::Connection::open_in_memory().unwrap();
    duckdb
        .execute_batch("INSTALL postgres; LOAD postgres; LOAD ducklake;")
        .unwrap();
    let dsn = format!("host=127.0.0.1 port={port} dbname=postgres user=postgres password=postgres");
    duckdb
        .execute_batch(&format!(
            "ATTACH 'ducklake:postgres:{dsn}' AS ours (METADATA_SCHEMA '{LAKE}', READ_ONLY)"
        ))
        .unwrap();
    let mut read = duckdb
        .prepare("SELECT id, name FROM ours.main.t ORDER BY id")
        .unwrap();
    let read: Vec<(i64, String)> = read
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(read, [(2, "B".into()), (3, "c".into()), (4, "d".into())]);
}

/// A window of a table's changes lists the delete files in use in it, and not each one the
/// table has had, which a writer that hands over a new one for every save leaves many of.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_window_of_changes_reads_only_the_delete_files_in_use_in_it() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let id: i64 = sqlx::query_scalar("SELECT table_id FROM lake.ducklake_table")
        .fetch_one(&pool)
        .await
        .unwrap();
    let files =
        DuckLakeTableWriter::new(writer(&pool, &data).await, Arc::new(LocalFileSystem::new()))
            .unwrap();
    for gone in 1..=3_i64 {
        let provider = table(&pool).await;
        let file = provider
            .downcast_ref::<DuckLakeTable>()
            .unwrap()
            .files()
            .unwrap()
            .remove(0);
        let positions: Vec<i64> = (0..gone).collect();
        let path = format!("{}/main/t/{}", data.path().display(), file.file.path);
        let delete = files
            .write_delete_file("main", "t", &path, &positions)
            .await
            .unwrap();
        let entry = DeleteFileEntry {
            data_file_id: file.data_file_id,
            expected_prev_delete_file: file.delete_file_id,
            delete,
        };
        let (writer, base) = (writer(&pool, &data).await, head(&pool).await);
        tokio::task::spawn_blocking(move || {
            writer.commit_positional_deletes(id, "main", "t", base, &[entry])
        })
        .await
        .unwrap()
        .unwrap();
    }
    assert_eq!(delete_files(&pool).await.len(), 3);
    let last = head(&pool).await;
    for (from, listed) in [(last, 1), (last - 1, 2), (last - 2, 3)] {
        let files = provider(&pool)
            .get_delete_files_added_between_snapshots(id, from, last)
            .unwrap();
        assert_eq!(files.len(), listed, "from {from} to {last}");
        let ctx = session(&pool, &data).await;
        let sql = format!(
            "SELECT id, name FROM ducklake_table_deletions('main.t', {from}, {last}) ORDER BY id"
        );
        let deleted: Vec<_> = rows(&ctx, &sql)
            .await
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        let expected: Vec<i64> = (4 - listed as i64..=3).collect();
        assert_eq!(deleted, expected, "from {from} to {last}");
    }
    // One that ends inside a window it began before, one that ends as it begins, and one in use.
    sqlx::query(
        "UPDATE lake.ducklake_delete_file SET begin_snapshot = begins, end_snapshot = ends
         FROM (SELECT delete_file_id AS id, begins, ends
               FROM (SELECT delete_file_id, row_number() OVER (ORDER BY delete_file_id) AS nth
                     FROM lake.ducklake_delete_file) AS file
               JOIN (VALUES (1, 10, 12), (2, 12, 12), (3, 13, NULL)) AS saved (n, begins, ends)
                   ON n = nth) AS numbered
         WHERE delete_file_id = numbered.id",
    )
    .execute(&pool)
    .await
    .unwrap();
    for ((from, to), listed) in [
        ((10, 13), vec![10, 12, 13]),
        ((11, 11), vec![10]),
        ((12, 12), vec![12]),
        ((13, 13), vec![13]),
        ((14, 14), vec![13]),
    ] {
        let files = provider(&pool)
            .get_delete_files_added_between_snapshots(id, from, to)
            .unwrap();
        let mut begins: Vec<i64> = files.iter().map(|file| file.snapshot_id).collect();
        begins.sort_unstable();
        assert_eq!(begins, listed, "{from} to {to}");
    }
}

/// Deleting and updating rows writes delete files, which are changes of the table,
/// listed with the snapshot that wrote each.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn deletes_and_updates_are_listed_as_changes_of_their_table() {
    use datafusion_ducklake::MetadataProvider;

    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let seeded = head(&pool).await;
    let ctx = session(&pool, &data).await;
    affected(&ctx, "DELETE FROM lake.main.t WHERE id = 1").await;
    let deleted = head(&pool).await;
    affected(&ctx, "UPDATE lake.main.t SET name = 'B' WHERE id = 2").await;
    let updated = head(&pool).await;
    assert!(!delete_files(&pool).await.is_empty());

    let table: i64 = sqlx::query_scalar(
        "SELECT table_id FROM lake.ducklake_table WHERE table_name = 't' AND end_snapshot IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    let listed = tokio::task::spawn_blocking({
        let provider = provider(&pool);
        move || provider.list_table_changes(table, Some(seeded)).unwrap()
    })
    .await
    .unwrap()
    .into_iter()
    .map(|change| change.snapshot_id)
    .collect::<Vec<_>>();
    assert_eq!(listed, [deleted, updated]);
}

/// A table's row changes say which snapshots removed rows from what the catalog keeps, not
/// from the change ledger alone: a flush that moves inlined deletes of file rows into delete
/// files names them `deleted_from_table` as a delete does, and a delete into a data file
/// that already has a delete file rewrites it from its earliest deletion, as such a flush
/// does, so the catalog cannot tell those two apart.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_flush_moving_deletes_removes_no_rows_and_a_delete_does() {
    use datafusion_ducklake::{CommitMessages, MetadataProvider, RowChangeLimit, RowsRemoved};

    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let seeded = head(&pool).await;
    let table: i64 = sqlx::query_scalar(
        "SELECT table_id FROM lake.ducklake_table WHERE table_name = 't' AND end_snapshot IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    let writer = writer(&pool, &data).await;
    let catalog =
        Arc::new(DuckLakeCatalog::with_writer(Arc::new(provider(&pool)), writer.clone()).unwrap());
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", catalog.clone());
    let entry = async |snapshot: i64| -> String {
        sqlx::query_scalar(
            "SELECT changes_made FROM lake.ducklake_snapshot_changes WHERE snapshot_id = $1",
        )
        .bind(snapshot)
        .fetch_one(&pool)
        .await
        .unwrap()
    };
    let inlining = async |limit: &'static str| {
        let writer = writer.clone();
        tokio::task::spawn_blocking(move || {
            writer
                .set_global_setting("data_inlining_row_limit", limit)
                .unwrap()
        })
        .await
        .unwrap();
    };
    // A delete into a delete file, and a second delete into the same data file, which
    // rewrites its delete file from the first.
    affected(&ctx, "DELETE FROM lake.main.t WHERE id = 1").await;
    let deleted = head(&pool).await;
    affected(&ctx, "DELETE FROM lake.main.t WHERE id = 4").await;
    let rewritten = head(&pool).await;
    assert_eq!(
        entry(rewritten).await,
        format!("deleted_from_table:{table}")
    );
    // Rows in a second file, one of them deleted into a delete file of its own.
    ctx.sql("INSERT INTO lake.main.t VALUES (5, 'e'), (6, 'f')")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let appended = head(&pool).await;
    affected(&ctx, "DELETE FROM lake.main.t WHERE id = 6").await;
    let deleted_six = head(&pool).await;
    // Deletes kept inlined in the catalog, then flushed into the first file's delete file,
    // which they replace from the first deletion: the flush's entry names its deletes alone.
    inlining("10").await;
    affected(&ctx, "DELETE FROM lake.main.t WHERE id = 2").await;
    let inlined = head(&pool).await;
    affected(&ctx, "DELETE FROM lake.main.t WHERE id = 3").await;
    let inlined_later = head(&pool).await;
    catalog
        .flush_inlined_data(&ctx.state(), None, None)
        .await
        .unwrap();
    let flushed = head(&pool).await;
    assert_eq!(entry(flushed).await, format!("deleted_from_table:{table}"));
    // A flush that also writes inlined rows to files, as DuckDB's or this crate's records
    // one: its entry names the flush beside the deletes it moved, and it replaces the
    // second file's delete file with one beginning at that file's first deletion.
    let flushed_rows = tokio::task::spawn_blocking({
        let writer = writer.clone();
        move || writer.create_snapshot().unwrap()
    })
    .await
    .unwrap();
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "INSERT INTO lake.ducklake_snapshot_changes (snapshot_id, changes_made)
             VALUES ({flushed_rows}, 'deleted_from_table:{table},inline_flush:{table}')
             ON CONFLICT (snapshot_id) DO UPDATE SET changes_made = EXCLUDED.changes_made;
         CREATE TEMP TABLE replaced AS
             SELECT * FROM lake.ducklake_delete_file
             WHERE table_id = {table} AND begin_snapshot = {deleted_six};
         DELETE FROM lake.ducklake_delete_file
             WHERE table_id = {table} AND begin_snapshot = {deleted_six};
         UPDATE replaced SET delete_file_id = delete_file_id + 2000000;
         INSERT INTO lake.ducklake_delete_file SELECT * FROM replaced;"
    )))
    .execute(&pool)
    .await
    .unwrap();
    // A delete beside a flush in one snapshot, as another writer may commit them: its
    // delete file begins there.
    let beside = tokio::task::spawn_blocking({
        let writer = writer.clone();
        move || writer.create_snapshot().unwrap()
    })
    .await
    .unwrap();
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "INSERT INTO lake.ducklake_snapshot_changes (snapshot_id, changes_made)
             VALUES ({beside}, 'deleted_from_table:{table},inline_flush:{table}')
             ON CONFLICT (snapshot_id) DO UPDATE SET changes_made = EXCLUDED.changes_made;
         CREATE TEMP TABLE copied AS
             SELECT * FROM lake.ducklake_delete_file WHERE table_id = {table} LIMIT 1;
         UPDATE copied SET delete_file_id = delete_file_id + 1000000,
             begin_snapshot = {beside}, end_snapshot = NULL;
         INSERT INTO lake.ducklake_delete_file SELECT * FROM copied;"
    )))
    .execute(&pool)
    .await
    .unwrap();
    // A participant's deletion of a file row kept inlined, as DuckDB records it: named a
    // delete from the table, with its inlined deletion beginning there.
    let participant = tokio::task::spawn_blocking({
        let writer = writer.clone();
        move || writer.create_snapshot().unwrap()
    })
    .await
    .unwrap();
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "INSERT INTO lake.ducklake_snapshot_changes (snapshot_id, changes_made)
             VALUES ({participant}, 'deleted_from_table:{table}')
             ON CONFLICT (snapshot_id) DO UPDATE SET changes_made = EXCLUDED.changes_made;
         CREATE TABLE IF NOT EXISTS lake.ducklake_inlined_delete_{table}
             (file_id BIGINT, row_id BIGINT, begin_snapshot BIGINT);
         INSERT INTO lake.ducklake_inlined_delete_{table} VALUES (1, 3, {participant});"
    )))
    .execute(&pool)
    .await
    .unwrap();

    // Some snapshots carry a commit message, as an application's alterations may.
    sqlx::query(
        "UPDATE lake.ducklake_snapshot_changes SET commit_message = 'marked'
         WHERE snapshot_id = ANY($1)",
    )
    .bind(vec![rewritten, deleted_six, inlined_later])
    .execute(&pool)
    .await
    .unwrap();
    let messaged = tokio::task::spawn_blocking({
        let provider = provider(&pool);
        move || {
            (
                provider
                    .list_table_row_changes(
                        table,
                        Some(seeded),
                        Some(inlined),
                        Some(RowChangeLimit::Newest(2)),
                        CommitMessages::Without("marked"),
                    )
                    .unwrap(),
                provider
                    .list_table_row_changes(
                        table,
                        Some(seeded),
                        None,
                        Some(RowChangeLimit::Oldest(2)),
                        CommitMessages::Without("marked"),
                    )
                    .unwrap(),
                provider
                    .list_table_row_changes(
                        table,
                        Some(seeded),
                        Some(inlined),
                        None,
                        CommitMessages::Only("marked"),
                    )
                    .unwrap(),
            )
        }
    })
    .await
    .unwrap();
    let provider = provider(&pool);
    let listed = tokio::task::spawn_blocking(move || {
        (
            provider
                .list_table_row_changes(table, None, None, None, CommitMessages::Any)
                .unwrap(),
            provider
                .list_table_row_changes(
                    table,
                    Some(seeded),
                    Some(inlined),
                    None,
                    CommitMessages::Any,
                )
                .unwrap(),
            provider
                .list_table_row_changes(
                    table,
                    Some(seeded),
                    Some(inlined),
                    Some(RowChangeLimit::Newest(2)),
                    CommitMessages::Any,
                )
                .unwrap(),
            provider
                .list_table_row_changes(
                    table,
                    Some(seeded),
                    Some(inlined),
                    Some(RowChangeLimit::Oldest(2)),
                    CommitMessages::Any,
                )
                .unwrap(),
            provider
                .list_table_row_changes(
                    table,
                    Some(deleted),
                    None,
                    Some(RowChangeLimit::Oldest(3)),
                    CommitMessages::Any,
                )
                .unwrap(),
        )
    })
    .await
    .unwrap();
    let told = |changes: &[datafusion_ducklake::TableRowChange]| {
        changes
            .iter()
            .map(|change| (change.snapshot_id, change.inserted, change.removed))
            .collect::<Vec<_>>()
    };
    use RowsRemoved::{No, Unknown, Yes};
    assert_eq!(
        told(&listed.0),
        [
            (seeded, true, No),
            (deleted, false, Yes),
            // Rewritten from the first delete, as a flush rewrites: only its changes tell.
            (rewritten, false, Unknown),
            (appended, true, No),
            (deleted_six, false, Yes),
            (inlined, false, Yes),
            (inlined_later, false, Yes),
            // The flush that moved them leaves the same rows as the rewrite.
            (flushed, false, Unknown),
            // A flush that names itself may share its snapshot with a delete: only its
            // changes tell.
            (flushed_rows, false, Unknown),
            (beside, false, Yes),
            (participant, false, Yes),
        ]
    );
    // Within a window, its ends included.
    assert_eq!(
        told(&listed.1),
        [
            (deleted, false, Yes),
            (rewritten, false, Unknown),
            (appended, true, No),
            (deleted_six, false, Yes),
            (inlined, false, Yes),
        ]
    );
    // The newest of them as far as a limit reaches, still in snapshot order.
    assert_eq!(
        told(&listed.2),
        [(deleted_six, false, Yes), (inlined, false, Yes)]
    );
    // The oldest of them as far as a limit reaches, read forward from the window's start.
    assert_eq!(
        told(&listed.3),
        [(deleted, false, Yes), (rewritten, false, Unknown)]
    );
    // Through the latest when the window has no end.
    assert_eq!(
        told(&listed.4),
        [(rewritten, false, Unknown), (appended, true, No), (deleted_six, false, Yes),]
    );
    // A snapshot a message leaves out is left out before the limit counts, from either
    // end, and a snapshot with no message is never one a message admits alone.
    assert_eq!(
        told(&messaged.0),
        [(appended, true, No), (inlined, false, Yes)]
    );
    assert_eq!(
        told(&messaged.1),
        [(deleted, false, Yes), (appended, true, No)]
    );
    assert_eq!(
        told(&messaged.2),
        [(rewritten, false, Unknown), (deleted_six, false, Yes)]
    );
}

/// `(rowid, id, name)` of every live row of `main.t`, by id, read through a row-lineage
/// catalog.
async fn lineage(pool: &PgPool) -> Vec<(i64, i64, String)> {
    let catalog = DuckLakeCatalog::new(provider(pool))
        .unwrap()
        .with_row_lineage(true);
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog));
    let batches = ctx
        .sql("SELECT rowid, id, name FROM lake.main.t ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    batches
        .iter()
        .flat_map(|batch| {
            let column = |index: usize| {
                arrow::compute::cast(batch.column(index), &DataType::Int64)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .clone()
            };
            let (rowid, id) = (column(0), column(1));
            let name = arrow::compute::cast(batch.column(2), &DataType::Utf8).unwrap();
            let name = name.as_any().downcast_ref::<StringArray>().unwrap().clone();
            (0..batch.num_rows())
                .map(move |i| (rowid.value(i), id.value(i), name.value(i).to_string()))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// `live`'s rows of `table`, each name upper-cased.
fn upper_cased(table: &DuckLakeTable, live: &datafusion_ducklake::LiveRows) -> RecordBatch {
    let names = arrow::compute::cast(live.rows.rows.column(1), &DataType::Utf8).unwrap();
    let names = names.as_any().downcast_ref::<StringArray>().unwrap();
    let upper: Vec<String> = names
        .iter()
        .map(|name| name.unwrap().to_uppercase())
        .collect();
    RecordBatch::try_new(
        table.data_schema(),
        vec![
            live.rows.rows.column(0).clone(),
            Arc::new(StringViewArray::from(
                upper.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap()
}

/// Stages `rows` in place of `live`'s rows of `table`, in one snapshot.
async fn rewrite(
    pool: &PgPool,
    data: &TempDir,
    table: &DuckLakeTable,
    live: &datafusion_ducklake::LiveRows,
    rows: &RecordBatch,
) -> datafusion_ducklake::Result<()> {
    let writer =
        DuckLakeTableWriter::new(writer(pool, data).await, Arc::new(LocalFileSystem::new()))
            .unwrap();
    let at = TableWriteOptions::new().with_expected_base_snapshot_id(table.snapshot());
    let mut transaction = writer.transaction().with_options(&at);
    transaction
        .stage_rewritten_rows(
            table,
            "main",
            "t",
            &[RewrittenFile {
                read: live,
                rows,
            }],
        )
        .await?;
    transaction.commit().await.map(|_| ())
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_file_rewritten_in_bounded_reads_keeps_each_rows_rowid() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    // A second file, whose rowids start after the first's rows, with a row deleted: its
    // rowids are not its positions.
    let more = RecordBatch::try_new(
        Arc::new(schema()),
        vec![
            Arc::new(Int64Array::from_iter_values(5..=8)),
            Arc::new(StringArray::from(vec!["e", "f", "g", "h"])),
        ],
    )
    .unwrap();
    DuckLakeTableWriter::new(writer(&pool, &data).await, Arc::new(LocalFileSystem::new()))
        .unwrap()
        .append_table("main", "t", &[more])
        .await
        .unwrap();
    let ctx = session(&pool, &data).await;
    assert_eq!(
        affected(&ctx, "DELETE FROM lake.main.t WHERE id = 6").await,
        1
    );
    let before = lineage(&pool).await;
    let rowid = |id: i64| before.iter().find(|row| row.1 == id).unwrap().0;
    let opened = table(&pool).await;
    let lake = opened.downcast_ref::<DuckLakeTable>().unwrap();
    let files = lake.files().unwrap();
    let second = files
        .iter()
        .max_by_key(|file| file.data_file_id)
        .unwrap()
        .clone();
    assert!(second.delete_file.is_some());

    // A read of no rows or no bytes would make no progress.
    for (rows, bytes) in [(0, 1 << 20), (2, 0)] {
        assert!(
            lake.live_rows_of(&ctx.state(), second.data_file_id, rows, bytes)
                .await
                .is_err()
        );
    }

    // The first two live rows, past the deleted one, each with the rowid it reads with.
    let first = lake
        .live_rows_of(&ctx.state(), second.data_file_id, 2, 1 << 20)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(first.rows.positions, [0, 2]);
    assert_eq!(first.rows.deleted, [1].into());
    assert!(first.more);
    assert_eq!(first.row_ids, [rowid(5), rowid(7)]);
    assert_ne!(first.row_ids, first.rows.positions);

    // Rows that are not as many as were read are refused.
    let rows = upper_cased(lake, &first);
    assert!(
        rewrite(&pool, &data, lake, &first, &rows.slice(0, 1))
            .await
            .is_err()
    );
    rewrite(&pool, &data, lake, &first, &rows).await.unwrap();

    // The rewritten rows keep their rowids with their new values, in a file of their own,
    // and the next read skips the rows the file's delete file now masks.
    let opened = table(&pool).await;
    let lake = opened.downcast_ref::<DuckLakeTable>().unwrap();
    let files = lake.files().unwrap();
    assert_eq!(files.len(), 3);
    let next = lake
        .live_rows_of(&ctx.state(), second.data_file_id, 4, 1 << 20)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(next.rows.positions, [3]);
    assert!(!next.more);
    assert_eq!(next.rows.deleted, [0, 1, 2].into());
    assert_eq!(next.row_ids, [rowid(8)]);
    let after = lineage(&pool).await;
    let expected: Vec<_> = before
        .iter()
        .map(|(rowid, id, name)| match id {
            5 | 7 => (*rowid, *id, name.to_uppercase()),
            _ => (*rowid, *id, name.clone()),
        })
        .collect();
    assert_eq!(after, expected);

    // A file of rows with embedded rowids, rewritten again, keeps them too.
    let embedded = files.iter().max_by_key(|file| file.data_file_id).unwrap();
    let again = lake
        .live_rows_of(&ctx.state(), embedded.data_file_id, 4, 1 << 20)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(again.row_ids, [rowid(5), rowid(7)]);
    let rows = upper_cased(lake, &again);
    rewrite(&pool, &data, lake, &again, &rows).await.unwrap();
    assert_eq!(lineage(&pool).await, after);
}

/// A table holding an inlined row says so, and a read of a file's live rows refuses it.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_table_holding_an_inlined_row_refuses_a_read_of_a_files_live_rows() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    seed(&pool, &data).await;
    let ctx = session(&pool, &data).await;
    let opened = table(&pool).await;
    let lake = opened.downcast_ref::<DuckLakeTable>().unwrap();
    assert!(!lake.holds_inlined_rows().unwrap());
    let [seeded] = <[_; 1]>::try_from(lake.files().unwrap()).unwrap();

    // A writer that inlines, as DuckDB does, keeps a small insert in the catalog; this
    // crate's single-catalog writer writes every insert to a file, so the row is laid out
    // as such a writer lays it out.
    let (table_id, snapshot, version): (i64, i64, i64) = sqlx::query_as(
        "SELECT t.table_id, s.snapshot_id, s.schema_version
         FROM lake.ducklake_table t,
              (SELECT snapshot_id, schema_version FROM lake.ducklake_snapshot
               ORDER BY snapshot_id DESC LIMIT 1) s
         WHERE t.table_name = 't' AND t.end_snapshot IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    let inlined = format!("ducklake_inlined_data_{table_id}_{version}");
    sqlx::raw_sql(sqlx::AssertSqlSafe(format!(
        "CREATE TABLE lake.{inlined} (
             row_id BIGINT, begin_snapshot BIGINT, end_snapshot BIGINT, id BIGINT, name BYTEA);
         INSERT INTO lake.ducklake_inlined_data_tables (table_id, table_name, schema_version)
             VALUES ({table_id}, '{inlined}', {version});
         INSERT INTO lake.{inlined} VALUES (4, {snapshot}, NULL, 5, convert_to('e', 'UTF8'));"
    )))
    .execute(&pool)
    .await
    .unwrap();
    let opened = table(&pool).await;
    let lake = opened.downcast_ref::<DuckLakeTable>().unwrap();
    assert_eq!(lake.files().unwrap().len(), 1, "the row is inlined");
    assert!(lake.holds_inlined_rows().unwrap());
    let refused = lake
        .live_rows_of(&ctx.state(), seeded.data_file_id, 4, 1 << 20)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        refused
            .contains("reading rows by position from a table with inlined rows is not supported"),
        "{refused}"
    );
}
