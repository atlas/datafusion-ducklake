#![cfg(feature = "write-postgres")]
//! What a commit on the single-catalog Postgres writer is conditional on beside
//! its own rows: tables it reads and does not write, its receipt and its
//! deadline, each checked in the catalog transaction that makes it.

use std::sync::Arc;

use arrow::array::{Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use chrono::{DateTime, Utc};
use object_store::local::LocalFileSystem;
use sqlx::postgres::PgPool;
use tempfile::TempDir;
use testcontainers::ContainerAsync;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::postgres::Postgres;

use datafusion_ducklake::metadata_writer::{MetadataWriter, WriteMode};
use datafusion_ducklake::{
    CommitFences, DuckLakeError, DuckLakeTableWriter, LakePool, MetadataProvider,
    PostgresMetadataProvider, PostgresSingleCatalogMetadataWriter, SnapshotCommitMetadata,
    TableWriteOptions,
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

async fn table_writer(pool: &PgPool, data: &TempDir) -> DuckLakeTableWriter {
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
    DuckLakeTableWriter::new(Arc::new(writer), Arc::new(LocalFileSystem::new())).unwrap()
}

fn provider(pool: &PgPool) -> PostgresMetadataProvider {
    PostgresMetadataProvider::from_lake(LakePool::in_schema(pool.clone(), LAKE))
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]))
}

fn batch(ids: std::ops::RangeInclusive<i64>) -> RecordBatch {
    RecordBatch::try_new(schema(), vec![Arc::new(Int64Array::from_iter_values(ids))]).unwrap()
}

/// Creates `main.<table>` with one row, returning its table id.
async fn seed(writer: &DuckLakeTableWriter, pool: &PgPool, table: &str) -> i64 {
    writer
        .append_table("main", table, &[batch(1..=1)])
        .await
        .unwrap();
    let provider = provider(pool);
    let snapshot = provider.get_current_snapshot().unwrap();
    let schema = provider
        .get_schema_by_name("main", snapshot)
        .unwrap()
        .unwrap();
    provider
        .get_table_by_name(schema.schema_id, table, snapshot)
        .unwrap()
        .unwrap()
        .table_id
}

async fn head(pool: &PgPool) -> i64 {
    sqlx::query_scalar("SELECT MAX(snapshot_id) FROM lake.ducklake_snapshot")
        .fetch_one(pool)
        .await
        .unwrap()
}

/// The live data files of the lake.
async fn data_files(pool: &PgPool) -> i64 {
    sqlx::query_scalar("SELECT COUNT(*) FROM lake.ducklake_data_file WHERE end_snapshot IS NULL")
        .fetch_one(pool)
        .await
        .unwrap()
}

/// Parquet files under `dir`, however deep.
fn parquet_files(dir: &std::path::Path) -> i64 {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| {
            if path.is_dir() {
                parquet_files(&path)
            } else {
                i64::from(path.extension().is_some_and(|ext| ext == "parquet"))
            }
        })
        .sum()
}

/// The metadata database's clock.
async fn database_now(pool: &PgPool) -> DateTime<Utc> {
    sqlx::query_scalar("SELECT clock_timestamp()")
        .fetch_one(pool)
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_condition_only_stage_refuses_a_commit_after_its_table_moved() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    seed(&writer, &pool, "t").await;
    let read = seed(&writer, &pool, "u").await;
    let base = head(&pool).await;
    writer
        .append_table("main", "u", &[batch(2..=2)])
        .await
        .unwrap();
    let before = head(&pool).await;
    let files = data_files(&pool).await;

    let options = TableWriteOptions::new().with_expected_base_snapshot_id(base);
    let mut transaction = writer.transaction().with_options(&options);
    transaction
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(2..=3)])
        .await
        .unwrap();
    transaction.stage_unchanged("main", "u", read).unwrap();
    let refused = transaction.commit().await.unwrap_err();

    assert!(matches!(refused, DuckLakeError::Conflict(_)), "{refused}");
    assert_eq!(head(&pool).await, before, "no snapshot");
    assert_eq!(data_files(&pool).await, files, "no data file registered");
    assert_eq!(parquet_files(data.path()), files, "staged files removed");

    // Read at the table's current base, the same write commits.
    let options = TableWriteOptions::new().with_expected_base_snapshot_id(before);
    let mut transaction = writer.transaction().with_options(&options);
    transaction
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(2..=3)])
        .await
        .unwrap();
    transaction.stage_unchanged("main", "u", read).unwrap();
    let committed = transaction.commit().await.unwrap()[0].snapshot_id;

    // A table dropped since the base moved as well.
    let catalog =
        PostgresSingleCatalogMetadataWriter::from_lake(LakePool::in_schema(pool.clone(), LAKE))
            .await
            .unwrap();
    assert!(catalog.drop_table("main", "u").await.unwrap());
    let options = TableWriteOptions::new().with_expected_base_snapshot_id(committed);
    let mut transaction = writer.transaction().with_options(&options);
    transaction
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(4..=4)])
        .await
        .unwrap();
    transaction.stage_unchanged("main", "u", read).unwrap();
    let refused = transaction.commit().await.unwrap_err();
    assert!(matches!(refused, DuckLakeError::Conflict(_)), "{refused}");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_condition_only_stage_moves_no_table_head() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let written = seed(&writer, &pool, "t").await;
    let read = seed(&writer, &pool, "u").await;
    let base = head(&pool).await;
    let read_head = provider(&pool).get_table_head(read, base).unwrap();

    let options = TableWriteOptions::new().with_expected_base_snapshot_id(base);
    let mut transaction = writer.transaction().with_options(&options);
    transaction.stage_unchanged("main", "u", read).unwrap();
    transaction
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(2..=3)])
        .await
        .unwrap();
    let results = transaction.commit().await.unwrap();
    let snapshot = results[0].snapshot_id;

    assert_eq!(snapshot, base + 1, "one snapshot");
    assert_eq!(results[0].table_id, read);
    assert_eq!(results[0].records_written, 0);
    assert_eq!(
        provider(&pool).get_table_head(read, snapshot).unwrap(),
        read_head
    );
    assert_eq!(
        provider(&pool).get_table_head(written, snapshot).unwrap(),
        Some(snapshot)
    );
    let changes: Option<String> = sqlx::query_scalar(
        "SELECT changes_made FROM lake.ducklake_snapshot_changes WHERE snapshot_id = $1",
    )
    .bind(snapshot)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(changes, Some(format!("inserted_into_table:{written}")));

    // A commit of condition-only stages alone changes nothing, and is refused.
    let options = TableWriteOptions::new().with_expected_base_snapshot_id(snapshot);
    let mut transaction = writer.transaction().with_options(&options);
    transaction.stage_unchanged("main", "u", read).unwrap();
    let refused = transaction.commit().await.unwrap_err();
    assert!(
        matches!(refused, DuckLakeError::InvalidConfig(_)),
        "{refused}"
    );

    // Without a base the stage conditions nothing, and is refused.
    let mut transaction = writer.transaction();
    transaction
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(4..=4)])
        .await
        .unwrap();
    transaction.stage_unchanged("main", "u", read).unwrap();
    let refused = transaction.commit().await.unwrap_err();
    assert!(
        matches!(refused, DuckLakeError::InvalidConfig(_)),
        "{refused}"
    );
    assert_eq!(head(&pool).await, snapshot, "no snapshot");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_commit_whose_receipt_landed_since_is_refused() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    seed(&writer, &pool, "t").await;
    let since = head(&pool).await;
    let receipt = TableWriteOptions::new()
        .with_commit_metadata(SnapshotCommitMetadata::new().with_extra_info("receipt-1"));
    let once = CommitFences::new().with_once_since(since);

    // Both are staged before either commits: the check is the commit's own.
    let mut first = writer
        .transaction()
        .with_options(&receipt)
        .with_fences(once);
    first
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(2..=2)])
        .await
        .unwrap();
    let mut second = writer
        .transaction()
        .with_options(&receipt)
        .with_fences(once);
    second
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(3..=3)])
        .await
        .unwrap();
    let landed = first.commit().await.unwrap()[0].snapshot_id;
    let files = data_files(&pool).await;
    let refused = second.commit().await.unwrap_err();

    assert!(
        matches!(refused, DuckLakeError::ReceiptCommitted { snapshot_id } if snapshot_id == landed),
        "{refused}"
    );
    assert_eq!(head(&pool).await, landed, "no snapshot");
    assert_eq!(data_files(&pool).await, files, "no data file registered");
    assert_eq!(parquet_files(data.path()), files, "staged files removed");

    // A receipt committed at or before `since` does not hold a commit back.
    let mut again = writer
        .transaction()
        .with_options(&receipt)
        .with_fences(CommitFences::new().with_once_since(landed));
    again
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(3..=3)])
        .await
        .unwrap();
    again.commit().await.unwrap();

    // A commit without a receipt cannot be made once.
    let mut unnamed = writer.transaction().with_fences(once);
    unnamed
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(4..=4)])
        .await
        .unwrap();
    let refused = unnamed.commit().await.unwrap_err();
    assert!(
        matches!(refused, DuckLakeError::InvalidConfig(_)),
        "{refused}"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_commit_past_its_deadline_is_refused() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    seed(&writer, &pool, "t").await;
    let before = head(&pool).await;
    let files = data_files(&pool).await;
    let deadline = database_now(&pool).await;

    let mut late = writer
        .transaction()
        .with_fences(CommitFences::new().with_apply_until(deadline));
    late.stage_write("main", "t", &schema(), WriteMode::Append, &[batch(2..=2)])
        .await
        .unwrap();
    let refused = late.commit().await.unwrap_err();

    assert!(
        matches!(refused, DuckLakeError::DeadlinePassed { now, .. } if now > deadline),
        "{refused}"
    );
    assert_eq!(head(&pool).await, before, "no snapshot");
    assert_eq!(data_files(&pool).await, files, "no data file registered");
    assert_eq!(parquet_files(data.path()), files, "staged files removed");

    let deadline = database_now(&pool).await + chrono::Duration::minutes(2);
    let mut timely = writer
        .transaction()
        .with_fences(CommitFences::new().with_apply_until(deadline));
    timely
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(2..=2)])
        .await
        .unwrap();
    let snapshot = timely.commit().await.unwrap()[0].snapshot_id;
    assert_eq!(snapshot, before + 1);
}
