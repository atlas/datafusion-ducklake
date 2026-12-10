#![cfg(feature = "write-postgres")]
//! Table tags a commit checks and writes, on the single-catalog Postgres writer:
//! in the catalog transaction of the commit, beside its rows or alone.

use std::sync::Arc;

use arrow::array::{Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use object_store::local::LocalFileSystem;
use sqlx::postgres::PgPool;
use tempfile::TempDir;
use testcontainers::ContainerAsync;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::postgres::Postgres;

use datafusion_ducklake::metadata_writer::{MetadataWriter, WriteMode};
use datafusion_ducklake::{
    DuckLakeError, DuckLakeTableWriter, LakePool, MetadataProvider, PostgresMetadataProvider,
    PostgresSingleCatalogMetadataWriter, TableTags, TableWriteOptions, TagObjectType, TagTarget,
    TagValue,
};

const LAKE: &str = "lake";
const KEY: &str = "geospatial.fence";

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

fn writes(value: TagValue) -> TableTags {
    TableTags::default().write(KEY, value).unwrap()
}

fn value(value: &str) -> TagValue {
    TagValue::Value(value.to_string())
}

/// `table_id`'s tag `KEY` at `snapshot`: its value and the snapshot it began at.
fn tag(pool: &PgPool, table_id: i64, snapshot: i64) -> Option<(Option<String>, i64)> {
    provider(pool)
        .get_tags(
            TagTarget::Object {
                object_type: TagObjectType::Table,
                object_id: table_id,
            },
            snapshot,
        )
        .unwrap()
        .into_iter()
        .find(|tag| tag.key == KEY)
        .map(|tag| (tag.value, tag.begin_snapshot))
}

async fn head(pool: &PgPool) -> i64 {
    sqlx::query_scalar("SELECT MAX(snapshot_id) FROM lake.ducklake_snapshot")
        .fetch_one(pool)
        .await
        .unwrap()
}

/// How many tag rows the catalog holds of `KEY`, live or ended: a commit that wrote none
/// leaves none, whatever snapshot is read.
async fn tag_rows(pool: &PgPool) -> i64 {
    sqlx::query_scalar("SELECT COUNT(*) FROM lake.ducklake_tag WHERE key = $1")
        .bind(KEY)
        .fetch_one(pool)
        .await
        .unwrap()
}

/// The single-catalog writer of `pool`'s lake.
async fn catalog_writer(pool: &PgPool) -> PostgresSingleCatalogMetadataWriter {
    PostgresSingleCatalogMetadataWriter::from_lake(LakePool::in_schema(pool.clone(), LAKE))
        .await
        .unwrap()
}

/// `changes_made` and `schema_version` of `snapshot`.
async fn recorded(pool: &PgPool, snapshot: i64) -> (String, i64) {
    sqlx::query_as(
        "SELECT c.changes_made, s.schema_version FROM lake.ducklake_snapshot s
         JOIN lake.ducklake_snapshot_changes c USING (snapshot_id)
         WHERE s.snapshot_id = $1",
    )
    .bind(snapshot)
    .fetch_one(pool)
    .await
    .unwrap()
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn tags_set_in_a_commit_are_read_at_its_snapshot() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;
    let before = head(&pool).await;

    let mut transaction = writer.transaction();
    transaction
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(2..=3)])
        .await
        .unwrap();
    transaction
        .stage_tags("main", "t", table, writes(value("a")))
        .unwrap();
    let snapshot = transaction.commit().await.unwrap()[0].snapshot_id;

    assert_eq!(snapshot, before + 1, "one snapshot");
    assert_eq!(
        tag(&pool, table, snapshot),
        Some((Some("a".into()), snapshot))
    );
    assert_eq!(tag(&pool, table, before), None);
    let (changes, version) = recorded(&pool, snapshot).await;
    assert_eq!(changes, format!("inserted_into_table:{table}"));
    assert_eq!(version, recorded(&pool, before).await.1, "no schema change");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_tag_only_commit_leaves_the_table_head() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;
    let before = head(&pool).await;
    let table_head = provider(&pool).get_table_head(table, before).unwrap();

    let mut transaction = writer.transaction();
    transaction
        .stage_tags("main", "t", table, writes(value("a")))
        .unwrap();
    let snapshot = transaction.commit().await.unwrap()[0].snapshot_id;

    assert_eq!(
        provider(&pool).get_table_head(table, snapshot).unwrap(),
        table_head
    );
    assert_eq!(
        tag(&pool, table, snapshot),
        Some((Some("a".into()), snapshot))
    );
    let (changes, version) = recorded(&pool, snapshot).await;
    assert_eq!(changes, format!("altered_table:{table}"));
    assert_eq!(
        version,
        recorded(&pool, before).await.1 + 1,
        "a comment's bump"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_refused_expectation_commits_nothing() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;
    let before = head(&pool).await;
    let files = data_files(&pool).await;

    let mut transaction = writer.transaction();
    transaction
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(2..=3)])
        .await
        .unwrap();
    let tags = TableTags::default()
        .expect(KEY, value("a"))
        .unwrap()
        .write(KEY, value("b"))
        .unwrap();
    transaction.stage_tags("main", "t", table, tags).unwrap();
    let refused = transaction.commit().await.unwrap_err();

    assert!(matches!(refused, DuckLakeError::Conflict(_)), "{refused}");
    assert_eq!(head(&pool).await, before, "no snapshot");
    assert_eq!(tag_rows(&pool).await, 0, "no tag written");
    assert_eq!(data_files(&pool).await, files, "no data file registered");
    assert_eq!(
        parquet_files(data.path()),
        files.len(),
        "staged files removed"
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_expectation_is_checked_when_the_commit_is_made() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;
    let claim = |token: &str| {
        TableTags::default()
            .expect(KEY, TagValue::Absent)
            .unwrap()
            .write(KEY, value(token))
            .unwrap()
    };

    let mut first = writer.transaction();
    first.stage_tags("main", "t", table, claim("a")).unwrap();
    let mut second = writer.transaction();
    second.stage_tags("main", "t", table, claim("b")).unwrap();
    let snapshot = first.commit().await.unwrap()[0].snapshot_id;
    let refused = second.commit().await.unwrap_err();

    assert!(matches!(refused, DuckLakeError::Conflict(_)), "{refused}");
    assert_eq!(head(&pool).await, snapshot);
    assert_eq!(
        tag(&pool, table, snapshot),
        Some((Some("a".into()), snapshot))
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_commit_that_writes_no_rows_and_no_tag_is_refused() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;
    let before = head(&pool).await;

    let mut transaction = writer.transaction();
    let expected = TableTags::default().expect(KEY, TagValue::Absent).unwrap();
    transaction
        .stage_tags("main", "t", table, expected)
        .unwrap();
    let refused = transaction.commit().await.unwrap_err();

    assert!(
        matches!(refused, DuckLakeError::InvalidConfig(_)),
        "{refused}"
    );
    assert_eq!(head(&pool).await, before, "no snapshot");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn writing_a_tag_again_moves_its_begin_and_absent_ends_it() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;
    let commit = |tags: TableTags| {
        let writer = &writer;
        async move {
            let mut transaction = writer.transaction();
            transaction.stage_tags("main", "t", table, tags).unwrap();
            transaction.commit().await.unwrap()[0].snapshot_id
        }
    };

    let first = commit(writes(value("a"))).await;
    let again = commit(
        TableTags::default()
            .expect(KEY, value("a"))
            .unwrap()
            .write(KEY, value("a"))
            .unwrap(),
    )
    .await;
    let ended = commit(writes(TagValue::Absent)).await;

    assert_eq!(tag(&pool, table, first), Some((Some("a".into()), first)));
    assert_eq!(tag(&pool, table, again), Some((Some("a".into()), again)));
    assert_eq!(tag(&pool, table, ended), None);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn tags_of_two_tables_commit_in_one_snapshot_or_none() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let t = seed(&writer, &pool, "t").await;
    let u = seed(&writer, &pool, "u").await;
    let before = head(&pool).await;

    let mut refused = writer.transaction();
    refused
        .stage_tags("main", "t", t, writes(value("a")))
        .unwrap();
    let held = TableTags::default()
        .expect(KEY, value("other"))
        .unwrap()
        .write(KEY, value("a"))
        .unwrap();
    refused.stage_tags("main", "u", u, held).unwrap();
    assert!(matches!(
        refused.commit().await.unwrap_err(),
        DuckLakeError::Conflict(_)
    ));
    assert_eq!(head(&pool).await, before);
    assert_eq!(tag_rows(&pool).await, 0, "no table's tag written");

    let mut both = writer.transaction();
    both.stage_tags("main", "t", t, writes(value("a"))).unwrap();
    both.stage_tags("main", "u", u, writes(value("a"))).unwrap();
    let results = both.commit().await.unwrap();

    assert_eq!(results[0].snapshot_id, before + 1);
    assert_eq!(results[1].snapshot_id, before + 1);
    assert_eq!(
        tag(&pool, t, before + 1),
        Some((Some("a".into()), before + 1))
    );
    assert_eq!(
        tag(&pool, u, before + 1),
        Some((Some("a".into()), before + 1))
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_data_stage_staged_after_tags_takes_them() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;

    let mut transaction = writer.transaction();
    transaction
        .stage_tags("main", "t", table, writes(value("a")))
        .unwrap();
    transaction
        .stage_write("main", "t", &schema(), WriteMode::Append, &[batch(2..=3)])
        .await
        .unwrap();
    let results = transaction.commit().await.unwrap();

    assert_eq!(results.len(), 1, "one stage");
    assert_eq!(results[0].records_written, 2);
    let snapshot = results[0].snapshot_id;
    assert_eq!(
        tag(&pool, table, snapshot),
        Some((Some("a".into()), snapshot))
    );
    assert_eq!(
        recorded(&pool, snapshot).await.0,
        format!("inserted_into_table:{table}")
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn tags_name_the_live_table_by_id_and_name() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    seed(&writer, &pool, "t").await;
    let other = seed(&writer, &pool, "u").await;
    let before = head(&pool).await;

    let mut transaction = writer.transaction();
    transaction
        .stage_tags("main", "t", other, writes(value("a")))
        .unwrap();
    let refused = transaction.commit().await.unwrap_err();

    assert!(
        matches!(refused, DuckLakeError::TableNotFound(_)),
        "{refused}"
    );
    assert_eq!(head(&pool).await, before);
    assert_eq!(tag_rows(&pool).await, 0);
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_tags_only_commit_refuses_a_table_changed_since_its_base() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;
    let base = head(&pool).await;
    writer
        .append_table("main", "t", &[batch(2..=2)])
        .await
        .unwrap();
    let before = head(&pool).await;

    let options = TableWriteOptions::new().with_expected_base_snapshot_id(base);
    let mut transaction = writer.transaction().with_options(&options);
    transaction
        .stage_tags("main", "t", table, writes(value("a")))
        .unwrap();
    let refused = transaction.commit().await.unwrap_err();

    assert!(matches!(refused, DuckLakeError::Conflict(_)), "{refused}");
    assert_eq!(head(&pool).await, before, "no snapshot");
    assert_eq!(tag_rows(&pool).await, 0);

    // At the table's current base, the same tags commit.
    let options = TableWriteOptions::new().with_expected_base_snapshot_id(before);
    let mut transaction = writer.transaction().with_options(&options);
    transaction
        .stage_tags("main", "t", table, writes(value("a")))
        .unwrap();
    let snapshot = transaction.commit().await.unwrap()[0].snapshot_id;
    assert_eq!(
        tag(&pool, table, snapshot),
        Some((Some("a".into()), snapshot))
    );
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn ending_a_tag_that_is_not_there_records_no_change() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;
    let before = head(&pool).await;

    let mut transaction = writer.transaction();
    transaction
        .stage_tags("main", "t", table, writes(TagValue::Absent))
        .unwrap();
    let snapshot = transaction.commit().await.unwrap()[0].snapshot_id;

    let altered: Option<Option<String>> = sqlx::query_scalar(
        "SELECT changes_made FROM lake.ducklake_snapshot_changes WHERE snapshot_id = $1",
    )
    .bind(snapshot)
    .fetch_optional(&pool)
    .await
    .unwrap();
    assert_eq!(altered.flatten(), None, "no change recorded");
    let version: i64 = sqlx::query_scalar(
        "SELECT schema_version FROM lake.ducklake_snapshot WHERE snapshot_id = $1",
    )
    .bind(snapshot)
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(version, recorded(&pool, before).await.1, "no schema change");
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_absent_expectation_refuses_a_live_null_tag() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;
    let catalog = catalog_writer(&pool).await;
    tokio::task::spawn_blocking(move || {
        catalog
            .set_tag(
                TagTarget::Object {
                    object_type: TagObjectType::Table,
                    object_id: table,
                },
                KEY,
                None,
            )
            .unwrap()
    })
    .await
    .unwrap();
    let before = head(&pool).await;

    let mut transaction = writer.transaction();
    let claim = TableTags::default()
        .expect(KEY, TagValue::Absent)
        .unwrap()
        .write(KEY, value("a"))
        .unwrap();
    transaction.stage_tags("main", "t", table, claim).unwrap();
    let refused = transaction.commit().await.unwrap_err();

    assert!(matches!(refused, DuckLakeError::Conflict(_)), "{refused}");
    assert_eq!(head(&pool).await, before);
    assert_eq!(tag(&pool, table, before), Some((None, before)));
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn one_table_staged_under_two_names_is_refused() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;

    let mut transaction = writer.transaction();
    transaction
        .stage_tags("main", "t", table, writes(value("a")))
        .unwrap();
    let refused = transaction
        .stage_tags(
            "main",
            "u",
            table,
            TableTags::default()
                .write("geospatial.other", value("b"))
                .unwrap(),
        )
        .unwrap_err();

    assert!(
        matches!(refused, DuckLakeError::TableNotFound(_)),
        "{refused}"
    );
}

/// Paths of the live data files of `main.t`, in id order.
async fn data_files(pool: &PgPool) -> Vec<String> {
    sqlx::query_scalar(
        "SELECT f.path FROM lake.ducklake_data_file f
         JOIN lake.ducklake_table t USING (table_id)
         WHERE t.table_name = 't' AND t.end_snapshot IS NULL AND f.end_snapshot IS NULL
         ORDER BY f.data_file_id",
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

/// Parquet files under `dir`, however deep.
fn parquet_files(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .map(|path| {
            if path.is_dir() {
                parquet_files(&path)
            } else {
                usize::from(path.extension().is_some_and(|ext| ext == "parquet"))
            }
        })
        .sum()
}

#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_drop_holds_the_tags_it_expects_in_its_transaction() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data).await;
    let table = seed(&writer, &pool, "t").await;
    let mut transaction = writer.transaction();
    transaction
        .stage_tags("main", "t", table, writes(value("a")))
        .unwrap();
    transaction.commit().await.unwrap();
    let before = head(&pool).await;
    let catalog = catalog_writer(&pool).await;

    let unfenced = TableTags::default().expect(KEY, TagValue::Absent).unwrap();
    let refused = catalog
        .drop_table_expecting("main", "t", unfenced)
        .await
        .unwrap_err();
    assert!(matches!(refused, DuckLakeError::Conflict(_)), "{refused}");
    assert_eq!(head(&pool).await, before, "no snapshot");
    assert!(
        provider(&pool)
            .get_table_by_name(
                provider(&pool)
                    .get_schema_by_name("main", before)
                    .unwrap()
                    .unwrap()
                    .schema_id,
                "t",
                before
            )
            .unwrap()
            .is_some(),
        "the table is live"
    );

    let writing = catalog
        .drop_table_expecting("main", "t", writes(value("b")))
        .await
        .unwrap_err();
    assert!(
        matches!(writing, DuckLakeError::InvalidConfig(_)),
        "{writing}"
    );

    let fenced = TableTags::default().expect(KEY, value("a")).unwrap();
    assert!(
        catalog
            .drop_table_expecting("main", "t", fenced)
            .await
            .unwrap()
    );
}
