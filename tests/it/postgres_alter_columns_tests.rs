#![cfg(feature = "write-postgres")]
//! Column changes on the single-catalog Postgres writer, as DuckLake's
//! `ALTER TABLE ... ADD COLUMN` and `DROP COLUMN` record them: an added column
//! takes a new column id, an ended column keeps its values in older files, and
//! every other column keeps its id. Several changes, with the table's data and
//! delete files, commit as one snapshot conditional on the snapshot read.

use std::sync::Arc;

use arrow::array::{Array, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::prelude::*;
use object_store::local::LocalFileSystem;
use sqlx::postgres::PgPool;
use tempfile::TempDir;
use testcontainers::ContainerAsync;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::postgres::Postgres;

use datafusion_ducklake::metadata_writer::{DeleteFileEntry, MetadataWriter, WriteMode};
use datafusion_ducklake::{
    ColumnChange, DuckLakeCatalog, DuckLakeError, DuckLakeTableWriter, LakePool,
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

/// The writer for the lake in [`LAKE`], its data under `data`, inlining rows
/// up to `inlining_row_limit`.
async fn table_writer(
    pool: &PgPool,
    data: &TempDir,
    inlining_row_limit: usize,
) -> DuckLakeTableWriter {
    let writer =
        PostgresSingleCatalogMetadataWriter::from_lake(LakePool::in_schema(pool.clone(), LAKE))
            .await
            .unwrap();
    let path = format!("{}/", data.path().display());
    let writer = tokio::task::spawn_blocking(move || {
        writer.initialize_schema().unwrap();
        writer.set_data_path(&path).unwrap();
        writer
            .set_global_setting("data_inlining_row_limit", &inlining_row_limit.to_string())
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

/// `main.t` as it is created: `id`, and a `name`.
fn created() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]))
}

/// A batch of `schema` whose columns are `columns`, in its order: an `id` column
/// of integers, and the others integers or strings by their type.
fn batch(schema: &SchemaRef, columns: Vec<Arc<dyn Array>>) -> RecordBatch {
    RecordBatch::try_new(Arc::clone(schema), columns).unwrap()
}

async fn head(pool: &PgPool) -> i64 {
    sqlx::query_scalar("SELECT MAX(snapshot_id) FROM lake.ducklake_snapshot")
        .fetch_one(pool)
        .await
        .unwrap()
}

/// `(data_file_id, path)` of `main.t`'s live data files, oldest first.
async fn data_files(pool: &PgPool) -> Vec<(i64, String)> {
    sqlx::query_as(
        "SELECT f.data_file_id, f.path FROM lake.ducklake_data_file f
         JOIN lake.ducklake_table t USING (table_id)
         WHERE t.table_name = 't' AND t.end_snapshot IS NULL AND f.end_snapshot IS NULL
         ORDER BY f.data_file_id",
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

/// `(column_name, column_id, begin_snapshot, end_snapshot)` of every version of
/// `main.t`'s columns, by column id.
async fn columns(pool: &PgPool) -> Vec<(String, i64, i64, Option<i64>)> {
    sqlx::query_as(
        "SELECT c.column_name, c.column_id, c.begin_snapshot, c.end_snapshot
         FROM lake.ducklake_column c JOIN lake.ducklake_table t USING (table_id)
         WHERE t.table_name = 't'
         ORDER BY c.column_id, c.begin_snapshot",
    )
    .fetch_all(pool)
    .await
    .unwrap()
}

/// A transaction committing against `base`, kept with `receipt`.
fn transaction<'a>(
    writer: &'a DuckLakeTableWriter,
    base: i64,
    receipt: &str,
) -> datafusion_ducklake::DuckLakeWriteTransaction<'a> {
    writer.transaction().with_options(
        &TableWriteOptions::new()
            .with_expected_base_snapshot_id(base)
            .with_commit_metadata(SnapshotCommitMetadata::new().with_extra_info(receipt)),
    )
}

/// Rows of `batches` as `name=value` lists, a null as `NULL`, in column order.
fn rows(batches: &[RecordBatch]) -> Vec<String> {
    let mut rows = Vec::new();
    for batch in batches {
        let schema = batch.schema();
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = schema
                .fields()
                .iter()
                .zip(batch.columns())
                .map(|(field, column)| {
                    let value = if column.is_null(row) {
                        "NULL".to_string()
                    } else {
                        arrow::util::display::array_value_to_string(column, row).unwrap()
                    };
                    format!("{}={value}", field.name())
                })
                .collect();
            rows.push(cells.join(" "));
        }
    }
    rows
}

/// `main.t` as this crate's reader reads it at `snapshot`, by id.
async fn read_at(pool: &PgPool, snapshot: i64) -> Vec<String> {
    let catalog = DuckLakeCatalog::with_snapshot(Arc::new(provider(pool)), snapshot).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog));
    let batches = ctx
        .sql("SELECT * FROM lake.main.t ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    rows(&batches)
}

/// A DuckDB session with the lake in `container` attached as `ours`, with
/// the attach options `options`.
#[cfg(feature = "metadata-duckdb")]
async fn duckdb_attached(
    container: &ContainerAsync<Postgres>,
    options: &str,
) -> duckdb::Connection {
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    crate::common::ensure_ducklake_installed();
    let duckdb = duckdb::Connection::open_in_memory().unwrap();
    duckdb
        .execute_batch("INSTALL postgres; LOAD postgres; LOAD ducklake;")
        .unwrap();
    let dsn = format!("host=127.0.0.1 port={port} dbname=postgres user=postgres password=postgres");
    duckdb
        .execute_batch(&format!(
            "ATTACH 'ducklake:postgres:{dsn}' AS ours (METADATA_SCHEMA '{LAKE}'{options})"
        ))
        .unwrap();
    duckdb
}

/// `main.t` as DuckDB's `ducklake` extension reads it at `snapshot`, by id, in
/// the form of [`rows`].
#[cfg(feature = "metadata-duckdb")]
fn duckdb_read_at(duckdb: &duckdb::Connection, snapshot: i64) -> Vec<String> {
    let mut statement = duckdb
        .prepare(&format!(
            "SELECT * FROM ours.main.t AT (VERSION => {snapshot}) ORDER BY id"
        ))
        .unwrap();
    let mut read = statement.query([]).unwrap();
    let names: Vec<String> = read.as_ref().unwrap().column_names();
    let mut rows = Vec::new();
    while let Some(row) = read.next().unwrap() {
        let cells: Vec<String> = names
            .iter()
            .enumerate()
            .map(|(index, name)| {
                let value = match row.get_ref(index).unwrap() {
                    duckdb::types::ValueRef::Null => "NULL".to_string(),
                    duckdb::types::ValueRef::BigInt(value) => value.to_string(),
                    duckdb::types::ValueRef::Boolean(value) => value.to_string(),
                    duckdb::types::ValueRef::Double(value) => value.to_string(),
                    duckdb::types::ValueRef::Text(value) => {
                        String::from_utf8(value.to_vec()).unwrap()
                    },
                    other => panic!("unexpected value {other:?}"),
                };
                format!("{name}={value}")
            })
            .collect();
        rows.push(cells.join(" "));
    }
    rows
}

/// `(column_id, contains_null, min_value, max_value)` of a column's table
/// statistics.
type ColumnStats = (i64, Option<bool>, Option<String>, Option<String>);

/// The snapshots of [`alter_the_table`], and the rows the table holds at each.
struct Altered {
    created: i64,
    added: i64,
    retyped: i64,
    readded: i64,
}

fn expected_at(altered: &Altered, snapshot: i64) -> Vec<&'static str> {
    if snapshot == altered.created {
        vec!["id=1 name=a", "id=2 name=b"]
    } else if snapshot == altered.added {
        vec!["id=1 name=a score=NULL", "id=2 name=b score=NULL"]
    } else if snapshot == altered.retyped {
        vec!["id=1 score=NULL label=NULL", "id=2 score=20 label=L2", "id=3 score=30 label=L3"]
    } else {
        // `name` again is a new column: the file written with the first one,
        // under its column id, does not hold it.
        vec![
            "id=1 score=NULL label=NULL name=NULL",
            "id=2 score=20 label=L2 name=NULL",
            "id=3 score=30 label=L3 name=NULL",
        ]
    }
}

/// Creates `main.t` with two rows in one file, then changes its columns:
/// adds `score` alone; adds `label` and ends `name` in one snapshot that also
/// rewrites row 2 (a delete file and a data file) and adds row 3; and adds a
/// new `name`.
async fn alter_the_table(pool: &PgPool, writer: &DuckLakeTableWriter) -> Altered {
    let schema = created();
    writer
        .append_table(
            "main",
            "t",
            &[batch(
                &schema,
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(StringArray::from(vec!["a", "b"])),
                ],
            )],
        )
        .await
        .unwrap();
    let created = head(pool).await;

    let mut adding = transaction(writer, created, "add-score");
    let schema = adding
        .stage_columns(
            "main",
            "t",
            &schema,
            &[ColumnChange::Add {
                within: &[],
                field: &Field::new("score", DataType::Int64, true),
                initial_default: None,
            }],
        )
        .unwrap();
    adding.commit().await.unwrap();
    let added = head(pool).await;

    let file = data_files(pool).await.remove(0);
    let mut retyping = transaction(writer, added, "retype-name");
    let schema = retyping
        .stage_columns(
            "main",
            "t",
            &schema,
            &[
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("label", DataType::Utf8, true),
                    initial_default: None,
                },
                ColumnChange::End(&["name"]),
            ],
        )
        .unwrap();
    let delete = writer
        .write_delete_file("main", "t", &file.1, &[1])
        .await
        .unwrap();
    retyping
        .stage_deletes(
            "main",
            "t",
            &schema,
            &[DeleteFileEntry {
                data_file_id: file.0,
                expected_prev_delete_file: None,
                delete,
            }],
            &[],
        )
        .unwrap();
    retyping
        .stage_write(
            "main",
            "t",
            &schema,
            WriteMode::Append,
            &[batch(
                &schema,
                vec![
                    Arc::new(Int64Array::from(vec![2, 3])),
                    Arc::new(Int64Array::from(vec![20, 30])),
                    Arc::new(StringArray::from(vec!["L2", "L3"])),
                ],
            )],
        )
        .await
        .unwrap();
    retyping.commit().await.unwrap();
    let retyped = head(pool).await;

    let mut readding = transaction(writer, retyped, "readd-name");
    readding
        .stage_columns(
            "main",
            "t",
            &schema,
            &[ColumnChange::Add {
                within: &[],
                field: &Field::new("name", DataType::Utf8, true),
                initial_default: None,
            }],
        )
        .unwrap();
    readding.commit().await.unwrap();
    let readded = head(pool).await;
    Altered {
        created,
        added,
        retyped,
        readded,
    }
}

/// Every snapshot of an altered table reads as it was: older files read an
/// added column as NULL, and an ended column's values only before its end.
/// Each kept column keeps its id, so this crate's reader resolves every older
/// file's columns by id, a column added again under an ended one's name
/// included.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn each_snapshot_of_an_altered_table_reads_as_it_was() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let altered = alter_the_table(&pool, &writer).await;

    for snapshot in [altered.created, altered.added, altered.retyped, altered.readded] {
        assert_eq!(
            read_at(&pool, snapshot).await,
            expected_at(&altered, snapshot),
            "at snapshot {snapshot}"
        );
    }

    let columns = columns(&pool).await;
    let id_of = |name: &str| {
        columns
            .iter()
            .filter(|column| column.0 == name)
            .map(|column| column.1)
            .collect::<Vec<_>>()
    };
    let (id, name, score, label) = (id_of("id"), id_of("name"), id_of("score"), id_of("label"));
    assert_eq!(
        columns,
        [
            ("id".to_string(), id[0], altered.created, None),
            (
                "name".to_string(),
                name[0],
                altered.created,
                Some(altered.retyped)
            ),
            ("score".to_string(), score[0], altered.added, None),
            ("label".to_string(), label[0], altered.retyped, None),
            ("name".to_string(), name[1], altered.readded, None),
        ]
    );

    // The changes and the rows are one schema change of the table in one
    // snapshot, kept with its receipt.
    let (changes, receipt): (String, String) = sqlx::query_as(
        "SELECT changes_made, commit_extra_info FROM lake.ducklake_snapshot_changes
         WHERE snapshot_id = $1",
    )
    .bind(altered.retyped)
    .fetch_one(&pool)
    .await
    .unwrap();
    let table: i64 = sqlx::query_scalar(
        "SELECT table_id FROM lake.ducklake_table WHERE table_name = 't' AND end_snapshot IS NULL",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert_eq!(
        changes,
        format!("altered_table:{table},inserted_into_table:{table},deleted_from_table:{table}")
    );
    assert_eq!(receipt, "retype-name");
    let versions: Vec<i64> = sqlx::query_scalar(
        "SELECT begin_snapshot FROM lake.ducklake_schema_versions
         WHERE table_id = $1 ORDER BY begin_snapshot",
    )
    .bind(table)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        versions,
        [altered.created, altered.added, altered.retyped, altered.readded]
    );

    // An added column has statistics from its snapshot on, as official's
    // `ADD COLUMN` writes them: the rows before read it as NULL.
    let stats: Vec<ColumnStats> = sqlx::query_as(
        "SELECT column_id, contains_null, min_value, max_value
         FROM lake.ducklake_table_column_stats WHERE table_id = $1 AND column_id = ANY($2)
         ORDER BY column_id",
    )
    .bind(table)
    .bind([score[0], name[1]])
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        stats,
        [
            (
                score[0],
                Some(true),
                Some("20".to_string()),
                Some("30".to_string())
            ),
            (name[1], Some(true), None, None),
        ]
    );
}

/// DuckDB attaches a lake our writer altered and reads each snapshot as this
/// crate's reader does.
#[cfg(feature = "metadata-duckdb")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn duckdb_reads_each_snapshot_of_an_altered_table() {
    let (pool, container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let altered = alter_the_table(&pool, &writer).await;

    let duckdb = duckdb_attached(&container, ", READ_ONLY").await;
    for snapshot in [altered.created, altered.added, altered.retyped, altered.readded] {
        assert_eq!(
            duckdb_read_at(&duckdb, snapshot),
            expected_at(&altered, snapshot),
            "at snapshot {snapshot}"
        );
    }
}

/// A column change and the table's inlined rows commit in one snapshot, the
/// rows inlined in the table's new schema version, and DuckDB reads them.
#[cfg(feature = "metadata-duckdb")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn inlined_rows_commit_with_a_column_change() {
    let (pool, container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 10).await;
    let schema = created();
    writer
        .append_table(
            "main",
            "t",
            &[batch(
                &schema,
                vec![Arc::new(Int64Array::from(vec![1])), Arc::new(StringArray::from(vec!["a"]))],
            )],
        )
        .await
        .unwrap();
    let base = head(&pool).await;

    let mut altering = transaction(&writer, base, "add-score");
    let schema = altering
        .stage_columns(
            "main",
            "t",
            &schema,
            &[
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("score", DataType::Int64, true),
                    initial_default: None,
                },
                ColumnChange::End(&["name"]),
            ],
        )
        .unwrap();
    altering
        .stage_write(
            "main",
            "t",
            &schema,
            WriteMode::Append,
            &[batch(
                &schema,
                vec![Arc::new(Int64Array::from(vec![2])), Arc::new(Int64Array::from(vec![20]))],
            )],
        )
        .await
        .unwrap();
    altering.commit().await.unwrap();
    let altered = head(&pool).await;
    let expected = ["id=1 score=NULL", "id=2 score=20"];
    assert_eq!(read_at(&pool, altered).await, expected);

    let duckdb = duckdb_attached(&container, ", READ_ONLY").await;
    assert_eq!(duckdb_read_at(&duckdb, altered), expected);
    assert_eq!(duckdb_read_at(&duckdb, base), ["id=1 name=a"]);
}

/// A column change commits only against the snapshot it read: a write of the
/// table since refuses it, and the table keeps its columns. Without an
/// expected base snapshot, it does not commit at all.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_column_change_against_a_stale_snapshot_is_refused() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let schema = created();
    let rows = |id: i64| {
        batch(
            &schema,
            vec![Arc::new(Int64Array::from(vec![id])), Arc::new(StringArray::from(vec!["x"]))],
        )
    };
    writer.append_table("main", "t", &[rows(1)]).await.unwrap();
    let read = head(&pool).await;
    writer.append_table("main", "t", &[rows(2)]).await.unwrap();
    let before = columns(&pool).await;

    let mut stale = transaction(&writer, read, "stale");
    stale
        .stage_columns(
            "main",
            "t",
            &schema,
            &[
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("score", DataType::Int64, true),
                    initial_default: None,
                },
                ColumnChange::End(&["name"]),
            ],
        )
        .unwrap();
    let refused = stale.commit().await;
    assert!(
        matches!(refused, Err(DuckLakeError::Conflict(_))),
        "{refused:?}"
    );
    assert_eq!(columns(&pool).await, before);

    let mut unconditioned = writer.transaction();
    unconditioned
        .stage_columns(
            "main",
            "t",
            &schema,
            &[ColumnChange::Add {
                within: &[],
                field: &Field::new("score", DataType::Int64, true),
                initial_default: None,
            }],
        )
        .unwrap();
    let refused = unconditioned.commit().await;
    assert!(
        matches!(refused, Err(DuckLakeError::InvalidConfig(_))),
        "{refused:?}"
    );
    assert_eq!(columns(&pool).await, before);
}

/// A table's later stages in the transaction take its columns after the
/// change: one with the columns it had is refused, and so is a second change.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn stages_after_a_column_change_take_the_changed_columns() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let schema = created();
    let rows = batch(
        &schema,
        vec![Arc::new(Int64Array::from(vec![1])), Arc::new(StringArray::from(vec!["x"]))],
    );
    writer
        .append_table("main", "t", std::slice::from_ref(&rows))
        .await
        .unwrap();
    let base = head(&pool).await;

    let mut altering = transaction(&writer, base, "alter");
    altering
        .stage_columns(
            "main",
            "t",
            &schema,
            &[ColumnChange::Add {
                within: &[],
                field: &Field::new("score", DataType::Int64, true),
                initial_default: None,
            }],
        )
        .unwrap();
    let refused = altering
        .stage_write("main", "t", &schema, WriteMode::Append, &[rows])
        .await;
    assert!(
        matches!(refused, Err(DuckLakeError::InvalidConfig(_))),
        "{refused:?}"
    );
    let again = altering.stage_columns(
        "main",
        "t",
        &schema,
        &[ColumnChange::Add {
            within: &[],
            field: &Field::new("other", DataType::Int64, true),
            initial_default: None,
        }],
    );
    assert!(
        matches!(again, Err(DuckLakeError::InvalidConfig(_))),
        "{again:?}"
    );
    altering.abort().await.unwrap();
}

/// A column change checks what official's `ALTER TABLE` checks: a column of
/// the table's sort key is not ended, and a catalog of DuckLake 1.0 takes no
/// column of a type only DuckLake 1.1 holds. The table keeps its columns.
#[cfg(feature = "metadata-duckdb")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_column_change_official_refuses_is_refused() {
    let (pool, container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let schema = created();
    writer
        .append_table(
            "main",
            "t",
            &[batch(
                &schema,
                vec![Arc::new(Int64Array::from(vec![1])), Arc::new(StringArray::from(vec!["a"]))],
            )],
        )
        .await
        .unwrap();
    duckdb_attached(&container, "")
        .await
        .execute_batch("ALTER TABLE ours.main.t SET SORTED BY (name)")
        .unwrap();
    let before = columns(&pool).await;

    let mut ending = transaction(&writer, head(&pool).await, "end-name");
    ending
        .stage_columns("main", "t", &schema, &[ColumnChange::End(&["name"])])
        .unwrap();
    let refused = ending.commit().await;
    assert!(
        matches!(&refused, Err(DuckLakeError::InvalidConfig(why)) if why.contains("sorted by")),
        "{refused:?}"
    );
    assert_eq!(columns(&pool).await, before);

    sqlx::query("UPDATE lake.ducklake_metadata SET value = '1.0' WHERE key = 'version'")
        .execute(&pool)
        .await
        .unwrap();
    let mut adding = transaction(&writer, head(&pool).await, "add-at");
    adding
        .stage_columns(
            "main",
            "t",
            &schema,
            &[ColumnChange::Add {
                within: &[],
                field: &Field::new(
                    "at",
                    DataType::Timestamp(arrow::datatypes::TimeUnit::Nanosecond, Some("UTC".into())),
                    true,
                ),
                initial_default: None,
            }],
        )
        .unwrap();
    let refused = adding.commit().await;
    assert!(
        matches!(&refused, Err(DuckLakeError::InvalidConfig(why))
            if why.contains("DuckLake 1.0 does not support the TIMESTAMPTZ_NS type")),
        "{refused:?}"
    );
    assert_eq!(columns(&pool).await, before);
}

/// A renamed table takes column changes: DuckDB's rename ends the table's
/// row and begins another under the same id.
#[cfg(feature = "metadata-duckdb")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_renamed_table_takes_column_changes() {
    let (pool, container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let schema = created();
    writer
        .append_table(
            "main",
            "u",
            &[batch(
                &schema,
                vec![Arc::new(Int64Array::from(vec![1])), Arc::new(StringArray::from(vec!["a"]))],
            )],
        )
        .await
        .unwrap();
    duckdb_attached(&container, "")
        .await
        .execute_batch("ALTER TABLE ours.main.u RENAME TO t")
        .unwrap();

    let mut adding = transaction(&writer, head(&pool).await, "add-score");
    adding
        .stage_columns(
            "main",
            "t",
            &schema,
            &[ColumnChange::Add {
                within: &[],
                field: &Field::new("score", DataType::Int64, true),
                initial_default: None,
            }],
        )
        .unwrap();
    adding.commit().await.unwrap();
    assert_eq!(
        read_at(&pool, head(&pool).await).await,
        ["id=1 name=a score=NULL"]
    );
}

/// A column change compares the nullability of the table's top-level columns
/// only, as a write of the table's rows does: a list whose items the stage
/// reads as nullable is still the table's list.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_column_change_compares_top_level_nullability_only() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let list = |items_nullable: bool| {
        let item = Arc::new(Field::new("item", DataType::Int64, items_nullable));
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("values", DataType::List(item), true),
        ]))
    };
    let created = list(false);
    let values = arrow::array::ListArray::from_iter_primitive::<arrow::datatypes::Int64Type, _, _>(
        [Some([Some(1), Some(2)])],
    );
    let values = values
        .into_data()
        .into_builder()
        .data_type(created.field(1).data_type().clone())
        .build()
        .unwrap();
    writer
        .append_table(
            "main",
            "t",
            &[batch(
                &created,
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    Arc::new(arrow::array::ListArray::from(values)),
                ],
            )],
        )
        .await
        .unwrap();

    let mut adding = transaction(&writer, head(&pool).await, "add-score");
    adding
        .stage_columns(
            "main",
            "t",
            &list(true),
            &[ColumnChange::Add {
                within: &[],
                field: &Field::new("score", DataType::Int64, true),
                initial_default: None,
            }],
        )
        .unwrap();
    adding.commit().await.unwrap();
    assert_eq!(
        read_at(&pool, head(&pool).await).await,
        ["id=1 values=[1, 2] score=NULL"]
    );
}

/// A column change keeps the table's columns in their order: a stage that
/// reads them in another order is refused, and the table keeps its columns
/// and schema versions.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_column_change_reading_the_columns_out_of_order_is_refused() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let schema = created();
    writer
        .append_table(
            "main",
            "t",
            &[batch(
                &schema,
                vec![Arc::new(Int64Array::from(vec![1])), Arc::new(StringArray::from(vec!["a"]))],
            )],
        )
        .await
        .unwrap();
    let before = columns(&pool).await;
    let versions = || async {
        sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM lake.ducklake_schema_versions")
            .fetch_one(&pool)
            .await
            .unwrap()
    };
    let versions_before = versions().await;

    let reordered = Schema::new(vec![schema.field(1).clone(), schema.field(0).clone()]);
    let mut adding = transaction(&writer, head(&pool).await, "add-score");
    adding
        .stage_columns(
            "main",
            "t",
            &reordered,
            &[ColumnChange::Add {
                within: &[],
                field: &Field::new("score", DataType::Int64, true),
                initial_default: None,
            }],
        )
        .unwrap();
    let refused = adding.commit().await;
    assert!(
        matches!(refused, Err(DuckLakeError::Conflict(_))),
        "{refused:?}"
    );
    assert_eq!(columns(&pool).await, before);
    assert_eq!(versions().await, versions_before);
}

/// `main.t` with a `name` of text and a struct `s` of one member, then a change
/// that ends both and adds them again, `name` an integer and `s` of two
/// members, rewriting the table's one row in the same snapshot.
async fn replace_columns(pool: &PgPool, writer: &DuckLakeTableWriter) -> (i64, i64) {
    let member = |name: &str| Field::new(name, DataType::Int64, true);
    let struct_of = |members: Vec<Field>| DataType::Struct(members.into());
    let schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("s", struct_of(vec![member("a")]), true),
    ]));
    let s = arrow::array::StructArray::from(vec![(
        Arc::new(member("a")),
        Arc::new(Int64Array::from(vec![7])) as Arc<dyn Array>,
    )]);
    writer
        .append_table(
            "main",
            "t",
            &[batch(
                &schema,
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    Arc::new(StringArray::from(vec!["8"])),
                    Arc::new(s),
                ],
            )],
        )
        .await
        .unwrap();
    let created = head(pool).await;

    let file = data_files(pool).await.remove(0);
    let mut replacing = transaction(writer, created, "replace");
    let schema = replacing
        .stage_columns(
            "main",
            "t",
            &schema,
            &[
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("name", DataType::Int64, true),
                    initial_default: None,
                },
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("s", struct_of(vec![member("a"), member("b")]), true),
                    initial_default: None,
                },
                ColumnChange::End(&["name"]),
                ColumnChange::End(&["s"]),
            ],
        )
        .unwrap();
    let delete = writer
        .write_delete_file("main", "t", &file.1, &[0])
        .await
        .unwrap();
    replacing
        .stage_deletes(
            "main",
            "t",
            &schema,
            &[DeleteFileEntry {
                data_file_id: file.0,
                expected_prev_delete_file: None,
                delete,
            }],
            &[],
        )
        .unwrap();
    let s = arrow::array::StructArray::from(vec![
        (
            Arc::new(member("a")),
            Arc::new(Int64Array::from(vec![7])) as Arc<dyn Array>,
        ),
        (
            Arc::new(member("b")),
            Arc::new(Int64Array::from(vec![9])) as Arc<dyn Array>,
        ),
    ]);
    replacing
        .stage_write(
            "main",
            "t",
            &schema,
            WriteMode::Append,
            &[batch(
                &schema,
                vec![
                    Arc::new(Int64Array::from(vec![1])),
                    Arc::new(Int64Array::from(vec![8])),
                    Arc::new(s),
                ],
            )],
        )
        .await
        .unwrap();
    replacing.commit().await.unwrap();
    (created, head(pool).await)
}

/// A column ended and added again under its name in one change is a new
/// column under a new id, of another type, its nested members included, and
/// every other column keeps its id: each snapshot reads as it was, to this
/// crate's reader and to DuckDB.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_column_ended_and_added_again_in_one_change_is_a_new_column() {
    let (pool, container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let before = columns(&pool).await;
    assert!(before.is_empty());
    let (created, replaced) = replace_columns(&pool, &writer).await;

    assert_eq!(read_at(&pool, created).await, ["id=1 name=8 s={a: 7}"]);
    assert_eq!(
        read_at(&pool, replaced).await,
        ["id=1 name=8 s={a: 7, b: 9}"]
    );

    let columns = columns(&pool).await;
    let versions = |name: &str| {
        columns
            .iter()
            .filter(|column| column.0 == name)
            .map(|column| (column.2, column.3))
            .collect::<Vec<_>>()
    };
    assert_eq!(versions("id"), [(created, None)]);
    for name in ["name", "s", "a"] {
        assert_eq!(
            versions(name),
            [(created, Some(replaced)), (replaced, None)],
            "{name}"
        );
    }
    assert_eq!(versions("b"), [(replaced, None)]);
    let ids: std::collections::HashSet<i64> = columns.iter().map(|column| column.1).collect();
    assert_eq!(
        ids.len(),
        columns.len(),
        "every column version has its own id"
    );

    #[cfg(feature = "metadata-duckdb")]
    {
        let port = container.get_host_port_ipv4(5432).await.unwrap();
        crate::common::ensure_ducklake_installed();
        let duckdb = duckdb::Connection::open_in_memory().unwrap();
        duckdb
            .execute_batch("INSTALL postgres; LOAD postgres; LOAD ducklake;")
            .unwrap();
        let dsn =
            format!("host=127.0.0.1 port={port} dbname=postgres user=postgres password=postgres");
        duckdb
            .execute_batch(&format!(
                "ATTACH 'ducklake:postgres:{dsn}' AS ours (METADATA_SCHEMA '{LAKE}', READ_ONLY)"
            ))
            .unwrap();
        let read = |snapshot: i64| -> (String, String, String) {
            duckdb
                .query_row(
                    &format!(
                        "SELECT typeof(name), name::VARCHAR, s::VARCHAR
                         FROM ours.main.t AT (VERSION => {snapshot})"
                    ),
                    [],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .unwrap()
        };
        assert_eq!(
            read(created),
            (
                "VARCHAR".to_string(),
                "8".to_string(),
                "{'a': 7}".to_string()
            )
        );
        assert_eq!(
            read(replaced),
            (
                "BIGINT".to_string(),
                "8".to_string(),
                "{'a': 7, 'b': 9}".to_string()
            )
        );
    }
    #[cfg(not(feature = "metadata-duckdb"))]
    drop(container);
}

/// A NOT NULL column ended and added again under its name, nullable, in one
/// change holds the new column's nullability for every later stage of the
/// change: its rows may leave it null.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_required_column_added_again_nullable_takes_a_null_in_the_same_change() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, false),
    ]));
    writer
        .append_table(
            "main",
            "t",
            &[batch(
                &schema,
                vec![Arc::new(Int64Array::from(vec![1])), Arc::new(StringArray::from(vec!["a"]))],
            )],
        )
        .await
        .unwrap();
    let created = head(&pool).await;

    let file = data_files(&pool).await.remove(0);
    let mut replacing = transaction(&writer, created, "readd");
    let after = replacing
        .stage_columns(
            "main",
            "t",
            &schema,
            &[
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("name", DataType::Utf8, true),
                    initial_default: None,
                },
                ColumnChange::End(&["name"]),
            ],
        )
        .unwrap();
    let delete = writer
        .write_delete_file("main", "t", &file.1, &[0])
        .await
        .unwrap();
    replacing
        .stage_deletes(
            "main",
            "t",
            &after,
            &[DeleteFileEntry {
                data_file_id: file.0,
                expected_prev_delete_file: None,
                delete,
            }],
            &[],
        )
        .unwrap();
    replacing
        .stage_write(
            "main",
            "t",
            &after,
            WriteMode::Append,
            &[batch(
                &after,
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(StringArray::from(vec![Some("a"), None])),
                ],
            )],
        )
        .await
        .unwrap();
    replacing.commit().await.unwrap();
    let replaced = head(&pool).await;

    assert_eq!(read_at(&pool, created).await, ["id=1 name=a"]);
    assert_eq!(
        read_at(&pool, replaced).await,
        ["id=1 name=a", "id=2 name=NULL"]
    );
}

/// A column added with an initial default, as `ADD COLUMN ... DEFAULT` records
/// one, reads as it in every row before it, whether in a file or inlined, as
/// this crate's reader and DuckDB read them and as a filter on it finds them;
/// no row is written for it, and a row staged after it in the same transaction
/// gives its own values. The catalog keeps each default as its value's own
/// text. A default that spells NULL, is no value of the column's type, or is
/// of a column other than text, Boolean, integer or float is refused.
#[cfg(feature = "metadata-duckdb")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn an_added_column_reads_its_initial_default_in_the_rows_before_it() {
    let (pool, container) = database().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 10).await;
    let schema = created();
    // Two rows in a file, then one inlined.
    writer
        .append_table(
            "main",
            "t",
            &[batch(
                &schema,
                vec![
                    Arc::new(Int64Array::from(vec![1, 2])),
                    Arc::new(StringArray::from(vec!["a", "b"])),
                ],
            )],
        )
        .await
        .unwrap();
    // DuckDB inlines a small insert; this crate's single-catalog writer writes files.
    crate::common::ensure_ducklake_installed();
    let duckdb = duckdb::Connection::open_in_memory().unwrap();
    duckdb
        .execute_batch("INSTALL postgres; LOAD postgres; LOAD ducklake;")
        .unwrap();
    let dsn = format!("host=127.0.0.1 port={port} dbname=postgres user=postgres password=postgres");
    duckdb
        .execute_batch(&format!(
            "ATTACH 'ducklake:postgres:{dsn}' AS ours (METADATA_SCHEMA '{LAKE}');
             INSERT INTO ours.main.t VALUES (3, 'c');
             DETACH ours;"
        ))
        .unwrap();
    // The third row is in no file: it is inlined.
    assert_eq!(data_files(&pool).await.len(), 1);
    let base = head(&pool).await;

    let refused = |default: &str, field: Field| {
        let mut altering = transaction(&writer, base, "refused");
        let staged = altering.stage_columns(
            "main",
            "t",
            &schema,
            &[ColumnChange::Add {
                within: &[],
                field: &field,
                initial_default: Some(default),
            }],
        );
        matches!(staged, Err(DuckLakeError::InvalidConfig(_)))
    };
    let x = |data_type: DataType| Field::new("x", data_type, true);
    assert!(refused("NULL", x(DataType::Utf8)));
    assert!(refused("null", x(DataType::Utf8)));
    assert!(refused("seven", x(DataType::Int64)));
    assert!(refused("inf", x(DataType::Float64)));
    // Only text, Boolean, integer and float columns take one.
    assert!(refused("2024-01-01", x(DataType::Date32)));
    assert!(refused(
        "POINT (1 2)",
        x(DataType::Binary).with_metadata(std::collections::HashMap::from([(
            "ARROW:extension:name".to_string(),
            "geoarrow.wkb".to_string()
        )]))
    ));

    let files = data_files(&pool).await;
    let mut adding = transaction(&writer, base, "add-defaulted");
    let after = adding
        .stage_columns(
            "main",
            "t",
            &schema,
            &[
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("label", DataType::Utf8, true),
                    initial_default: Some("it's"),
                },
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("score", DataType::Int64, true),
                    initial_default: Some("7"),
                },
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("ok", DataType::Boolean, true),
                    initial_default: Some("TRUE"),
                },
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("ratio", DataType::Float64, true),
                    initial_default: Some("0.10"),
                },
                ColumnChange::Add {
                    within: &[],
                    field: &Field::new("none", DataType::Utf8, true),
                    initial_default: None,
                },
            ],
        )
        .unwrap();
    // A row staged after the change, in the same transaction, gives its own
    // values.
    adding
        .stage_write(
            "main",
            "t",
            &after,
            WriteMode::Append,
            &[batch(
                &after,
                vec![
                    Arc::new(Int64Array::from(vec![4])),
                    Arc::new(StringArray::from(vec!["d"])),
                    Arc::new(StringArray::from(vec![None::<&str>])),
                    Arc::new(Int64Array::from(vec![8])),
                    Arc::new(BooleanArray::from(vec![false])),
                    Arc::new(Float64Array::from(vec![None])),
                    Arc::new(StringArray::from(vec!["n"])),
                ],
            )],
        )
        .await
        .unwrap();
    adding.commit().await.unwrap();
    let added = head(&pool).await;
    // The files before it are kept, and only the staged row is written.
    let now = data_files(&pool).await;
    assert_eq!(now[..files.len()], files[..]);
    assert_eq!(now.len(), files.len() + 1);
    let recorded: Vec<(String, Option<String>, Option<String>)> = sqlx::query_as(
        "SELECT column_name, initial_default, default_value FROM lake.ducklake_column
         WHERE begin_snapshot = $1 ORDER BY column_id",
    )
    .bind(added)
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        recorded,
        [
            ("label".to_string(), Some("it's".to_string()), None),
            ("score".to_string(), Some("7".to_string()), None),
            ("ok".to_string(), Some("true".to_string()), None),
            ("ratio".to_string(), Some("0.1".to_string()), None),
            ("none".to_string(), None, None),
        ]
    );

    let written = added;
    let before = |id: i64, name: &str| {
        format!("id={id} name={name} label=it's score=7 ok=true ratio=0.1 none=NULL")
    };
    let expected = [
        before(1, "a"),
        before(2, "b"),
        before(3, "c"),
        "id=4 name=d label=NULL score=8 ok=false ratio=NULL none=n".to_string(),
    ];
    assert_eq!(read_at(&pool, written).await, expected);

    let catalog = DuckLakeCatalog::with_snapshot(Arc::new(provider(&pool)), written).unwrap();
    let ctx = SessionContext::new();
    ctx.register_catalog("lake", Arc::new(catalog));
    for (filter, ids) in [
        ("label = 'it''s'", "1,2,3"),
        ("label IS NULL", "4"),
        ("score = 7", "1,2,3"),
        ("score > 7", "4"),
        ("ok", "1,2,3"),
        ("ratio = 0.1", "1,2,3"),
    ] {
        let batches = ctx
            .sql(&format!(
                "SELECT string_agg(CAST(id AS VARCHAR), ',' ORDER BY id) AS ids \
                 FROM lake.main.t WHERE {filter}"
            ))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(rows(&batches), [format!("ids={ids}")], "where {filter}");
    }

    duckdb
        .execute_batch(&format!(
            "ATTACH 'ducklake:postgres:{dsn}' AS ours (METADATA_SCHEMA '{LAKE}', READ_ONLY)"
        ))
        .unwrap();
    assert_eq!(duckdb_read_at(&duckdb, written), expected);
}

/// The snapshots of [`change_members`].
struct Members {
    created: i64,
    added: i64,
    ended: i64,
}

/// Creates `main.t` with a struct `s` of members `a` and `b`, two rows, then
/// adds the member `s.c` alone, writes a third row with it, and ends `s.b`
/// alone, as DuckDB's `ALTER TABLE t ADD COLUMN s.c` and `DROP COLUMN s.b` do.
async fn change_members(pool: &PgPool, writer: &DuckLakeTableWriter) -> Members {
    let struct_of = |members: Vec<Field>| DataType::Struct(members.into());
    let a = Field::new("a", DataType::Int64, true);
    let b = Field::new("b", DataType::Utf8, true);
    let c = Field::new("c", DataType::Int64, true);
    let schema: SchemaRef = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("s", struct_of(vec![a.clone(), b.clone()]), true),
    ]));
    let s = arrow::array::StructArray::from(vec![
        (
            Arc::new(a.clone()),
            Arc::new(Int64Array::from(vec![1, 2])) as Arc<dyn Array>,
        ),
        (
            Arc::new(b.clone()),
            Arc::new(StringArray::from(vec!["x", "y"])) as Arc<dyn Array>,
        ),
    ]);
    writer
        .append_table(
            "main",
            "t",
            &[batch(
                &schema,
                vec![Arc::new(Int64Array::from(vec![1, 2])), Arc::new(s)],
            )],
        )
        .await
        .unwrap();
    let created = head(pool).await;

    let mut adding = transaction(writer, created, "add-member");
    let schema = adding
        .stage_columns(
            "main",
            "t",
            &schema,
            &[ColumnChange::Add {
                within: &["s"],
                field: &c,
                initial_default: None,
            }],
        )
        .unwrap();
    assert_eq!(
        schema.field(1).data_type(),
        &struct_of(vec![a.clone(), b.clone(), c.clone()])
    );
    let s = arrow::array::StructArray::from(vec![
        (
            Arc::new(a.clone()),
            Arc::new(Int64Array::from(vec![3])) as Arc<dyn Array>,
        ),
        (
            Arc::new(b.clone()),
            Arc::new(StringArray::from(vec!["z"])) as Arc<dyn Array>,
        ),
        (
            Arc::new(c.clone()),
            Arc::new(Int64Array::from(vec![30])) as Arc<dyn Array>,
        ),
    ]);
    adding
        .stage_write(
            "main",
            "t",
            &schema,
            WriteMode::Append,
            &[batch(
                &schema,
                vec![Arc::new(Int64Array::from(vec![3])), Arc::new(s)],
            )],
        )
        .await
        .unwrap();
    adding.commit().await.unwrap();
    let added = head(pool).await;

    let mut ending = transaction(writer, added, "end-member");
    let schema = ending
        .stage_columns("main", "t", &schema, &[ColumnChange::End(&["s", "b"])])
        .unwrap();
    assert_eq!(schema.field(1).data_type(), &struct_of(vec![a, c]));
    ending.commit().await.unwrap();
    let ended = head(pool).await;
    Members {
        created,
        added,
        ended,
    }
}

/// A struct's member added and ended in place: the struct keeps its column id,
/// the member takes a new one under it, files written before read an added
/// member as NULL and an ended one only before its end, and no row is
/// written again. This crate's reader and DuckDB read each snapshot alike.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_structs_members_are_added_and_ended_in_place() {
    let (pool, container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let files = || async {
        sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM lake.ducklake_data_file")
            .fetch_one(&pool)
            .await
            .unwrap()
    };
    let members = change_members(&pool, &writer).await;
    let at = |snapshot: i64| {
        if snapshot == members.created {
            vec!["id=1 s={a: 1, b: x}", "id=2 s={a: 2, b: y}"]
        } else if snapshot == members.added {
            vec![
                "id=1 s={a: 1, b: x, c: }",
                "id=2 s={a: 2, b: y, c: }",
                "id=3 s={a: 3, b: z, c: 30}",
            ]
        } else {
            vec!["id=1 s={a: 1, c: }", "id=2 s={a: 2, c: }", "id=3 s={a: 3, c: 30}"]
        }
    };
    for snapshot in [members.created, members.added, members.ended] {
        assert_eq!(
            read_at(&pool, snapshot).await,
            at(snapshot),
            "at snapshot {snapshot}"
        );
    }
    // No row is written again: the first file holds the rows before, the
    // second the third row.
    assert_eq!(files().await, 2);

    let columns = columns(&pool).await;
    let column = |name: &str| {
        columns
            .iter()
            .find(|column| column.0 == name)
            .unwrap()
            .clone()
    };
    let parents: Vec<(String, Option<String>)> = sqlx::query_as(
        "SELECT c.column_name, p.column_name FROM lake.ducklake_column c
         LEFT JOIN lake.ducklake_column p
           ON p.table_id = c.table_id AND p.column_id = c.parent_column
         ORDER BY c.column_id",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(
        parents,
        [
            ("id".to_string(), None),
            ("s".to_string(), None),
            ("a".to_string(), Some("s".to_string())),
            ("b".to_string(), Some("s".to_string())),
            ("c".to_string(), Some("s".to_string())),
        ]
    );
    assert_eq!(column("s").2, members.created);
    assert_eq!(column("s").3, None);
    assert_eq!(column("c").2, members.added);
    assert_eq!(column("b").3, Some(members.ended));
    let versions: Vec<i64> = sqlx::query_scalar(
        "SELECT begin_snapshot FROM lake.ducklake_schema_versions ORDER BY begin_snapshot",
    )
    .fetch_all(&pool)
    .await
    .unwrap();
    assert_eq!(versions, [members.created, members.added, members.ended]);

    #[cfg(feature = "metadata-duckdb")]
    {
        let duckdb = duckdb_attached(&container, "").await;
        let read = |snapshot: i64| -> Vec<String> {
            let mut statement = duckdb
                .prepare(&format!(
                    "SELECT s::VARCHAR FROM ours.main.t AT (VERSION => {snapshot}) ORDER BY id"
                ))
                .unwrap();
            statement
                .query_map([], |row| row.get::<_, String>(0))
                .unwrap()
                .map(Result::unwrap)
                .collect()
        };
        assert_eq!(
            read(members.created),
            ["{'a': 1, 'b': x}", "{'a': 2, 'b': y}"]
        );
        assert_eq!(
            read(members.added),
            [
                "{'a': 1, 'b': x, 'c': NULL}",
                "{'a': 2, 'b': y, 'c': NULL}",
                "{'a': 3, 'b': z, 'c': 30}"
            ]
        );
        assert_eq!(
            read(members.ended),
            ["{'a': 1, 'c': NULL}", "{'a': 2, 'c': NULL}", "{'a': 3, 'c': 30}"]
        );
        // DuckDB's own member change of a table like it records the
        // catalog's columns as ours does, but for a member's nullability,
        // which no reader takes (DuckDB records a member `ADD COLUMN s.c`
        // adds as not null, and one `CREATE TABLE` makes as nullable).
        duckdb
            .execute_batch(
                "CREATE TABLE ours.main.u (id BIGINT NOT NULL, s STRUCT(a BIGINT, b VARCHAR));
                 ALTER TABLE ours.main.u ADD COLUMN s.c BIGINT;
                 ALTER TABLE ours.main.u DROP COLUMN s.b;",
            )
            .unwrap();
        let recorded = |table: &'static str| {
            let pool = pool.clone();
            async move {
                sqlx::query_as::<
                    _,
                    (
                        String,
                        String,
                        Option<String>,
                        Option<bool>,
                        Option<String>,
                        bool,
                        bool,
                    ),
                >(
                    "SELECT c.column_name, c.column_type, p.column_name,
                            CASE WHEN c.parent_column IS NULL THEN c.nulls_allowed END,
                            c.initial_default, c.end_snapshot IS NULL,
                            c.column_order = c.column_id
                     FROM lake.ducklake_column c
                     JOIN lake.ducklake_table t ON t.table_id = c.table_id
                     LEFT JOIN lake.ducklake_column p
                       ON p.table_id = c.table_id AND p.column_id = c.parent_column
                          AND p.end_snapshot IS NULL
                     WHERE t.table_name = $1
                     ORDER BY c.column_id",
                )
                .bind(table)
                .fetch_all(&pool)
                .await
                .unwrap()
            }
        };
        assert_eq!(recorded("t").await, recorded("u").await);
    }
    #[cfg(not(feature = "metadata-duckdb"))]
    drop(container);
}

/// A member change the table cannot hold is refused as it is staged: a
/// struct's last member ended, a member added to a column that is no struct or
/// with an initial default, or under a name its struct has.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_member_change_the_table_cannot_hold_is_refused() {
    let (pool, _container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let members = change_members(&pool, &writer).await;
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "s",
            DataType::Struct(
                vec![
                    Field::new("a", DataType::Int64, true),
                    Field::new("c", DataType::Int64, true),
                ]
                .into(),
            ),
            true,
        ),
    ]);
    let x = Field::new("x", DataType::Int64, true);
    let a = Field::new("A", DataType::Int64, true);
    for changes in [
        vec![ColumnChange::End(&["s", "a"]), ColumnChange::End(&["s", "c"])],
        vec![ColumnChange::End(&["s", "b"])],
        vec![ColumnChange::Add {
            within: &["id"],
            field: &x,
            initial_default: None,
        }],
        vec![ColumnChange::Add {
            within: &["s"],
            field: &x,
            initial_default: Some("1"),
        }],
        vec![ColumnChange::Add {
            within: &["s"],
            field: &a,
            initial_default: None,
        }],
        vec![
            ColumnChange::End(&["s", "c"]),
            ColumnChange::Add {
                within: &["s"],
                field: &Field::new("c", DataType::Utf8, true),
                initial_default: None,
            },
        ],
        vec![ColumnChange::End(&["s"]), ColumnChange::End(&["s", "a"])],
    ] {
        let mut changing = transaction(&writer, members.ended, "refused");
        let refused = changing.stage_columns("main", "t", &schema, &changes);
        assert!(
            matches!(refused, Err(DuckLakeError::InvalidConfig(_))),
            "{changes:?}: {refused:?}"
        );
    }
}

/// A struct's member a sort key may read is not ended, though official's
/// `DROP COLUMN s.a` ends it and its sorted writes then fail to bind it: a key
/// reading its struct (`struct_extract(s, 'a')`) refuses the end, and so does
/// a key this crate cannot parse. A key of other columns does not.
#[cfg(feature = "metadata-duckdb")]
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_member_a_sort_key_may_read_is_not_ended() {
    let (pool, container) = database().await.unwrap();
    let data = TempDir::new().unwrap();
    let writer = table_writer(&pool, &data, 0).await;
    let members = change_members(&pool, &writer).await;
    let schema = Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "s",
            DataType::Struct(
                vec![
                    Field::new("a", DataType::Int64, true),
                    Field::new("c", DataType::Int64, true),
                ]
                .into(),
            ),
            true,
        ),
    ]);
    let end = |path: &'static [&'static str]| {
        let (writer, pool, schema) = (&writer, &pool, &schema);
        async move {
            let mut ending = transaction(writer, head(pool).await, "end-member");
            ending
                .stage_columns("main", "t", schema, &[ColumnChange::End(path)])
                .unwrap();
            ending.commit().await
        }
    };
    let duckdb = duckdb_attached(&container, "").await;

    duckdb
        .execute_batch("ALTER TABLE ours.main.t SET SORTED BY (struct_extract(s, 'a'))")
        .unwrap();
    let before = columns(&pool).await;
    let refused = end(&["s", "a"]).await;
    assert!(
        matches!(&refused, Err(DuckLakeError::InvalidConfig(why)) if why.contains("sorted by")),
        "{refused:?}"
    );
    assert_eq!(columns(&pool).await, before);

    sqlx::query("UPDATE lake.ducklake_sort_expression SET expression = 'v +* ('")
        .execute(&pool)
        .await
        .unwrap();
    let refused = end(&["s", "c"]).await;
    assert!(
        matches!(&refused, Err(DuckLakeError::InvalidConfig(why)) if why.contains("could not be parsed")),
        "{refused:?}"
    );
    assert_eq!(columns(&pool).await, before);

    duckdb
        .execute_batch("ALTER TABLE ours.main.t SET SORTED BY (id)")
        .unwrap();
    end(&["s", "c"]).await.unwrap();
    assert!(head(&pool).await > members.ended);
}
