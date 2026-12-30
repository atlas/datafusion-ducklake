#![cfg(feature = "write-postgres")]
//! Upkeep of a table's files on the single-catalog Postgres writer: whatever it does to the
//! files, every snapshot shows the rows it showed, every change feed reports what it
//! reported, and the table's head stays where it was, read by this crate and by DuckDB.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Array, Int64Array, RecordBatch, StringArray, StringViewArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::catalog::CatalogProvider;
use datafusion::prelude::*;
use object_store::local::LocalFileSystem;
use sqlx::postgres::PgPool;
use tempfile::TempDir;
use testcontainers::ContainerAsync;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::postgres::Postgres;

use datafusion_ducklake::metadata_writer::{DeleteFileEntry, MetadataWriter, WriteMode};
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeError, DuckLakeTable, DuckLakeTableWriter, FoldOptions, LakePool,
    MetadataProvider, PostgresMetadataProvider, PostgresSingleCatalogMetadataWriter,
    TableWriteOptions, register_ducklake_functions,
};

const LAKE: &str = "lake";

/// The rows of a snapshot, and what a change feed reports: each as text, in order.
type Rows = Vec<String>;

/// What readers of the table can see of it.
struct Seen {
    /// The rows at each snapshot, from the one that made the table.
    at: BTreeMap<i64, Rows>,
    /// The changes of each snapshot, and of the whole table's life.
    changes: BTreeMap<(i64, i64), Rows>,
    /// The table's head at each snapshot.
    heads: BTreeMap<i64, i64>,
}

struct Lake {
    pool: PgPool,
    data: TempDir,
    writer: Arc<PostgresSingleCatalogMetadataWriter>,
    container: ContainerAsync<Postgres>,
    /// The first snapshot that shows the table.
    first: i64,
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8View, true),
    ]))
}

fn batch(rows: &[(i64, String)]) -> RecordBatch {
    let ids = rows.iter().map(|(id, _)| *id);
    let names = rows.iter().map(|(_, name)| name.as_str());
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from_iter_values(ids)),
            Arc::new(StringViewArray::from_iter_values(names)),
        ],
    )
    .unwrap()
}

impl Lake {
    /// A lake whose `main.t` holds ids 1 to `rows`, in one data file.
    async fn holding(rows: i64) -> Self {
        let container = Postgres::default().start().await.unwrap();
        let port = container.get_host_port_ipv4(5432).await.unwrap();
        let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
        let pool = LakePool::connect(&url, 6).await.unwrap();
        let data = TempDir::new().unwrap();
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
        let mut lake = Self {
            pool,
            data,
            writer: Arc::new(writer),
            container,
            first: 0,
        };
        let rows: Vec<_> = (1..=rows).map(|id| (id, format!("made {id}"))).collect();
        lake.table_writer()
            .write_table("main", "t", &[batch(&rows)])
            .await
            .unwrap();
        lake.first = lake.newest().await;
        lake
    }

    fn table_writer(&self) -> DuckLakeTableWriter {
        DuckLakeTableWriter::new(self.writer.clone(), Arc::new(LocalFileSystem::new())).unwrap()
    }

    fn provider(&self) -> PostgresMetadataProvider {
        PostgresMetadataProvider::from_lake(LakePool::in_schema(self.pool.clone(), LAKE))
    }

    async fn number(&self, sql: &str) -> i64 {
        sqlx::query_scalar(sqlx::AssertSqlSafe(sql))
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn table_id(&self) -> i64 {
        self.number("SELECT table_id FROM lake.ducklake_table WHERE table_name = 't'")
            .await
    }

    async fn newest(&self) -> i64 {
        self.number("SELECT MAX(snapshot_id) FROM lake.ducklake_snapshot")
            .await
    }

    /// `main.t` at the newest snapshot, to be written through.
    async fn table(&self) -> (Arc<dyn datafusion::catalog::TableProvider>, SessionContext) {
        let catalog =
            DuckLakeCatalog::with_writer(Arc::new(self.provider()), self.writer.clone()).unwrap();
        let schema = catalog.schema("main").unwrap();
        let table = schema.table("t").await.unwrap().unwrap();
        (table, SessionContext::new())
    }

    /// One save, as a writer of single rows makes it: the rows `gone` deleted, `written`
    /// written (over those of the same id), in one snapshot. Every data file that loses a
    /// row gets a delete file that names all it has lost, with no snapshot beside them.
    async fn save(&self, written: &[(i64, String)], gone: &[i64]) -> i64 {
        let (provider, ctx) = self.table().await;
        let table = provider.downcast_ref::<DuckLakeTable>().unwrap();
        let base = self.newest().await;
        let ids = written
            .iter()
            .map(|(id, _)| *id)
            .chain(gone.iter().copied());
        let filter = col("id").in_list(ids.map(lit).collect(), false);
        let filter = ctx
            .create_physical_expr(filter, &schema().as_ref().clone().try_into().unwrap())
            .unwrap();
        let matched = table.matching_rows(&ctx.state(), &filter).await.unwrap();
        let writer = self.table_writer();
        let mut deletes = Vec::new();
        for file in &matched {
            let mut positions: Vec<i64> = file.deleted.iter().copied().collect();
            positions.extend(&file.positions);
            positions.sort_unstable();
            let delete = writer
                .write_delete_file("main", "t", &file.data_file_path, &positions)
                .await
                .unwrap();
            deletes.push(DeleteFileEntry {
                data_file_id: file.data_file_id,
                expected_prev_delete_file: file.delete_file_id,
                delete,
            });
        }
        if written.is_empty() {
            let writer = self.writer.clone();
            let id = self.table_id().await;
            let commit = move || writer.commit_positional_deletes(id, "main", "t", base, &deletes);
            let commit = tokio::task::spawn_blocking(commit).await.unwrap();
            return commit.unwrap().snapshot_id;
        }
        let at_base = TableWriteOptions::new().with_expected_base_snapshot_id(base);
        let mut transaction = writer.transaction().with_options(&at_base);
        transaction
            .stage_write_with_deletes(
                "main",
                "t",
                &schema(),
                WriteMode::Append,
                &[batch(written)],
                &deletes,
                &[],
            )
            .await
            .unwrap();
        transaction.commit().await.unwrap()[0].snapshot_id
    }

    /// Everything a reader can see of the table up to snapshot `newest`.
    async fn seen(&self, newest: i64) -> Seen {
        let ctx = SessionContext::new();
        register_ducklake_functions(&ctx, Arc::new(self.provider()));
        let rows = async |ctx: &SessionContext, sql: &str| -> Rows {
            let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
            let mut rows = Vec::new();
            for batch in &batches {
                let columns: Vec<_> = batch
                    .columns()
                    .iter()
                    .map(|column| arrow::compute::cast(column, &DataType::Utf8).unwrap())
                    .collect();
                for row in 0..batch.num_rows() {
                    let values = columns.iter().map(|column| {
                        let column = column.as_any().downcast_ref::<StringArray>().unwrap();
                        if column.is_null(row) {
                            "null"
                        } else {
                            column.value(row)
                        }
                    });
                    rows.push(values.collect::<Vec<_>>().join("|"));
                }
            }
            rows.sort_unstable();
            rows
        };
        let mut seen = Seen {
            at: BTreeMap::new(),
            changes: BTreeMap::new(),
            heads: BTreeMap::new(),
        };
        let id = self.table_id().await;
        for snapshot in self.first..=newest {
            let provider = self.provider();
            let head = provider.get_table_head(id, snapshot).unwrap().unwrap();
            seen.heads.insert(snapshot, head);
            let catalog = DuckLakeCatalog::with_snapshot(Arc::new(provider), snapshot)
                .unwrap()
                .with_row_lineage(true);
            ctx.register_catalog("at", Arc::new(catalog));
            let sql = "SELECT id, name, rowid FROM at.main.t";
            seen.at.insert(snapshot, rows(&ctx, sql).await);
        }
        let single = (self.first..=newest).map(|snapshot| (snapshot, snapshot));
        for (from, to) in single.chain([(self.first, newest)]) {
            let sql = format!("SELECT * FROM ducklake_table_changes('main.t', {from}, {to})");
            seen.changes.insert((from, to), rows(&ctx, &sql).await);
        }
        seen
    }

    /// The rows at each snapshot and the changes of each, as DuckDB reads them. Not its feed
    /// over several snapshots, which reports a deletion again for every later delete file
    /// that repeats it, and so reports fewer once they are folded.
    #[cfg(feature = "metadata-duckdb")]
    async fn seen_by_duckdb(&self, newest: i64) -> BTreeMap<String, Rows> {
        crate::common::ensure_ducklake_installed();
        let port = self.container.get_host_port_ipv4(5432).await.unwrap();
        let first = self.first;
        tokio::task::spawn_blocking(move || {
            let duckdb = duckdb::Connection::open_in_memory().unwrap();
            duckdb
                .execute_batch(&format!(
                    "INSTALL postgres; LOAD postgres; LOAD ducklake;
                     ATTACH 'ducklake:postgres:host=127.0.0.1 port={port} dbname=postgres \
                     user=postgres password=postgres' AS ours (METADATA_SCHEMA '{LAKE}', READ_ONLY)"
                ))
                .unwrap();
            let read = |sql: String| -> Rows {
                let mut statement = duckdb.prepare(&sql).unwrap();
                let rows = statement.query_map([], |row| row.get(0)).unwrap();
                rows.collect::<Result<_, _>>().unwrap()
            };
            let mut seen = BTreeMap::new();
            for at in first..=newest {
                let rows = read(format!(
                    "SELECT concat_ws('|', id, name, rowid) AS row FROM ours.main.t \
                     AT (VERSION => {at}) ORDER BY row"
                ));
                seen.insert(format!("rows at {at}"), rows);
                let changes = read(format!(
                    "SELECT concat_ws('|', snapshot_id, rowid, change_type, id, name) AS row \
                     FROM ours.table_changes('t', {at}, {at}) ORDER BY row"
                ));
                seen.insert(format!("changes of {at}"), changes);
            }
            seen
        })
        .await
        .unwrap()
    }

    /// Does `upkeep` and requires that nothing a reader can see has changed.
    async fn unchanged_by<T>(&self, what: &str, upkeep: impl AsyncFnOnce() -> T) -> T {
        let newest = self.newest().await;
        let before = self.seen(newest).await;
        #[cfg(feature = "metadata-duckdb")]
        let by_duckdb = self.seen_by_duckdb(newest).await;
        let done = upkeep().await;
        let after = self.seen(newest).await;
        for (snapshot, rows) in &before.at {
            assert_eq!(&after.at[snapshot], rows, "rows at {snapshot} after {what}");
        }
        for (window, changes) in &before.changes {
            assert_eq!(
                &after.changes[window], changes,
                "changes {window:?} after {what}"
            );
        }
        assert_eq!(after.heads, before.heads, "heads after {what}");
        #[cfg(feature = "metadata-duckdb")]
        for (part, rows) in self.seen_by_duckdb(newest).await {
            assert_eq!(rows, by_duckdb[&part], "{part} in DuckDB after {what}");
        }
        // Its own snapshot shows the same rows, moves no head and reports no change.
        let now = self.newest().await;
        let own = self.seen(now).await;
        for snapshot in newest + 1..=now {
            assert_eq!(
                own.at[&snapshot], before.at[&newest],
                "at its own after {what}"
            );
            assert_eq!(
                own.heads[&snapshot], before.heads[&newest],
                "head after {what}"
            );
            assert_eq!(own.changes[&(snapshot, snapshot)], Rows::new(), "of {what}");
        }
        done
    }

    async fn fold(&self, options: FoldOptions) -> (usize, usize) {
        let (table, ctx) = self.table().await;
        let table = table.downcast_ref::<DuckLakeTable>().unwrap();
        let done = table
            .fold_delete_files(&ctx.state(), options)
            .await
            .unwrap();
        (done.files_processed, done.files_created)
    }
}

fn named(id: i64, name: &str) -> Vec<(i64, String)> {
    vec![(id, name.to_string())]
}

fn files_under(folder: &Path) -> usize {
    std::fs::read_dir(folder)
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

/// A data file deleted from again and again ends up with one delete file, however often it
/// is folded, and a table folded in parts as one folded at once.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn folding_delete_files_changes_nothing_a_reader_sees() {
    let lake = Lake::holding(40).await;
    for id in 1..=6 {
        lake.save(&named(id, "again"), &[]).await;
    }
    lake.save(&[], &[7, 8]).await;
    lake.save(&named(100, "new"), &[]).await;
    // The saved row, in a data file of its own, is written once more.
    lake.save(&named(3, "a third time"), &[9]).await;
    let files = files_under(lake.data.path());

    // Four of the first data file's eight, then what is left with them.
    let part = FoldOptions {
        max_delete_files: 4,
        ..FoldOptions::default()
    };
    let done = lake.unchanged_by("a fold of a part", async || lake.fold(part.clone()).await);
    assert_eq!(done.await, (4, 1));
    let done = lake.unchanged_by("a fold", async || lake.fold(FoldOptions::default()).await);
    assert_eq!(done.await, (5, 1));
    let left = "SELECT COUNT(*) FROM lake.ducklake_delete_file";
    assert_eq!(lake.number(left).await, 2, "one for each data file");
    let scheduled = "SELECT COUNT(*) FROM lake.ducklake_files_scheduled_for_deletion";
    assert_eq!(lake.number(scheduled).await, 9);
    assert_eq!(
        files_under(lake.data.path()),
        files + 2,
        "no file is deleted"
    );

    // Saves go on over a folded delete file, and it is folded again with theirs.
    lake.save(&named(10, "after"), &[11]).await;
    lake.save(&[], &[12]).await;
    let done = lake.unchanged_by("a second fold", async || {
        lake.fold(FoldOptions::default()).await
    });
    assert_eq!(done.await, (3, 1));
    assert_eq!(lake.fold(FoldOptions::default()).await, (0, 0));
}

/// A save between reading the delete files and committing the fold keeps its deletions, and
/// a fold whose files another folded first is refused and leaves no file.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_fold_gives_way_to_what_was_committed_meanwhile() {
    let lake = Lake::holding(20).await;
    for id in 1..=3 {
        lake.save(&[], &[id]).await;
    }
    let (table, ctx) = lake.table().await;
    let table = table.downcast_ref::<DuckLakeTable>().unwrap();
    let state = ctx.state();
    let stage = async || {
        table
            .stage_delete_fold(&state, FoldOptions::default())
            .await
            .unwrap()
    };
    let (first, second, third) = (stage().await, stage().await, stage().await);
    lake.save(&[], &[4]).await;
    let done = lake.unchanged_by("a fold behind a save", async || first.commit().await);
    assert_eq!(done.await.unwrap().files_processed, 3);

    let files = files_under(lake.data.path());
    let newest = lake.newest().await;
    let refused = second.commit().await;
    assert!(
        matches!(refused, Err(DuckLakeError::Conflict(_))),
        "{refused:?}"
    );
    assert_eq!(lake.newest().await, newest);
    third.discard().await;
    assert_eq!(files_under(lake.data.path()), files - 2);
}
