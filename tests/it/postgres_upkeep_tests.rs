#![cfg(all(feature = "write-postgres", feature = "restore", feature = "metadata-duckdb"))]
//! Upkeep of a table's files on the single-catalog Postgres writer: whatever it does to the
//! files, every snapshot shows the rows it showed, every change feed reports what it
//! reported, and the table's head stays where it was, read by this crate and by DuckDB.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use arrow::array::{AsArray, BinaryArray, Int64Array, RecordBatch, StringViewArray};
use arrow::datatypes::{DataType, Field, Int64Type, Schema, SchemaRef};
use arrow::util::display::{ArrayFormatter, FormatOptions};
use datafusion::catalog::CatalogProvider;
use datafusion::prelude::*;
use object_store::local::LocalFileSystem;
use sqlx::postgres::PgPool;
use tempfile::TempDir;
use testcontainers::ContainerAsync;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::postgres::Postgres;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

use datafusion_ducklake::geometry::{GeometryStats, geometry_field};
use datafusion_ducklake::metadata_provider::{CommitMessages, RowsRemoved};
use datafusion_ducklake::metadata_writer::{DeleteFileEntry, MetadataWriter, WriteMode};
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeError, DuckLakeTable, DuckLakeTableWriter, FoldOptions, LakePool,
    MergeOptions, MetadataProvider, PostgresMetadataProvider, PostgresSingleCatalogMetadataWriter,
    RewriteOptions, RewrittenFile, TableWriteOptions, register_ducklake_functions,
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
    /// What the catalog tells of each snapshot without its rows being read, and the keys it
    /// changed.
    told: BTreeMap<i64, String>,
}

impl Seen {
    fn forget(&mut self, snapshot: i64) {
        self.at.remove(&snapshot);
        self.changes.remove(&(snapshot, snapshot));
        self.heads.remove(&snapshot);
        self.told.remove(&snapshot);
    }

    fn extend(&mut self, other: Self) {
        self.at.extend(other.at);
        self.changes.extend(other.changes);
        self.heads.extend(other.heads);
        self.told.extend(other.told);
    }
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
        geometry_field("shape", true),
    ]))
}

/// Where a row lies, by its ID: a point as WKB.
fn shape(id: i64) -> Vec<u8> {
    let mut wkb = vec![1, 1, 0, 0, 0];
    wkb.extend((id as f64).to_le_bytes());
    wkb.extend((60.0 + id as f64 / 1000.0).to_le_bytes());
    wkb
}

fn batch(rows: &[(i64, String)]) -> RecordBatch {
    let ids = rows.iter().map(|(id, _)| *id);
    let names = rows.iter().map(|(_, name)| name.as_str());
    let shapes = rows.iter().map(|(id, _)| shape(*id));
    RecordBatch::try_new(
        schema(),
        vec![
            Arc::new(Int64Array::from_iter_values(ids)),
            Arc::new(StringViewArray::from_iter_values(names)),
            Arc::new(BinaryArray::from_iter_values(shapes)),
        ],
    )
    .unwrap()
}

/// The rows of `sql`, in order.
async fn rows(ctx: &SessionContext, sql: &str) -> Rows {
    let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
    let mut rows = Vec::new();
    for batch in &batches {
        let options = FormatOptions::default().with_null("null");
        let columns: Vec<_> = batch
            .columns()
            .iter()
            .map(|column| ArrayFormatter::try_new(column, &options).unwrap())
            .collect();
        for row in 0..batch.num_rows() {
            let values = columns.iter().map(|column| column.value(row).to_string());
            rows.push(values.collect::<Vec<_>>().join("|"));
        }
    }
    rows.sort_unstable();
    rows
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

    /// The snapshots from `from` to `to` the lake still holds.
    async fn kept(&self, from: i64, to: i64) -> Vec<i64> {
        sqlx::query_scalar(
            "SELECT snapshot_id FROM lake.ducklake_snapshot
             WHERE snapshot_id BETWEEN $1 AND $2 ORDER BY snapshot_id",
        )
        .bind(from)
        .bind(to)
        .fetch_all(&self.pool)
        .await
        .unwrap()
    }

    /// A DuckDB session with the lake attached as `ours`.
    async fn duckdb(&self, options: &str) -> duckdb::Connection {
        crate::common::ensure_ducklake_installed();
        let port = self.container.get_host_port_ipv4(5432).await.unwrap();
        let duckdb = duckdb::Connection::open_in_memory().unwrap();
        duckdb
            .execute_batch(&format!(
                "INSTALL postgres; LOAD postgres; LOAD ducklake;
                 ATTACH 'ducklake:postgres:host=127.0.0.1 port={port} dbname=postgres \
                 user=postgres password=postgres' AS ours (METADATA_SCHEMA '{LAKE}'{options})"
            ))
            .unwrap();
        duckdb
    }

    /// Has DuckDB run each of `script` on the lake, whose table it calls `ours.t`.
    async fn run(&self, script: &[&str]) {
        let duckdb = self.duckdb("").await;
        for sql in script {
            let ran = tokio::task::block_in_place(|| duckdb.execute_batch(sql));
            ran.unwrap_or_else(|error| panic!("{sql}: {error}"));
        }
    }

    /// Gives the named rows new names under the row ids they have, in one snapshot.
    async fn update(&self, named: &[(i64, String)]) {
        let named: BTreeMap<i64, &String> = named.iter().map(|(id, name)| (*id, name)).collect();
        let (provider, ctx) = self.table().await;
        let table = provider.downcast_ref::<DuckLakeTable>().unwrap();
        let live = "SELECT data_file_id FROM lake.ducklake_data_file WHERE end_snapshot IS NULL";
        let files: Vec<i64> = sqlx::query_scalar(live)
            .fetch_all(&self.pool)
            .await
            .unwrap();
        let (state, mut written) = (ctx.state(), Vec::new());
        for file in files {
            let read = table.live_rows_of(&state, file, 10_000, 1 << 24);
            let mut read = read.await.unwrap().unwrap();
            let ids = read.rows.rows.column(0).as_primitive::<Int64Type>().clone();
            let chosen: Vec<usize> = (0..ids.len())
                .filter(|row| named.contains_key(&ids.value(*row)))
                .collect();
            if chosen.is_empty() {
                continue;
            }
            read.rows.positions = chosen.iter().map(|row| read.rows.positions[*row]).collect();
            read.row_ids = chosen.iter().map(|row| read.row_ids[*row]).collect();
            let rows: Vec<_> = chosen
                .iter()
                .map(|row| ids.value(*row))
                .map(|id| (id, named[&id].clone()))
                .collect();
            written.push((read, batch(&rows)));
        }
        let files: Vec<_> = written
            .iter()
            .map(|(read, rows)| RewrittenFile {
                read,
                rows,
            })
            .collect();
        let at_base = TableWriteOptions::new().with_expected_base_snapshot_id(self.newest().await);
        let writer = self.table_writer();
        let mut transaction = writer.transaction().with_options(&at_base);
        transaction
            .stage_rewritten_rows(table, "main", "t", &files)
            .await
            .unwrap();
        transaction.commit().await.unwrap();
    }

    /// Brings the rows of `snapshot` back, each under the row id it had.
    async fn restore(&self, snapshot: i64) {
        let (table, ctx) = self.table().await;
        let table = table.downcast_ref::<DuckLakeTable>().unwrap();
        table.restore_rows_to(&ctx.state(), snapshot).await.unwrap();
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
        let mut seen = self.seen_from(self.first, newest).await;
        let first = *seen.at.keys().next().unwrap();
        let changes = self.changes(first, newest).await;
        seen.changes.insert((first, newest), changes);
        self.in_order(first, newest).await;
        seen
    }

    /// Requires that the snapshots `from` to `to` read as `known` of them.
    async fn reads(&self, known: &Seen, from: i64, to: i64, context: &str) {
        let now = self.seen_from(from, to).await;
        for at in from..=to {
            assert_eq!(now.at[&at], known.at[&at], "rows at {at}, {context}");
            assert_eq!(now.heads[&at], known.heads[&at], "head at {at}, {context}");
            assert_eq!(
                now.told.get(&at),
                known.told.get(&at),
                "told of {at}, {context}"
            );
            assert_eq!(
                now.changes[&(at, at)],
                known.changes[&(at, at)],
                "of {at}, {context}"
            );
        }
    }

    /// Requires that the feed from `from` to `to` is the changes `known` of each snapshot in it.
    async fn feeds(&self, known: &Seen, from: i64, to: i64, seed: u64) {
        let single = known.changes.range((from, from)..=(to, to));
        let mut expected: Rows = single.flat_map(|(_, changes)| changes.clone()).collect();
        expected.sort_unstable();
        assert_eq!(
            self.changes(from, to).await,
            expected,
            "seed {seed}: {from} to {to}"
        );
        self.in_order(from, to).await;
    }

    /// Whether `snapshot` inserted or may have removed rows of table `id`, how many as the
    /// catalog counts them, and the keys it changed. Whether it removed any for certain is
    /// left out: a delete file that dates its deletions no longer begins at each.
    async fn told(&self, id: i64, snapshot: i64) -> String {
        let provider = self.provider();
        let window = (Some(snapshot - 1), Some(snapshot));
        let listed = provider
            .list_table_row_changes(id, window.0, window.1, None, CommitMessages::Any)
            .unwrap();
        let listed: Vec<_> = listed
            .iter()
            .map(|change| (change.inserted, change.removed != RowsRemoved::No))
            .collect();
        let catalog = DuckLakeCatalog::with_snapshot(Arc::new(provider), snapshot).unwrap();
        let schema = catalog.schema("main").unwrap();
        let table = schema.table("t").await.unwrap().unwrap();
        let table = table.downcast_ref::<DuckLakeTable>().unwrap();
        let state = SessionContext::new().state();
        let keys = table
            .changed_keys(&state, "id", None, 1000, 1_000_000)
            .await;
        format!("{listed:?} {:?}", keys.unwrap())
    }

    async fn changes(&self, from: i64, to: i64) -> Rows {
        let ctx = SessionContext::new();
        register_ducklake_functions(&ctx, Arc::new(self.provider()));
        let sql = format!("SELECT * FROM ducklake_table_changes('main.t', {from}, {to})");
        rows(&ctx, &sql).await
    }

    /// Requires that the feed from `from` to `to` is in the order asked for, which no order a
    /// file claims to be in may take the sort from.
    async fn in_order(&self, from: i64, to: i64) {
        let ctx = SessionContext::new();
        register_ducklake_functions(&ctx, Arc::new(self.provider()));
        let sql = format!(
            "SELECT snapshot_id, rowid FROM ducklake_table_changes('main.t', {from}, {to})
             ORDER BY snapshot_id, rowid"
        );
        let mut read = Vec::new();
        for batch in ctx.sql(&sql).await.unwrap().collect().await.unwrap() {
            let [at, row] = [0, 1].map(|i| batch.column(i).as_primitive::<Int64Type>().clone());
            read.extend(
                at.values()
                    .iter()
                    .copied()
                    .zip(row.values().iter().copied()),
            );
        }
        assert!(read.is_sorted(), "{from} to {to}: {read:?}");
    }

    /// The rows, the changes and the head of each snapshot from `from` to `to`.
    async fn seen_from(&self, from: i64, to: i64) -> Seen {
        let ctx = SessionContext::new();
        let mut seen = Seen {
            at: BTreeMap::new(),
            changes: BTreeMap::new(),
            heads: BTreeMap::new(),
            told: BTreeMap::new(),
        };
        let id = self.table_id().await;
        let kept = self.kept(from - 1, to).await;
        for snapshot in kept.iter().copied().filter(|at| *at >= from) {
            let provider = self.provider();
            let head = provider.get_table_head(id, snapshot).unwrap().unwrap();
            seen.heads.insert(snapshot, head);
            // After an expired one it is told to have deleted what that one did too, until
            // upkeep dates each.
            if kept.contains(&(snapshot - 1)) {
                seen.told.insert(snapshot, self.told(id, snapshot).await);
            }
            let catalog = DuckLakeCatalog::with_snapshot(Arc::new(provider), snapshot)
                .unwrap()
                .with_row_lineage(true);
            ctx.register_catalog("at", Arc::new(catalog));
            let read = rows(&ctx, "SELECT * FROM at.main.t").await;
            seen.at.insert(snapshot, read);
            let changes = self.changes(snapshot, snapshot).await;
            seen.changes.insert((snapshot, snapshot), changes);
        }
        seen
    }

    /// The rows at each snapshot and the changes of each, as DuckDB reads them. Not its feed
    /// over several snapshots, which reports a deletion again for every later delete file
    /// that repeats it, and so reports fewer once they are folded.
    async fn seen_by_duckdb(&self, newest: i64) -> BTreeMap<String, Rows> {
        let duckdb = self.duckdb(", READ_ONLY").await;
        let kept = self.kept(self.first, newest).await;
        tokio::task::block_in_place(|| {
            let mut seen = BTreeMap::new();
            for at in kept {
                let row = "told::VARCHAR";
                let from =
                    format!("(SELECT rowid AS row_id, * FROM ours.t AT (VERSION => {at})) AS told");
                seen.insert(format!("rows at {at}"), told_by(&duckdb, row, &from));
                let from = format!("(FROM ours.table_changes('t', {at}, {at})) AS told");
                seen.insert(format!("changes of {at}"), told_by(&duckdb, row, &from));
            }
            seen
        })
    }

    /// Does `upkeep` and requires that nothing a reader can see has changed.
    async fn unchanged_by<T>(&self, what: &str, upkeep: impl AsyncFnOnce() -> T) -> T {
        let newest = self.newest().await;
        let before = self.seen(newest).await;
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
        assert_eq!(
            after.told, before.told,
            "what the catalog tells after {what}"
        );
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

    /// Requires that merging, folding, merging again and rewriting change nothing a reader
    /// sees after `what`, and that the first merge makes `merged.1` files of `merged.0`.
    async fn survives_upkeep(&self, what: &str, merged: (usize, usize)) {
        let merge = async || self.merge(with_deleted_rows(SMALL)).await;
        let step = |step: &str| format!("{step} after {what}");
        let done = self.unchanged_by(&step("a merge"), merge).await;
        assert_eq!(done, merged, "{what}");
        let fold = async || self.fold(FoldOptions::default()).await;
        self.unchanged_by(&step("a fold"), fold).await;
        self.unchanged_by(&step("a second merge"), merge).await;
        self.unchanged_by(&step("a rewrite"), async || self.rewrite(0.1).await)
            .await;
    }

    async fn merge(&self, options: MergeOptions) -> (usize, usize) {
        let (table, ctx) = self.table().await;
        let table = table.downcast_ref::<DuckLakeTable>().unwrap();
        let done = table
            .merge_adjacent_files(&ctx.state(), options)
            .await
            .unwrap();
        (done.files_processed, done.files_created)
    }

    /// Rewrites the data files that have lost at least the part `lost` of their rows.
    async fn rewrite(&self, lost: f64) -> (usize, usize) {
        let (table, ctx) = self.table().await;
        let table = table.downcast_ref::<DuckLakeTable>().unwrap();
        let options = RewriteOptions {
            delete_threshold: lost,
            ..RewriteOptions::default()
        };
        let done = table
            .rewrite_data_files(&ctx.state(), options)
            .await
            .unwrap();
        (done.files_processed, done.files_created)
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

/// `row`, a text, of each row of `from` in DuckDB, in order.
fn told_by(duckdb: &duckdb::Connection, row: &str, from: &str) -> Rows {
    let sql = format!("SELECT {row} FROM {from}");
    let mut statement = duckdb.prepare(&sql).unwrap();
    let rows = statement.query_map([], |row| row.get(0)).unwrap();
    let mut rows = rows.collect::<Result<Rows, _>>().unwrap();
    rows.sort_unstable();
    rows
}

/// `rows` with each [`shape`] as DuckDB writes it.
fn with_points(rows: &Rows) -> Rows {
    let point = |field: &str| {
        let number = |hex: &str| {
            let bits = u64::from_str_radix(hex, 16).ok()?;
            Some(f64::from_bits(bits.swap_bytes()))
        };
        let numbers = field.strip_prefix("0101000000")?;
        let (x, y) = numbers.split_at_checked(16)?;
        Some(format!("POINT ({} {})", number(x)?, number(y)?))
    };
    let told = |row: &String| {
        let fields = row.split('|');
        let fields = fields.map(|field| point(field).unwrap_or_else(|| field.to_string()));
        fields.collect::<Vec<_>>().join("|")
    };
    let mut rows: Rows = rows.iter().map(told).collect();
    rows.sort_unstable();
    rows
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

/// Merges files whatever they lost, up to `target` bytes each.
fn with_deleted_rows(target: u64) -> MergeOptions {
    MergeOptions {
        target_file_size: target,
        ..MergeOptions::keeping_deleted_rows()
    }
}

const SMALL: u64 = 1024 * 1024;

/// Small files merge into one with every row they ever held, those deleted since beside a
/// delete file that dates them, and again with what was saved after.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn merging_files_with_their_deleted_rows_changes_nothing_a_reader_sees() {
    let lake = Lake::holding(12).await;
    for round in ["once", "twice"] {
        for id in 1..=4 {
            lake.save(&named(id, round), &[]).await;
        }
    }
    lake.save(&[], &[4, 5]).await;
    lake.save(&named(20, "new"), &[]).await;
    let files = files_under(lake.data.path());
    let live = "SELECT COUNT(*) FROM lake.ducklake_data_file WHERE end_snapshot IS NULL";
    let deletes = "SELECT COUNT(*) FROM lake.ducklake_delete_file";

    let (table, ctx) = lake.table().await;
    let table = table.downcast_ref::<DuckLakeTable>().unwrap();
    let refused = table
        .stage_merge(&ctx.state(), MergeOptions::default())
        .await;
    assert!(
        matches!(refused, Err(DuckLakeError::InvalidConfig(_))),
        "one that would lose what was deleted from its sources"
    );
    let done = lake.unchanged_by("a merge", async || {
        lake.merge(with_deleted_rows(SMALL)).await
    });
    assert_eq!(
        done.await,
        (10, 1),
        "those that lost a row and those that did not"
    );
    assert_eq!(
        (lake.number(live).await, lake.number(deletes).await),
        (1, 1)
    );
    assert!(files_under(lake.data.path()) > files, "no file is deleted");
    // The merged file's shapes keep the box readers skip files by.
    let boxed: String = sqlx::query_scalar(
        "SELECT stats.extra_stats::text FROM lake.ducklake_file_column_stats AS stats
         JOIN lake.ducklake_column AS shape USING (table_id, column_id)
         JOIN lake.ducklake_data_file AS file USING (data_file_id)
         WHERE shape.column_name = 'shape' AND file.end_snapshot IS NULL",
    )
    .fetch_one(&lake.pool)
    .await
    .unwrap();
    assert!(GeometryStats::parse(&boxed).is_some(), "{boxed}");

    lake.save(&named(2, "a third time"), &[20]).await;
    lake.save(&named(21, "last"), &[]).await;
    let merge = || with_deleted_rows(SMALL);
    let gathering = MergeOptions {
        min_merged_files: 4,
        ..merge()
    };
    assert_eq!(
        lake.merge(gathering).await,
        (0, 0),
        "three files wait for a fourth"
    );
    let done = lake.unchanged_by("a second merge", async || lake.merge(merge()).await);
    assert_eq!(done.await, (3, 1));
    assert_eq!(lake.merge(merge()).await, (0, 0));
}

/// A merge gives way to a save that deleted from one of its files meanwhile, and leaves no
/// file; and it leaves what a rewrite wrote alone, whose rows a feed would report as new.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_merge_gives_way_to_a_save_and_leaves_what_a_rewrite_wrote() {
    let lake = Lake::holding(10).await;
    lake.save(&named(1, "again"), &[2, 3]).await;
    lake.save(&named(4, "again"), &[]).await;
    let (table, ctx) = lake.table().await;
    let table = table.downcast_ref::<DuckLakeTable>().unwrap();
    let staged = table
        .stage_merge(&ctx.state(), with_deleted_rows(SMALL))
        .await
        .unwrap();
    assert_eq!(staged.result().files_processed, 3);
    lake.save(&[], &[1]).await;
    let (files, newest) = (files_under(lake.data.path()), lake.newest().await);
    let refused = staged.commit().await;
    assert!(
        matches!(refused, Err(DuckLakeError::Conflict(_))),
        "{refused:?}"
    );
    assert_eq!(lake.newest().await, newest);
    assert_eq!(
        files_under(lake.data.path()),
        files - 2,
        "the merged file and its deletions"
    );

    let done = lake
        .unchanged_by("a rewrite", async || lake.rewrite(0.2).await)
        .await;
    assert_eq!(
        done,
        (2, 1),
        "of the file that lost four of ten rows, and one that lost all"
    );
    lake.save(&named(30, "new"), &[]).await;
    lake.save(&named(31, "new"), &[]).await;
    let done = lake.unchanged_by("a merge after it", async || {
        lake.merge(with_deleted_rows(SMALL)).await
    });
    assert_eq!(done.await, (3, 1), "the rewritten file is not among them");
}

/// Columns added with a default, renamed and dropped between the files, with values that are
/// missing, not a number or long: files are merged with those of the same columns, and one
/// that holds a dropped column keeps it for the snapshots that show it.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn upkeep_after_column_changes_changes_nothing_a_reader_sees() {
    let lake = Lake::holding(6).await;
    lake.run(&[
        "INSERT INTO ours.t VALUES (10, 'ten', NULL)",
        "UPDATE ours.t SET name = 'one again' WHERE id = 1",
        "ALTER TABLE ours.t ADD COLUMN size DOUBLE DEFAULT 7.5",
        "INSERT INTO ours.t VALUES (11, 'eleven', NULL, 'NaN'), (12, NULL, NULL, NULL)",
        "UPDATE ours.t SET size = 8 WHERE id IN (2, 10)",
        "ALTER TABLE ours.t RENAME COLUMN name TO title",
        "INSERT INTO ours.t VALUES (13, repeat('long ', 2000), NULL, '-Infinity')",
        "DELETE FROM ours.t WHERE id IN (3, 11)",
    ])
    .await;
    lake.survives_upkeep("a column added and one renamed", (4, 2))
        .await;

    let lake = Lake::holding(6).await;
    lake.run(&[
        "ALTER TABLE ours.t ADD COLUMN size BIGINT DEFAULT 7",
        "INSERT INTO ours.t VALUES (10, 'ten', NULL, 10)",
        "INSERT INTO ours.t VALUES (11, 'eleven', NULL, 11)",
        "INSERT INTO ours.t VALUES (12, 'twelve', NULL, 12)",
        "ALTER TABLE ours.t DROP COLUMN size",
        "INSERT INTO ours.t VALUES (13, 'thirteen', NULL)",
        "UPDATE ours.t SET name = 'again' WHERE id IN (1, 10)",
    ])
    .await;
    // Those with the dropped column come first, and take no place from the others.
    let two = MergeOptions {
        max_merged_files: 2,
        ..with_deleted_rows(SMALL)
    };
    let done = lake.unchanged_by("a merge of two", async || lake.merge(two).await);
    assert_eq!(done.await, (2, 1));
    lake.survives_upkeep("a column dropped", (0, 0)).await;
}

/// A file another program wrote names its columns by their names alone, so it is left as it
/// is: a dropped column's values are in it and nowhere else.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_merge_leaves_files_without_field_ids() {
    let lake = Lake::holding(6).await;
    for file in 1..=2 {
        let path = lake.data.path().join(format!("added {file}.parquet"));
        let path = path.display();
        let (copied, added) = (
            format!("COPY (SELECT {file}00::BIGINT AS id, 'added' AS name) TO '{path}'"),
            format!("CALL ducklake_add_data_files('ours', 't', '{path}', allow_missing => true)"),
        );
        lake.run(&[&copied, &added]).await;
    }
    lake.run(&[
        "DELETE FROM ours.t WHERE id = 100",
        "ALTER TABLE ours.t DROP COLUMN name",
        "INSERT INTO ours.t VALUES (10, NULL)",
        "INSERT INTO ours.t VALUES (11, NULL)",
    ])
    .await;
    lake.survives_upkeep("files added", (2, 1)).await;
}

/// A row written again under the row id it had, by an update or a restore, is one row of
/// several versions, which a merged file holds together.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn upkeep_keeps_every_version_of_a_row_under_its_row_id() {
    let lake = Lake::holding(8).await;
    // Each beside another row, whose file then keeps the first one's earlier version.
    for (other, name) in [(2, "second"), (3, "third"), (4, "fourth")] {
        let rows = [(1, name.to_string()), (other, name.to_string())];
        lake.update(&rows).await;
    }
    let before = lake.newest().await;
    lake.save(&[], &[1, 2, 3]).await;
    lake.save(&named(4, "saved"), &[]).await;
    lake.restore(before).await;
    lake.update(&named(2, "after")).await;
    // The first file, three updates, the save, the restore and the last update.
    lake.survives_upkeep("updates and a restore", (6, 1)).await;
    lake.restore(before).await;
    lake.save(&named(5, "saved"), &[]).await;
    lake.survives_upkeep("a restore of what was merged", (2, 1))
        .await;
}

/// Files are merged with those of their partition, and what the catalog holds of rows and
/// deletions itself stays apart from them until it is flushed.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn upkeep_of_partitions_and_inlined_rows_changes_nothing_a_reader_sees() {
    let lake = Lake::holding(3).await;
    lake.run(&[
        "ALTER TABLE ours.t SET PARTITIONED BY (name)",
        "INSERT INTO ours.t VALUES (10, 'a', NULL), (11, 'b', NULL), (12, NULL, NULL)",
        "INSERT INTO ours.t VALUES (13, 'a', NULL), (14, 'b', NULL), (15, NULL, NULL)",
        "DELETE FROM ours.t WHERE id = 10",
        "UPDATE ours.t SET id = 24 WHERE id = 14",
    ])
    .await;
    lake.survives_upkeep("partitions", (4, 2)).await;

    let lake = Lake::holding(6).await;
    lake.run(&[
        // A shape is never inlined, nor a row with one.
        "ALTER TABLE ours.t DROP COLUMN shape",
        "INSERT INTO ours.t VALUES (10, 'ten')",
        "INSERT INTO ours.t VALUES (11, 'eleven'), (14, 'fourteen')",
        "DELETE FROM ours.t WHERE id = 14",
        // Of the sessions after this one.
        "CALL ours.set_option('data_inlining_row_limit', 10)",
    ])
    .await;
    lake.run(&[
        "INSERT INTO ours.t VALUES (12, 'twelve'), (13, 'thirteen')",
        "DELETE FROM ours.t WHERE id IN (2, 12)",
        "UPDATE ours.t SET name = 'inlined' WHERE id IN (1, 13)",
    ])
    .await;
    // The first file has lost rows the catalog alone tells of.
    let deleted = lake.table_id().await;
    let deleted = format!("SELECT COUNT(*) FROM lake.ducklake_inlined_delete_{deleted}");
    assert_eq!(lake.number(&deleted).await, 2);
    lake.survives_upkeep("inlined rows", (2, 1)).await;
    lake.run(&["CALL ducklake_flush_inlined_data('ours')"])
        .await;
    lake.unchanged_by("a merge of what was flushed", async || {
        lake.merge(with_deleted_rows(SMALL)).await
    })
    .await;
}

/// Snapshots expired before and after a merge leave the others as they were, and so does
/// a table emptied and written again.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn upkeep_beside_expiry_and_a_truncated_table_changes_nothing_a_reader_sees() {
    let lake = Lake::holding(6).await;
    for id in 1..=4 {
        lake.save(&named(id, "again"), &[]).await;
    }
    let first = lake.first;
    let expire = |snapshots: &[i64]| {
        format!("CALL ducklake_expire_snapshots('ours', versions => {snapshots:?})")
    };
    // The third save's, and with it the snapshot that deleted a row of the first file.
    lake.run(&[&expire(&[first + 3])]).await;
    lake.survives_upkeep("one snapshot expired", (5, 1)).await;
    lake.save(&named(5, "again"), &[6]).await;
    lake.save(&named(9, "new"), &[]).await;
    lake.run(&[&expire(&[first, first + 1])]).await;
    lake.survives_upkeep("the first expired", (2, 1)).await;
    lake.run(&["TRUNCATE ours.t"]).await;
    lake.survives_upkeep("a truncated table", (0, 0)).await;
    lake.save(&named(7, "new"), &[]).await;
    lake.save(&named(8, "new"), &[]).await;
    lake.survives_upkeep("rows after it", (2, 1)).await;
}

/// A file deleted from once and not now has no delete file to carry its deletion on, and an
/// overlay names the rows it hides by the file they are in: neither is merged.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_merge_leaves_an_ended_deletion_and_an_overlaid_table() {
    let lake = Lake::holding(6).await;
    lake.save(&[], &[2]).await;
    let back = lake.save(&named(10, "new"), &[]).await;
    lake.save(&named(11, "new"), &[]).await;
    let table = lake.table_id().await;
    let end = format!("UPDATE lake.ducklake_delete_file SET end_snapshot = {back}");
    sqlx::raw_sql(sqlx::AssertSqlSafe(end))
        .execute(&lake.pool)
        .await
        .unwrap();
    let done = lake.unchanged_by("a merge", async || {
        lake.merge(with_deleted_rows(SMALL)).await
    });
    assert_eq!(done.await, (2, 1), "the first file is not among them");

    lake.save(&named(12, "new"), &[]).await;
    let newest = lake.newest().await;
    let overlay = format!(
        "INSERT INTO lake.ducklake_overlay
             (overlay_table_id, underlay_table_id, base_snapshot, begin_snapshot)
         VALUES ({table} + 1000, {table}, {newest}, {newest})"
    );
    sqlx::raw_sql(sqlx::AssertSqlSafe(overlay))
        .execute(&lake.pool)
        .await
        .unwrap();
    let files = files_under(lake.data.path());
    // One that has ended is still read at the snapshots before.
    for ends in ["NULL".to_string(), format!("{newest} + 1")] {
        let end = format!("UPDATE lake.ducklake_overlay SET end_snapshot = {ends}");
        sqlx::raw_sql(sqlx::AssertSqlSafe(end))
            .execute(&lake.pool)
            .await
            .unwrap();
        let (table, ctx) = lake.table().await;
        let table = table.downcast_ref::<DuckLakeTable>().unwrap();
        let refused = table
            .stage_merge(&ctx.state(), with_deleted_rows(SMALL))
            .await;
        assert!(
            matches!(refused, Err(DuckLakeError::Conflict(_))),
            "ended at {ends}"
        );
        assert_eq!(files_under(lake.data.path()), files, "no file is written");
    }

    // One made while the merge writes is found at its commit.
    let overlays = async |sql: &str| {
        let sql = sqlx::AssertSqlSafe(sql.to_string());
        sqlx::raw_sql(sql).execute(&lake.pool).await.unwrap();
    };
    overlays("UPDATE lake.ducklake_overlay SET underlay_table_id = -1").await;
    let (table, ctx) = lake.table().await;
    let table = table.downcast_ref::<DuckLakeTable>().unwrap();
    let staged = table
        .stage_merge(&ctx.state(), with_deleted_rows(SMALL))
        .await
        .unwrap();
    assert_eq!(staged.result().files_processed, 2);
    let id = lake.table_id().await;
    overlays(&format!(
        "UPDATE lake.ducklake_overlay SET underlay_table_id = {id}"
    ))
    .await;
    let refused = staged.commit().await;
    assert!(
        matches!(refused, Err(DuckLakeError::Conflict(_))),
        "{refused:?}"
    );
    assert_eq!(files_under(lake.data.path()), files, "it leaves no file");
    assert_eq!(lake.newest().await, newest);
}

/// A merged file of a sorted table holds its rows in that order, so each deleted one is at
/// another place than in its source.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn upkeep_of_a_sorted_table_changes_nothing_a_reader_sees() {
    let lake = Lake::holding(12).await;
    lake.run(&["ALTER TABLE ours.t SET SORTED BY (name DESC, id ASC)"])
        .await;
    // Named so that no file is in the order of its ids.
    let name = |id: i64, round: i64| (id, format!("{:03} of {round}", (id * 37 + round) % 101));
    for round in 1..=4 {
        let rows: Vec<_> = (0..5).map(|row| name(20 * round + row, round)).collect();
        lake.save(&rows, &[round]).await;
        lake.update(&[name(20 * round + 1, 9), name(5, round), name(6, round)])
            .await;
        lake.save(&[name(20 * round + 2, 7)], &[20 * round + 3, 6 + round])
            .await;
    }
    let live = "SELECT COUNT(*) FROM lake.ducklake_data_file WHERE end_snapshot IS NULL";
    let files = usize::try_from(lake.number(live).await).unwrap();
    // The first was written before the table was sorted, which makes it no other kind.
    lake.survives_upkeep("saves of a sorted table", (files, 1))
        .await;
    lake.save(&[name(200, 1), name(201, 1)], &[21]).await;
    lake.save(&[name(202, 1)], &[200]).await;
    lake.survives_upkeep("more of them", (2, 1)).await;
}

/// What another commits while a merge writes its files stands, whichever way it deletes: the
/// merge is refused where one of its files was deleted from, and goes through beside a flush.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_merge_gives_way_to_every_kind_of_deletion() {
    let inlining = "CALL ours.set_option('data_inlining_row_limit', 10)";
    let inlined = "INSERT INTO ours.t VALUES (30, 'inlined')";
    // What is run before the merge, each in a session of its own, and what beside it.
    for (before, meanwhile, refused) in [
        (
            vec![],
            "UPDATE ours.t SET name = 'updated' WHERE id = 10",
            true,
        ),
        (vec![], "DELETE FROM ours.t WHERE id = 13", true),
        (vec![inlining], "DELETE FROM ours.t WHERE id = 13", true),
        (vec![inlining], inlined, false),
        (
            vec![inlining, inlined],
            "CALL ducklake_flush_inlined_data('ours')",
            false,
        ),
    ] {
        let lake = Lake::holding(1).await;
        lake.run(&[
            // A row with a shape is never inlined.
            "ALTER TABLE ours.t DROP COLUMN shape",
            "INSERT INTO ours.t VALUES (10, 'new'), (11, 'new'), (13, 'new')",
            "INSERT INTO ours.t VALUES (12, 'new')",
            "DELETE FROM ours.t WHERE id = 11",
        ])
        .await;
        for sql in before {
            lake.run(&[sql]).await;
        }
        let (table, ctx) = lake.table().await;
        let table = table.downcast_ref::<DuckLakeTable>().unwrap();
        let staged = table
            .stage_merge(&ctx.state(), with_deleted_rows(SMALL))
            .await
            .unwrap();
        assert_eq!(staged.result().files_processed, 2, "{meanwhile}");
        let newest = lake.newest().await;
        lake.run(&[meanwhile]).await;
        assert!(lake.newest().await > newest, "{meanwhile}");
        let done = lake.unchanged_by(meanwhile, async || staged.commit().await);
        let done = done.await;
        assert_eq!(
            matches!(done, Err(DuckLakeError::Conflict(_))),
            refused,
            "{meanwhile}: {done:?}"
        );
        assert_eq!(done.is_err(), refused, "{meanwhile}: {done:?}");
    }
}

/// Delete files that are not each the one before it and more stay as they are, and take no
/// place from another data file's.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_fold_goes_past_delete_files_it_cannot_fold() {
    let lake = Lake::holding(6).await;
    let rows: Vec<_> = (10..16).map(|id| (id, format!("made {id}"))).collect();
    lake.save(&rows, &[]).await;
    let one = lake.save(&[], &[1]).await;
    let two = lake.save(&[], &[2]).await;
    lake.save(&[], &[10]).await;
    lake.save(&[], &[11]).await;
    // The first data file's change places, so that its second leaves out what its first deletes.
    let swapped = format!(
        "UPDATE lake.ducklake_delete_file
         SET begin_snapshot = CASE begin_snapshot WHEN {one} THEN {two} ELSE {one} END,
             end_snapshot = CASE begin_snapshot WHEN {one} THEN NULL::BIGINT ELSE {two} END
         WHERE begin_snapshot IN ({one}, {two})"
    );
    sqlx::raw_sql(sqlx::AssertSqlSafe(swapped))
        .execute(&lake.pool)
        .await
        .unwrap();
    for (most, folded) in [(2, (2, 1)), (3, (0, 0))] {
        let options = FoldOptions {
            max_delete_files: most,
            ..FoldOptions::default()
        };
        let done = lake.unchanged_by("a fold", async || lake.fold(options).await);
        assert_eq!(done.await, folded, "at most {most}");
    }
}

/// Where the way to the database is cut at a `COMMIT`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Cut {
    Nowhere,
    /// The `COMMIT` does not get there.
    Before,
    /// Its answer does not get back.
    After,
}

/// A port that leads to `port`, but for a `COMMIT` while `cut` says otherwise, once.
async fn way_to(port: u16, cut: Arc<Mutex<Cut>>) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let ours = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        while let Ok((mut client, _)) = listener.accept().await {
            let cut = cut.clone();
            tokio::spawn(async move {
                let mut server = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
                let (mut asked, mut answered) = (vec![0; 1 << 16], vec![0; 1 << 16]);
                loop {
                    tokio::select! {
                        read = client.read(&mut asked) => {
                            let Ok(read @ 1..) = read else { return };
                            let asks = asked[..read].windows(6).any(|part| part == b"COMMIT");
                            let mut at = Cut::Nowhere;
                            if asks {
                                at = std::mem::replace(&mut *cut.lock().unwrap(), at);
                            }
                            if at == Cut::Before {
                                return;
                            }
                            server.write_all(&asked[..read]).await.unwrap();
                            if at == Cut::After {
                                let read = server.read(&mut answered).await.unwrap();
                                assert!(read > 0, "an answer to cut");
                                return;
                            }
                        }
                        read = server.read(&mut answered) => {
                            let Ok(read @ 1..) = read else { return };
                            if client.write_all(&answered[..read]).await.is_err() {
                                return;
                            }
                        }
                    }
                }
            });
        }
    });
    ours
}

/// A merge or a fold whose connection is lost at its `COMMIT` leaves its files, as the
/// catalog may name them, and the lake as it was or as it was to be.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn upkeep_that_loses_its_connection_at_the_commit_loses_no_file() {
    let mut lake = Lake::holding(6).await;
    let cut = Arc::new(Mutex::new(Cut::Nowhere));
    let port = lake.container.get_host_port_ipv4(5432).await.unwrap();
    let port = way_to(port, cut.clone()).await;
    let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    let pool = LakePool::connect(&url, 4).await.unwrap();
    let writer = PostgresSingleCatalogMetadataWriter::from_lake(LakePool::in_schema(pool, LAKE));
    lake.writer = Arc::new(writer.await.unwrap());
    for at in [Cut::Before, Cut::After] {
        for folds in [true, false] {
            for id in 1..=2 {
                lake.save(&named(id, "again"), &[]).await;
            }
            let (table, ctx) = lake.table().await;
            let table = table.downcast_ref::<DuckLakeTable>().unwrap();
            let state = ctx.state();
            let staged = match folds {
                true => {
                    table
                        .stage_delete_fold(&state, FoldOptions::default())
                        .await
                },
                false => table.stage_merge(&state, with_deleted_rows(SMALL)).await,
            };
            let staged = staged.unwrap();
            let staged_of = staged.result().files_processed;
            assert!(staged_of > 1, "{at:?} {folds}");
            let (files, newest) = (files_under(lake.data.path()), lake.newest().await);
            *cut.lock().unwrap() = at;
            let what = format!("a connection lost {at:?} the commit of a fold: {folds}");
            let lost = lake.unchanged_by(&what, async || staged.commit().await);
            let lost = lost.await;
            assert!(
                matches!(lost, Err(DuckLakeError::CommitOutcomeUnknown(_))),
                "{what}: {lost:?}"
            );
            assert_eq!(files_under(lake.data.path()), files, "{what}");
            let committed = i64::from(at == Cut::After);
            assert_eq!(lake.newest().await, newest + committed, "{what}");
            let done = match folds {
                true => lake.fold(FoldOptions::default()).await,
                false => lake.merge(with_deleted_rows(SMALL)).await,
            };
            let left = if at == Cut::After {
                0
            } else {
                staged_of
            };
            assert_eq!(done.0, left, "again after {what}");
        }
    }
}

/// A run of saves and upkeep in an order drawn at random: every snapshot and every feed read
/// after it as they did when they were made. `UPKEEP_SEEDS` and `UPKEEP_STEPS` make it longer.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn saves_and_upkeep_in_any_order_keep_every_snapshot_and_feed() {
    let set = |name: &str, default: u64| {
        std::env::var(name).map_or(default, |value| value.parse::<u64>().unwrap())
    };
    let (seeds, steps) = (set("UPKEEP_SEEDS", 2), set("UPKEEP_STEPS", 40));
    for seed in 0..seeds {
        a_run_of(seed + set("UPKEEP_FIRST_SEED", 0), steps).await;
    }
}

/// Numbers drawn at random, the same for the same seed (SplitMix64).
struct Random(u64);

impl Random {
    /// One from `low` up to, not including, `high`.
    fn within(&mut self, low: i64, high: i64) -> i64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        low + i64::try_from((z ^ (z >> 31)) % u64::try_from(high - low).unwrap()).unwrap()
    }

    fn one_of<T: Copy>(&mut self, of: &[T]) -> T {
        of[usize::try_from(self.within(0, i64::try_from(of.len()).unwrap())).unwrap()]
    }
}

/// The first `fields` fields of a row told as text.
fn before(row: &str, fields: usize) -> String {
    row.split('|').take(fields).collect::<Vec<_>>().join("|")
}

async fn a_run_of(seed: u64, steps: u64) {
    let mut random = Random(seed);
    let rows = random.within(1, 60);
    let lake = Lake::holding(rows).await;
    let mut names: BTreeMap<i64, String> =
        (1..=rows).map(|id| (id, format!("made {id}"))).collect();
    let mut known = lake.seen_from(lake.first, lake.first).await;
    let mut next = rows + 1;
    let mut lost: Vec<i64> = Vec::new();
    for step in 0..steps {
        let context = format!("seed {seed} step {step}");
        let options = MergeOptions {
            target_file_size: random.one_of(&[2_000, 6_000, SMALL]),
            min_merged_files: random.one_of(&[2, 3, 4]),
            max_merged_files: random.one_of(&[5, 1024]),
            ..with_deleted_rows(SMALL)
        };
        let fold = FoldOptions {
            max_delete_files: random.one_of(&[3, 1024]),
            ..FoldOptions::default()
        };
        match random.within(0, 21) {
            0..10 => {
                let mut written = Vec::new();
                for _ in 0..random.within(0, 4) {
                    // Half of what is written was there before, or was deleted and comes back.
                    let id = if random.within(0, 8) == 0 && !lost.is_empty() {
                        random.one_of(&lost)
                    } else if random.within(0, 2) == 0 && !names.is_empty() {
                        random.one_of(&names.keys().copied().collect::<Vec<_>>())
                    } else {
                        next += 1;
                        next
                    };
                    if written.iter().all(|(other, _)| *other != id) {
                        written.push((id, format!("{id} at {step}")));
                    }
                }
                let gone: Vec<i64> = names
                    .keys()
                    .copied()
                    .filter(|id| written.iter().all(|(other, _)| other != id))
                    .filter(|_| random.within(0, 25) == 0)
                    .collect();
                if written.is_empty() && gone.is_empty() {
                    continue;
                }
                lake.save(&written, &gone).await;
                names.retain(|id, _| !gone.contains(id));
                lost.extend(&gone);
                names.extend(written);
            },
            10..14 => {
                let ids: Vec<i64> = names.keys().copied().collect();
                if ids.is_empty() {
                    continue;
                }
                let updated: BTreeMap<i64, String> = (0..random.within(1, 4))
                    .map(|_| random.one_of(&ids))
                    .map(|id| (id, format!("{id} updated at {step}")))
                    .collect();
                lake.update(&updated.clone().into_iter().collect::<Vec<_>>())
                    .await;
                names.extend(updated);
            },
            14..17 => drop(lake.merge(options).await),
            17..19 => drop(lake.fold(fold).await),
            19 => drop(lake.rewrite(0.3).await),
            // One of those between the first and the newest, and what its next tells then.
            _ => {
                let newest = lake.newest().await;
                let between = known
                    .at
                    .keys()
                    .filter(|at| **at > lake.first && **at < newest);
                let between: Vec<i64> = between.copied().collect();
                if !between.is_empty() {
                    let gone = random.one_of(&between);
                    let sql =
                        format!("CALL ducklake_expire_snapshots('ours', versions => [{gone}])");
                    lake.run(&[&sql]).await;
                    let next = *known.at.range(gone + 1..).next().unwrap().0;
                    known.forget(gone);
                    known.forget(next);
                    known.extend(lake.seen_from(next, next).await);
                }
            },
        }
        let newest = lake.newest().await;
        let recorded = *known.at.keys().last().unwrap();
        known.extend(lake.seen_from(recorded + 1, newest).await);
        // A few of what was made before each time, and all of it at the end.
        for _ in 0..3 {
            let snapshots: Vec<i64> = known.at.keys().copied().collect();
            let at = random.one_of(&snapshots);
            lake.reads(&known, at, at, &context).await;
        }
    }
    let newest = lake.newest().await;
    for at in known.at.keys() {
        lake.reads(&known, *at, *at, &format!("seed {seed} at the end"))
            .await;
    }
    for _ in 0..20 {
        let from = random.within(lake.first, newest + 1);
        let to = random.within(from, newest + 1);
        // One across an expired snapshot is read by what is kept of it, told by nothing here.
        let kept = lake.kept(from, to).await;
        if i64::try_from(kept.len()).unwrap() == to - from + 1 {
            lake.feeds(&known, from, to, seed).await;
        }
    }
    let rows: Rows = names
        .iter()
        .map(|(id, name)| format!("{id}|{name}"))
        .collect();
    let now = &lake.seen_from(newest, newest).await.at[&newest];
    let mut now: Vec<(i64, String)> = now
        .iter()
        .map(|row| {
            (
                row.split('|').next().unwrap().parse().unwrap(),
                before(row, 2),
            )
        })
        .collect();
    now.sort_unstable();
    let now: Rows = now.into_iter().map(|(_, row)| row).collect();
    assert_eq!(now, rows, "seed {seed}: the rows saved");
    let duckdb = lake.duckdb(", READ_ONLY").await;
    for (at, rows) in &known.at {
        let read = told_by(
            &duckdb,
            "concat_ws('|', id, name, shape::VARCHAR, rowid)",
            &format!("ours.t AT (VERSION => {at})"),
        );
        assert_eq!(
            read,
            with_points(rows),
            "seed {seed}: rows at {at} in DuckDB"
        );
        let changes = told_by(
            &duckdb,
            "concat_ws('|', snapshot_id, rowid, change_type, id, name, shape::VARCHAR)",
            &format!("ours.table_changes('t', {at}, {at})"),
        );
        let ours = with_points(&known.changes[&(*at, *at)]);
        assert_eq!(changes, ours, "seed {seed}: changes of {at} in DuckDB");
    }
}
