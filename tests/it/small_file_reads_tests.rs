//! A session's [`SmallFileReads`] changes when a scan's files are read, not
//! what is read: the same rows in the same order from tables, their change
//! feeds and a store that fails, within the bounds it was given.

#![cfg(all(feature = "write-sqlite", feature = "metadata-sqlite"))]

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use arrow::array::{ArrayRef, Int32Array, Int64Array};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use datafusion::prelude::*;
use futures::StreamExt;
use futures::stream::BoxStream;
use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use tempfile::TempDir;

use datafusion_ducklake::small_files::{FILES_AHEAD, SMALL_FILE_BYTES};
use datafusion_ducklake::{
    DuckLakeCatalog, DuckLakeTableWriter, DuckLakeWriteOptions, MetadataProvider, MetadataWriter,
    SmallFileReads, SqliteMetadataProvider, SqliteMetadataWriter, register_ducklake_functions,
};

/// The local files behind a wait, counting the reads of a whole file under way,
/// which only a [`SmallFileReads`] makes: a scan reads past a file's magic bytes.
#[derive(Debug)]
struct Watched {
    inner: LocalFileSystem,
    wait: Duration,
    fail_whole: AtomicBool,
    failed: AtomicUsize,
    whole: AtomicUsize,
    under_way: AtomicUsize,
    most: AtomicUsize,
}

impl Watched {
    fn new(wait: Duration) -> Arc<Self> {
        Arc::new(Self {
            inner: LocalFileSystem::new(),
            wait,
            fail_whole: AtomicBool::new(false),
            failed: AtomicUsize::new(0),
            whole: AtomicUsize::new(0),
            under_way: AtomicUsize::new(0),
            most: AtomicUsize::new(0),
        })
    }
}

impl fmt::Display for Watched {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Watched")
    }
}

#[async_trait::async_trait]
impl ObjectStore for Watched {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let whole = matches!(&options.range, Some(GetRange::Bounded(range)) if range.start == 0);
        let one = usize::from(whole);
        self.whole.fetch_add(one, Ordering::SeqCst);
        if whole && self.fail_whole.load(Ordering::SeqCst) {
            self.failed.fetch_add(1, Ordering::SeqCst);
            return Err(object_store::Error::Generic {
                store: "Watched",
                source: "refused".into(),
            });
        }
        let now = self.under_way.fetch_add(one, Ordering::SeqCst) + one;
        self.most.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(self.wait).await;
        let answer = self.inner.get_opts(location, options).await;
        self.under_way.fetch_sub(one, Ordering::SeqCst);
        answer
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

struct Lake {
    _dir: TempDir,
    catalog: String,
}

/// Numbers with no order to them, the same ones each run.
fn dice(at: u64) -> u64 {
    let mut z = at.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^ (z >> 27)
}

/// Rows whose one file is larger than those fetched whole.
const MANY: u64 = 200_000;

impl Lake {
    /// `t`, a file of `rows` rows and `edits` changes to a row or a few, each a
    /// commit with files of its own: rows moved, some more than once, rows added
    /// and rows deleted.
    async fn edited(rows: u64, edits: u64) -> Self {
        Self::changed(rows, edits, |edit| {
            (edit % 5, dice(edit / 2 * 2 + 7) % rows)
        })
        .await
    }

    /// `t`, a file of `rows` rows and `edits` commits, `change` telling what each does
    /// (a row moved, up to 2, two added, 3, or a row deleted, 4) and to which row.
    async fn changed(rows: u64, edits: u64, change: impl Fn(u64) -> (u64, u64)) -> Self {
        let dir = TempDir::new().unwrap();
        let data = dir.path().join("data");
        std::fs::create_dir_all(&data).unwrap();
        let catalog = format!("sqlite:{}?mode=rwc", dir.path().join("test.db").display());
        let writer = SqliteMetadataWriter::new_with_init(&catalog).await.unwrap();
        writer.set_data_path(data.to_str().unwrap()).unwrap();
        let writer = Arc::new(writer.with_data_inlining_row_limit(0));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("val", DataType::Int64, true),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from_iter_values(0..rows as i32)),
            Arc::new(Int64Array::from_iter_values(
                (0..rows).map(|row| dice(row) as i64),
            )),
        ];
        let batch = RecordBatch::try_new(schema, columns).unwrap();
        DuckLakeTableWriter::new(writer, Arc::new(LocalFileSystem::new()))
            .unwrap()
            .write_table("main", "t", &[batch])
            .await
            .unwrap();
        let largest = std::fs::read_dir(data.join("main/t"))
            .unwrap()
            .map(|file| file.unwrap().metadata().unwrap().len())
            .max()
            .unwrap();
        assert_eq!(largest > SMALL_FILE_BYTES, rows == MANY);
        let lake = Self {
            _dir: dir,
            catalog,
        };
        let ctx = lake.writing().await;
        for edit in 0..edits {
            let (what, id) = change(edit);
            let statement = match what {
                0..=2 => format!("UPDATE lake.main.t SET val = {edit} WHERE id = {id}"),
                3 => format!(
                    "INSERT INTO lake.main.t VALUES ({}, {edit}), ({}, NULL)",
                    rows + edit,
                    id
                ),
                _ => format!("DELETE FROM lake.main.t WHERE id = {id}"),
            };
            ctx.sql(&statement).await.unwrap().collect().await.unwrap();
        }
        lake
    }

    async fn writing(&self) -> SessionContext {
        let writer = SqliteMetadataWriter::new(&self.catalog).await.unwrap();
        let provider = SqliteMetadataProvider::new(&self.catalog).await.unwrap();
        let catalog = DuckLakeCatalog::with_writer(Arc::new(provider), Arc::new(writer))
            .unwrap()
            .with_write_options(DuckLakeWriteOptions::default().with_data_inlining_row_limit(0));
        let ctx = SessionContext::new();
        ctx.register_catalog("lake", Arc::new(catalog));
        ctx
    }

    /// A session of its own, which has read nothing yet.
    async fn reading(
        &self,
        partitions: usize,
        reads: Option<Arc<SmallFileReads>>,
        store: Arc<Watched>,
    ) -> SessionContext {
        let provider = || async { SqliteMetadataProvider::new(&self.catalog).await.unwrap() };
        let mut config = SessionConfig::new().with_target_partitions(partitions);
        if let Some(reads) = reads {
            config = config.with_extension(reads);
        }
        let ctx = SessionContext::new_with_config(config);
        let files = url::Url::parse("file:///").unwrap();
        ctx.register_object_store(&files, store);
        let lineage = DuckLakeCatalog::new(provider().await)
            .unwrap()
            .with_row_lineage(true);
        ctx.register_catalog(
            "lake",
            Arc::new(DuckLakeCatalog::new(provider().await).unwrap()),
        );
        ctx.register_catalog("lineage", Arc::new(lineage));
        let feeds: Arc<dyn MetadataProvider> = Arc::new(provider().await);
        register_ducklake_functions(&ctx, feeds);
        ctx
    }
}

/// The rows `sql` answers, by partition of its plan and in the order each gives them.
async fn rows(ctx: &SessionContext, sql: &str) -> Vec<Vec<String>> {
    let partitions = ctx.sql(sql).await.unwrap().collect_partitioned().await;
    let options = FormatOptions::default().with_null("NULL");
    let mut answered = Vec::new();
    for batches in partitions.unwrap() {
        let mut rows = Vec::new();
        for batch in &batches {
            let columns: Vec<_> = batch
                .columns()
                .iter()
                .map(|column| ArrayFormatter::try_new(column, &options).unwrap())
                .collect();
            for row in 0..batch.num_rows() {
                let cells: Vec<String> = columns.iter().map(|c| c.value(row).to_string()).collect();
                rows.push(cells.join("|"));
            }
        }
        answered.push(rows);
    }
    answered
}

fn sorted(partitions: &[Vec<String>]) -> Vec<&String> {
    let mut rows: Vec<_> = partitions.iter().flatten().collect();
    rows.sort_unstable();
    rows
}

const EDITS: u64 = 60;

/// Reads of the table, of its rows' ids and of its change feeds. The feeds'
/// windows are the whole history and its middle.
fn questions(head: i64) -> Vec<String> {
    let mut questions = vec![
        "SELECT * FROM lake.main.t".into(),
        "SELECT id FROM lake.main.t WHERE val < 60 AND val >= 0".into(),
        "SELECT count(*), count(val), sum(id) FROM lake.main.t".into(),
        "SELECT rowid, id, val FROM lineage.main.t WHERE id % 1000 = 7 OR val < 60".into(),
    ];
    for (from, to) in [(1, head), (20, 35)] {
        for columns in ["*", "id, change_type", "val, rowid"] {
            questions.push(format!(
                "SELECT {columns} FROM ducklake_table_changes('main.t', {from}, {to}) \
                 WHERE snapshot_id > 3"
            ));
        }
        questions.push(format!(
            "SELECT * FROM ducklake_table_deletions('main.t', {from}, {to})"
        ));
        questions.push(format!(
            "SELECT * FROM ducklake_table_insertions('main.t', {from}, {to}) WHERE snapshot_id > 3"
        ));
    }
    questions
}

#[tokio::test(flavor = "multi_thread")]
async fn the_rows_and_their_order_are_the_same() {
    same_rows(Lake::edited(MANY, EDITS).await).await;
}

/// As above of a table whose first file is small too, which its change feeds read
/// again for each delete file of it.
#[tokio::test(flavor = "multi_thread")]
async fn the_rows_of_small_files_alone_are_the_same() {
    same_rows(Lake::edited(3_000, EDITS).await).await;
}

async fn same_rows(lake: Lake) {
    let head = SqliteMetadataProvider::new(&lake.catalog)
        .await
        .unwrap()
        .get_current_snapshot()
        .unwrap();
    for partitions in [1, 4] {
        let alone = lake
            .reading(partitions, None, Watched::new(Duration::ZERO))
            .await;
        for question in questions(head) {
            let expected = rows(&alone, &question).await;
            assert!(!sorted(&expected).is_empty(), "{question}");
            // Room for everything, one request at a time, a few files' bytes, none.
            for (requests, bytes) in [(64, 64 << 20), (1, 64 << 20), (4, 5_000), (4, 0)] {
                let reads = Arc::new(SmallFileReads::new(requests, bytes));
                let store = Watched::new(Duration::from_millis(1));
                let ahead = lake.reading(partitions, Some(reads), store).await;
                let found = rows(&ahead, &question).await;
                let case = format!(
                    "{question} with {partitions} partitions, {requests} requests and {bytes} bytes"
                );
                assert!(sorted(&expected) == sorted(&found), "rows of {case}");
                // Several partitions take a scan's files as each is ready for one, and a
                // feed's joins give rows as they are matched.
                if partitions == 1 && !question.contains("ducklake_table") {
                    assert!(expected == found, "the order of {case}");
                }
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_that_cannot_be_fetched_is_read_by_the_scan() {
    let lake = Lake::edited(MANY, 20).await;
    let alone = lake.reading(1, None, Watched::new(Duration::ZERO)).await;
    let store = Watched::new(Duration::ZERO);
    store.fail_whole.store(true, Ordering::SeqCst);
    let ahead = lake
        .reading(1, Some(Arc::new(SmallFileReads::default())), store.clone())
        .await;
    // Of the last column, so that the scan itself reads no file from its first byte.
    let question = "SELECT val FROM lake.main.t WHERE val >= 0 AND val < 60";
    assert_eq!(rows(&alone, question).await, rows(&ahead, question).await);
    assert!(store.failed.load(Ordering::SeqCst) > 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_scans_of_every_session_share_the_requests() {
    let lake = Lake::edited(MANY, EDITS).await;
    let store = Watched::new(Duration::from_millis(5));
    let reads = Arc::new(SmallFileReads::new(6, 64 << 20));
    let scans = 4;
    let mut reading = Vec::new();
    for _ in 0..scans {
        let ctx = lake
            .reading(1, Some(Arc::clone(&reads)), Arc::clone(&store))
            .await;
        reading.push(async move { sorted(&rows(&ctx, "SELECT id FROM lake.main.t").await).len() });
    }
    let counts = futures::stream::iter(reading)
        .buffer_unordered(scans)
        .collect::<Vec<_>>()
        .await;
    assert!(counts.iter().all(|count| *count == counts[0]));
    assert_eq!(store.most.load(Ordering::SeqCst), 6);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_scan_that_footers_answer_fetches_few_files() {
    let lake = Lake::changed(MANY, 100, |edit| (0, edit * 7)).await;
    let store = Watched::new(Duration::from_millis(1));
    let ctx = lake
        .reading(1, Some(Arc::new(SmallFileReads::default())), store.clone())
        .await;
    // Every row, which leaves each file's footer in the session's cache.
    rows(&ctx, "SELECT * FROM lake.main.t").await;
    assert!(store.whole.swap(0, Ordering::SeqCst) > 5 * FILES_AHEAD);
    // A file of one row holds one value, which its statistics tell.
    let question = "SELECT count(*) FROM lake.main.t WHERE val % 7 = 3";
    let alone = lake.reading(1, None, Watched::new(Duration::ZERO)).await;
    assert_eq!(rows(&ctx, question).await, rows(&alone, question).await);
    let whole = store.whole.load(Ordering::SeqCst);
    assert!(whole < 2 * FILES_AHEAD, "{whole} files");
}

/// A change feed reads its files ahead too, which the rows it gives do not tell, and so does
/// a scan by several partitions.
#[tokio::test(flavor = "multi_thread")]
async fn change_feeds_and_scans_by_several_partitions_read_ahead() {
    let lake = Lake::changed(MANY, 100, |edit| (0, edit * 7)).await;
    let feed = "SELECT * FROM ducklake_table_changes('main.t', 2, 101)";
    for (question, partitions) in [(feed, 1), (feed, 4), ("SELECT * FROM lake.main.t", 4)] {
        let mut whole = Vec::new();
        for reads in [None, Some(Arc::new(SmallFileReads::default()))] {
            let store = Watched::new(Duration::from_millis(5));
            let ctx = lake.reading(partitions, reads, store.clone()).await;
            rows(&ctx, question).await;
            whole.push(store.whole.load(Ordering::SeqCst));
        }
        assert_eq!(whole[0], 0, "{question}");
        assert!(
            whole[1] > 80,
            "{} files of {question} by {partitions}",
            whole[1]
        );
    }
}

/// Under a sort DataFusion opens a table's files in another order, by their statistics.
#[tokio::test(flavor = "multi_thread")]
async fn a_page_in_order_fetches_few_files() {
    // Each commit adds a row of an id of its own, not in the order of the commits.
    let lake = Lake::changed(MANY, 150, |edit| (3, dice(edit + 3) % MANY)).await;
    let question = "SELECT * FROM lake.main.t ORDER BY id LIMIT 100";
    let alone = lake.reading(1, None, Watched::new(Duration::ZERO)).await;
    let store = Watched::new(Duration::from_millis(1));
    let reads = Some(Arc::new(SmallFileReads::default()));
    let ctx = lake.reading(1, reads, store.clone()).await;
    assert_eq!(rows(&ctx, question).await, rows(&alone, question).await);
    let whole = store.whole.load(Ordering::SeqCst);
    // Those asked for with the first file, and that one.
    assert!(
        (FILES_AHEAD..=FILES_AHEAD + 1).contains(&whole),
        "{whole} files"
    );
}
