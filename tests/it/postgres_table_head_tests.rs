//! `MetadataProvider::get_table_head` over what other tools do to a lake: merging and
//! rewriting its files, and expiring its snapshots.

#![cfg(all(feature = "write-postgres", feature = "metadata-duckdb"))]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use datafusion_ducklake::{
    DuckLakeError, MetadataProvider, PostgresMetadataProvider, PostgresSingleCatalogMetadataWriter,
};
use sqlx::PgPool;
use tempfile::TempDir;
use testcontainers::ContainerAsync;
use testcontainers::runners::AsyncRunner;
use testcontainers_modules::postgres::Postgres;

/// A lake official DuckDB made and writes.
struct Lake {
    duckdb: duckdb::Connection,
    pool: PgPool,
    provider: PostgresMetadataProvider,
    _data: TempDir,
    _container: ContainerAsync<Postgres>,
}

impl Lake {
    /// One that keeps up to `inlined` rows of a write in its catalog.
    async fn new(inlined: usize) -> Self {
        let container = Postgres::default().start().await.unwrap();
        let port = container.get_host_port_ipv4(5432).await.unwrap();
        let data = TempDir::new().unwrap();
        crate::common::ensure_ducklake_installed();
        let duckdb = duckdb::Connection::open_in_memory().unwrap();
        duckdb
            .execute_batch(&format!(
                "INSTALL postgres; LOAD postgres; LOAD ducklake;
                 ATTACH 'ducklake:postgres:host=127.0.0.1 port={port} dbname=postgres \
                 user=postgres password=postgres' AS lake \
                 (DATA_PATH '{}/', DATA_INLINING_ROW_LIMIT {inlined});
                 USE lake;",
                data.path().display()
            ))
            .unwrap();
        let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
        Self {
            duckdb,
            pool: PgPool::connect(&url).await.unwrap(),
            provider: PostgresMetadataProvider::new(&url).await.unwrap(),
            _data: data,
            _container: container,
        }
    }

    fn run(&self, sql: &str) {
        self.duckdb
            .execute_batch(sql)
            .unwrap_or_else(|error| panic!("{sql}: {error}"));
    }

    fn newest(&self) -> i64 {
        self.provider.get_current_snapshot().unwrap()
    }

    async fn table(&self) -> i64 {
        sqlx::query_scalar("SELECT max(table_id) FROM ducklake_table WHERE table_name = 't'")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn kept(&self) -> Vec<i64> {
        sqlx::query_scalar("SELECT snapshot_id FROM ducklake_snapshot ORDER BY snapshot_id")
            .fetch_all(&self.pool)
            .await
            .unwrap()
    }
}

/// Which snapshots are expired after each step.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Expire {
    None,
    /// Every one but the newest.
    All,
    /// The one before the newest, those before it kept.
    LastButOne,
    /// The one before that, its next kept.
    LastButTwo,
}

impl Expire {
    /// Those of `kept` that go when `newest` is the newest.
    fn of(self, newest: i64, kept: &[i64]) -> Vec<i64> {
        let goes = |at: &i64| match self {
            Self::None => false,
            Self::All => *at < newest,
            Self::LastButOne => *at == newest - 1,
            Self::LastButTwo => *at == newest - 2,
        };
        kept.iter().copied().filter(goes).collect()
    }
}

/// A table's head is the last snapshot that changed the table itself: not another's, nor one
/// that merged or rewrote its files. Expiring snapshots leaves it there, whatever rows of the
/// catalog that takes, and so it is at each snapshot still kept.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn official_upkeep_and_expiry_leave_a_tables_head_where_it_was() {
    let rewrite = "CALL ducklake_rewrite_data_files('lake', 't', delete_threshold => 0)";
    let merge = "CALL ducklake_merge_adjacent_files('lake')";
    // Each a commit, and whether it changes `t`.
    let steps = [
        ("CREATE TABLE t (id INTEGER, v VARCHAR)", true),
        ("CREATE TABLE o (id INTEGER)", false),
        ("INSERT INTO t SELECT i, 'a' FROM range(0, 10) r(i)", true),
        ("INSERT INTO t SELECT i, 'b' FROM range(10, 20) r(i)", true),
        // A file whose every row goes ends with them, and nothing begins.
        ("DELETE FROM t WHERE id < 10", true),
        ("INSERT INTO o VALUES (1)", false),
        ("INSERT INTO t SELECT i, 'c' FROM range(20, 60) r(i)", true),
        ("DELETE FROM t WHERE id = 20", true),
        (rewrite, false),
        ("INSERT INTO o VALUES (2)", false),
        ("DELETE FROM t WHERE id = 21", true),
        ("DELETE FROM t WHERE id = 22", true),
        (rewrite, false),
        ("INSERT INTO t VALUES (60, 'd')", true),
        ("INSERT INTO t VALUES (61, 'e')", true),
        // Of the rewritten file too.
        (merge, false),
        ("INSERT INTO o VALUES (3)", false),
        ("DELETE FROM t WHERE id = 60", true),
        (rewrite, false),
        ("INSERT INTO t VALUES (62, 'f')", true),
        (merge, false),
        ("ALTER TABLE t ADD COLUMN w INTEGER", true),
        ("ALTER TABLE t DROP COLUMN w", true),
        ("INSERT INTO o VALUES (4)", false),
        ("DELETE FROM t WHERE id >= 0", true),
        ("INSERT INTO o VALUES (5)", false),
    ];
    for expire in [Expire::None, Expire::All, Expire::LastButOne, Expire::LastButTwo] {
        let lake = Lake::new(0).await;
        let mut heads = BTreeMap::new();
        for (sql, changes) in steps {
            let before = lake.newest();
            lake.run(sql);
            let newest = lake.newest();
            assert_eq!(newest, before + 1, "{sql} is a commit, {expire:?}");
            let last = heads.last_key_value().map(|(_, head)| *head);
            heads.insert(
                newest,
                if changes {
                    newest
                } else {
                    last.unwrap()
                },
            );
            let table = lake.table().await;
            for when in ["before", "after"] {
                for at in lake.kept().await {
                    let expected = heads.get(&at).copied();
                    let head = lake.provider.get_table_head(table, at).unwrap();
                    assert_eq!(
                        head, expected,
                        "at {at} {when} {expire:?} at {newest}: {sql}"
                    );
                }
                // Listed as often as they are changes.
                let listed = lake.provider.list_table_changes(table, None).unwrap();
                let listed: Vec<i64> = listed.iter().map(|change| change.snapshot_id).collect();
                let mut changed: Vec<i64> = heads.values().copied().collect();
                changed.dedup();
                assert_eq!(listed, changed, "{when} {expire:?} at {newest}: {sql}");
                let kept = lake.kept().await;
                let gone = expire.of(newest, &kept);
                if when == "before" && !gone.is_empty() {
                    lake.run(&format!(
                        "CALL ducklake_expire_snapshots('lake', versions => {gone:?})"
                    ));
                    assert_eq!(lake.newest(), newest, "an expiry is no commit");
                }
            }
        }
    }
}

/// Where an expiry leaves less to tell the head by, it may name a later snapshot than before
/// and never an earlier one: DuckDB 1.3 to 1.5 deleted the expired snapshots' ledger entries
/// with them. Where they are kept, it stays where it was, over rows kept in the catalog too.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_head_never_goes_back_where_an_expiry_leaves_less_to_tell() {
    let rewrite = "CALL ducklake_rewrite_data_files('lake', 't', delete_threshold => 0)";
    let merge = "CALL ducklake_merge_adjacent_files('lake')";
    let flush = "CALL ducklake_flush_inlined_data('lake')";
    // Each a commit, and whether it changes rows of `t`.
    let steps = [
        ("CREATE TABLE t (id INTEGER, v VARCHAR)", true),
        ("CREATE TABLE o (id INTEGER)", false),
        ("INSERT INTO o SELECT * FROM range(0, 20)", false),
        ("INSERT INTO t VALUES (1, 'a'), (2, 'a')", true),
        ("INSERT INTO o SELECT * FROM range(0, 20)", false),
        (flush, false),
        ("DELETE FROM t WHERE id = 1", true),
        ("INSERT INTO o SELECT * FROM range(0, 20)", false),
        (rewrite, false),
        ("INSERT INTO o SELECT * FROM range(0, 20)", false),
        ("INSERT INTO t VALUES (3, 'b')", true),
        ("DELETE FROM t WHERE id = 3", true),
        ("INSERT INTO o SELECT * FROM range(0, 20)", false),
        ("INSERT INTO t SELECT i, 'c' FROM range(10, 60) r(i)", true),
        ("DELETE FROM t WHERE id < 20", true),
        ("INSERT INTO o SELECT * FROM range(0, 20)", false),
        (flush, false),
        (rewrite, false),
        ("INSERT INTO t SELECT i, 'd' FROM range(60, 90) r(i)", true),
        (merge, false),
        ("DELETE FROM t WHERE id >= 0", true),
        ("INSERT INTO o SELECT * FROM range(0, 20)", false),
        (flush, false),
        ("INSERT INTO o SELECT * FROM range(0, 20)", false),
    ];
    for (inlined, forgets) in [(0, true), (10, false), (10, true)] {
        for expire in [Expire::All, Expire::LastButOne, Expire::LastButTwo] {
            let lake = Lake::new(inlined).await;
            let mut heads: BTreeMap<i64, i64> = BTreeMap::new();
            // The latest change at each snapshot, and those the ledger no longer tells of.
            let (mut changed, mut forgotten) = (BTreeMap::new(), Vec::new());
            // A flush may move it on, though it changes no row.
            let mut flushes = Vec::new();
            for (sql, changes) in steps {
                lake.run(sql);
                let table = lake.table().await;
                let newest = lake.newest();
                let last = changed.last_key_value().map_or(0, |(_, at)| *at);
                changed.entry(newest).or_insert(if changes {
                    newest
                } else {
                    last
                });
                if sql == flush {
                    flushes.push(newest);
                }
                for when in ["before", "after"] {
                    let kept = lake.kept().await;
                    let mut last = 0;
                    for at in kept.iter().copied() {
                        let Some(head) = lake.provider.get_table_head(table, at).unwrap() else {
                            continue;
                        };
                        let case = format!(
                            "at {at} {when} {expire:?} at {newest}, {inlined} rows inlined, \
                             entries forgotten: {forgets}: {sql}"
                        );
                        let gone = forgotten.iter().chain(&flushes).copied();
                        let gone = gone.filter(|gone| *gone <= at);
                        let latest = gone.max().unwrap_or(0).max(changed[&at]);
                        assert!(head <= latest, "{head} past {latest} {case}");
                        assert!(head >= changed[&at], "{head} {case}");
                        assert!(head >= last, "{head} after {last} {case}");
                        let was = heads.insert(at, head).unwrap_or(0);
                        assert!(head >= was, "{head}, where it was {was}, {case}");
                        last = head;
                    }
                    let gone = expire.of(newest, &kept);
                    if when == "before" && !gone.is_empty() {
                        lake.run(&format!(
                            "CALL ducklake_expire_snapshots('lake', versions => {gone:?})"
                        ));
                        if forgets {
                            forgotten.extend(&gone);
                            sqlx::query(
                                "DELETE FROM ducklake_snapshot_changes WHERE snapshot_id = ANY($1)",
                            )
                            .bind(&gone)
                            .execute(&lake.pool)
                            .await
                            .unwrap();
                        }
                    }
                }
            }
        }
    }
}

/// A head asked for at a snapshot is the same whatever is committed, merged, rewritten or
/// expired while it is asked for, between its statements too.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_head_is_the_same_while_others_commit() {
    for inlined in [0, 10] {
        heads_stay_while_others_commit(inlined).await;
    }
}

async fn heads_stay_while_others_commit(inlined: usize) {
    let lake = Lake::new(inlined).await;
    lake.run("CREATE TABLE o (id INTEGER); CREATE TABLE t (id INTEGER)");
    let (table, first) = (lake.table().await, lake.newest());
    let Lake {
        duckdb,
        pool,
        provider,
        _data,
        _container,
    } = lake;
    let heads = Arc::new(Mutex::new(BTreeMap::from([(first, first)])));
    let known = heads.clone();
    let writes = provider.clone();
    let writing = tokio::task::spawn_blocking(move || {
        let run = |sql: &str| duckdb.execute_batch(sql).unwrap();
        for round in 0..25 {
            let from = round * 10;
            for (sql, changes) in [
                (
                    format!("INSERT INTO t (id) SELECT * FROM range({from}, {from} + 10)"),
                    true,
                ),
                ("INSERT INTO o VALUES (1)".to_string(), false),
                (format!("DELETE FROM t WHERE id = {from}"), true),
                (
                    "CALL ducklake_rewrite_data_files('lake', 't', delete_threshold => 0)".into(),
                    false,
                ),
                (format!("INSERT INTO t (id) VALUES ({from})"), true),
                ("CALL ducklake_merge_adjacent_files('lake')".into(), false),
                ("CALL ducklake_flush_inlined_data('lake')".into(), false),
                // Rows inlined from here on are kept in a table of their own.
                (format!("ALTER TABLE t ADD COLUMN c{round} INTEGER"), true),
            ] {
                let before = writes.get_current_snapshot().unwrap();
                run(&sql);
                let newest = writes.get_current_snapshot().unwrap();
                let mut heads = known.lock().unwrap();
                let last = *heads.last_key_value().unwrap().1;
                // A flush may move it on, though it changes no row.
                let head = writes.get_table_head(table, newest).unwrap().unwrap();
                assert!([last, newest].contains(&head), "{head}: {sql}");
                assert!(!changes || head == newest, "{head}: {sql}");
                if newest > before {
                    heads.insert(newest, head);
                }
            }
            let newest = writes.get_current_snapshot().unwrap();
            run(&format!(
                "CALL ducklake_expire_snapshots('lake', versions => [{}, {}])",
                newest - 7,
                newest - 3
            ));
        }
    });
    let mut asked = 0;
    while !writing.is_finished() {
        let some: Vec<(i64, i64)> = heads.lock().unwrap().clone().into_iter().collect();
        for (at, expected) in some.into_iter().rev().take(12) {
            let head = provider.get_table_head(table, at).unwrap();
            let kept: bool = sqlx::query_scalar(
                "SELECT EXISTS (SELECT 1 FROM ducklake_snapshot WHERE snapshot_id = $1)",
            )
            .bind(at)
            .fetch_one(&pool)
            .await
            .unwrap();
            if kept {
                assert_eq!(head, Some(expected), "at {at}");
                asked += 1;
            }
        }
    }
    writing.await.unwrap();
    assert!(asked > 100, "{asked}");
}

/// A flush moves the rows it read, and not those written into the catalog since: the head
/// stays at them, with every snapshot kept and with the one before the rows expired.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_flush_leaves_the_head_at_rows_written_while_it_ran() {
    for expires in [false, true] {
        let lake = Lake::new(10).await;
        lake.run("CREATE TABLE t (id INTEGER)");
        lake.run("CREATE TABLE o (id INTEGER)");
        let gone = lake.newest();
        lake.run("INSERT INTO t VALUES (1)");
        if expires {
            lake.run(&format!(
                "CALL ducklake_expire_snapshots('lake', versions => [{gone}])"
            ));
        }
        let table = lake.table().await;
        let head = |at: i64| lake.provider.get_table_head(table, at).unwrap().unwrap();
        let first = lake.newest();
        assert_eq!(head(first), first, "a row kept in the catalog moves it");

        let flushing = lake.duckdb.try_clone().unwrap();
        flushing
            .execute_batch("USE lake; BEGIN; CALL ducklake_flush_inlined_data('lake')")
            .unwrap();
        lake.run("INSERT INTO t VALUES (2)");
        let second = lake.newest();
        assert_eq!((second, head(second)), (first + 1, second));
        flushing.execute_batch("COMMIT").unwrap();

        let flushed = lake.newest();
        assert_eq!(flushed, second + 1);
        let left: i64 = sqlx::query_scalar(sqlx::AssertSqlSafe(format!(
            "SELECT count(*) FROM {}",
            sqlx::query_scalar::<_, String>(
                "SELECT table_name FROM ducklake_inlined_data_tables WHERE table_id = $1"
            )
            .bind(table)
            .fetch_one(&lake.pool)
            .await
            .unwrap()
        )))
        .fetch_one(&lake.pool)
        .await
        .unwrap();
        assert_eq!(left, 1, "the second row is left in the catalog");
        assert_eq!(head(flushed), second, "expired: {expires}");
        assert_eq!((head(second), head(first)), (second, first));

        lake.run("DELETE FROM t WHERE id = 2");
        assert_eq!(
            head(lake.newest()),
            flushed + 1,
            "a deletion there moves it"
        );
        lake.run("DELETE FROM t WHERE id = 1");
        assert_eq!(head(lake.newest()), flushed + 2, "and one of a file's row");
    }
}

/// Rows written into the catalog at several snapshots and flushed into one file leave the
/// head at each of those snapshots where it was, and so at those of other tables between.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_flush_of_several_snapshots_leaves_the_head_at_each() {
    let lake = Lake::new(10).await;
    lake.run("CREATE TABLE t (id INTEGER, v VARCHAR)");
    lake.run("CREATE TABLE o (id INTEGER)");
    for id in 1..=4 {
        lake.run(&format!("INSERT INTO t VALUES ({id}, 'a'), ({id}0, 'b')"));
        lake.run("INSERT INTO o VALUES (1)");
        lake.run(&format!("DELETE FROM t WHERE id = {id}0"));
        lake.run("INSERT INTO o VALUES (2)");
    }
    let table = lake.table().await;
    let kept = lake.kept().await;
    let heads = || -> Vec<Option<i64>> {
        let head = |at: &i64| lake.provider.get_table_head(table, *at).unwrap();
        kept.iter().map(head).collect()
    };
    let before = heads();
    let mut moved = before.clone();
    moved.dedup();
    assert_eq!(
        moved.len(),
        1 + 1 + 8,
        "none, the creation and each change: {moved:?}"
    );
    lake.run("CALL ducklake_flush_inlined_data('lake', table_name => 't')");
    assert_eq!(heads(), before, "after the flush");
    lake.run("CALL ducklake_merge_adjacent_files('lake')");
    assert_eq!(heads(), before, "after a merge");
}

/// A store of several catalogs numbers snapshots before they commit, so its provider for one
/// catalog alone refuses to tell a head there.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_store_of_several_catalogs_tells_no_head() {
    let container = Postgres::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    let pool = PgPool::connect(&url).await.unwrap();
    datafusion_ducklake::initialize_multicatalog_schema(&pool)
        .await
        .unwrap();
    sqlx::raw_sql(
        "INSERT INTO ducklake_table (table_id, begin_snapshot, schema_id, table_name)
             OVERRIDING SYSTEM VALUE VALUES (7, 1, 1, 't')",
    )
    .execute(&pool)
    .await
    .unwrap();
    let provider = PostgresMetadataProvider::new(&url).await.unwrap();
    let head = provider.get_table_head(7, 1);
    assert!(
        matches!(head, Err(DuckLakeError::Unsupported(_))),
        "{head:?}"
    );
}

/// In a table of many files the head is read by the indexes the layout has for it, and no
/// table of files from end to end.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_head_is_read_by_the_layouts_indexes() {
    let container = Postgres::default().start().await.unwrap();
    let port = container.get_host_port_ipv4(5432).await.unwrap();
    let url = format!("postgresql://postgres:postgres@127.0.0.1:{port}/postgres");
    PostgresSingleCatalogMetadataWriter::new_with_init(&url)
        .await
        .unwrap();
    let pool = PgPool::connect(&url).await.unwrap();
    // Half its files ended, and a tenth holding rows of several snapshots.
    sqlx::raw_sql(
        "INSERT INTO ducklake_schema (schema_id, begin_snapshot, schema_name) VALUES (1, 0, 'main')
             ON CONFLICT DO NOTHING;
         INSERT INTO ducklake_table (table_id, begin_snapshot, schema_id, table_name)
             VALUES (7, 1, 1, 't');
         INSERT INTO ducklake_snapshot (snapshot_id, snapshot_time, schema_version)
             SELECT i, now(), 0 FROM generate_series(1, 40000) i ON CONFLICT DO NOTHING;
         INSERT INTO ducklake_snapshot_changes (snapshot_id, changes_made)
             SELECT i, 'inserted_into_table:7' FROM generate_series(1, 40000) i
             ON CONFLICT DO NOTHING;
         INSERT INTO ducklake_data_file (data_file_id, table_id, begin_snapshot, end_snapshot,
                 partial_max, path, path_is_relative, file_size_bytes, record_count)
             SELECT i, 7, i, CASE WHEN i % 2 = 0 THEN i + 1 END, CASE WHEN i % 10 = 5 THEN i + 1 END,
                    'd', true, 1, 1
             FROM generate_series(1, 39000) i;
         INSERT INTO ducklake_delete_file (delete_file_id, table_id, data_file_id, begin_snapshot,
                 end_snapshot, partial_max, path, path_is_relative, file_size_bytes, delete_count)
             SELECT i, 7, i, i, CASE WHEN i % 2 = 0 THEN i + 1 END,
                    CASE WHEN i % 10 = 5 THEN i + 1 END, 'd', true, 1, 1
             FROM generate_series(1, 39000) i;
         ANALYZE",
    )
    .execute(&pool)
    .await
    .unwrap();
    let provider = PostgresMetadataProvider::new(&url).await.unwrap();
    assert_eq!(provider.get_table_head(7, 40_000).unwrap(), Some(39_001));
    // A session tells what it read a second later at the latest, or as it ends.
    let read = async || -> (i64, i64) {
        sqlx::query_as(
            "SELECT (SELECT count(*) FROM pg_stat_user_indexes
                     WHERE indexrelname ~
                         '^idx_ducklake_((data|delete)_file_(changes|ended|dated)|.*_inlined)$'
                       AND idx_scan > 0),
                    (SELECT sum(seq_scan)::bigint FROM pg_stat_user_tables
                     WHERE relname IN ('ducklake_data_file', 'ducklake_delete_file',
                                       'ducklake_snapshot_changes'))",
        )
        .fetch_one(&pool)
        .await
        .unwrap()
    };
    let scans = read().await.1;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while read().await.0 < 7 {
        assert!(
            std::time::Instant::now() < deadline,
            "{} of the seven were read",
            read().await.0
        );
        assert_eq!(provider.get_table_head(7, 40_000).unwrap(), Some(39_001));
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    }
    assert_eq!(read().await.1, scans, "a table was read whole");
}

/// A snapshot that rewrote files and changed rows beside is a change; one that only rewrote
/// files, several tables' at once, is not, in the head and in the list alike.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn only_an_entry_of_nothing_but_rewriting_is_passed_over() {
    let lake = Lake::new(0).await;
    lake.run("CREATE TABLE t (id INTEGER)");
    let created = lake.newest();
    lake.run("INSERT INTO t VALUES (1)");
    let inserted = lake.newest();
    let table = lake.table().await;
    for (entry, head) in [
        ("merge_adjacent:T,inserted_into_table:T", inserted),
        ("inserted_into_table:T,rewrite_delete:T", inserted),
        ("rewrite_delete:T,altered_table:T", inserted),
        ("merge_adjacent:T", created),
        ("rewrite_delete:T,merge_adjacent:T0", created),
        ("compacted_table:T", created),
        ("", inserted),
    ] {
        let entry = entry.replace('T', &table.to_string());
        sqlx::query(
            "UPDATE ducklake_snapshot_changes SET changes_made = $1 WHERE snapshot_id = $2",
        )
        .bind(&entry)
        .bind(inserted)
        .execute(&lake.pool)
        .await
        .unwrap();
        let found = lake.provider.get_table_head(table, inserted).unwrap();
        assert_eq!(found, Some(head), "{entry}");
        let listed = lake.provider.list_table_changes(table, None).unwrap();
        let last = listed.last().map(|change| change.snapshot_id);
        assert_eq!(last, Some(head), "{entry}");
    }
}

/// A catalog without `partial_max`, as DuckLake made them before it merged files, answers.
#[tokio::test(flavor = "multi_thread")]
#[cfg_attr(all(feature = "skip-tests-with-docker", target_os = "macos"), ignore)]
async fn a_catalog_without_partial_max_tells_a_tables_head() {
    let lake = Lake::new(0).await;
    lake.run("CREATE TABLE t (id INTEGER); INSERT INTO t SELECT * FROM range(0, 10)");
    lake.run("DELETE FROM t WHERE id = 1");
    let changed = lake.newest();
    lake.run("CREATE TABLE o (id INTEGER)");
    sqlx::raw_sql(
        "ALTER TABLE ducklake_data_file DROP COLUMN partial_max;
         ALTER TABLE ducklake_delete_file DROP COLUMN partial_max;",
    )
    .execute(&lake.pool)
    .await
    .unwrap();
    let table = lake.table().await;
    let head = lake.provider.get_table_head(table, lake.newest()).unwrap();
    assert_eq!(head, Some(changed));
}
