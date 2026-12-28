//! A Postgres pool shared by many lakes, each in its own schema.
//!
//! The catalog SQL names its tables unqualified, so which lake a statement
//! reaches is decided by the connection's `search_path`. A [`LakePool`] sets it
//! to the lake's schema every time it hands out a connection, so one pool can
//! serve any number of lakes without a pool per lake. DuckDB attaches the same
//! layout with `METADATA_SCHEMA`.

use futures::future::BoxFuture;
use futures::stream::{self, BoxStream, StreamExt, TryStreamExt};
use sqlx::pool::PoolConnection;
use sqlx::postgres::{PgPool, PgQueryResult, PgRow, PgStatement, PgTypeInfo};
use sqlx::{Either, Execute, Executor, Postgres, Transaction};
use std::time::Duration;
use tokio::sync::oneshot::error::TryRecvError;
use tokio::time::Instant;

/// A connection pool and the schema holding one lake's catalog tables.
///
/// Without a schema the connection's own `search_path` is used, as before; a
/// pool shared with lakes that have one must not be used that way, because a
/// connection keeps the last lake's `search_path` when it goes back.
#[derive(Debug, Clone)]
pub struct LakePool {
    pool: PgPool,
    search_path: Option<String>,
}

impl LakePool {
    /// The lake whose tables resolve through each connection's `search_path`.
    pub fn new(pool: PgPool) -> Self {
        Self {
            pool,
            search_path: None,
        }
    }

    /// The lake whose tables are in `schema`.
    pub fn in_schema(pool: PgPool, schema: &str) -> Self {
        Self {
            pool,
            search_path: Some(quote(schema)),
        }
    }

    /// Opens a pool of at most `max_connections` to a database holding lakes, for
    /// [`LakePool::in_schema`] to share between them. Like
    /// [`crate::PostgresMetadataProvider::new`], it opens the pool on the runtime this
    /// crate drives catalog I/O on, so a synchronous catalog call never waits on a
    /// connection registered with the caller's runtime.
    pub async fn connect(url: &str, max_connections: u32) -> crate::Result<PgPool> {
        let url = url.to_string();
        Ok(
            crate::metadata_provider::connect_on_catalog_runtime(async move {
                sqlx::postgres::PgPoolOptions::new()
                    .max_connections(max_connections)
                    .connect(&url)
                    .await
            })
            .await?,
        )
    }

    /// [`LakePool::connect`] for a pool whose connections hold tables' locks
    /// ([`LakePool::lock_tables`]). A connection that holds one is idle for as long as its
    /// writer works, so a machine that dies without closing it would leave the lock held until
    /// PostgreSQL's operating system gave the connection up, hours later. Each asks the server
    /// to probe it once it has been silent for 15 seconds, and to drop it after three probes
    /// five seconds apart, which ends its transaction and its locks: about half a minute. A
    /// machine that dies just before its lock is granted is sent the answer again and again
    /// instead, and is not probed meanwhile, so a server that can (PostgreSQL 12+) also drops a
    /// connection whose answer went unacknowledged for 30 seconds.
    pub async fn connect_for_locks(url: &str, max_connections: u32) -> crate::Result<PgPool> {
        let url = url.to_string();
        Ok(
            crate::metadata_provider::connect_on_catalog_runtime(async move {
                sqlx::postgres::PgPoolOptions::new()
                    .max_connections(max_connections)
                    .after_connect(|connection, _| {
                        Box::pin(async move {
                            sqlx::query(
                                "SELECT set_config(name, value, false) \
                                 FROM (VALUES ('tcp_keepalives_idle', '15'), \
                                     ('tcp_keepalives_interval', '5'), \
                                     ('tcp_keepalives_count', '3'), \
                                     ('tcp_user_timeout', '30000')) AS wanted (name, value) \
                                 WHERE name IN (SELECT name FROM pg_catalog.pg_settings)",
                            )
                            .execute(connection)
                            .await?;
                            Ok(())
                        })
                    })
                    .connect(&url)
                    .await
            })
            .await?,
        )
    }

    /// The pool, shared with every other lake on it.
    pub fn pool(&self) -> &PgPool {
        &self.pool
    }

    /// The schema's quoted name, when the lake has one.
    pub fn schema(&self) -> Option<&str> {
        self.search_path.as_deref()
    }

    /// A connection whose unqualified names reach this lake.
    pub async fn acquire(&self) -> Result<PoolConnection<Postgres>, sqlx::Error> {
        let mut connection = self.pool.acquire().await?;
        if let Some(path) = &self.search_path {
            sqlx::query("SELECT set_config('search_path', $1, false)")
                .bind(path)
                .execute(&mut *connection)
                .await?;
        }
        Ok(connection)
    }

    /// A connection whose unqualified names reach this lake, without waiting
    /// for an idle one: an idle one, or a new one while the pool has fewer
    /// than its maximum. `None` when every connection the pool may hold is
    /// taken, or when one cannot be opened or pointed at the lake.
    pub(crate) async fn try_acquire(&self) -> Option<PoolConnection<Postgres>> {
        let mut connection = match self.pool.try_acquire() {
            Some(connection) => connection,
            None if self.pool.size() < self.pool.options().get_max_connections() => {
                match self.pool.acquire().await {
                    Ok(connection) => connection,
                    Err(error) => {
                        tracing::debug!(%error, "no catalog connection to take");
                        return None;
                    },
                }
            },
            None => return None,
        };
        if let Some(path) = &self.search_path
            && let Err(error) = sqlx::query("SELECT set_config('search_path', $1, false)")
                .bind(path)
                .execute(&mut *connection)
                .await
        {
            tracing::debug!(%error, "a catalog connection could not reach its lake");
            connection.close_on_drop();
            return None;
        }
        Some(connection)
    }

    /// Waits for the write locks of `tables` in this lake, on one connection in
    /// one transaction, and holds them until the returned lock is released or
    /// dropped.
    ///
    /// Nothing in this crate takes them. They are for callers whose writes to a
    /// table must not interleave, such as a keyed write that reads which keys
    /// exist and then commits: without them, a write committed in between makes
    /// the second one conflict. Lakes in other schemas lock their tables apart.
    ///
    /// Each lock is keyed by a hash of the schema and the name
    /// ([`TableLock::keys`]). The keys are deduplicated and taken in their own
    /// order, not the names', so callers locking overlapping tables in any order
    /// wait for each other rather than deadlock, and two names whose hashes
    /// collide are one lock, which delays but never breaks them.
    ///
    /// The wait runs on the catalog runtime, like every other use of the pool, so
    /// a connection it opens never belongs to the caller's runtime. PostgreSQL
    /// does not withdraw a request for a lock when its caller stops waiting, so a
    /// caller that does leaves its connection to the request until it is granted;
    /// [`LakePool::lock_tables_within`] bounds that.
    pub async fn lock_tables<I>(&self, tables: I) -> Result<TableLock, sqlx::Error>
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        self.locked(tables, None).await
    }

    /// [`Self::lock_tables`], waiting at most `wait` for a connection and the locks
    /// together. Past it, it fails and holds nothing: as
    /// [`sqlx::Error::PoolTimedOut`] where it had no connection, and otherwise as
    /// PostgreSQL refuses a statement past its `lock_timeout` (`55P03`), which is
    /// set to the time left before each key, so the server ends the wait whether
    /// or not the caller still waits. A caller that stops waiting for a
    /// connection takes none, and one that stops while it waits for a key asks for
    /// no further key.
    ///
    /// PostgreSQL grants a lock in the order it was asked for, and a caller that asks
    /// again after a refused wait goes to the end of that line.
    pub async fn lock_tables_within<I>(
        &self,
        tables: I,
        wait: Duration,
    ) -> Result<TableLock, sqlx::Error>
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        // A wait past what the clock can tell is no bound.
        self.locked(tables, Instant::now().checked_add(wait)).await
    }

    async fn locked<I>(&self, tables: I, until: Option<Instant>) -> Result<TableLock, sqlx::Error>
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        let pool = self.pool.clone();
        let schema = self.search_path.clone().unwrap_or_default();
        let tables: Vec<String> = tables
            .into_iter()
            .map(|table| table.as_ref().to_string())
            .collect();
        // Dropped with this future, which tells the task its caller is gone.
        let (_caller, mut gone) = tokio::sync::oneshot::channel::<()>();
        crate::metadata_provider::connect_on_catalog_runtime(async move {
            let connected = async {
                match until {
                    Some(until) => tokio::time::timeout_at(until, pool.begin())
                        .await
                        .unwrap_or(Err(sqlx::Error::PoolTimedOut)),
                    None => pool.begin().await,
                }
            };
            let mut transaction = tokio::select! {
                biased;
                _ = &mut gone => return Err(sqlx::Error::PoolTimedOut),
                connected = connected => connected?,
            };
            if let Some(until) = until {
                bound(&mut transaction, "statement_timeout", until).await?;
            }
            let mut keys: Vec<(i32, i32)> =
                sqlx::query_as("SELECT hashtext($1), hashtext(name) FROM unnest($2::text[]) name")
                    .bind(&schema)
                    .bind(&tables)
                    .fetch_all(&mut *transaction)
                    .await?;
            keys.sort_unstable();
            keys.dedup();
            if until.is_some() {
                // From here `lock_timeout` ends a wait, which says that it was one.
                sqlx::query("SET LOCAL statement_timeout TO DEFAULT")
                    .execute(&mut *transaction)
                    .await?;
            }
            for (schema_key, table_key) in &keys {
                // Never cancelled part way: a statement dropped while it waits
                // keeps its connection waiting all the same.
                if !matches!(gone.try_recv(), Err(TryRecvError::Empty)) {
                    return Err(sqlx::Error::PoolTimedOut);
                }
                if let Some(until) = until {
                    bound(&mut transaction, "lock_timeout", until).await?;
                }
                sqlx::query("SELECT pg_advisory_xact_lock($1, $2)")
                    .bind(schema_key)
                    .bind(table_key)
                    .execute(&mut *transaction)
                    .await?;
            }
            Ok(TableLock {
                transaction,
                keys,
            })
        })
        .await
    }

    /// A transaction whose unqualified names reach this lake.
    pub async fn begin(&self) -> Result<Transaction<'static, Postgres>, sqlx::Error> {
        let mut transaction = self.pool.begin().await?;
        if let Some(path) = &self.search_path {
            sqlx::query("SELECT set_config('search_path', $1, true)")
                .bind(path)
                .execute(&mut *transaction)
                .await?;
        }
        Ok(transaction)
    }
}

/// Holds the statements of `transaction` after this one to `limit`, a timeout setting, for the
/// time left before `until`: a millisecond at least, since zero would be no limit.
async fn bound(
    transaction: &mut Transaction<'static, Postgres>,
    limit: &str,
    until: Instant,
) -> Result<(), sqlx::Error> {
    let left = until
        .saturating_duration_since(Instant::now())
        .as_millis()
        .clamp(1, i32::MAX as u128);
    sqlx::query("SELECT set_config($1, $2, true)")
        .bind(limit)
        .bind(left.to_string())
        .execute(&mut **transaction)
        .await?;
    Ok(())
}

/// Tables' write locks, held until they are dropped or released.
///
/// They are transaction-scoped advisory locks on a connection of their own, so
/// they are released when the transaction ends, however the holder ends: a
/// dropped lock rolls back when its connection goes back to the pool, and a
/// connection that is lost takes the locks with it.
#[derive(Debug)]
pub struct TableLock {
    transaction: Transaction<'static, Postgres>,
    keys: Vec<(i32, i32)>,
}

impl TableLock {
    /// Whether `error`, from [`LakePool::lock_tables_within`], only says that a
    /// connection or the locks were not had in time, so asking again may succeed.
    pub fn waited_out(error: &sqlx::Error) -> bool {
        match error {
            sqlx::Error::PoolTimedOut => true,
            // The wait for a lock, and the query before it, which its time also bounds.
            sqlx::Error::Database(error) => {
                matches!(error.code().as_deref(), Some("55P03" | "57014"))
            },
            _ => false,
        }
    }

    /// The advisory lock keys held, `(hashtext(schema), hashtext(table))`, in
    /// the order they were taken: ascending, each once.
    pub fn keys(&self) -> &[(i32, i32)] {
        &self.keys
    }

    /// Releases the locks now, rather than when the connection is next used.
    pub async fn release(self) -> Result<(), sqlx::Error> {
        self.transaction.rollback().await
    }
}

/// Something a catalog transaction can be begun on: a pool for one lake, or
/// one whose connections' own `search_path` decides.
pub(crate) trait Begin: Sync {
    fn begin_catalog(&self) -> BoxFuture<'_, Result<Transaction<'static, Postgres>, sqlx::Error>>;
}

impl Begin for PgPool {
    fn begin_catalog(&self) -> BoxFuture<'_, Result<Transaction<'static, Postgres>, sqlx::Error>> {
        Box::pin(self.begin())
    }
}

impl Begin for LakePool {
    fn begin_catalog(&self) -> BoxFuture<'_, Result<Transaction<'static, Postgres>, sqlx::Error>> {
        Box::pin(self.begin())
    }
}

fn quote(schema: &str) -> String {
    format!("\"{}\"", schema.replace('"', "\"\""))
}

impl<'p> Executor<'p> for &'_ LakePool {
    type Database = Postgres;

    fn fetch_many<'e, 'q: 'e, E>(
        self,
        query: E,
    ) -> BoxStream<'e, Result<Either<PgQueryResult, PgRow>, sqlx::Error>>
    where
        E: 'q + Execute<'q, Postgres>,
    {
        let lake = self.clone();
        // Collected because the stream would otherwise borrow the connection it
        // owns; catalog queries are small and `fetch_all` collects anyway.
        stream::once(async move {
            let mut connection = lake.acquire().await?;
            connection.fetch_many(query).try_collect::<Vec<_>>().await
        })
        .map(|rows| match rows {
            Ok(rows) => stream::iter(rows.into_iter().map(Ok)).boxed(),
            Err(error) => stream::once(async move { Err(error) }).boxed(),
        })
        .flatten()
        .boxed()
    }

    fn fetch_optional<'e, 'q: 'e, E>(
        self,
        query: E,
    ) -> BoxFuture<'e, Result<Option<PgRow>, sqlx::Error>>
    where
        E: 'q + Execute<'q, Postgres>,
    {
        let lake = self.clone();
        Box::pin(async move { lake.acquire().await?.fetch_optional(query).await })
    }

    fn prepare_with<'e>(
        self,
        sql: sqlx::SqlStr,
        parameters: &'e [PgTypeInfo],
    ) -> BoxFuture<'e, Result<PgStatement, sqlx::Error>>
    where
        'p: 'e,
    {
        let lake = self.clone();
        Box::pin(async move { lake.acquire().await?.prepare_with(sql, parameters).await })
    }

    fn describe<'e>(
        self,
        sql: sqlx::SqlStr,
    ) -> BoxFuture<'e, Result<sqlx::Describe<Postgres>, sqlx::Error>> {
        let lake = self.clone();
        Box::pin(async move { lake.acquire().await?.describe(sql).await })
    }
}
