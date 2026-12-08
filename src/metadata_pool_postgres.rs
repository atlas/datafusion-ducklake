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
    /// a connection it opens never belongs to the caller's runtime. A caller that
    /// stops waiting leaves it to finish there and release the locks at once.
    pub async fn lock_tables<I>(&self, tables: I) -> Result<TableLock, sqlx::Error>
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
        crate::metadata_provider::connect_on_catalog_runtime(async move {
            let mut transaction = pool.begin().await?;
            let mut keys: Vec<(i32, i32)> =
                sqlx::query_as("SELECT hashtext($1), hashtext(name) FROM unnest($2::text[]) name")
                    .bind(&schema)
                    .bind(&tables)
                    .fetch_all(&mut *transaction)
                    .await?;
            keys.sort_unstable();
            keys.dedup();
            for (schema_key, table_key) in &keys {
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
