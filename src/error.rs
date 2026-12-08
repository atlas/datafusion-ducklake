//! Error types for the DuckLake DataFusion extension

use std::fmt;

use thiserror::Error;

/// The data-write mode that attempted an unsupported column type change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeChangeWriteMode {
    /// Drop existing data and replace with new data.
    Replace,
    /// Keep existing data and append new records.
    Append,
}

impl fmt::Display for TypeChangeWriteMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TypeChangeWriteMode::Replace => write!(f, "Replace"),
            TypeChangeWriteMode::Append => write!(f, "Append"),
        }
    }
}

/// The operation that attempted an unsupported column type change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeChangeOperation {
    /// Explicit metadata-only schema evolution through `promote_column_type`.
    PromoteColumnType,
    /// A data write tried to change the type of an existing same-name column.
    DataWrite {
        mode: TypeChangeWriteMode,
    },
}

impl fmt::Display for TypeChangeOperation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TypeChangeOperation::PromoteColumnType => write!(f, "promote_column_type"),
            TypeChangeOperation::DataWrite {
                mode,
            } => write!(f, "{mode} data write"),
        }
    }
}

/// Error type for DuckLake operations
#[derive(Error, Debug)]
pub enum DuckLakeError {
    /// Error from DataFusion
    #[error("DataFusion error: {0}")]
    DataFusion(#[from] datafusion::error::DataFusionError),

    /// Error from Arrow
    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),

    /// DuckDB error
    #[cfg(feature = "metadata-duckdb")]
    #[error("DuckDB error: {0}")]
    DuckDb(#[from] duckdb::Error),

    /// sqlx database error (for PostgreSQL/MySQL/SQLite metadata providers)
    #[cfg(any(
        feature = "metadata-postgres",
        feature = "metadata-mysql",
        feature = "metadata-sqlite"
    ))]
    #[error("Database error: {0}")]
    Sqlx(#[from] sqlx::Error),

    /// The `COMMIT` of a metadata transaction failed on a PostgreSQL or MySQL
    /// catalog, so whether it took effect is unknown: the server may have
    /// committed it before the connection failed. Raised by the commits that
    /// register data files and by `commit_multi_table`; any other error from
    /// those means nothing was committed. Read the catalog before retrying.
    #[cfg(any(feature = "metadata-postgres", feature = "metadata-mysql"))]
    #[error("Commit outcome unknown: {0}")]
    CommitOutcomeUnknown(#[source] sqlx::Error),

    /// A PostgreSQL metadata writer's commit guard refused a commit, so its
    /// transaction was rolled back and nothing was committed. The source is the
    /// error the guard returned; see
    /// [`PostgresCommitGuard`](crate::metadata_writer_postgres::PostgresCommitGuard).
    #[cfg(feature = "write-postgres")]
    #[error("Commit refused: {0}")]
    CommitRefused(#[source] crate::metadata_writer_postgres::CommitGuardError),

    /// Catalog not found
    #[error("Catalog not found: {0}")]
    CatalogNotFound(String),

    /// Schema not found
    #[error("Schema not found: {0}")]
    SchemaNotFound(String),

    /// Table not found
    #[error("Table not found: {0}")]
    TableNotFound(String),

    /// Invalid snapshot
    #[error("Invalid snapshot: {0}")]
    InvalidSnapshot(String),

    /// Invalid catalog configuration
    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    /// A write or promotion tried to change an existing column to a type that
    /// DuckLake cannot adopt through metadata-only schema evolution.
    #[error(
        "Unsupported type change during {operation}: column '{column}' from '{from}' to '{to}'"
    )]
    UnsupportedTypeChange {
        operation: TypeChangeOperation,
        column: String,
        from: String,
        to: String,
    },

    /// Unsupported DuckLake type
    #[error("Unsupported DuckLake type: {0}")]
    UnsupportedType(String),

    /// Unsupported feature
    #[error("Unsupported feature: {0}")]
    Unsupported(String),

    /// ObjectStore error
    #[error("ObjectStore error: {0}")]
    ObjectStore(#[from] object_store::Error),

    /// IO error
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// Parquet error
    #[error("Parquet error: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),

    /// The catalog was created by an earlier release of this crate, or at an
    /// older layout version than this release writes. The message names the
    /// `migrate` function that brings it up to date; opening never migrates on
    /// its own.
    #[error("Migration required: {0}")]
    MigrationRequired(String),

    /// A concurrent write conflict detected at commit time: another writer
    /// published a newer generation of the table since this write began. The
    /// loser aborts (DuckLake-style optimistic concurrency) rather than silently
    /// unioning or clobbering the concurrent commit. Callers may retry.
    #[error("Write conflict: {0}")]
    Conflict(String),

    /// A commit made once since a snapshot
    /// ([`CommitFences::with_once_since`](crate::CommitFences::with_once_since))
    /// found its receipt committed at `snapshot_id`, after that snapshot, so
    /// nothing was committed.
    #[cfg(feature = "write-postgres")]
    #[error("Receipt already committed at snapshot {snapshot_id}")]
    ReceiptCommitted {
        snapshot_id: i64,
    },

    /// A commit's deadline
    /// ([`CommitFences::with_apply_until`](crate::CommitFences::with_apply_until))
    /// had passed by the catalog database's clock, which read `now`, so nothing
    /// was committed.
    #[cfg(feature = "write-postgres")]
    #[error("Commit deadline {deadline} passed at {now}")]
    DeadlinePassed {
        deadline: chrono::DateTime<chrono::Utc>,
        now: chrono::DateTime<chrono::Utc>,
    },

    /// A read of the keys a snapshot changed
    /// ([`DuckLakeTable::changed_keys`](crate::DuckLakeTable::changed_keys)) counted more
    /// work than its budget, so it stopped there and returned no key. What it counts is
    /// in [`table_change_keys`](crate::table_change_keys).
    #[error("Reading the keys snapshot {snapshot_id} changed passed its budget of {budget}")]
    ChangedKeysPastBudget {
        snapshot_id: i64,
        budget: u64,
    },

    /// Generic error
    #[error("Internal error: {0}")]
    Internal(String),
}

impl From<DuckLakeError> for datafusion::error::DataFusionError {
    fn from(err: DuckLakeError) -> Self {
        match err {
            // If it's already a DataFusion error, unwrap it
            DuckLakeError::DataFusion(e) => e,
            // For all other errors, wrap them as External
            other => datafusion::error::DataFusionError::External(Box::new(other)),
        }
    }
}
