//! Folding the delete files a data file has had into one that dates each deletion.
//!
//! A delete file written by a commit names every row its data file has lost so far, so a
//! data file deleted from in 1,000 commits has had 1,000 delete files, each repeating the
//! one before. A read of the table opens only the live one, but a change feed over those
//! commits opens every one of them. [`DuckLakeTable::fold_delete_files`] writes one in
//! their place, with the snapshot that made each deletion beside it
//! (`_ducklake_internal_snapshot_id`, as a flush of inlined deletions writes them), so
//! every snapshot, and every change feed, reads as before.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use datafusion::catalog::Session;
use futures::{StreamExt, TryStreamExt};

use crate::compaction::{CompactionResult, DELETIONS_HELD, StagedChange, StagedCompaction};
use crate::lazy_delete_filter::read_delete_entries;
use crate::metadata_provider::DeleteFileVersion;
use crate::metadata_writer::{FoldedDeletes, InlinedFlushDeleteFile};
use crate::path_resolver::resolve_path;
use crate::table::DuckLakeTable;
use crate::table_writer::DuckLakeTableWriter;
use crate::{DuckLakeError, Result};

/// Options for [`DuckLakeTable::fold_delete_files`].
#[derive(Debug, Clone)]
pub struct FoldOptions {
    /// Leave a data file alone that has had fewer delete files than this; at least 2.
    pub min_delete_files: usize,
    /// How many delete files one call reads at most, over all data files. What it cuts is
    /// the end of a data file's: those before are folded, and the rest wait for a later call.
    pub max_delete_files: usize,
}

impl Default for FoldOptions {
    fn default() -> Self {
        Self {
            min_delete_files: 2,
            max_delete_files: 1024,
        }
    }
}

/// How many delete files are read at once, while the positions they hold together stay
/// within [`POSITIONS_READ_AT_ONCE`].
const FILES_READ_AT_ONCE: usize = 16;
const POSITIONS_READ_AT_ONCE: usize = 4_000_000;

impl DuckLakeTable {
    /// Fold the delete files each live data file has had into one that dates each deletion,
    /// in ONE snapshot. Which rows a snapshot shows, and which a change feed reports, stay
    /// as they were; the table's head stays where it was.
    ///
    /// The delete files folded are removed from the catalog and scheduled for deletion, as
    /// a merge's sources are, and not deleted. A data file whose delete files are not each
    /// the one before it and more, which no writer known leaves, keeps them.
    ///
    /// Aborts with [`DuckLakeError::Conflict`] when a delete file it folds is no longer in
    /// the catalog. One written since does not matter: it takes over where the folded one
    /// ends.
    pub async fn fold_delete_files(
        &self,
        state: &dyn Session,
        options: FoldOptions,
    ) -> Result<CompactionResult> {
        self.stage_delete_fold(state, options).await?.commit().await
    }

    /// [`Self::fold_delete_files`] up to its commit.
    pub async fn stage_delete_fold(
        &self,
        state: &dyn Session,
        options: FoldOptions,
    ) -> Result<StagedCompaction> {
        let writer = self.writer().ok_or_else(|| {
            DuckLakeError::InvalidConfig(
                "fold_delete_files: table is read-only; open the catalog with a writer".to_string(),
            )
        })?;
        let schema_name = self.schema_name().ok_or_else(|| {
            DuckLakeError::Internal("writable table has no schema name".to_string())
        })?;
        crate::inlined_flush::refuse_encrypted_catalog(writer.as_ref(), "fold_delete_files")?;
        self.write_options().validate()?;
        let object_store = state
            .runtime_env()
            .object_store(self.object_store_url().as_ref())?;
        let table_writer = DuckLakeTableWriter::new(Arc::clone(writer), object_store)?
            .with_options(self.write_options());
        let mut staged = StagedCompaction::new(self, table_writer, schema_name);
        let mut folds = Vec::new();
        if !self.write_options().auto_compact.unwrap_or(true) {
            return Ok(staged);
        }
        let at_least = options.min_delete_files.max(2);
        let mut after = None;
        // Until some are folded, so that any number of data files whose delete files must stay
        // as they are keeps none after them waiting.
        while folds.is_empty() {
            let versions =
                self.delete_file_versions(None, after, at_least, options.max_delete_files)?;
            let Some(last) = versions.last() else {
                break;
            };
            // What the limit cut of the last data file's is read again behind the others.
            let whole = versions
                .iter()
                .rev()
                .find(|version| version.data_file_id != last.data_file_id)
                .filter(|_| versions.len() >= options.max_delete_files);
            after = Some(whole.unwrap_or(last).data_file_id);
            for versions in versions.chunk_by(|one, next| one.data_file_id == next.data_file_id) {
                if versions.len() < at_least {
                    continue;
                }
                match self.fold(state, &staged, versions).await {
                    Ok(Some(fold)) => {
                        staged.result.files_processed += versions.len();
                        staged.result.files_created += 1;
                        staged.result.rows_written += fold.delete.delete.delete_count;
                        folds.push(fold);
                    },
                    Ok(None) => {},
                    Err(error) => {
                        staged.change = StagedChange::Deletes(folds);
                        staged.discard().await;
                        return Err(error);
                    },
                }
            }
        }
        staged.change = StagedChange::Deletes(folds);
        Ok(staged)
    }

    /// Writes the delete file that takes the place of `versions`, a data file's in order.
    async fn fold(
        &self,
        state: &dyn Session,
        staged: &StagedCompaction,
        versions: &[DeleteFileVersion],
    ) -> Result<Option<FoldedDeletes>> {
        let (Some(first), Some(last)) = (versions.first(), versions.last()) else {
            return Ok(None);
        };
        let Some(deletions) = self.dated_deletions(state, versions).await? else {
            return Ok(None);
        };
        let dates = || deletions.iter().map(|(_, snapshot)| *snapshot);
        let (Some(begin_snapshot), partial_max) = (dates().min(), dates().max()) else {
            return Ok(None);
        };
        let data_file_path = resolve_path(
            self.table_path(),
            &first.data_file.path,
            first.data_file.path_is_relative,
        )?;
        let mut written = Vec::new();
        let delete = staged
            .table_writer
            .write_delete_file_with_snapshots(
                &staged.schema_name,
                &staged.table_name,
                &data_file_path,
                &deletions,
                &mut written,
            )
            .await?;
        Ok(Some(FoldedDeletes {
            data_file_id: first.data_file_id,
            replaced: versions
                .iter()
                .map(|version| version.delete_file_id)
                .collect(),
            delete: InlinedFlushDeleteFile {
                delete,
                begin_snapshot,
                partial_max,
                end_snapshot: last.end_snapshot,
            },
        }))
    }

    /// Each position `versions`, one data file's delete files in order, delete, with the
    /// snapshot that deleted it: what a file records for it, or else the first snapshot of
    /// the first file to name it, which is the first one kept that shows it deleted. By position. `None`, and nothing changed, where they do
    /// not follow on from each other, so that no one file can say what they do.
    pub(crate) async fn dated_deletions(
        &self,
        state: &dyn Session,
        versions: &[DeleteFileVersion],
    ) -> Result<Option<Vec<(i64, i64)>>> {
        let left = |why: &str| {
            tracing::warn!(
                table = self.table_name(),
                data_file_id = versions.first().map(|version| version.data_file_id),
                "leaving a data file's delete files as they are: {why}"
            );
            Ok(None)
        };
        if versions
            .iter()
            .any(|version| version.file.encryption_key.is_some())
        {
            return left("one is encrypted");
        }
        for pair in versions.windows(2) {
            let (end, next) = (pair[0].end_snapshot, pair[1].begin_snapshot);
            // Expiring the snapshots a delete file was read at alone removes it, so of those
            // between two that do not meet none may be kept.
            let follows = match end {
                Some(end) if end < next => {
                    let missing = self.provider().first_snapshots_missing(end, next - 1)?;
                    missing == Some((end, next - 1))
                },
                end => end == Some(next),
            };
            if !follows {
                return left("they do not follow on from each other");
            }
        }
        let largest = versions.iter().map(|version| version.delete_count).max();
        let largest = usize::try_from(largest.unwrap_or(0)).unwrap_or(0).max(1);
        if largest > DELETIONS_HELD {
            return left("they delete more rows than one fold holds");
        }
        let reads: Vec<_> = versions
            .iter()
            .map(|version| async {
                let (scan, path) = self.delete_file_scan(state, &version.file)?;
                let store = self.object_store_url();
                let entries = read_delete_entries(&scan, &state.task_ctx(), store, &path).await?;
                Ok::<_, DuckLakeError>((version.begin_snapshot, entries))
            })
            .collect();
        let mut read = futures::stream::iter(reads)
            .buffered((POSITIONS_READ_AT_ONCE / largest).clamp(1, FILES_READ_AT_ONCE));
        let mut dated: HashMap<i64, i64> = HashMap::new();
        while let Some((begin_snapshot, entries)) = read.try_next().await? {
            let mut named = HashSet::with_capacity(entries.len());
            for (position, snapshot) in entries {
                named.insert(position);
                dated
                    .entry(position)
                    .or_insert(snapshot.unwrap_or(begin_snapshot));
            }
            if named.len() != dated.len() {
                return left("one brings back a row that one before it deleted");
            }
        }
        let mut dated: Vec<(i64, i64)> = dated.into_iter().collect();
        dated.sort_unstable();
        Ok(Some(dated))
    }
}
