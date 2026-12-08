//! The key values one snapshot changed in a table, read in key order as far as a limit
//! reaches: [`DuckLakeTable::changed_keys`].
//!
//! The read lists where the snapshot's changes are kept
//! ([`MetadataProvider::snapshot_row_changes`](crate::MetadataProvider::snapshot_row_changes)),
//! then reads the key column alone from them. Each key is one entry, saying whether the
//! snapshot wrote a row under it, removed one, or both, as an update does; which written
//! row replaced which removed one is not told. Rows whose key is null are not listed: no
//! key names them.
//!
//! # Order and stopping
//!
//! The read keeps the smallest `limit` keys after `after`, and visits data files in
//! ascending order of the catalog's smallest key, and within a file its pages (or row
//! groups, without a page index) in ascending order of their smallest key. Once `limit`
//! keys are kept, a file or page whose smallest key is above the largest kept cannot add
//! one, and neither can any after it, so the read stops there; one whose largest key is
//! not after `after` is skipped. A file or page without bounds is read. A file whose rows
//! span several snapshots (a flush's or a merge's, with `partial_max`) is read only in the
//! row groups and pages whose bounds of the embedded snapshot column hold the snapshot:
//! the Parquet writer this crate uses records them for every row group and page.
//!
//! Only keys whose order the catalog's and Parquet's bounds keep are read: signed and
//! unsigned integers, strings, UUIDs, dates and timestamps. A float's bounds are not
//! sound (`-0.0` and `0.0` compare equal, and either may be recorded as the largest), so
//! other types are refused.
//!
//! # Budget and memory
//!
//! Work is counted against `budget`, in key values: each key decoded from a data file,
//! each inlined row and inlined deletion read, each position of a delete file read, and
//! [`FILE_CHARGE`] for each data or delete file opened. A delete file is counted before it
//! is read, by the positions the catalog records it holds, so once the count passes
//! `budget` the read is refused with [`DuckLakeError::ChangedKeysPastBudget`] before it
//! holds more. Memory is the kept keys, one batch of decoded keys, the catalog's lists of
//! the snapshot's data and delete files, at most `budget` and one more inlined rows and
//! inlined deletions of each kind, and the positions of one data file's delete files.
//!
//! # Maintenance
//!
//! Maintenance lists nothing: a rewrite or merge, and a flush of inlined rows, moves rows
//! the snapshots that wrote or deleted them already list, and the change ledger names
//! neither an insert nor a delete for them. A flush leaves the rows it moved where an
//! earlier snapshot's read finds them: their own snapshots, embedded in the file it
//! writes, and the deletions it moves, dated at the snapshots that made them.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::compute::{cast, concat};
use arrow::datatypes::{DataType, Int64Type, Schema};
use arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion::catalog::Session;
use datafusion::common::ScalarValue;
use datafusion::datasource::listing::PartitionedFile;
use datafusion::error::DataFusionError;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use futures::TryStreamExt;
use parquet::arrow::arrow_reader::statistics::StatisticsConverter;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, RowSelection, RowSelector,
};
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::arrow::{PARQUET_FIELD_ID_META_KEY, ParquetRecordBatchStreamBuilder, ProjectionMask};
use parquet::file::metadata::{PageIndexPolicy, ParquetMetaData};

use crate::metadata_provider::{
    ChangedDataFile, ChangedDeleteFile, DuckLakeTableColumn, RemovedRows, SnapshotRowChanges,
};
use crate::path_resolver::resolve_path;
use crate::row_id::SNAPSHOT_ID_PARQUET_FIELD_ID;
use crate::table::{
    DuckLakeTable, cached_parquet_reader_factory, metadata_size_hint, parse_statistic_scalar,
    validated_file_size,
};
use crate::{DuckLakeError, Result};

/// Rows decoded at a time from a data file.
const BATCH_SIZE: usize = 8192;

/// What opening a data or delete file counts against a read's budget, in key values.
pub const FILE_CHARGE: u64 = 64;

/// A key value a snapshot changed, as [`DuckLakeTable::changed_keys`] returns it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ChangedKey {
    /// The value, of the column's type in the table's schema: a `varchar` key is a
    /// [`ScalarValue::Utf8View`].
    pub key: ScalarValue,
    /// Whether the snapshot wrote a row under the key.
    pub written: bool,
    /// Whether the snapshot removed a row under the key.
    pub removed: bool,
}

impl DuckLakeTable {
    /// The values of column `key` the table's snapshot changed, ordered by value, strictly
    /// after `after`, at most `limit` of them, each saying whether the snapshot wrote a
    /// row under it, removed one, or both.
    ///
    /// Fails with [`DuckLakeError::ChangedKeysPastBudget`] once its work passes `budget`,
    /// with [`DuckLakeError::InvalidSnapshot`] for a snapshot the catalog no longer keeps,
    /// with [`DuckLakeError::Unsupported`] for a key whose type it does not read, and with
    /// [`DuckLakeError::InvalidConfig`] for a column the table does not have or an `after`
    /// that is null. What it reads, counts and holds is in the
    /// [module documentation](crate::table_change_keys).
    pub async fn changed_keys(
        &self,
        state: &dyn Session,
        key: &str,
        after: Option<&ScalarValue>,
        limit: usize,
        budget: u64,
    ) -> Result<Vec<ChangedKey>> {
        let column = self
            .columns()
            .iter()
            .find(|column| column.column_name == key)
            .ok_or_else(|| {
                DuckLakeError::InvalidConfig(format!(
                    "table {} has no column {key}",
                    self.table_id()
                ))
            })?
            .clone();
        let key_type = self
            .physical_schema()
            .field_with_name(key)?
            .data_type()
            .clone();
        if !is_ordered_key(&key_type) {
            return Err(DuckLakeError::Unsupported(format!(
                "reading the keys a snapshot changed by a column of type {key_type}"
            )));
        }
        if after.is_some_and(ScalarValue::is_null) {
            return Err(DuckLakeError::InvalidConfig(
                "a key to read after cannot be null".to_string(),
            ));
        }
        let snapshot_id = self.snapshot_id();
        let mut found = Found::new(key_type, after, limit, budget, snapshot_id)?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let changes =
            self.provider()
                .snapshot_row_changes(self.table_id(), snapshot_id, &column, budget)?;
        match self
            .read_changed_keys(state, &column, &changes, &mut found)
            .await
        {
            Ok(()) => found.into_keys(),
            Err(
                error @ DuckLakeError::ChangedKeysPastBudget {
                    ..
                },
            ) => Err(error),
            // A file the catalog listed may be gone because the snapshot expired since.
            Err(error) => match self.provider().snapshot_kept(snapshot_id) {
                Ok(kept) if !kept.kept => Err(DuckLakeError::InvalidSnapshot(format!(
                    "snapshot {snapshot_id} is not kept"
                ))),
                _ => Err(error),
            },
        }
    }

    async fn read_changed_keys(
        &self,
        state: &dyn Session,
        column: &DuckLakeTableColumn,
        changes: &SnapshotRowChanges,
        found: &mut Found,
    ) -> Result<()> {
        for (rows, written) in changes
            .inlined_written
            .iter()
            .map(|rows| (rows, true))
            .chain(changes.inlined_removed.iter().map(|rows| (rows, false)))
        {
            found.charge(rows.batch.num_rows())?;
            if rows.batch.num_columns() > 0 {
                found.offer(rows.batch.column(0), None, written)?;
            }
        }
        found.charge(
            changes
                .removed
                .iter()
                .map(|removed| removed.inlined.len() + removed.inlined_before.len())
                .sum(),
        )?;

        let mut units = Vec::new();
        for file in &changes.written {
            let (min, max) = found.catalog_bounds(file, column)?;
            units.push((min, max, Change::Written(file)));
        }
        for removed in &changes.removed {
            let (min, max) = found.catalog_bounds(&removed.data_file, column)?;
            units.push((min, max, Change::Removed(removed)));
        }
        units.sort_by(|left, right| left.0.cmp(&right.0));

        let mut files = DataFiles {
            table: self,
            state,
            column,
            mappings: HashMap::new(),
        };
        for (min, max, change) in units {
            if found.beyond(min.as_ref()) {
                break;
            }
            if found.not_after(max.as_ref()) {
                continue;
            }
            match change {
                Change::Written(file) => {
                    let at = file.partial_max.map(|_| found.snapshot_id);
                    files.offer(file, &Positions::All, at, true, found).await?;
                },
                Change::Removed(removed) => {
                    let positions = files.removed_positions(removed, found).await?;
                    if !positions.is_empty() {
                        files
                            .offer(&removed.data_file, &positions, None, false, found)
                            .await?;
                    }
                },
            }
        }
        Ok(())
    }
}

/// Whether the catalog's and Parquet's bounds of a key of `data_type` keep its order.
fn is_ordered_key(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::FixedSizeBinary(16)
            | DataType::Date32
            | DataType::Date64
            | DataType::Timestamp(_, _)
    )
}

/// Where a data file's changes at the snapshot are.
enum Change<'a> {
    Written(&'a ChangedDataFile),
    Removed(&'a RemovedRows),
}

/// The rows of a data file a read takes, by position.
enum Positions {
    All,
    /// These, ascending.
    Only(Vec<i64>),
    AllBut(HashSet<i64>),
}

impl Positions {
    fn is_empty(&self) -> bool {
        matches!(self, Self::Only(positions) if positions.is_empty())
    }

    fn takes(&self, position: i64) -> bool {
        match self {
            Self::All => true,
            Self::Only(positions) => positions.binary_search(&position).is_ok(),
            Self::AllBut(positions) => !positions.contains(&position),
        }
    }

    /// The selection of `run`'s row group that takes these rows of `run` lying within
    /// `within` (ascending, disjoint ranges; every row when `None`), or `None` when it
    /// takes none.
    fn selection(&self, run: &Run, within: Option<&[(i64, i64)]>) -> Option<RowSelection> {
        let inside = |position: i64| {
            within.is_none_or(|within| {
                let next = within.partition_point(|(_, end)| *end <= position);
                within
                    .get(next)
                    .is_some_and(|(start, _)| *start <= position)
            })
        };
        if within.is_some_and(|within| {
            !within
                .iter()
                .any(|(start, end)| *start < run.end && run.start < *end)
        }) {
            return None;
        }
        let mut selectors = vec![RowSelector::skip(to_rows(run.start - run.group_start))];
        let mut taken = false;
        for position in run.start..run.end {
            let take = self.takes(position) && inside(position);
            taken |= take;
            match selectors.last_mut() {
                Some(last) if last.skip != take => last.row_count += 1,
                _ => selectors.push(match take {
                    true => RowSelector::select(1),
                    false => RowSelector::skip(1),
                }),
            }
        }
        selectors.push(RowSelector::skip(to_rows(run.group_end - run.end)));
        taken.then(|| RowSelection::from(selectors))
    }
}

fn to_rows(count: i64) -> usize {
    usize::try_from(count).unwrap_or(0)
}

fn as_values(work: usize) -> u64 {
    u64::try_from(work).unwrap_or(u64::MAX)
}

/// Which sides of a key the snapshot changed.
#[derive(Debug, Default, Clone, Copy)]
struct Sides {
    written: bool,
    removed: bool,
}

/// The keys found so far: the smallest `limit` after `after`, and the work counted.
struct Found {
    key_type: DataType,
    converter: RowConverter,
    after: Option<OwnedRow>,
    limit: usize,
    keys: BTreeMap<OwnedRow, Sides>,
    read: u64,
    budget: u64,
    snapshot_id: i64,
}

impl Found {
    fn new(
        key_type: DataType,
        after: Option<&ScalarValue>,
        limit: usize,
        budget: u64,
        snapshot_id: i64,
    ) -> Result<Self> {
        let converter = RowConverter::new(vec![SortField::new(key_type.clone())])?;
        let mut found = Self {
            key_type,
            converter,
            after: None,
            limit,
            keys: BTreeMap::new(),
            read: 0,
            budget,
            snapshot_id,
        };
        found.after = match after {
            Some(after) => found.row(after)?,
            None => None,
        };
        Ok(found)
    }

    /// Count `work` key values against the budget, refusing once it is passed.
    fn charge(&mut self, work: usize) -> Result<()> {
        self.charge_values(as_values(work))
    }

    fn charge_values(&mut self, work: u64) -> Result<()> {
        self.read = self.read.saturating_add(work);
        match self.read > self.budget {
            true => Err(DuckLakeError::ChangedKeysPastBudget {
                snapshot_id: self.snapshot_id,
                budget: self.budget,
            }),
            false => Ok(()),
        }
    }

    /// `value` as a row of the key, `None` when it is null.
    fn row(&self, value: &ScalarValue) -> Result<Option<OwnedRow>> {
        Ok(self.rows(&value.to_array()?)?.into_iter().next().flatten())
    }

    /// Each value of `values` as a row of the key, `None` where it is null: a key, or a
    /// bound that is unknown.
    fn rows(&self, values: &ArrayRef) -> Result<Vec<Option<OwnedRow>>> {
        let values = cast(values, &self.key_type)?;
        let rows = self
            .converter
            .convert_columns(std::slice::from_ref(&values))?;
        Ok((0..values.len())
            .map(|index| values.is_valid(index).then(|| rows.row(index).owned()))
            .collect())
    }

    /// The largest key kept once `limit` are: nothing above it can enter.
    fn ceiling(&self) -> Option<&OwnedRow> {
        match self.keys.len() >= self.limit {
            true => self.keys.last_key_value().map(|(key, _)| key),
            false => None,
        }
    }

    /// Whether nothing at or above `min` can enter.
    fn beyond(&self, min: Option<&OwnedRow>) -> bool {
        matches!((min, self.ceiling()), (Some(min), Some(ceiling)) if min > ceiling)
    }

    /// Whether nothing at or below `max` is after `after`.
    fn not_after(&self, max: Option<&OwnedRow>) -> bool {
        matches!((max, &self.after), (Some(max), Some(after)) if max <= after)
    }

    /// Offer each of `keys` that `selected` takes (every one when it is `None`) as written
    /// or removed. A key equal to the largest kept still adds its side.
    fn offer(
        &mut self,
        keys: &ArrayRef,
        selected: Option<&dyn Fn(usize) -> bool>,
        written: bool,
    ) -> Result<()> {
        for (index, key) in self.rows(keys)?.into_iter().enumerate() {
            let Some(key) = key else {
                continue;
            };
            if selected.is_some_and(|selected| !selected(index))
                || self.after.as_ref().is_some_and(|after| key <= *after)
                || self.ceiling().is_some_and(|ceiling| key > *ceiling)
            {
                continue;
            }
            let sides = self.keys.entry(key).or_default();
            match written {
                true => sides.written = true,
                false => sides.removed = true,
            }
            if self.keys.len() > self.limit {
                self.keys.pop_last();
            }
        }
        Ok(())
    }

    /// The catalog's bounds of the key in `file`.
    fn catalog_bounds(
        &self,
        file: &ChangedDataFile,
        column: &DuckLakeTableColumn,
    ) -> Result<(Option<OwnedRow>, Option<OwnedRow>)> {
        let bound = |value: &Option<String>| -> Result<Option<OwnedRow>> {
            match value
                .as_deref()
                .and_then(|value| parse_statistic_scalar(value, column, &self.key_type))
            {
                Some(value) => self.row(&value),
                None => Ok(None),
            }
        };
        Ok((bound(&file.min_value)?, bound(&file.max_value)?))
    }

    fn into_keys(self) -> Result<Vec<ChangedKey>> {
        let keys = self.keys.into_iter().collect::<Vec<_>>();
        let values = self
            .converter
            .convert_rows(keys.iter().map(|(key, _)| key.row()))?;
        let Some(values) = values.first() else {
            return Ok(Vec::new());
        };
        keys.iter()
            .enumerate()
            .map(|(index, (_, sides))| {
                Ok(ChangedKey {
                    key: ScalarValue::try_from_array(values, index)?,
                    written: sides.written,
                    removed: sides.removed,
                })
            })
            .collect()
    }
}

/// A run of a data file's rows: a page of one column, or a row group where the file has
/// no page index for it.
struct Run {
    row_group: usize,
    group_start: i64,
    group_end: i64,
    start: i64,
    end: i64,
}

/// Reads the key column out of a table's data files.
struct DataFiles<'a> {
    table: &'a DuckLakeTable,
    state: &'a dyn Session,
    column: &'a DuckLakeTableColumn,
    /// The Parquet name of the key column under each name mapping read.
    mappings: HashMap<i64, Option<String>>,
}

impl DataFiles<'_> {
    /// Offer the keys of the rows of `file` that `positions` takes and, where `at` is set,
    /// whose embedded snapshot is it.
    async fn offer(
        &mut self,
        file: &ChangedDataFile,
        positions: &Positions,
        at: Option<i64>,
        written: bool,
        found: &mut Found,
    ) -> Result<()> {
        if file
            .file
            .encryption_key
            .as_deref()
            .is_some_and(|key| !key.is_empty())
        {
            return Err(DuckLakeError::Unsupported(
                "reading the keys a snapshot changed in an encrypted data file".to_string(),
            ));
        }
        let resolved = resolve_path(
            self.table.table_path(),
            &file.file.path,
            file.file.path_is_relative,
        )?;
        let partitioned = PartitionedFile::new(
            resolved.clone(),
            validated_file_size(file.file.file_size_bytes, &resolved)?,
        );
        let factory = cached_parquet_reader_factory(self.state, self.table.object_store_url())?;
        let hint = metadata_size_hint(file.file.footer_size);
        let open = || -> Result<Box<dyn AsyncFileReader>> {
            Ok(factory.create_reader(
                0,
                partitioned.clone(),
                hint,
                &ExecutionPlanMetricsSet::new(),
            )?)
        };
        found.charge_values(FILE_CHARGE)?;
        let metadata = ArrowReaderMetadata::load_async(
            &mut open()?,
            ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional),
        )
        .await?;
        let schema = Arc::clone(metadata.schema());
        let Some(key) = self.key_root(file, &schema)? else {
            // The column was added after the file was written: its rows hold its initial
            // default, which is null, so no key names them.
            return Ok(());
        };
        let parquet_schema = metadata.metadata().file_metadata().schema_descr_ptr();
        let (snapshot, within) = match at {
            Some(at) => {
                let snapshot =
                    field_with_id(&schema, SNAPSHOT_ID_PARQUET_FIELD_ID).ok_or_else(|| {
                        DataFusionError::Execution(format!(
                            "data file {resolved} spans snapshots without recording each row's"
                        ))
                    })?;
                let statistics = StatisticsConverter::try_new(
                    schema.field(snapshot).name(),
                    &schema,
                    &parquet_schema,
                )?;
                let (runs, mins, maxes) = runs(metadata.metadata(), &statistics)?;
                let mins = cast(&mins, &DataType::Int64)?;
                let maxes = cast(&maxes, &DataType::Int64)?;
                let (mins, maxes) = (
                    mins.as_primitive::<Int64Type>(),
                    maxes.as_primitive::<Int64Type>(),
                );
                let within = runs
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| {
                        (mins.is_null(*index) || mins.value(*index) <= at)
                            && (maxes.is_null(*index) || maxes.value(*index) >= at)
                    })
                    .map(|(_, run)| (run.start, run.end))
                    .collect::<Vec<_>>();
                (Some(snapshot), Some(within))
            },
            None => (None, None),
        };
        let key_name = schema.field(key).name().clone();
        let statistics = StatisticsConverter::try_new(&key_name, &schema, &parquet_schema)?;
        let (runs, mins, maxes) = runs(metadata.metadata(), &statistics)?;
        let mut segments = runs
            .into_iter()
            .zip(found.rows(&mins)?.into_iter().zip(found.rows(&maxes)?))
            .collect::<Vec<_>>();
        segments.sort_by(|left, right| left.1.0.cmp(&right.1.0));
        let roots = std::iter::once(key).chain(snapshot).collect::<Vec<_>>();

        for (run, (min, max)) in segments {
            if found.beyond(min.as_ref()) {
                break;
            }
            if found.not_after(max.as_ref()) {
                continue;
            }
            let Some(selection) = positions.selection(&run, within.as_deref()) else {
                continue;
            };
            let mut stream =
                ParquetRecordBatchStreamBuilder::new_with_metadata(open()?, metadata.clone())
                    .with_row_groups(vec![run.row_group])
                    .with_projection(ProjectionMask::roots(
                        &parquet_schema,
                        roots.iter().copied(),
                    ))
                    .with_row_selection(selection)
                    .with_batch_size(BATCH_SIZE)
                    .build()?;
            while let Some(batch) = stream.try_next().await? {
                found.charge(batch.num_rows())?;
                let keys = batch.column(batch.schema().index_of(&key_name)?);
                match (at, snapshot) {
                    (Some(at), Some(snapshot)) => {
                        let name = schema.field(snapshot).name();
                        let snapshots = cast(
                            batch.column(batch.schema().index_of(name)?),
                            &DataType::Int64,
                        )?;
                        let snapshots = snapshots.as_primitive::<Int64Type>();
                        let of_snapshot = |index: usize| {
                            snapshots.is_valid(index) && snapshots.value(index) == at
                        };
                        found.offer(keys, Some(&of_snapshot), written)?;
                    },
                    _ => found.offer(keys, None, written)?,
                }
            }
        }
        Ok(())
    }

    /// The top-level field of `schema`, a data file's, holding the key column: by the
    /// file's name mapping where it has one, else by field id where the file records
    /// them, else by name. `None` for a file written before the column was added, whose
    /// rows hold a null initial default; a non-null one is refused.
    fn key_root(&mut self, file: &ChangedDataFile, schema: &Schema) -> Result<Option<usize>> {
        let found = match file.file.mapping_id {
            Some(mapping_id) => {
                let name = match self.mappings.get(&mapping_id) {
                    Some(name) => name.clone(),
                    None => {
                        let mapping = self.table.provider().get_name_mapping(mapping_id)?;
                        let entry = mapping.entries.iter().find(|entry| {
                            entry.parent_column.is_none()
                                && entry.target_field_id == self.column.column_id
                        });
                        if entry.is_some_and(|entry| entry.is_partition) {
                            return Err(DuckLakeError::Unsupported(
                                "reading the keys a snapshot changed from a partition column"
                                    .to_string(),
                            ));
                        }
                        let name = entry.map(|entry| entry.source_name.clone());
                        self.mappings.insert(mapping_id, name.clone());
                        name
                    },
                };
                name.and_then(|name| schema.index_of(&name).ok())
            },
            None if schema
                .fields()
                .iter()
                .any(|field| field.metadata().contains_key(PARQUET_FIELD_ID_META_KEY)) =>
            {
                i32::try_from(self.column.column_id)
                    .ok()
                    .and_then(|id| field_with_id(schema, id))
            },
            None => schema.index_of(&self.column.column_name).ok(),
        };
        let null_default = self
            .column
            .initial_default
            .as_deref()
            .is_none_or(|value| value.eq_ignore_ascii_case("NULL"));
        match (found, null_default) {
            (Some(index), _) => Ok(Some(index)),
            (None, true) => Ok(None),
            (None, false) => Err(DuckLakeError::Unsupported(format!(
                "reading the keys a snapshot changed from data file {}, written before key \
                 column {} was added with a default",
                file.file.path, self.column.column_name
            ))),
        }
    }

    /// Every position `file` holds with the snapshot it records for it, counted against
    /// the budget before it is read where the catalog records how many it holds.
    async fn delete_entries(
        &self,
        file: &ChangedDeleteFile,
        found: &mut Found,
    ) -> Result<HashMap<i64, Option<i64>>> {
        let recorded = file
            .delete_count
            .map(|positions| u64::try_from(positions).unwrap_or(0));
        found.charge_values(FILE_CHARGE.saturating_add(recorded.unwrap_or(0)))?;
        let entries = self
            .table
            .read_delete_file_entries(self.state, &file.file)
            .await?;
        if recorded.is_none() {
            found.charge(entries.len())?;
        }
        Ok(entries)
    }

    /// The rows the snapshot removed from `removed`'s data file.
    async fn removed_positions(
        &self,
        removed: &RemovedRows,
        found: &mut Found,
    ) -> Result<Positions> {
        let snapshot_id = found.snapshot_id;
        let before = |at: Option<i64>| at.is_none_or(|at| at < snapshot_id);
        if removed.retired {
            let mut kept = removed
                .inlined_before
                .iter()
                .copied()
                .collect::<HashSet<_>>();
            if let Some(file) = &removed.deleted_before {
                let entries = self.delete_entries(file, found).await?;
                kept.extend(
                    entries
                        .into_iter()
                        .filter(|(_, at)| before(*at))
                        .map(|(position, _)| position),
                );
            }
            return Ok(Positions::AllBut(kept));
        }
        let mut positions = removed.inlined.iter().copied().collect::<HashSet<_>>();
        for delete_file in &removed.delete_files {
            let entries = self.delete_entries(delete_file, found).await?;
            // A delete file recording no deletion's snapshot holds every deletion of the
            // data file through its own; its own are those the one before it lacks.
            let mut earlier = HashSet::new();
            if delete_file.begin_snapshot == snapshot_id
                && entries.values().any(Option::is_none)
                && let Some(file) = &removed.deleted_before
            {
                earlier = self
                    .delete_entries(file, found)
                    .await?
                    .into_iter()
                    .filter(|(_, at)| before(*at))
                    .map(|(position, _)| position)
                    .collect();
            }
            for (position, at) in entries {
                let made = match at {
                    Some(at) => at == snapshot_id,
                    None => {
                        delete_file.begin_snapshot == snapshot_id && !earlier.contains(&position)
                    },
                };
                if made {
                    positions.insert(position);
                }
            }
        }
        let mut positions = positions.into_iter().collect::<Vec<_>>();
        positions.sort_unstable();
        Ok(Positions::Only(positions))
    }
}

/// The index of the top-level field of `schema` with Parquet field id `id`.
fn field_with_id(schema: &Schema, id: i32) -> Option<usize> {
    let id = id.to_string();
    schema.fields().iter().position(|field| {
        field
            .metadata()
            .get(PARQUET_FIELD_ID_META_KEY)
            .is_some_and(|field_id| *field_id == id)
    })
}

/// A data file's pages of the column `statistics` reads, or its row groups where it has
/// no page index for the column, in file order, with the column's smallest and largest
/// value in each (null where unknown).
fn runs(
    metadata: &ParquetMetaData,
    statistics: &StatisticsConverter<'_>,
) -> Result<(Vec<Run>, ArrayRef, ArrayRef)> {
    let groups = metadata.row_groups();
    let group_mins = statistics.row_group_mins(groups.iter())?;
    let group_maxes = statistics.row_group_maxes(groups.iter())?;
    let pages = match (
        metadata.column_index(),
        metadata.offset_index(),
        statistics.parquet_column_index(),
    ) {
        (Some(column_index), Some(offset_index), Some(leaf)) => {
            Some((column_index, offset_index, leaf))
        },
        _ => None,
    };
    let mut runs = Vec::new();
    let mut mins = Vec::new();
    let mut maxes = Vec::new();
    let mut group_start = 0i64;
    for (row_group, group) in groups.iter().enumerate() {
        let group_end = group_start + group.num_rows();
        let locations = pages.and_then(|(_, offset_index, leaf)| {
            offset_index
                .get(row_group)?
                .get(leaf)
                .map(|offsets| offsets.page_locations())
                .filter(|locations| !locations.is_empty())
        });
        let page_bounds = match (pages, locations) {
            (Some((column_index, offset_index, _)), Some(locations)) => {
                let page_mins =
                    statistics.data_page_mins(column_index, offset_index, [&row_group])?;
                let page_maxes =
                    statistics.data_page_maxes(column_index, offset_index, [&row_group])?;
                (page_mins.len() == locations.len() && page_maxes.len() == locations.len())
                    .then_some((locations, page_mins, page_maxes))
            },
            _ => None,
        };
        match page_bounds {
            Some((locations, page_mins, page_maxes)) => {
                for (page, location) in locations.iter().enumerate() {
                    let end = locations
                        .get(page + 1)
                        .map_or(group.num_rows(), |next| next.first_row_index);
                    runs.push(Run {
                        row_group,
                        group_start,
                        group_end,
                        start: group_start + location.first_row_index,
                        end: group_start + end,
                    });
                }
                mins.push(page_mins);
                maxes.push(page_maxes);
            },
            None => {
                runs.push(Run {
                    row_group,
                    group_start,
                    group_end,
                    start: group_start,
                    end: group_end,
                });
                mins.push(group_mins.slice(row_group, 1));
                maxes.push(group_maxes.slice(row_group, 1));
            },
        }
        group_start = group_end;
    }
    let joined = |arrays: Vec<ArrayRef>, empty: &ArrayRef| -> Result<ArrayRef> {
        match arrays.is_empty() {
            true => Ok(empty.slice(0, 0)),
            false => Ok(concat(
                &arrays
                    .iter()
                    .map(|array| array.as_ref())
                    .collect::<Vec<_>>(),
            )?),
        }
    };
    Ok((
        runs,
        joined(mins, &group_mins)?,
        joined(maxes, &group_maxes)?,
    ))
}
