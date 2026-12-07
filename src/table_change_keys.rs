//! The key values one snapshot changed in a table, read in key order as far as a limit
//! reaches: [`DuckLakeTable::changed_keys`].
//!
//! The read lists where the snapshot's changes are kept
//! ([`MetadataProvider::snapshot_row_changes`](crate::MetadataProvider::snapshot_row_changes)),
//! then reads the key column alone from them. Each written row and each removed row is
//! one entry, uncorrelated: an update is a removal and a write of its key.
//!
//! It keeps the smallest `limit` entries after `after` in a bounded set, and visits data
//! files in ascending order of the catalog's smallest key, and within a file its pages
//! (or row groups, without a page index) in ascending order of their smallest key. Once
//! the set is full, a file or page whose smallest key is above the set's largest cannot
//! add one, and neither can any after it, so the read stops there; one whose largest key
//! is not after `after` is skipped. Memory is the set, one batch of keys, and the delete
//! positions of the data file being read.
//!
//! Maintenance lists nothing: a rewrite or merge, and a flush of inlined rows, moves rows
//! the snapshots that wrote or deleted them already list, and the change ledger names
//! neither an insert nor a delete for them. A flush leaves the rows it moved where an
//! earlier snapshot's read finds them: their own snapshots, embedded in the file it
//! writes, and the deletions it moves, dated at the snapshots that made them.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Int64Array};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Schema};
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

use crate::metadata_provider::{ChangedDataFile, DuckLakeTableColumn, RemovedRows};
use crate::path_resolver::resolve_path;
use crate::row_id::SNAPSHOT_ID_PARQUET_FIELD_ID;
use crate::table::{
    DuckLakeTable, cached_parquet_reader_factory, float_bound_is_usable, metadata_size_hint,
    parse_statistic_scalar, validated_file_size,
};
use crate::{DuckLakeError, Result};

/// Rows decoded at a time from a data file.
const BATCH_SIZE: usize = 8192;

/// A key value a snapshot changed, as [`DuckLakeTable::changed_keys`] returns it.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ChangedKey {
    pub key: ScalarValue,
    /// Whether the snapshot wrote a row under the key; otherwise it removed one.
    pub written: bool,
}

impl DuckLakeTable {
    /// The values of column `key` the table's snapshot changed, ordered by value (a
    /// removal before a write of the same value), strictly after `after`, at most `limit`
    /// of them. A row the snapshot wrote is one entry and a row it removed another, so an
    /// update is both; rows without a value are left out.
    ///
    /// Fails with [`DuckLakeError::ChangedKeysPastBudget`] once it has read more than
    /// `budget` key values, and with [`DuckLakeError::InvalidSnapshot`] for a snapshot the
    /// catalog no longer keeps. What it reads, and what it does with maintenance, is in
    /// the [module documentation](crate::table_change_keys).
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
                DataFusionError::Plan(format!("table {} has no column {key}", self.table_id()))
            })?
            .clone();
        let key_type = self
            .physical_schema()
            .field_with_name(key)?
            .data_type()
            .clone();
        let snapshot_id = self.snapshot_id();
        let changes =
            self.provider()
                .snapshot_row_changes(self.table_id(), snapshot_id, &column)?;
        let mut found = Found::new(key_type, after, limit, budget, snapshot_id)?;
        if limit == 0 {
            return Ok(Vec::new());
        }

        for (rows, written) in changes
            .inlined_written
            .iter()
            .map(|rows| (rows, true))
            .chain(changes.inlined_removed.iter().map(|rows| (rows, false)))
        {
            if rows.batch.num_columns() > 0 {
                found.offer(rows.batch.column(0), None, written)?;
            }
        }

        let mut units = Vec::new();
        for file in &changes.written {
            let (min, max) = found.catalog_bounds(file, &column)?;
            units.push((min, max, Change::Written(file)));
        }
        for removed in &changes.removed {
            let (min, max) = found.catalog_bounds(&removed.data_file, &column)?;
            units.push((min, max, Change::Removed(removed)));
        }
        units.sort_by(|left, right| left.0.cmp(&right.0));

        let mut files = DataFiles {
            table: self,
            state,
            column: &column,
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
                    let at = file.partial_max.map(|_| snapshot_id);
                    files
                        .offer(file, &Positions::All, at, true, &mut found)
                        .await?;
                },
                Change::Removed(removed) => {
                    let positions = files.removed_positions(removed, snapshot_id).await?;
                    if !positions.is_empty() {
                        files
                            .offer(&removed.data_file, &positions, None, false, &mut found)
                            .await?;
                    }
                },
            }
        }
        found.into_keys()
    }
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

    /// The selection of row group `[group_start, group_end)` that takes these rows in
    /// `[start, end)`, or `None` when it takes none.
    fn selection(
        &self,
        group_start: i64,
        group_end: i64,
        start: i64,
        end: i64,
    ) -> Option<RowSelection> {
        let mut selectors = vec![RowSelector::skip(to_rows(start - group_start))];
        let mut taken = false;
        for position in start..end {
            let take = self.takes(position);
            taken |= take;
            match selectors.last_mut() {
                Some(last) if last.skip != take => last.row_count += 1,
                _ => selectors.push(match take {
                    true => RowSelector::select(1),
                    false => RowSelector::skip(1),
                }),
            }
        }
        selectors.push(RowSelector::skip(to_rows(group_end - end)));
        taken.then(|| RowSelection::from(selectors))
    }
}

fn to_rows(count: i64) -> usize {
    usize::try_from(count).unwrap_or(0)
}

/// The entries found so far: the smallest `limit` after `after`.
struct Found {
    key_type: DataType,
    converter: RowConverter,
    after: Option<OwnedRow>,
    limit: usize,
    keys: BTreeSet<(OwnedRow, bool)>,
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
            keys: BTreeSet::new(),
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

    /// `value` as a row of the key, `None` when it is null.
    fn row(&self, value: &ScalarValue) -> Result<Option<OwnedRow>> {
        Ok(self.rows(&value.to_array()?)?.into_iter().next().flatten())
    }

    /// Each value of `values` as a row of the key, `None` where it is null.
    fn rows(&self, values: &ArrayRef) -> Result<Vec<Option<OwnedRow>>> {
        let values = cast(values, &self.key_type)?;
        let rows = self
            .converter
            .convert_columns(std::slice::from_ref(&values))?;
        Ok((0..values.len())
            .map(|index| values.is_valid(index).then(|| rows.row(index).owned()))
            .collect())
    }

    /// The largest key kept once the set is full: nothing above it can enter.
    fn ceiling(&self) -> Option<&OwnedRow> {
        match self.keys.len() >= self.limit {
            true => self.keys.last().map(|(key, _)| key),
            false => None,
        }
    }

    /// Whether nothing at or above `min` can enter the set.
    fn beyond(&self, min: Option<&OwnedRow>) -> bool {
        matches!((min, self.ceiling()), (Some(min), Some(ceiling)) if min > ceiling)
    }

    /// Whether nothing at or below `max` is after `after`.
    fn not_after(&self, max: Option<&OwnedRow>) -> bool {
        matches!((max, &self.after), (Some(max), Some(after)) if max <= after)
    }

    /// Count `keys` as read and offer each one `selected` takes (every one when it is
    /// `None`) as written or removed.
    fn offer(
        &mut self,
        keys: &ArrayRef,
        selected: Option<&dyn Fn(usize) -> bool>,
        written: bool,
    ) -> Result<()> {
        self.read += keys.len() as u64;
        if self.read > self.budget {
            return Err(DuckLakeError::ChangedKeysPastBudget {
                snapshot_id: self.snapshot_id,
                budget: self.budget,
            });
        }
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
            self.keys.insert((key, written));
            if self.keys.len() > self.limit {
                self.keys.pop_last();
            }
        }
        Ok(())
    }

    /// The catalog's bounds of the key in `file`, where they are usable.
    fn catalog_bounds(
        &self,
        file: &ChangedDataFile,
        column: &DuckLakeTableColumn,
    ) -> Result<(Option<OwnedRow>, Option<OwnedRow>)> {
        if !float_bound_is_usable(&self.key_type, file.contains_nan) {
            return Ok((None, None));
        }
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

    /// Each value of a statistics array as a bound, `None` where it is unknown or, for a
    /// float key, never trusted.
    fn bounds(&self, values: &ArrayRef) -> Result<Vec<Option<OwnedRow>>> {
        match self.key_type {
            DataType::Float16 | DataType::Float32 | DataType::Float64 => {
                Ok(vec![None; values.len()])
            },
            _ => self.rows(values),
        }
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
            .map(|(index, (_, written))| {
                Ok(ChangedKey {
                    key: ScalarValue::try_from_array(values, index)?,
                    written: *written,
                })
            })
            .collect()
    }
}

/// A run of a data file's rows with the bounds of their keys: a page, or a row group
/// where the file has no page index.
struct Segment {
    row_group: usize,
    group_start: i64,
    group_end: i64,
    start: i64,
    end: i64,
    min: Option<OwnedRow>,
    max: Option<OwnedRow>,
}

/// Reads the key column out of a table's data files.
struct DataFiles<'a> {
    table: &'a DuckLakeTable,
    state: &'a dyn Session,
    column: &'a DuckLakeTableColumn,
    /// The Parquet name of the key column under each name mapping read.
    mappings: HashMap<i64, String>,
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
        let metadata = ArrowReaderMetadata::load_async(
            &mut open()?,
            ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional),
        )
        .await?;
        let schema = Arc::clone(metadata.schema());
        let key = self.key_root(file, &schema)?;
        let snapshot = match at {
            Some(_) => Some(
                field_with_id(&schema, SNAPSHOT_ID_PARQUET_FIELD_ID).ok_or_else(|| {
                    DataFusionError::Execution(format!(
                        "data file {resolved} spans snapshots without recording each row's"
                    ))
                })?,
            ),
            None => None,
        };
        let key_name = schema.field(key).name().clone();
        let parquet_schema = metadata.metadata().file_metadata().schema_descr_ptr();
        let statistics = StatisticsConverter::try_new(&key_name, &schema, &parquet_schema)?;
        let mut segments = segments(metadata.metadata(), &statistics, found)?;
        segments.sort_by(|left, right| left.min.cmp(&right.min));
        let roots = std::iter::once(key).chain(snapshot).collect::<Vec<_>>();

        for segment in segments {
            if found.beyond(segment.min.as_ref()) {
                break;
            }
            if found.not_after(segment.max.as_ref()) {
                continue;
            }
            let Some(selection) = positions.selection(
                segment.group_start,
                segment.group_end,
                segment.start,
                segment.end,
            ) else {
                continue;
            };
            let mut stream =
                ParquetRecordBatchStreamBuilder::new_with_metadata(open()?, metadata.clone())
                    .with_row_groups(vec![segment.row_group])
                    .with_projection(ProjectionMask::roots(
                        &parquet_schema,
                        roots.iter().copied(),
                    ))
                    .with_row_selection(selection)
                    .with_batch_size(BATCH_SIZE)
                    .build()?;
            while let Some(batch) = stream.try_next().await? {
                let keys = batch.column(batch.schema().index_of(&key_name)?);
                match (at, snapshot) {
                    (Some(at), Some(snapshot)) => {
                        let name = schema.field(snapshot).name();
                        let snapshots = cast(
                            batch.column(batch.schema().index_of(name)?),
                            &DataType::Int64,
                        )?;
                        let snapshots = snapshots
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .ok_or_else(|| {
                                DataFusionError::Internal(
                                    "a snapshot column cast to Int64 is not one".to_string(),
                                )
                            })?;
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
    /// them, else by name.
    fn key_root(&mut self, file: &ChangedDataFile, schema: &Schema) -> Result<usize> {
        let found = match file.file.mapping_id {
            Some(mapping_id) => {
                let name = match self.mappings.get(&mapping_id) {
                    Some(name) => name.clone(),
                    None => {
                        let mapping = self.table.provider().get_name_mapping(mapping_id)?;
                        let entry = mapping
                            .entries
                            .iter()
                            .find(|entry| {
                                entry.parent_column.is_none()
                                    && entry.target_field_id == self.column.column_id
                            })
                            .ok_or_else(|| {
                                DataFusionError::Execution(format!(
                                    "name mapping {mapping_id} maps no column to {}",
                                    self.column.column_name
                                ))
                            })?;
                        if entry.is_partition {
                            return Err(DuckLakeError::Unsupported(
                                "reading the keys a snapshot changed from a partition column"
                                    .to_string(),
                            ));
                        }
                        self.mappings.insert(mapping_id, entry.source_name.clone());
                        entry.source_name.clone()
                    },
                };
                schema.index_of(&name).ok()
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
        found.ok_or_else(|| {
            DuckLakeError::from(DataFusionError::Execution(format!(
                "data file {} holds no column {}",
                file.file.path, self.column.column_name
            )))
        })
    }

    /// The rows the snapshot removed from `removed`'s data file.
    async fn removed_positions(
        &self,
        removed: &RemovedRows,
        snapshot_id: i64,
    ) -> Result<Positions> {
        let before = |at: Option<i64>| at.is_none_or(|at| at < snapshot_id);
        if removed.retired {
            let mut kept = removed
                .inlined_before
                .iter()
                .copied()
                .collect::<HashSet<_>>();
            if let Some(file) = &removed.deleted_before {
                let entries = self
                    .table
                    .read_delete_file_entries(self.state, file)
                    .await?;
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
            let entries = self
                .table
                .read_delete_file_entries(self.state, &delete_file.file)
                .await?;
            // A delete file recording no deletion's snapshot holds every deletion of the
            // data file through its own; its own are those the one before it lacks.
            let mut earlier = HashSet::new();
            if delete_file.begin_snapshot == snapshot_id
                && entries.values().any(Option::is_none)
                && let Some(file) = &removed.deleted_before
            {
                earlier = self
                    .table
                    .read_delete_file_entries(self.state, file)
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

/// A data file's pages, or its row groups where it has no page index for the key, with
/// the bounds of their keys.
fn segments(
    metadata: &ParquetMetaData,
    statistics: &StatisticsConverter<'_>,
    found: &Found,
) -> Result<Vec<Segment>> {
    let groups = metadata.row_groups();
    let group_mins = found.bounds(&statistics.row_group_mins(groups.iter())?)?;
    let group_maxes = found.bounds(&statistics.row_group_maxes(groups.iter())?)?;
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
    let mut segments = Vec::new();
    let mut group_start = 0i64;
    for (row_group, (group, (group_min, group_max))) in groups
        .iter()
        .zip(group_mins.into_iter().zip(group_maxes))
        .enumerate()
    {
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
                let mins = statistics.data_page_mins(column_index, offset_index, [&row_group])?;
                let maxes = statistics.data_page_maxes(column_index, offset_index, [&row_group])?;
                (mins.len() == locations.len() && maxes.len() == locations.len())
                    .then(|| Ok::<_, DuckLakeError>((found.bounds(&mins)?, found.bounds(&maxes)?)))
                    .transpose()?
                    .map(|bounds| (locations, bounds))
            },
            _ => None,
        };
        match page_bounds {
            Some((locations, (mins, maxes))) => {
                for (page, (min, max)) in mins.into_iter().zip(maxes).enumerate() {
                    let start = locations[page].first_row_index;
                    let end = locations
                        .get(page + 1)
                        .map_or(group.num_rows(), |next| next.first_row_index);
                    segments.push(Segment {
                        row_group,
                        group_start,
                        group_end,
                        start: group_start + start,
                        end: group_start + end,
                        min,
                        max,
                    });
                }
            },
            None => segments.push(Segment {
                row_group,
                group_start,
                group_end,
                start: group_start,
                end: group_end,
                min: group_min,
                max: group_max,
            }),
        }
        group_start = group_end;
    }
    Ok(segments)
}
