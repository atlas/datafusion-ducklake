//! Reading a scan's small files ahead of it, side by side.
//!
//! A table written a few rows at a time has a file for each write, and a scan
//! opens its files one after another, so on a store some milliseconds away it
//! spends its time waiting. A session given a [`SmallFileReads`] fetches the
//! next small files whole while it reads the one it is at. What is fetched
//! changes when a file's bytes arrive and nothing else: the files, their order
//! and the plan's partitions are the same with and without it.
//!
//! One [`SmallFileReads`] bounds every session it is given to, so a process
//! makes one and shares it:
//!
//! ```
//! use datafusion::prelude::SessionConfig;
//! use datafusion_ducklake::SmallFileReads;
//! use std::sync::Arc;
//!
//! let reads = Arc::new(SmallFileReads::default());
//! let config = SessionConfig::new().with_extension(Arc::clone(&reads));
//! # let _ = config;
//! ```
//!
//! # Bounds
//!
//! - **Requests:** the requests made ahead share [`SmallFileReads::new`]'s
//!   `requests`, in the order they were asked for. A scan asks for
//!   [`FILES_AHEAD`] files at most at a time, so one of thousands of files
//!   delays another by that many requests, not by all of its own. It asks for
//!   one fewer each time a file turns out to need no request, its footer being
//!   cached and enough, and for eight more each time one does need it: a file
//!   fetched for nothing costs a request, and one waited for a round trip. One
//!   that stops at a number of rows starts by asking for none.
//! - **Memory:** a file's bytes take room from the time it is asked for until
//!   its reader is dropped, or, for a file the scan never comes to, until the
//!   scan has gone well past it or its plan is dropped. The room is within
//!   `bytes` for the process and [`BYTES_AHEAD`] for a scan; without any, the
//!   scan reads no further ahead. It is not reserved in the session's memory
//!   pool, where it could make an operator that needs the memory fail.
//!
//! A running scan never waits for another's turn. A file reached before its
//! request was begun, one that did not fit, and one whose request failed are
//! read by the scan itself, as without a [`SmallFileReads`]; so a scan that
//! holds what it fetched while nothing reads it cannot stop another. One whose
//! request takes longer than [`WAITED`] is read by the scan too, which then asks
//! for no more, so a store that fails is told of about as soon as without this. A
//! change feed's plan reads the footers it lacks one after another itself, and more
//! of them beside that as the same requests have turns to give, so it waits for no
//! other's either; at the first that fails it goes on as without this.
//!
//! On a line that gives a scan less than about 2 MiB a second, a file near
//! [`SMALL_FILE_BYTES`] can take longer than that to come. The scan then reads it
//! and the rest itself, and what it had asked for by then, [`BYTES_AHEAD`] at most,
//! is all that is asked for twice.
//!
//! # Order
//!
//! A scan's files are asked for in the order its plan lists them. Under a sort
//! DataFusion opens them by their statistics instead, which it decides as the scan
//! runs and tells no reader of. A table's scan seen to open a file far from the ones
//! before it reads none ahead from then on.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use datafusion::catalog::Session;
use datafusion::common::runtime::{JoinSet, SpawnedTask};
use datafusion::datasource::listing::PartitionedFile;
use datafusion::datasource::physical_plan::ParquetFileReaderFactory;
use datafusion::datasource::physical_plan::parquet::CachedParquetFileReaderFactory;
use datafusion::error::Result as DataFusionResult;
use datafusion::execution::cache::cache_manager::FileMetadataCache;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_datasource_parquet::metadata::DFParquetMetadata;
use futures::future::{BoxFuture, Shared};
use futures::stream::BoxStream;
use futures::{FutureExt, StreamExt, TryStreamExt};
use object_store::memory::InMemory;
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, GetResultPayload, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use parquet::arrow::async_reader::AsyncFileReader;
use tokio::sync::{Notify, OnceCell, OwnedSemaphorePermit, Semaphore};

use crate::table::{cached_parquet_reader_factory, epoch_object_meta, metadata_size_hint};

/// How many files past the one it is at a scan asks for.
pub const FILES_AHEAD: usize = 16;

/// The bytes a scan holds of files it has not finished reading.
pub const BYTES_AHEAD: u64 = 4 << 20;

/// The largest file fetched whole. A scan reads the columns it needs of a
/// larger one.
pub const SMALL_FILE_BYTES: u64 = 1 << 20;

/// How long a scan waits for a request made ahead before it reads the file itself, and
/// those after it.
/// The store retries a request that fails, for minutes where it is set to, and the scan's
/// own would then be tried as long again.
pub const WAITED: Duration = Duration::from_secs(2);

/// What the scans of every session holding it may read ahead; see the
/// [module's description](self).
#[derive(Debug)]
pub struct SmallFileReads {
    requests: Arc<Semaphore>,
    bytes: Arc<Semaphore>,
}

impl SmallFileReads {
    /// At most `requests` requests at once, one at least, and `bytes` bytes held.
    pub fn new(requests: usize, bytes: usize) -> Self {
        let requests = requests.clamp(1, Semaphore::MAX_PERMITS);
        Self {
            requests: Arc::new(Semaphore::new(requests)),
            bytes: Arc::new(Semaphore::new(bytes.min(Semaphore::MAX_PERMITS))),
        }
    }
}

impl Default for SmallFileReads {
    /// 64 requests at once and 64 MiB held.
    fn default() -> Self {
        Self::new(64, 64 << 20)
    }
}

fn reads_of(state: &dyn Session) -> Option<Arc<SmallFileReads>> {
    state.config().get_extension::<SmallFileReads>()
}

/// A file whose footer a plan will read: its resolved path, and its size and its
/// footer's as the catalog has them.
pub(crate) type FooterOf = (String, Option<i64>, Option<i64>);

/// Put the footers of `files` that the session's cache lacks into it, side by
/// side, where the session has a [`SmallFileReads`]. The plan then reads them
/// one after another as it does without this, finding them there. The first that
/// cannot be fetched ends this, and is left for that read to report. So does the one that
/// fills half the cache: past what it holds, each would put out one the plan is still to
/// read, and be read twice. The plan reads the rest itself.
///
/// One at a time is read without a turn, as the plan itself would, so this ends
/// however long others keep the shared requests; the rest have a turn each.
pub(crate) async fn fetch_footers(
    state: &dyn Session,
    object_store_url: &ObjectStoreUrl,
    files: impl IntoIterator<Item = FooterOf>,
) -> DataFusionResult<()> {
    let Some(limits) = reads_of(state) else {
        return Ok(());
    };
    let runtime = state.runtime_env();
    let store = runtime.object_store(object_store_url)?;
    let cache = runtime.cache_manager.get_file_metadata_cache();
    let mut named = HashSet::new();
    let mut lacking = Vec::new();
    for (path, size, footer) in files {
        let path = Path::from(path);
        let Some(size) = size.and_then(|size| u64::try_from(size).ok()) else {
            continue;
        };
        if named.insert(path.clone()) && !cache.contains_key(&path) {
            lacking.push((epoch_object_meta(path, size), metadata_size_hint(footer)));
        }
    }
    let mut left = lacking.len();
    let lacking = Arc::new(Mutex::new(lacking.into_iter()));
    let (tell, mut told) = tokio::sync::mpsc::unbounded_channel();
    let room = Arc::new(AtomicUsize::new(cache.cache_limit() / 2));
    // Tasks of their own, so that each uses its turn and gives it back whether or not
    // the plan is polled meanwhile, and ends with the plan.
    let mut lanes = JoinSet::new();
    for lane in 0..left.min(FILES_AHEAD) {
        let turns = (lane > 0).then(|| Arc::clone(&limits.requests));
        let (store, cache) = (Arc::clone(&store), Arc::clone(&cache));
        let (lacking, tell, room) = (Arc::clone(&lacking), tell.clone(), Arc::clone(&room));
        lanes.spawn(async move {
            loop {
                let _turn = match &turns {
                    // The semaphore is never closed.
                    Some(turns) => Arc::clone(turns).acquire_owned().await.ok(),
                    None => None,
                };
                let next = lacking
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .next();
                let Some((file, hint)) = next else {
                    return;
                };
                let footer = DFParquetMetadata::new(store.as_ref(), &file)
                    .with_metadata_size_hint(hint)
                    .with_file_metadata_cache(Some(Arc::clone(&cache)));
                let goes_on = match footer.fetch_metadata().await {
                    Ok(footer) => {
                        let left = |room: usize| room.checked_sub(footer.memory_size());
                        room.fetch_update(Ordering::Relaxed, Ordering::Relaxed, left)
                            .is_ok()
                    },
                    Err(error) => {
                        tracing::debug!(%error, path = %file.location, "could not fetch a footer ahead");
                        false
                    },
                };
                if !goes_on {
                    // Nothing is left for the other lanes either.
                    *lacking.lock().unwrap_or_else(PoisonError::into_inner) = Vec::new().into_iter();
                }
                if tell.send(goes_on).is_err() || !goes_on {
                    return;
                }
            }
        });
    }
    // Until each is told of, so that none waits for a turn in vain, or one ended it.
    while left > 0 {
        tokio::select! {
            Some(fetched) = told.recv() => match fetched {
                true => left -= 1,
                false => break,
            },
            Some(ended) = lanes.join_next() => if ended.is_err() {
                break;
            },
            else => break,
        }
    }
    Ok(())
}

/// The reader factory of the scans that read `files`, in about that order: the
/// session's cached one, reading ahead where the session has a
/// [`SmallFileReads`]. A file read more than once is named as often, and `limit`
/// is the number of rows the scans may stop at. `one_scan` says that a single scan
/// reads them all, each once, so that one opened far from those before it tells that
/// they are read in another order.
pub(crate) fn reader_factory_over<'a>(
    state: &dyn Session,
    object_store_url: &ObjectStoreUrl,
    files: impl IntoIterator<Item = &'a PartitionedFile>,
    limit: Option<usize>,
    one_scan: bool,
) -> DataFusionResult<Arc<dyn ParquetFileReaderFactory>> {
    let Some(limits) = reads_of(state) else {
        return cached_parquet_reader_factory(state, object_store_url);
    };
    let files: Vec<(Path, u64)> = files
        .into_iter()
        .map(|file| (file.object_meta.location.clone(), file.object_meta.size))
        .collect();
    // The first file is read by the scan itself.
    if !files
        .iter()
        .skip(1)
        .any(|(_, size)| *size <= SMALL_FILE_BYTES)
    {
        return cached_parquet_reader_factory(state, object_store_url);
    }
    let ahead = ReadAhead::new(state, object_store_url, limits, files)?;
    {
        let mut progress = locked(&ahead.progress);
        progress.one_scan = one_scan;
        if limit.is_some() {
            progress.ahead = 0;
        }
    }
    Ok(Arc::new(ahead))
}

/// Reads the files of one scan, or of the scans one node runs, ahead of them.
#[derive(Debug)]
struct ReadAhead {
    limits: Arc<SmallFileReads>,
    store: Arc<dyn ObjectStore>,
    footers: Arc<FileMetadataCache>,
    /// Each file's path and size, in the order they are read.
    files: Vec<(Path, u64)>,
    /// The bytes of every [`Fetch`] of this scan that is still kept.
    held: Arc<AtomicU64>,
    progress: Arc<Mutex<Progress>>,
}

/// How far a scan has come. A file is known by its path, however often it is
/// read, so that it is asked for once while its reads are near each other.
#[derive(Debug)]
struct Progress {
    /// The places in the scan's files each path is still to be opened at, in order.
    places: HashMap<Path, VecDeque<usize>>,
    /// The files asked for that are still to be opened.
    asked: HashMap<Path, Arc<Fetch>>,
    /// What the open readers read. The Parquet reader can open a file again before
    /// it lets go of its first reader, and that is no further place in the scan.
    open: HashMap<Path, Weak<Fetch>>,
    /// The furthest place opened.
    reached: usize,
    /// How many files to ask for past the one the scan is at.
    ahead: usize,
    /// Whether one scan reads the files, each once, and so in their order.
    one_scan: bool,
    /// Whether to ask for no more: that scan was seen to read them in another order,
    /// or a request took longer than [`WAITED`].
    stopped: bool,
    /// Wakes the readers waiting for a request when it stops.
    wake: Arc<Notify>,
}

impl Progress {
    /// Ask for no more, and give up what was asked for and not opened, `kept` aside.
    fn stop(&mut self, kept: Option<&Path>) {
        self.stopped = true;
        self.wake.notify_waiters();
        self.ahead = 0;
        self.asked.retain(|asked, _| Some(asked) == kept);
    }

    /// Learn from a small file the scan is done with, whether or not it was
    /// fetched ahead, how far ahead the next are worth asking for.
    fn finished(&mut self, needed: bool) {
        if self.stopped {
            return;
        }
        if needed {
            self.ahead = (self.ahead + 8).min(FILES_AHEAD);
            return;
        }
        self.ahead = self.ahead.saturating_sub(1);
        while self.asked.len() > self.ahead {
            let next = |path: &Path| self.places.get(path).and_then(|places| places.front());
            let furthest = self.asked.keys().max_by_key(|path| next(path)).cloned();
            if let Some(path) = furthest {
                self.asked.remove(&path);
            }
        }
    }

    /// Move to where `path` is next opened, and return that place.
    ///
    /// A scan's partitions take its files from one queue and so are near each
    /// other: a place far behind the furthest is one the scan had no need of.
    fn move_to(&mut self, path: &Path) -> Option<usize> {
        if self.one_scan && !self.stopped {
            let next = self.places.get(path).and_then(|places| places.front());
            // The scan's partitions open files near each other, not in order.
            let near =
                self.reached.saturating_sub(2 * FILES_AHEAD)..=self.reached + 2 * FILES_AHEAD;
            if next.is_some_and(|place| !near.contains(place)) {
                self.stop(Some(path));
            }
        }
        let near = self.reached.saturating_sub(2 * FILES_AHEAD);
        let places = self.places.get_mut(path)?;
        while places.front().is_some_and(|place| *place < near) {
            places.pop_front();
        }
        let place = places.pop_front()?;
        self.reached = self.reached.max(place);
        let near = self.reached.saturating_sub(2 * FILES_AHEAD);
        let places = &mut self.places;
        self.asked.retain(|asked, _| {
            // The one being opened is the caller's to take.
            asked == path
                || places.get_mut(asked).is_some_and(|places| {
                    while places.front().is_some_and(|place| *place < near) {
                        places.pop_front();
                    }
                    !places.is_empty()
                })
        });
        Some(place)
    }
}

/// One file's request and, for as long as it is kept, the room its bytes take.
struct Fetch {
    size: u64,
    begun: Arc<AtomicBool>,
    /// The file, or `None` when it could not be read whole. Dropping the last
    /// of these ends the request.
    file: Shared<BoxFuture<'static, Option<Bytes>>>,
    /// The scan's count of what it holds.
    held: Arc<AtomicU64>,
    _room: OwnedSemaphorePermit,
}

impl Drop for Fetch {
    fn drop(&mut self) {
        self.held.fetch_sub(self.size, Ordering::Relaxed);
    }
}

impl fmt::Debug for Fetch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fetch").field("size", &self.size).finish()
    }
}

/// The progress is whole between any two of its steps, so a panic elsewhere
/// leaves nothing to refuse.
fn locked(progress: &Mutex<Progress>) -> MutexGuard<'_, Progress> {
    progress.lock().unwrap_or_else(PoisonError::into_inner)
}

impl ReadAhead {
    fn new(
        state: &dyn Session,
        object_store_url: &ObjectStoreUrl,
        limits: Arc<SmallFileReads>,
        files: Vec<(Path, u64)>,
    ) -> DataFusionResult<Self> {
        let runtime = state.runtime_env();
        let mut places: HashMap<Path, VecDeque<usize>> = HashMap::with_capacity(files.len());
        for (place, (path, _)) in files.iter().enumerate() {
            places.entry(path.clone()).or_default().push_back(place);
        }
        Ok(Self {
            limits,
            store: runtime.object_store(object_store_url)?,
            footers: runtime.cache_manager.get_file_metadata_cache(),
            files,
            held: Arc::default(),
            progress: Arc::new(Mutex::new(Progress {
                places,
                asked: HashMap::new(),
                open: HashMap::new(),
                reached: 0,
                ahead: FILES_AHEAD,
                one_scan: false,
                stopped: false,
                wake: Arc::default(),
            })),
        })
    }

    /// Note that a scan opens the file at `path` and ask for those after it.
    /// Returns the file's own request where one was begun.
    fn open(&self, path: &Path) -> Option<Arc<Fetch>> {
        let mut progress = locked(&self.progress);
        let reopened = progress.open.get(path).and_then(Weak::upgrade);
        // A reader that is there takes the file's place only where the scan has it
        // among the next: a change feed can name a file for each of its commits.
        let near = progress.reached + FILES_AHEAD;
        let next = progress.places.get(path).and_then(|places| places.front());
        if reopened.is_some() && next.is_none_or(|next| *next > near) {
            return reopened;
        }
        let Some(place) = progress.move_to(path) else {
            progress.asked.remove(path);
            return reopened;
        };
        // One still waiting for its turn is given up: the scan needs the file now.
        let asked = progress.asked.remove(path);
        let fetch = reopened.or(asked.filter(|fetch| fetch.begun.load(Ordering::Acquire)));
        if let Some(fetch) = &fetch {
            progress.open.insert(path.clone(), Arc::downgrade(fetch));
            // Kept for its next read, if that is near.
            let next = progress.places.get(path).and_then(|places| places.front());
            if next.is_some_and(|next| *next <= place + FILES_AHEAD) {
                progress.asked.insert(path.clone(), Arc::clone(fetch));
            }
        } else {
            progress.open.remove(path);
        }
        self.ask_after(place, &mut progress);
        fetch
    }

    /// Ask for the small files that follow `place`, as far as there is room.
    fn ask_after(&self, place: usize, progress: &mut Progress) {
        let after = self.files.iter().enumerate().skip(place + 1);
        for (next, (path, size)) in after.take(4 * FILES_AHEAD) {
            if progress.asked.len() >= progress.ahead {
                return;
            }
            let unread = progress
                .places
                .get(path)
                .is_some_and(|places| places.binary_search(&next).is_ok());
            if *size > SMALL_FILE_BYTES || !unread || progress.asked.contains_key(path) {
                continue;
            }
            let Some(fetch) = self.ask(path, *size) else {
                return;
            };
            progress.asked.insert(path.clone(), Arc::new(fetch));
        }
    }

    /// Ask for the whole of `path`, or `None` where there is no room for it.
    fn ask(&self, path: &Path, size: u64) -> Option<Fetch> {
        if self.held.load(Ordering::Relaxed) + size > BYTES_AHEAD {
            return None;
        }
        let room = Arc::clone(&self.limits.bytes)
            .try_acquire_many_owned(u32::try_from(size).ok()?)
            .ok()?;
        let begun = Arc::new(AtomicBool::new(false));
        let request = {
            let begun = Arc::clone(&begun);
            let requests = Arc::clone(&self.limits.requests);
            let store = Arc::clone(&self.store);
            let path = path.clone();
            async move {
                // The semaphore is never closed.
                let _turn = requests.acquire_owned().await.ok()?;
                begun.store(true, Ordering::Release);
                match store.get_range(&path, 0..size).await {
                    Ok(bytes) if bytes.len() as u64 == size => Some(bytes),
                    Ok(_) => None,
                    Err(error) => {
                        // The scan reads the file itself and reports what fails.
                        tracing::debug!(%error, %path, "could not read a small file ahead");
                        None
                    },
                }
            }
        };
        let task = SpawnedTask::spawn(request);
        self.held.fetch_add(size, Ordering::Relaxed);
        Some(Fetch {
            size,
            begun,
            file: async move { task.join().await.ok().flatten() }
                .boxed()
                .shared(),
            held: Arc::clone(&self.held),
            _room: room,
        })
    }

    fn small_file(&self, path: &Path) -> SmallFile {
        SmallFile {
            fetch: self.open(path),
            whole: OnceCell::new(),
            store: Arc::clone(&self.store),
            needed: AtomicBool::new(false),
            progress: Arc::clone(&self.progress),
        }
    }
}

impl ParquetFileReaderFactory for ReadAhead {
    fn create_reader(
        &self,
        partition_index: usize,
        file: PartitionedFile,
        metadata_size_hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> DataFusionResult<Box<dyn AsyncFileReader + Send>> {
        let store: Arc<dyn ObjectStore> = if file.object_meta.size > SMALL_FILE_BYTES {
            self.open(&file.object_meta.location);
            Arc::clone(&self.store)
        } else {
            Arc::new(self.small_file(&file.object_meta.location))
        };
        CachedParquetFileReaderFactory::new(store, Arc::clone(&self.footers)).create_reader(
            partition_index,
            file,
            metadata_size_hint,
            metrics,
        )
    }
}

/// The store as the reader of one small file sees it: the file's bytes once they
/// have come, where it was asked for ahead, and else the store itself. A reader
/// that finds all it needs in the footer cache asks for nothing here and so
/// waits for nothing. The bytes' room is given back with the reader, so what it
/// is handed is a copy of the ranges it asks for: a batch can keep the bytes it
/// was decoded from, and would keep the whole file.
#[derive(Debug)]
struct SmallFile {
    fetch: Option<Arc<Fetch>>,
    whole: OnceCell<Option<InMemory>>,
    store: Arc<dyn ObjectStore>,
    needed: AtomicBool,
    progress: Arc<Mutex<Progress>>,
}

impl SmallFile {
    /// The file, where it was fetched whole.
    async fn fetched(&self, path: &Path) -> object_store::Result<Option<&InMemory>> {
        self.needed.store(true, Ordering::Relaxed);
        let Some(fetch) = &self.fetch else {
            return Ok(None);
        };
        let whole = self
            .whole
            .get_or_try_init(|| async {
                // Once it has stopped, only what has come is taken: a reader that was
                // open then, or one of a file another has open, would wait as long again.
                // One that waits already is woken, as it began later than the one that
                // gave up. It hears of a stop from here on, before `stopped` is read.
                let wake = Arc::clone(&locked(&self.progress).wake);
                let woken = wake.notified();
                let stopped = locked(&self.progress).stopped;
                let bytes = tokio::select! {
                    biased;
                    bytes = fetch.file.clone() => bytes,
                    () = std::future::ready(()), if stopped => None,
                    () = woken => None,
                    () = tokio::time::sleep(WAITED) => {
                        // The next would be waited for as long, one after another.
                        locked(&self.progress).stop(None);
                        None
                    },
                };
                let Some(bytes) = bytes else {
                    return Ok::<_, object_store::Error>(None);
                };
                let whole = InMemory::new();
                whole.put(path, PutPayload::from_bytes(bytes)).await?;
                Ok(Some(whole))
            })
            .await?;
        Ok(whole.as_ref())
    }
}

impl Drop for SmallFile {
    fn drop(&mut self) {
        let needed = self.needed.load(Ordering::Relaxed);
        locked(&self.progress).finished(needed);
    }
}

impl fmt::Display for SmallFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SmallFile({})", self.store)
    }
}

#[async_trait]
impl ObjectStore for SmallFile {
    async fn get_opts(&self, path: &Path, options: GetOptions) -> object_store::Result<GetResult> {
        let Some(whole) = self.fetched(path).await? else {
            return self.store.get_opts(path, options).await;
        };
        let mut found = whole.get_opts(path, options).await?;
        if let GetResultPayload::Stream(bytes) = found.payload {
            let copied = bytes.map_ok(|bytes| Bytes::copy_from_slice(&bytes));
            found.payload = GetResultPayload::Stream(copied.boxed());
        }
        Ok(found)
    }

    async fn get_ranges(
        &self,
        path: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        let Some(whole) = self.fetched(path).await? else {
            return self.store.get_ranges(path, ranges).await;
        };
        let found = whole.get_ranges(path, ranges).await?;
        Ok(found
            .iter()
            .map(|bytes| Bytes::copy_from_slice(bytes))
            .collect())
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.store.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.store.put_multipart_opts(path, options).await
    }

    fn delete_stream(
        &self,
        paths: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.store.delete_stream(paths)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.store.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        self.store.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.store.copy_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::prelude::{SessionConfig, SessionContext};

    const SIZE: usize = 1000;

    /// A reader over files `sizes` long, all of them in a store of its own.
    async fn over(
        limits: &Arc<SmallFileReads>,
        sizes: &[usize],
    ) -> (SessionContext, Arc<ReadAhead>) {
        let config = SessionConfig::new().with_extension(Arc::clone(limits));
        let ctx = SessionContext::new_with_config(config);
        let store = Arc::new(InMemory::new());
        for (file, size) in sizes.iter().enumerate() {
            let bytes = Bytes::from(vec![file as u8; *size]);
            store.put(&path(file), bytes.into()).await.unwrap();
        }
        let url = ObjectStoreUrl::parse("test://files").unwrap();
        ctx.runtime_env().register_object_store(url.as_ref(), store);
        let files: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(file, size)| (path(file), *size as u64))
            .collect();
        let state = ctx.state();
        let ahead = ReadAhead::new(&state, &url, Arc::clone(limits), files).unwrap();
        (ctx, Arc::new(ahead))
    }

    fn path(file: usize) -> Path {
        Path::from(format!("{file}.parquet"))
    }

    fn asked(ahead: &ReadAhead) -> Vec<usize> {
        let progress = locked(&ahead.progress);
        let mut asked: Vec<usize> = (progress.asked.keys())
            .map(|path| progress.places[path][0])
            .collect();
        asked.sort_unstable();
        asked
    }

    /// Once every request made has been answered.
    async fn answered(ahead: &ReadAhead) {
        let asked: Vec<_> = {
            let progress = locked(&ahead.progress);
            progress.asked.values().map(|f| f.file.clone()).collect()
        };
        futures::future::join_all(asked).await;
    }

    #[tokio::test]
    async fn the_files_after_the_one_opened_are_fetched_whole() {
        let limits = Arc::new(SmallFileReads::new(4, 1 << 20));
        let (_ctx, ahead) = over(&limits, &[SIZE; 40]).await;
        assert!(asked(&ahead).is_empty(), "nothing before the scan starts");
        assert!(ahead.open(&path(0)).is_none());
        assert_eq!(asked(&ahead), (1..=FILES_AHEAD).collect::<Vec<_>>());
        answered(&ahead).await;
        let one = ahead.open(&path(1)).unwrap();
        assert_eq!(one.file.clone().await.unwrap(), vec![1u8; SIZE]);
        // Opened again while its first reader is there, it is the same request.
        assert!(Arc::ptr_eq(&one, &ahead.open(&path(1)).unwrap()));
        assert_eq!(asked(&ahead), (2..=FILES_AHEAD + 1).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn what_is_held_stays_within_the_bytes_and_is_given_back() {
        let limits = Arc::new(SmallFileReads::new(4, 3 * SIZE + 1));
        let (_ctx, ahead) = over(&limits, &[SIZE; 40]).await;
        let (_other_ctx, other) = over(&limits, &[SIZE; 40]).await;
        ahead.open(&path(0));
        assert_eq!(asked(&ahead), [1, 2, 3]);
        // The other scan finds no room, and reads its files itself.
        other.open(&path(0));
        assert!(asked(&other).is_empty() && other.open(&path(1)).is_none());
        answered(&ahead).await;
        let reader = ahead.open(&path(1)).unwrap();
        assert_eq!(asked(&ahead), [2, 3], "held until its reader is done");
        drop(reader);
        other.open(&path(2));
        assert_eq!(asked(&other), [3]);
        drop((ahead, other));
        assert_eq!(limits.bytes.available_permits(), 3 * SIZE + 1);
    }

    #[tokio::test]
    async fn a_scan_waits_for_no_other_scans_turn() {
        let limits = Arc::new(SmallFileReads::new(1, 1 << 20));
        let turn = limits.requests.clone().acquire_owned().await.unwrap();
        let (_ctx, ahead) = over(&limits, &[SIZE; 5]).await;
        ahead.open(&path(0));
        assert_eq!(asked(&ahead), [1, 2, 3, 4]);
        assert!(ahead.open(&path(1)).is_none(), "its request had not begun");
        drop(turn);
        answered(&ahead).await;
        assert!(ahead.open(&path(2)).is_some());
    }

    #[tokio::test]
    async fn a_scan_that_needs_no_file_soon_asks_for_none() {
        let limits = Arc::new(SmallFileReads::default());
        let (_ctx, ahead) = over(&limits, &[SIZE; 40]).await;
        for file in 0..FILES_AHEAD + 2 {
            drop(ahead.small_file(&path(file)));
            let left = (FILES_AHEAD - 1).saturating_sub(file);
            assert_eq!(asked(&ahead).len(), left, "after file {file}");
        }
        let next = FILES_AHEAD + 2;
        for (file, more) in [(next, 0), (next + 1, 8), (next + 2, 16)] {
            let one = ahead.small_file(&path(file));
            assert_eq!(asked(&ahead), (file + 1..=file + more).collect::<Vec<_>>());
            let read = one.get_range(&path(file), 0..SIZE as u64).await.unwrap();
            assert_eq!(read, vec![file as u8; SIZE]);
        }
    }

    /// Counts the requests a scan of `files`, some named more than once, makes ahead
    /// and how many of its opens find theirs, letting go of each file before the next.
    async fn scan(sizes: &[usize], files: &[usize]) -> (usize, usize) {
        let limits = Arc::new(SmallFileReads::default());
        let (ctx, _) = over(&limits, sizes).await;
        let url = ObjectStoreUrl::parse("test://files").unwrap();
        let named = files.iter().map(|file| (path(*file), sizes[*file] as u64));
        let ahead = ReadAhead::new(&ctx.state(), &url, limits, named.collect()).unwrap();
        let (mut fetches, mut found) = (HashSet::new(), 0);
        let mut kept = Vec::new();
        for file in files {
            answered(&ahead).await;
            let one = ahead.small_file(&path(*file));
            found += usize::from(one.fetch.is_some());
            let bytes = one.get_range(&path(*file), 0..1).await.unwrap();
            assert_eq!(bytes[0], *file as u8);
            drop(one);
            for fetch in locked(&ahead.progress).asked.values() {
                if fetches.insert(Arc::as_ptr(fetch)) {
                    // So that no later one takes its address.
                    kept.push(Arc::downgrade(fetch));
                }
            }
        }
        assert!(asked(&ahead).is_empty());
        assert_eq!(ahead.held.load(Ordering::Relaxed), 0);
        assert_eq!(ahead.limits.bytes.available_permits(), 64 << 20);
        (kept.len(), found)
    }

    /// A change feed names an edited data file with each delete file of it, and each
    /// delete file for its own commit and again for the next one.
    #[tokio::test]
    async fn a_file_named_many_times_is_fetched_once() {
        let commits = 100;
        let mut cumulative = Vec::new();
        let mut each_with_the_last = vec![1, 0];
        for commit in 1..=commits {
            cumulative.extend([commit, 0]);
            if commit > 1 {
                each_with_the_last.extend([commit, commit - 1, 0]);
            }
        }
        let mut sizes = vec![SIZE; commits + 1];
        sizes[0] = 200 * SIZE;
        // Every file but the first, which the scan reads itself.
        let all = cumulative.len() - 1;
        assert_eq!(scan(&sizes, &cumulative).await, (commits, all));
        let all = each_with_the_last.len() - 1;
        let (fetches, found) = scan(&sizes, &each_with_the_last).await;
        // The first is read alone and is asked for when it comes again.
        assert_eq!((fetches, found), (commits + 1, all));
    }

    #[tokio::test]
    async fn large_files_and_those_passed_by_are_not_held() {
        let limits = Arc::new(SmallFileReads::default());
        let mut sizes = vec![SIZE; 60];
        sizes[2] = SMALL_FILE_BYTES as usize + 1;
        let (_ctx, ahead) = over(&limits, &sizes).await;
        ahead.open(&path(0));
        assert!(!asked(&ahead).contains(&2) && asked(&ahead).contains(&3));
        // The scan goes on far past what it asked for first.
        ahead.open(&path(3 + 4 * FILES_AHEAD - 10));
        assert!(
            asked(&ahead)
                .iter()
                .all(|place| *place > 2 * FILES_AHEAD - 10)
        );
        ahead.open(&path(3));
        assert!(ahead.open(&path(4)).is_none(), "never asked for twice");
    }

    /// A store some of whose requests never end, counting all of them and those under
    /// way.
    #[derive(Debug)]
    struct Hangs {
        files: InMemory,
        hangs: fn(&GetOptions) -> bool,
        asked: AtomicU64,
        under_way: AtomicU64,
    }

    impl Hangs {
        fn new(hangs: fn(&GetOptions) -> bool) -> Arc<Self> {
            Arc::new(Self {
                files: InMemory::new(),
                hangs,
                asked: AtomicU64::new(0),
                under_way: AtomicU64::new(0),
            })
        }

        /// A session holding `limits`, with this store at the URL.
        fn session(
            self: &Arc<Self>,
            limits: &Arc<SmallFileReads>,
        ) -> (SessionContext, ObjectStoreUrl) {
            let config = SessionConfig::new().with_extension(Arc::clone(limits));
            let ctx = SessionContext::new_with_config(config);
            let url = ObjectStoreUrl::parse("test://hangs").unwrap();
            let store: Arc<dyn ObjectStore> = Arc::clone(self) as _;
            ctx.register_object_store(url.as_ref(), store);
            (ctx, url)
        }
    }

    impl fmt::Display for Hangs {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("Hangs")
        }
    }

    struct UnderWay<'a>(&'a AtomicU64);
    impl Drop for UnderWay<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl ObjectStore for Hangs {
        async fn get_opts(
            &self,
            path: &Path,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            self.asked.fetch_add(1, Ordering::SeqCst);
            self.under_way.fetch_add(1, Ordering::SeqCst);
            let _under_way = UnderWay(&self.under_way);
            if (self.hangs)(&options) {
                std::future::pending::<()>().await;
            }
            self.files.get_opts(path, options).await
        }

        async fn put_opts(
            &self,
            _: &Path,
            _: PutPayload,
            _: PutOptions,
        ) -> object_store::Result<PutResult> {
            std::future::pending().await
        }

        async fn put_multipart_opts(
            &self,
            _: &Path,
            _: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            std::future::pending().await
        }

        fn delete_stream(
            &self,
            paths: BoxStream<'static, object_store::Result<Path>>,
        ) -> BoxStream<'static, object_store::Result<Path>> {
            paths
        }

        fn list(&self, _: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            futures::stream::pending().boxed()
        }

        async fn list_with_delimiter(&self, _: Option<&Path>) -> object_store::Result<ListResult> {
            std::future::pending().await
        }

        async fn copy_opts(&self, _: &Path, _: &Path, _: CopyOptions) -> object_store::Result<()> {
            std::future::pending().await
        }
    }

    /// Lets every other task run until `done`, or fails.
    async fn soon(done: impl Fn() -> bool) {
        for _ in 0..1000 {
            if done() {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("not done soon");
    }

    #[tokio::test]
    async fn a_scan_dropped_during_its_requests_gives_them_back() {
        let limits = Arc::new(SmallFileReads::new(4, 1 << 20));
        let store = Hangs::new(|_| true);
        let (ctx, url) = store.session(&limits);
        let files = (0..40).map(|file| (path(file), SIZE as u64)).collect();
        let ahead = ReadAhead::new(&ctx.state(), &url, Arc::clone(&limits), files).unwrap();
        ahead.open(&path(0));
        soon(|| store.under_way.load(Ordering::SeqCst) == 4).await;
        assert_eq!(limits.requests.available_permits(), 0);
        // One of them is a reader's, dropped while it waits, as when the query ends.
        let one = ahead.small_file(&path(1));
        assert!(one.fetch.is_some());
        let file = path(1);
        let mut waiting = Box::pin(one.get_range(&file, 0..2));
        assert!(futures::poll!(&mut waiting).is_pending());
        drop(waiting);
        drop((one, ahead));
        soon(|| store.under_way.load(Ordering::SeqCst) == 0).await;
        soon(|| limits.requests.available_permits() == 4).await;
        assert_eq!(limits.bytes.available_permits(), 1 << 20);
    }

    #[tokio::test]
    async fn a_store_that_hangs_is_waited_for_once_a_scan() {
        let limits = Arc::new(SmallFileReads::default());
        // The requests ahead are the ones for a whole file.
        let store = Hangs::new(|asked| {
            asked.range == Some(object_store::GetRange::Bounded(0..SIZE as u64))
        });
        for file in 0..40 {
            let bytes = Bytes::from(vec![file as u8; SIZE]);
            store.files.put(&path(file), bytes.into()).await.unwrap();
        }
        let (ctx, url) = store.session(&limits);
        let files = (0..40).map(|file| (path(file), SIZE as u64)).collect();
        let ahead = ReadAhead::new(&ctx.state(), &url, Arc::clone(&limits), files).unwrap();
        let began = std::time::Instant::now();
        for file in 0..40 {
            let one = ahead.small_file(&path(file));
            // For the requests this one's opening asked for to begin.
            soon(|| store.under_way.load(Ordering::SeqCst) == asked(&ahead).len() as u64).await;
            let read = one.get_range(&path(file), 5..9).await.unwrap();
            assert_eq!(read, vec![file as u8; 4]);
        }
        let waited = began.elapsed();
        assert!(waited >= WAITED && waited < WAITED * 3 / 2, "{waited:?}");
        assert!(asked(&ahead).is_empty());
        soon(|| store.under_way.load(Ordering::SeqCst) == 0).await;
        assert_eq!(limits.bytes.available_permits(), 64 << 20);
    }

    /// The partitions of a change feed read one small file side by side, and others open
    /// when one of them finds the store hanging.
    #[tokio::test]
    async fn readers_side_by_side_wait_once_for_a_store_that_hangs() {
        let limits = Arc::new(SmallFileReads::default());
        // The first file named comes whole and the others do not.
        let store = Hangs::new(|asked| {
            asked.range == Some(object_store::GetRange::Bounded(0..SIZE as u64))
        });
        for file in 0..4 {
            let bytes = Bytes::from(vec![file as u8; SIZE - usize::from(file == 1)]);
            store.files.put(&path(file), bytes.into()).await.unwrap();
        }
        let (ctx, url) = store.session(&limits);
        let named = [0, 1, 2, 2, 2, 2, 3];
        let size = |file| (SIZE - usize::from(file == 1)) as u64;
        let files = named.map(|file| (path(file), size(file))).to_vec();
        let ahead = ReadAhead::new(&ctx.state(), &url, Arc::clone(&limits), files).unwrap();
        ahead.open(&path(0));
        soon(|| store.asked.load(Ordering::SeqCst) == 3).await;
        let came = ahead.small_file(&path(1));
        let before: Vec<_> = (0..2).map(|_| ahead.small_file(&path(2))).collect();
        let other = ahead.small_file(&path(3));
        let began = std::time::Instant::now();
        assert_eq!(
            before[0].get_range(&path(2), 5..9).await.unwrap(),
            vec![2u8; 4]
        );
        let waited = began.elapsed();
        assert!(waited >= WAITED, "{waited:?}");
        // One was open with it, one opens now, while it is, and one is of another file.
        let after = ahead.small_file(&path(2));
        assert!(after.fetch.is_some(), "the request another has open");
        for (one, file) in [(&before[1], 2), (&after, 2), (&other, 3)] {
            let read = one.get_range(&path(file), 5..9).await.unwrap();
            assert_eq!(read, vec![file as u8; 4]);
        }
        // What came before is still taken from what was fetched.
        assert_eq!(came.get_range(&path(1), 5..9).await.unwrap(), vec![1u8; 4]);
        assert!(came.whole.get().is_some_and(Option::is_some));
        assert!(began.elapsed() < WAITED * 3 / 2, "{:?}", began.elapsed());
    }

    /// A reader that began to wait later gives up with the first that does, not as long after.
    #[tokio::test]
    async fn readers_that_wait_already_stop_with_the_first_that_gives_up() {
        let limits = Arc::new(SmallFileReads::default());
        let store = Hangs::new(|asked| {
            asked.range == Some(object_store::GetRange::Bounded(0..SIZE as u64))
        });
        for file in 0..3 {
            let bytes = Bytes::from(vec![file as u8; SIZE]);
            store.files.put(&path(file), bytes.into()).await.unwrap();
        }
        let (ctx, url) = store.session(&limits);
        let files = (0..3).map(|file| (path(file), SIZE as u64)).collect();
        let ahead = ReadAhead::new(&ctx.state(), &url, Arc::clone(&limits), files).unwrap();
        ahead.open(&path(0));
        soon(|| store.asked.load(Ordering::SeqCst) == 2).await;
        let (first, later) = (ahead.small_file(&path(1)), ahead.small_file(&path(2)));
        let began = std::time::Instant::now();
        let (one, two) = (path(1), path(2));
        let (first, later) = futures::join!(first.get_range(&one, 5..9), async {
            tokio::time::sleep(WAITED * 3 / 4).await;
            later.get_range(&two, 5..9).await
        });
        assert_eq!(first.unwrap(), vec![1u8; 4]);
        assert_eq!(later.unwrap(), vec![2u8; 4]);
        let waited = began.elapsed();
        assert!(waited >= WAITED && waited < WAITED * 5 / 4, "{waited:?}");
    }

    #[tokio::test]
    async fn a_file_shorter_than_the_catalog_says_is_read_by_the_scan() {
        let limits = Arc::new(SmallFileReads::default());
        let (ctx, _) = over(&limits, &[SIZE; 3]).await;
        let url = ObjectStoreUrl::parse("test://files").unwrap();
        let files = (0..3).map(|file| (path(file), SIZE as u64 + 1)).collect();
        let ahead = ReadAhead::new(&ctx.state(), &url, limits, files).unwrap();
        ahead.open(&path(0));
        answered(&ahead).await;
        let one = ahead.small_file(&path(1));
        assert_eq!(one.fetch.as_ref().unwrap().file.clone().await, None);
        let read = one.get_range(&path(1), 5..9).await.unwrap();
        assert_eq!(read, vec![1u8; 4]);
    }

    #[tokio::test]
    async fn a_request_that_does_not_end_is_waited_for_only_so_long() {
        let limits = Arc::new(SmallFileReads::default());
        let (_ctx, ahead) = over(&limits, &[SIZE; 3]).await;
        let mut one = ahead.small_file(&path(0));
        one.fetch = Some(Arc::new(Fetch {
            size: 0,
            begun: Arc::default(),
            file: futures::future::pending().boxed().shared(),
            held: Arc::default(),
            _room: limits.bytes.clone().acquire_owned().await.unwrap(),
        }));
        let began = std::time::Instant::now();
        assert_eq!(one.get_range(&path(0), 0..2).await.unwrap(), vec![0u8; 2]);
        let waited = began.elapsed();
        assert!(waited >= WAITED, "{waited:?}");
        assert_eq!(one.get_range(&path(0), 0..2).await.unwrap(), vec![0u8; 2]);
        assert!(began.elapsed() < waited + WAITED / 2, "and only once");
    }

    /// A Parquet file of one row.
    fn parquet_file() -> Vec<u8> {
        use parquet::arrow::ArrowWriter;
        let ids: arrow::array::ArrayRef = Arc::new(arrow::array::Int64Array::from(vec![1]));
        let batch = arrow::record_batch::RecordBatch::try_from_iter([("id", ids)]).unwrap();
        let mut file = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut file, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        file
    }

    fn footers_cached(ctx: &SessionContext) -> usize {
        let cache = ctx.runtime_env().cache_manager.get_file_metadata_cache();
        (0..40).filter(|at| cache.contains_key(&path(*at))).count()
    }

    #[tokio::test]
    async fn footers_are_read_while_others_keep_every_request() {
        let file = parquet_file();
        for kept in [true, false] {
            let limits = Arc::new(SmallFileReads::new(3, 1 << 20));
            let store = Hangs::new(|_| false);
            let (ctx, url) = store.session(&limits);
            for at in 0..40 {
                let file = file.clone().into();
                store.files.put(&path(at), file).await.unwrap();
            }
            let turns = match kept {
                true => limits.requests.clone().acquire_many_owned(3).await.ok(),
                false => None,
            };
            let named = (0..40).map(|at| (path(at).to_string(), Some(file.len() as i64), None));
            let state = ctx.state();
            let fetched = fetch_footers(&state, &url, named);
            let within = Duration::from_secs(20);
            tokio::time::timeout(within, fetched)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(footers_cached(&ctx), 40);
            drop(turns);
            soon(|| limits.requests.available_permits() == 3).await;
        }
    }

    /// Where the cache holds fewer footers than the plan reads, as many are fetched ahead as
    /// stay in it until the plan comes to them, so none is asked for twice.
    #[tokio::test]
    async fn footers_are_fetched_no_further_than_the_cache_holds() {
        let file = parquet_file();
        let store = Hangs::new(|_| false);
        let (ctx, url) = store.session(&Arc::new(SmallFileReads::default()));
        for at in 0..40 {
            let file = file.clone().into();
            store.files.put(&path(at), file).await.unwrap();
        }
        let named = |files: usize| {
            (0..files).map(|at| (path(at).to_string(), Some(file.len() as i64), None))
        };
        let cache = ctx.runtime_env().cache_manager.get_file_metadata_cache();
        fetch_footers(&ctx.state(), &url, named(1)).await.unwrap();
        let one: usize = cache
            .list_entries()
            .values()
            .map(|entry| entry.size_bytes)
            .sum();
        let requests = store.asked.load(Ordering::SeqCst);
        cache.clear();
        cache.update_cache_limit(one * 20);

        fetch_footers(&ctx.state(), &url, named(40)).await.unwrap();
        let ahead = footers_cached(&ctx);
        let asked = store.asked.load(Ordering::SeqCst) - requests;
        assert!((8..20).contains(&ahead), "{ahead} of 40");
        // Those asked for as the last came end with it.
        let most = (ahead + FILES_AHEAD) as u64 * requests;
        assert!(asked <= most, "{asked} for {ahead}");
    }

    /// A plan that is not polled again keeps no turn from others, whether it was
    /// waiting for them or had them.
    #[tokio::test]
    async fn a_plan_nobody_polls_gives_its_turns_back() {
        let file = parquet_file();
        let limits = Arc::new(SmallFileReads::new(3, 1 << 20));
        let store = Hangs::new(|_| false);
        let (ctx, url) = store.session(&limits);
        for at in 0..40 {
            let file = file.clone().into();
            store.files.put(&path(at), file).await.unwrap();
        }
        let turns = limits.requests.clone().acquire_many_owned(3).await.unwrap();
        let named = (0..40).map(|at| (path(at).to_string(), Some(file.len() as i64), None));
        let state = ctx.state();
        let mut fetching = Box::pin(fetch_footers(&state, &url, named));
        assert!(futures::poll!(&mut fetching).is_pending());
        tokio::task::yield_now().await;
        drop(turns);
        soon(|| footers_cached(&ctx) == 40).await;
        soon(|| limits.requests.available_permits() == 3).await;
        fetching.await.unwrap();
    }

    #[tokio::test]
    async fn a_plan_dropped_during_its_footers_gives_its_turns_back() {
        let limits = Arc::new(SmallFileReads::new(3, 1 << 20));
        let store = Hangs::new(|_| true);
        let (ctx, url) = store.session(&limits);
        let named = (0..40).map(|at| (path(at).to_string(), Some(1000), None));
        let state = ctx.state();
        let mut fetching = Box::pin(fetch_footers(&state, &url, named));
        assert!(futures::poll!(&mut fetching).is_pending());
        // One without a turn, and one for each of them.
        soon(|| store.under_way.load(Ordering::SeqCst) == 4).await;
        drop(fetching);
        soon(|| store.under_way.load(Ordering::SeqCst) == 0).await;
        soon(|| limits.requests.available_permits() == 3).await;
    }

    #[tokio::test]
    async fn the_first_footer_that_fails_ends_the_others() {
        let limits = Arc::new(SmallFileReads::default());
        // A store without any of the files.
        let store = Hangs::new(|_| false);
        let (ctx, url) = store.session(&limits);
        let named = (0..1000).map(|at| (path(at).to_string(), Some(1000), None));
        fetch_footers(&ctx.state(), &url, named).await.unwrap();
        let asked = store.asked.load(Ordering::SeqCst);
        assert!(
            (1..=FILES_AHEAD as u64).contains(&asked),
            "{asked} requests"
        );
        soon(|| limits.requests.available_permits() == 64).await;
    }

    #[tokio::test]
    async fn a_scan_in_another_order_reads_none_ahead() {
        let limits = Arc::new(SmallFileReads::default());
        let furthest = 2 * FILES_AHEAD;
        for (second, asks) in [(3, true), (furthest, true), (furthest + 1, false), (150, false)] {
            let (_ctx, ahead) = over(&limits, &[SIZE; 200]).await;
            locked(&ahead.progress).one_scan = true;
            drop(ahead.small_file(&path(0)));
            for file in [second, second + 1] {
                let one = ahead.small_file(&path(file));
                assert_eq!(!asked(&ahead).is_empty(), asks, "after file {file}");
                one.get_range(&path(file), 0..1).await.unwrap();
            }
            assert_eq!(!asked(&ahead).is_empty(), asks);
        }
        assert_eq!(limits.bytes.available_permits(), 64 << 20);
    }
    /// As far back as ahead: a scan's partitions open files near each other.
    #[tokio::test]
    async fn a_scan_that_goes_far_back_reads_none_ahead() {
        let limits = Arc::new(SmallFileReads::default());
        for (back, asks) in [(2 * FILES_AHEAD, true), (2 * FILES_AHEAD + 1, false)] {
            let (_ctx, ahead) = over(&limits, &[SIZE; 200]).await;
            locked(&ahead.progress).one_scan = true;
            for file in [30, 60, 90, 90 - back] {
                ahead.open(&path(file));
            }
            assert_eq!(!asked(&ahead).is_empty(), asks, "{back} back");
        }
    }
}
