//! (`LARP_DSTORAGE_DECODE_CACHE=1`, off unless set; read once) The decoded
//! bytes of compressed requests from files, kept in memory: the same
//! request again is a copy of them, with no read, no inflate and no BCPack
//! decode. It is asked before the decoded-result store on disk ([`super::store`]),
//! and holds zlib-only requests too, which the store does not.
//!
//! An entry is found by what decides a request's bytes: the store's key
//! (the file's path hash, size and modification time, the source offset
//! and size, the size between the stages, the decoding bits, the
//! destination size) and the file's whole path, compared on every hit. A
//! request from a memory source or from a file the store cannot tell apart
//! has no key: it is never looked up and never kept. Only the bytes a
//! request that succeeded wrote are kept, taken from its destination where
//! the decode (or the store) put them.
//!
//! Bytes a zlib recovery step made (a damaged read, `LARP_ZLIB_RECOVER`) are
//! never handed here (`super::decoded`), so a later request for the block
//! reads and decodes the file again rather than repeat them.
//!
//! At most `LARP_DSTORAGE_DECODE_CACHE_MB` MiB (256; 16 to 2048, and no more
//! than an eighth of the PC's memory: 2 GiB on 16 GB) of decoded bytes, in
//! eight parts, each with a lock of its own and an eighth of the room; the
//! entry of a part used longest ago goes first. A result larger than a
//! part's room is not kept. A line every 30 s of requests while on (target
//! `acted`, kept by the minimal log): `acted: LARP_DSTORAGE_DECODE_CACHE`.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use super::Request;
use super::store::{FileId, Key};

const PARTS: usize = 8;
const DEFAULT_MB: u64 = 256;
/// The most `LARP_DSTORAGE_DECODE_CACHE_MB` takes.
const MOST_MB: u64 = 2048;
/// And no more than this share of the PC's memory (one part in eight).
const SHARE_OF_RAM: u64 = 8;
/// How often its line is written (from the requests).
const LINE_EVERY_MS: u64 = 30_000;
/// Counted with each entry's bytes: the entry itself and its places in the
/// two maps.
const ENTRY: usize = 160;

struct Entry {
    path: Box<str>,
    bytes: Arc<[u8]>,
    /// When it was last used, by the part's count.
    used: u64,
}

impl Entry {
    fn room(&self) -> usize {
        self.bytes.len() + self.path.len() + ENTRY
    }
}

#[derive(Default)]
struct Part {
    entries: HashMap<Key, Entry>,
    /// By when they were last used: the first is the next to go.
    order: BTreeMap<u64, Key>,
    room: usize,
    count: u64,
}

impl Part {
    fn remove(&mut self, key: &Key) {
        if let Some(entry) = self.entries.remove(key) {
            self.order.remove(&entry.used);
            self.room -= entry.room();
        }
    }
}

/// Hits, their bytes, misses, kept, their bytes, evicted, too large to keep.
#[derive(Default)]
struct Counts([AtomicU64; 7]);

pub(super) struct Cache {
    parts: [Mutex<Part>; PARTS],
    /// The room of one part.
    cap: usize,
    counts: Counts,
}

impl Cache {
    fn new(bytes: usize) -> Cache {
        Cache { parts: Default::default(), cap: bytes / PARTS, counts: Counts::default() }
    }

    fn part(&self, key: &Key) -> std::sync::MutexGuard<'_, Part> {
        self.parts[key.hash() as usize % PARTS].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The bytes kept for `key` of the file `path`, if they fit `most` (the
    /// destination's size: they always do, it is in the key).
    fn get(&self, key: &Key, path: &str, most: usize) -> Option<Arc<[u8]>> {
        let found = {
            let mut part = self.part(key);
            part.count += 1;
            let now = part.count;
            let part = &mut *part;
            match part.entries.get_mut(key) {
                Some(entry) if *entry.path == *path && entry.bytes.len() <= most => {
                    part.order.remove(&entry.used);
                    entry.used = now;
                    part.order.insert(now, *key);
                    Some(entry.bytes.clone())
                }
                _ => None,
            }
        };
        match &found {
            Some(bytes) => {
                self.counts.0[0].fetch_add(1, Relaxed);
                self.counts.0[1].fetch_add(bytes.len() as u64, Relaxed);
            }
            None => {
                self.counts.0[2].fetch_add(1, Relaxed);
            }
        }
        found
    }

    /// Keeps `bytes` as what `key` of the file `path` decodes to.
    fn put(&self, key: &Key, path: &str, bytes: &[u8]) {
        let entry = Entry { path: path.into(), bytes: bytes.into(), used: 0 };
        let room = entry.room();
        if room > self.cap {
            self.counts.0[6].fetch_add(1, Relaxed);
            return;
        }
        let mut evicted = 0;
        {
            let mut part = self.part(key);
            // (Two workers decoded the same request side by side, or another
            // path under the same hash: the newer one stays.)
            part.remove(key);
            while part.room + room > self.cap {
                let Some((_, oldest)) = part.order.pop_first() else { break };
                if let Some(gone) = part.entries.remove(&oldest) {
                    part.room -= gone.room();
                    evicted += 1;
                }
            }
            part.count += 1;
            let now = part.count;
            part.order.insert(now, *key);
            part.room += room;
            part.entries.insert(*key, Entry { used: now, ..entry });
        }
        self.counts.0[3].fetch_add(1, Relaxed);
        self.counts.0[4].fetch_add(bytes.len() as u64, Relaxed);
        self.counts.0[5].fetch_add(evicted, Relaxed);
    }

    /// Entries and bytes held now.
    fn held(&self) -> (usize, usize) {
        self.parts.iter().fold((0, 0), |(n, room), part| {
            let part = part.lock().unwrap_or_else(|e| e.into_inner());
            (n + part.entries.len(), room + part.room)
        })
    }
}

/// The cache, while the switch is on.
fn cache() -> Option<&'static Cache> {
    #[cfg(test)]
    if let Some(cache) = FOR_TEST.get() {
        return Some(cache);
    }
    static CACHE: OnceLock<Option<Cache>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            if !dilih_core::switch::on("LARP_DSTORAGE_DECODE_CACHE") {
                return None;
            }
            let asked = dilih_core::switch::num::<u64>("LARP_DSTORAGE_DECODE_CACHE_MB").unwrap_or(DEFAULT_MB);
            let mb = cap_mb(asked, physical_mb());
            tracing::info!(
                "dstorage: decoded requests are kept in memory, up to {mb} MiB (LARP_DSTORAGE_DECODE_CACHE; asked {asked} MiB)"
            );
            Some(Cache::new((mb as usize) << 20))
        })
        .as_ref()
}

/// The cache's room in MiB for `asked` on a PC with `physical` MiB of memory
/// (`None`: not known): 16 to [`MOST_MB`], and no more than one part in
/// [`SHARE_OF_RAM`] of the memory.
fn cap_mb(asked: u64, physical: Option<u64>) -> u64 {
    let most = physical.map_or(MOST_MB, |p| (p / SHARE_OF_RAM).clamp(16, MOST_MB));
    asked.clamp(16, most)
}

/// The PC's memory in MiB.
fn physical_mb() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: a plain struct, its length set as the call asks.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: as above.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status.ullTotalPhys >> 20)
}

#[cfg(test)]
thread_local! {
    /// A cache for this thread's requests, whatever the switch says.
    static FOR_TEST: std::cell::Cell<Option<&'static Cache>> = const { std::cell::Cell::new(None) };
}

/// Turns a cache of `bytes` on (or with `None` off again) for the requests
/// this thread runs; its hits so far are [`hits_for_test`].
#[cfg(test)]
pub(super) fn for_test(bytes: Option<usize>) {
    FOR_TEST.set(bytes.map(|b| &*Box::leak(Box::new(Cache::new(b)))));
}

#[cfg(test)]
pub(super) fn hits_for_test() -> u64 {
    FOR_TEST.get().map_or(0, |c| c.counts.0[0].load(Relaxed))
}

/// A request the cache could serve or keep.
pub(super) struct Slot<'a> {
    cache: &'a Cache,
    key: Key,
    file: &'a FileId,
}

/// The cache's interest in a compressed request: while on, one from a file
/// the store can tell apart (`file`: none for a memory source).
pub(super) fn slot<'a>(request: &Request, file: Option<&'a FileId>) -> Option<Slot<'a>> {
    let cache = cache()?;
    let file = file?;
    Some(Slot { cache, key: Key::of(file, request), file })
}

impl Slot<'_> {
    /// The request's decoded bytes, if kept (no more than `most`).
    pub(super) fn get(&self, most: usize) -> Option<Arc<[u8]>> {
        line(self.cache);
        self.cache.get(&self.key, self.file.path(), most)
    }

    /// Keeps what the request wrote.
    pub(super) fn put(&self, bytes: &[u8]) {
        self.cache.put(&self.key, self.file.path(), bytes);
    }
}

/// A line every [`LINE_EVERY_MS`], from the requests (target `acted`: the
/// minimal log keeps it): the counts since the last line, then what is held.
fn line(cache: &Cache) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    /// The counts at the last line.
    static BEFORE: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1;
    let said = SAID.load(Relaxed);
    if now < said + LINE_EVERY_MS || SAID.compare_exchange(said, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let c: [u64; 7] = std::array::from_fn(|i| {
        let n = cache.counts.0[i].load(Relaxed);
        n.saturating_sub(BEFORE[i].swap(n, Relaxed))
    });
    let (entries, room) = cache.held();
    tracing::info!(
        target: "acted",
        "acted: LARP_DSTORAGE_DECODE_CACHE last {} s: hits {} ({} MB copied, not read nor decoded), misses {}, kept {} \
         ({} MB), evicted {}, too large to keep {}; held {} entries, {} of {} MB",
        (now - said) / 1000,
        c[0],
        c[1] >> 20,
        c[2],
        c[3],
        c[4] >> 20,
        c[5],
        c[6],
        entries,
        room >> 20,
        (cache.cap * PARTS) >> 20
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u8) -> Key {
        let mut bytes = [0u8; 48];
        bytes[0] = n;
        Key::for_test(bytes)
    }

    /// Keys that all fall in one part, so the order of eviction is one part's.
    fn keys_of_one_part(n: usize) -> Vec<Key> {
        let part = key(0).hash() as usize % PARTS;
        (0..=255).map(key).filter(|k| k.hash() as usize % PARTS == part).take(n).collect()
    }

    fn count(cache: &Cache, i: usize) -> u64 {
        cache.counts.0[i].load(Relaxed)
    }

    #[test]
    fn a_hit_is_the_bytes_kept_for_that_key_and_path() {
        let cache = Cache::new(8 << 20);
        let bytes: Vec<u8> = (0..5000u32).map(|i| (i * 7) as u8).collect();
        assert!(cache.get(&key(1), "a.rpf", 5000).is_none(), "nothing kept yet");
        cache.put(&key(1), "a.rpf", &bytes);
        assert_eq!(&*cache.get(&key(1), "a.rpf", 5000).unwrap(), &bytes[..]);
        assert!(cache.get(&key(2), "a.rpf", 5000).is_none(), "another key");
        assert!(cache.get(&key(1), "b.rpf", 5000).is_none(), "another file under the same key");
        assert!(cache.get(&key(1), "a.rpf", 4999).is_none(), "longer than the destination");
        assert_eq!((count(&cache, 0), count(&cache, 1), count(&cache, 2)), (1, 5000, 4));
        // A short result (a zlib stream that ends early) comes back as short.
        cache.put(&key(3), "a.rpf", &bytes[..10]);
        assert_eq!(cache.get(&key(3), "a.rpf", 5000).unwrap().len(), 10);
        // Kept again (another path under the key): the newer one is served.
        cache.put(&key(1), "b.rpf", b"new");
        assert_eq!(&*cache.get(&key(1), "b.rpf", 5000).unwrap(), b"new");
        assert!(cache.get(&key(1), "a.rpf", 5000).is_none());
        assert_eq!(cache.held().0, 2);
    }

    #[test]
    fn the_entry_used_longest_ago_goes_first_and_the_room_holds() {
        // Room for three 1000-byte entries in a part.
        let room = 1000 + 1 + ENTRY;
        let cache = Cache::new(PARTS * (3 * room + 10));
        let keys = keys_of_one_part(5);
        for k in &keys[..3] {
            cache.put(k, "f", &[1; 1000]);
        }
        // The first is used: the second is now the oldest.
        assert!(cache.get(&keys[0], "f", 1000).is_some());
        cache.put(&keys[3], "f", &[2; 1000]);
        assert!(cache.get(&keys[1], "f", 1000).is_none(), "the oldest went");
        assert!(cache.get(&keys[0], "f", 1000).is_some());
        assert!(cache.get(&keys[2], "f", 1000).is_some());
        assert!(cache.get(&keys[3], "f", 1000).is_some());
        assert_eq!(count(&cache, 5), 1);
        // One too large for a part is not kept and evicts nothing.
        cache.put(&keys[4], "f", &vec![3; 4 * room]);
        assert!(cache.get(&keys[4], "f", usize::MAX).is_none());
        assert_eq!((count(&cache, 5), count(&cache, 6)), (1, 1));
        let (entries, held) = cache.held();
        assert_eq!((entries, held), (3, 3 * room));
        assert!(held <= cache.cap);
    }

    /// 256 MiB by default; never past 2 GiB, nor an eighth of the memory.
    #[test]
    fn the_room_is_bounded_by_the_pc_memory() {
        assert_eq!(cap_mb(DEFAULT_MB, Some(16 * 1024)), 256);
        assert_eq!(cap_mb(8192, Some(16 * 1024)), 2048, "16 GB: an eighth");
        assert_eq!(cap_mb(8192, Some(8 * 1024)), 1024, "8 GB: an eighth");
        assert_eq!(cap_mb(8192, Some(64 * 1024)), MOST_MB);
        assert_eq!(cap_mb(8192, None), MOST_MB);
        assert_eq!(cap_mb(1, Some(16 * 1024)), 16);
        assert_eq!(cap_mb(256, Some(64)), 16, "a tiny PC still gets the least");
        assert!(physical_mb().is_some_and(|mb| mb > 0));
    }

    #[test]
    fn many_threads_get_what_they_put() {
        let cache = Cache::new(1 << 20);
        std::thread::scope(|s| {
            for t in 0..8u8 {
                let cache = &cache;
                s.spawn(move || {
                    for i in 0..2000u32 {
                        let n = (i % 64) as u8;
                        let want = vec![n; 512 + usize::from(n)];
                        match cache.get(&key(n), "f", 4096) {
                            Some(bytes) => assert_eq!(&*bytes, &want[..], "thread {t}"),
                            None => cache.put(&key(n), "f", &want),
                        }
                    }
                });
            }
        });
        let (_, held) = cache.held();
        assert!(held <= cache.cap * PARTS);
    }
}
