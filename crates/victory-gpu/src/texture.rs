//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    buffer: ID3D12Resource,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: victory_formats::texture::Layout,
    /// Mips per array slice.
    mips: u32,
    /// The first of them that is uploaded, and the bytes of title memory
    /// read for it and the smaller ones.
    first: u32,
    size: usize,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list's
    /// prelude last uploaded it, and whether one has uploaded it at all:
    /// `HostList::prelude` records the GPU copy only when either holds,
    /// after `refresh` has already checked title memory for this submission.
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// Whether a prelude recorded a copy out of the staging buffer that has
    /// not been sent yet, and the fence of the last submission sent ahead
    /// (not waited for) whose prelude copies out of it: a detile waits for
    /// that one first ([`Staging::upload_sent`]).
    upload_queued: std::sync::atomic::AtomicBool,
    last_upload: std::sync::atomic::AtomicU64,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// Highest late-submission number (`crate::host::STARTED`) that may
    /// still be reading this staging buffer on the GPU (`0` if none).
    in_flight: std::sync::atomic::AtomicU64,
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<blake3::Hash>,
    asked: u64,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// The frame a hash last found the texture's memory changed in (see
    /// [`guard_skips`]).
    changed: Option<u64>,
}

impl Last {
    /// Takes `hash` as the hash of the texture's memory; true when it
    /// differs from the last one. The frame is noted only when there was a
    /// last one: a texture's first hash is not a change, so a texture just
    /// read takes turns as before until a hash finds it changed (a static
    /// one is not hashed at every check for its first frames).
    fn rehash(&mut self, hash: blake3::Hash) -> bool {
        if self.hash == Some(hash) {
            return false;
        }
        if self.hash.is_some() {
            self.changed = Some(crate::frame::current());
        }
        self.hash = Some(hash);
        true
    }

    /// Whether a partly mapped texture is due a read: at most every 30
    /// frames (reading around unmapped pages is slow, and the guard reports
    /// sparse blocks it cannot protect as written even when unchanged).
    fn partial_due(&self, frame: u64) -> bool {
        self.partial.is_none_or(|at| frame.saturating_sub(at) >= 30)
    }

    /// Takes a read of a partly mapped texture: true when it is to be
    /// detiled. An all-zero read (nothing mapped yet) is not uploaded, and
    /// its hash is not kept either: kept, a later fully mapped texture of
    /// zeros would compare equal to bytes the staging buffer never held.
    fn accept_partial(&mut self, bytes: &[u8]) -> bool {
        if bytes.iter().all(|&b| b == 0) {
            return false;
        }
        self.rehash(blake3::hash(bytes))
    }
}

/// A guarded texture in view memory is hashed every eighth frame only, by
/// its address so that textures take turns.
const HASH_EVERY: u64 = 8;
/// For this many frames after a hash found a guarded texture changed, it is
/// hashed at every check. A texture the title rewrites through another
/// view (startup screens, video frames) changes where the guard cannot see
/// it; hashed every eighth frame only, it showed repeated and stale frames
/// and flickered (#269). Two turns, so a texture that keeps changing never
/// leaves this state while one that stops goes back to taking turns.
const RECENTLY_CHANGED: u64 = 2 * HASH_EVERY;

/// Whether a guarded texture in view memory is passed over at a check in
/// `frame`: the guard saw no write to it (`unwritten`), it is not its turn
/// to be hashed, and no hash found it changed lately.
fn guard_skips(unwritten: bool, frame: u64, start: usize, changed: Option<u64>) -> bool {
    let turn = frame
        .wrapping_add((start >> 16) as u64)
        .is_multiple_of(HASH_EVERY);
    let recent = changed.is_some_and(|at| frame.wrapping_sub(at) < RECENTLY_CHANGED);
    unwritten && !turn && !recent
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

/// The footprints a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format ([`alias`]):
/// every level of every layer as each of the two formats lays it out for a
/// copy (the same bytes: the texels are as wide), the written texture's
/// layout first. All alias copies share one lazily grown device-local buffer
/// ([`ALIAS_BUFFER`]) since every `HostList` runs serially on `Host::queue`.
struct Through {
    bytes: u64,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: plain footprint metadata with no thread-affine handles.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy footprints of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);

/// Shared device-local scratch buffer used by [`alias`] copies, grown lazily
/// to the largest single alias copy footprint seen so far.
struct SharedAlias {
    buffer: ID3D12Resource,
    bytes: u64,
}

// SAFETY: a device-local buffer only lists on the single direct queue copy through.
unsafe impl Send for SharedAlias {}

static ALIAS_BUFFER: Mutex<Option<SharedAlias>> = Mutex::new(None);

/// Returns a shared device-local buffer of at least `bytes` for [`alias`].
fn alias_buffer(host: &crate::host::Host, bytes: u64) -> Option<ID3D12Resource> {
    let mut guard = ALIAS_BUFFER.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(shared) = guard.as_ref()
        && shared.bytes >= bytes
    {
        return Some(shared.buffer.clone());
    }
    let buffer = host.uav_buffer(bytes)?;
    crate::host::name(&buffer, || format!("alias copy shared scratch ({bytes} B)"));
    let old = guard.replace(SharedAlias {
        buffer: buffer.clone(),
        bytes,
    });
    drop(guard);
    if let Some(old) = old {
        crate::host::retire(old.buffer);
    }
    Some(buffer)
}

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Recorded the first time
/// the list reads the view
/// and again whenever the list used `source` in another way since (wrote
/// it, or read it itself). Leaves `placed` in the copy destination state,
/// as [`upload`] does. False if the copy cannot be made: the caller fills
/// the texture from title memory, as before.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const TARGET_OR_UNORDERED: u32 = 0x4 | 0x8;
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(to), Some(from)) = (
        crate::resource::host_resource(placed),
        crate::resource::host_resource(source),
    ) else {
        return false;
    };
    let Some(host) = host() else { return false };
    let through = {
        let mut map = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
        let map = map.get_or_insert_with(HashMap::new);
        match map.get(&(placed as usize)) {
            Some(through) => through.clone(),
            None => {
                // SAFETY: live textures.
                let (of_from, of_to) = unsafe { (from.GetDesc(), to.GetDesc()) };
                // Levels times layers (a volume's slices are one part).
                let count = |d: &D3D12_RESOURCE_DESC| {
                    let layers = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                        1
                    } else {
                        u32::from(d.DepthOrArraySize)
                    };
                    u32::from(d.MipLevels) * layers
                };
                let parts = count(&of_from);
                if parts == 0 || parts > ALIAS_PARTS || parts != count(&of_to) {
                    return false;
                }
                let mut rows = [(); 2]
                    .map(|()| vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); parts as usize]);
                let mut bytes = [0u64; 2];
                // SAFETY: plain queries; the out pointers are ours and
                // hold `parts` layouts each.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &of_from,
                        0,
                        parts,
                        0,
                        Some(rows[0].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[0]),
                    );
                    host.device.GetCopyableFootprints(
                        &of_to,
                        0,
                        parts,
                        0,
                        Some(rows[1].as_mut_ptr()),
                        None,
                        None,
                        Some(&mut bytes[1]),
                    );
                }
                let alike = rows[0].iter().zip(&rows[1]).all(|(a, b)| {
                    let (fa, fb) = (a.Footprint, b.Footprint);
                    a.Offset == b.Offset
                        && (fa.Width, fa.Height, fa.Depth, fa.RowPitch)
                            == (fb.Width, fb.Height, fb.Depth, fb.RowPitch)
                });
                if bytes[0] == 0 || bytes[0] != bytes[1] || !alike {
                    return false;
                }
                tracing::info!(
                    view = ?placed,
                    texture = ?source,
                    width = of_from.Width,
                    height = of_from.Height,
                    parts,
                    written_as = of_from.Format.0,
                    read_as = of_to.Format.0,
                    "a view placed in the memory of a texture the host writes, in another format: read from that texture by a copy on the host"
                );
                let [of_written, of_read] = rows;
                let through = Arc::new(Through {
                    bytes: bytes[0],
                    parts: of_written.into_iter().zip(of_read).collect(),
                });
                map.insert(placed as usize, through.clone());
                through
            }
        }
    };
    let Some(buffer) = alias_buffer(host, through.bytes) else {
        return false;
    };
    let first = list.first_use(placed as usize);
    // The source's first use in the list records nothing (its prelude
    // brings it to the state); a use in another way since the last copy
    // shows as a change of state.
    let before = list.transition(source, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(texture, COPY_SOURCE);
        let barrier = crate::host::transition(
            texture,
            D3D12_RESOURCE_STATES(before as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[barrier]) };
        before
    });
    if !first && before.is_none() {
        return true;
    }
    crate::list::ensure_state(list, placed, COPY_DEST);
    let part = |texture: &ID3D12Resource, index: usize| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index as u32,
        },
    };
    let rows = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(&buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, read, written) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("alias copy of {source:?} into {placed:?}"));
    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        list.list
            .ResourceBarrier(&[crate::host::transition(&buffer, common, written)]);
        for (index, (of_written, _)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&rows(of_written), 0, 0, 0, &part(from, index), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&buffer, written, read)]);
        for (index, (_, of_read)) in through.parts.iter().enumerate() {
            list.list
                .CopyTextureRegion(&part(to, index), 0, 0, 0, &rows(of_read), None);
        }
        list.list
            .ResourceBarrier(&[crate::host::transition(&buffer, read, common)]);
    }
    list.keep(&buffer);
    // A draw that also writes the source (a view of it handled before
    // this one) needs it in that state again; the next read of the alias
    // then copies once more, as it must after a write.
    if let Some(before) = before
        && before & TARGET_OR_UNORDERED != 0
    {
        crate::list::ensure_state(list, source, before);
    }
    true
}

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`VICTORY_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. It never shows partly read.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there.
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(started.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        f(&mut read[..size])
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`VICTORY_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        crate::host::copy_mapped(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}

/// Staging buffers alive (also those only a list still holds) and their
/// bytes.
static STAGED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Staging {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        STAGED[0].fetch_sub(1, Relaxed);
        STAGED[1].fetch_sub(self.bytes, Relaxed);
    }
}

/// For the memory line: staging buffers alive, their bytes, and how many
/// of them their texture still has (the others wait for a list's reset).
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 3] {
    use std::sync::atomic::Ordering::Relaxed;
    let kept = STAGING
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |map| map.len() as u64);
    [STAGED[0].load(Relaxed), STAGED[1].load(Relaxed), kept]
}

/// Staging buffers let go as idle since the start, and their bytes.
static LET_GO: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line: staging buffers let go as idle, and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [LET_GO[0].load(Relaxed), LET_GO[1].load(Relaxed)]
}

/// Lets go of the staging buffers no list recorded a use of for `IDLE_MS`
/// and `IDLE_FRAMES` frames and no list holds: a staging buffer is system memory the size of its
/// texture, kept so that an unchanged texture is not uploaded again, and
/// those of textures no longer sampled were kept for the run (2,246 of
/// them, 2.1 GB, at the end of run 24). The next list that samples such a
/// texture makes a staging buffer anew, detiles and uploads once more.
/// Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = map.as_mut() else {
        return;
    };
    if map.is_empty() {
        return;
    }
    let idle_ms = crate::host::ram_idle_ms(crate::host::available_memory_headroom());
    // A list that recorded an upload or a check holds the staging until it
    // is reset: one only the table holds is named by no list, recorded or
    // running.
    let (mut went, mut bytes) = (0u64, 0u64);
    map.retain(|_, s| {
        let keep = Arc::strong_count(s) > 1
            || !crate::host::long_ago(s.used.load(Relaxed), idle_ms, IDLE_FRAMES);
        if !keep {
            LET_GO[0].fetch_add(1, Relaxed);
            LET_GO[1].fetch_add(s.bytes, Relaxed);
            went += 1;
            bytes += s.bytes;
        }
        keep
    });
    if went > 0 {
        crate::host::trail(|| format!("sweep: {went} staging buffers of textures let go ({} KiB), held by no list", bytes >> 10));
    }
}

/// Textures the host GPU wrote by a copy or resolve: their contents are on
/// the host, not in title memory, which stays as it was.
static HOST_WRITTEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// A host copy or resolve writes `resource`.
pub(crate) fn host_written(resource: This) {
    let new = {
        let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
        set.get_or_insert_with(Default::default).insert(resource as usize)
    };
    // Diagnostics (run 177): where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    #[cfg(not(feature = "diagnostics"))]
    let _ = new;
    #[cfg(feature = "diagnostics")]
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
#[cfg(feature = "diagnostics")]
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so once if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is filled from title
/// memory, which the copy never reached: the copied texels are on the
/// card in the other texture, where no shader that reads this view finds
/// them. Diagnostics builds only.
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::warn!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "HERO LEAD: a placed texture view lies in the memory of a texture the host copied into: it is filled from title memory, which the copy never reached"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory.
pub(crate) fn host_wrote(resource: usize) -> bool {
    HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&resource))
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&resource);
    }
    let mut set = HOST_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(set) = set.as_mut() {
        set.remove(&resource);
    }
    // Its memory may be given to other textures now (run 177: most of the
    // "HERO LEAD" lines were views in memory a released texture had held).
    #[cfg(feature = "diagnostics")]
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
    let mut through = THROUGH.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(through) = through.as_mut() {
        through.remove(&resource);
    }
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Schedules, once per list, the submission-time refresh of `resource`'s
/// staging buffer and (in the list's prelude) its copy into the host
/// texture whenever this is the first upload or `refresh` detiled new
/// contents.
pub(crate) fn upload(list: &HostList, resource: This, texture: &ID3D12Resource) {
    upload_from(list, resource, texture, 0);
}

/// [`upload`] of the mips from `first` on, the ones a view shows: of a
/// placed texture the title may have no memory for the larger ones, and
/// what lies there is another texture's.
pub(crate) fn upload_from(list: &HostList, resource: This, texture: &ID3D12Resource, first: u32) {
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written || !list.first_use(resource as usize) && staged_from(resource) <= first {
        return;
    }
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    let Some(staging) = staging(resource, texture, first) else {
        return;
    };
    staging
        .used
        .store(crate::host::moment(), std::sync::atomic::Ordering::Relaxed);
    // Once per submission however many of its lists sample the texture;
    // the list's prelude then records the GPU copy only if `refresh`
    // detiled new contents (or this is the first upload), so unchanged
    // textures skip the copy and changed ones upload on the same submission.
    list.defer_texture(staging.clone());
    list.defer_texture_upload(copy, staging);
}

impl Staging {
    /// The title memory the texture is read from: address and bytes.
    pub(crate) fn memory(&self) -> (usize, usize) {
        (self.memory as usize, self.size)
    }

    /// The mip and the array slice of the `i`th part of the staging buffer.
    fn part(&self, i: usize) -> (u32, u32) {
        let mips = self.mips - self.first;
        (self.first + i as u32 % mips, i as u32 / mips)
    }

    /// The texture's subresource the `i`th part of the staging buffer is.
    fn subresource(&self, i: usize) -> u32 {
        let (mip, slice) = self.part(i);
        slice * self.mips + mip
    }

    /// Whether this staging buffer needs to be copied into its host texture
    /// now (first upload or detiled since the last upload), marking it
    /// uploaded. Called from `HostList::prelude` after `refresh` has run.
    pub(crate) fn take_upload(&self) -> bool {
        use std::sync::atomic::Ordering::AcqRel;
        let first = !self.uploaded.swap(true, AcqRel);
        let dirty = self.dirty.swap(false, AcqRel);
        first || dirty
    }

    /// A prelude recorded a copy out of the staging buffer ([`Staging::take_upload`]).
    pub(crate) fn upload_queued(&self) {
        self.upload_queued.store(true, std::sync::atomic::Ordering::Release);
    }

    /// The submission whose prelude copies out of the staging buffer is
    /// sent: with `fence` (sent ahead, not waited for) a later detile waits
    /// for it; without (waited for) nothing is left to wait for.
    pub(crate) fn upload_sent(&self, fence: Option<u64>) {
        use std::sync::atomic::Ordering::AcqRel;
        if self.upload_queued.swap(false, AcqRel) {
            self.last_upload.store(fence.unwrap_or(0), std::sync::atomic::Ordering::Release);
        }
    }
    /// Records the copy of every subresource from the staging buffer into
    /// `texture` (which must be in `D3D12_RESOURCE_STATE_COPY_DEST`).
    pub(crate) fn record_copy(
        &self,
        list: &ID3D12GraphicsCommandList,
        texture: &ID3D12Resource,
    ) {
        for (i, footprint) in self.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: self.subresource(i),
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&self.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: *footprint,
                },
            };
            // SAFETY: an open list; both locations name live resources.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }

    /// Detiles the texture memory into the staging buffer if it changed
    /// since the last time (and is mapped at all).
    pub(crate) fn refresh(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let read = self.refresh_now();
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
    }

    /// Returns the bytes of title memory read.
    fn refresh_now(&self) -> usize {
        let whole = std::time::Instant::now();
        let read = self.refresh_timed();
        REFRESH_WAITS[3].fetch_add(whole.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        read
    }

    fn refresh_timed(&self) -> usize {
        let size = self.size;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        if let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, false)) {
            if last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked) {
                return 0;
            }
            last.asked = now;
            // Read through the copy, which stands unmapped pages: memory of
            // big pools is too slow to ask page by page.
            with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                self.detile(read);
            });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, size as u64);
            return size;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns; and at every
        // check for a while once it found the texture changed
        // ([`guard_skips`]).
        // `VICTORY_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *GUARD.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, written)) = waited(1, || crate::watch::writes(start, start + size, true))
        {
            let unwritten = last.asked != 0 && written.iter().all(|&(_, w)| w <= last.asked);
            last.asked = now;
            if guard_skips(unwritten, crate::frame::current(), start, last.changed) {
                return 0;
            }
        }
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now(start, size) else {
                return self.refresh_unlocked(last, size);
            };
            mapped
        } else {
            waited(2, || crate::watch::title_memory_reading(start, size))
        };
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if !last.partial_due(frame) {
                return 0;
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                crate::host::copy_mapped(read.as_mut_ptr(), self.memory, size, false);
                if !last.accept_partial(read) {
                    return false;
                }
                self.detile(read);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            let _ = changed;
            return size;
        }
        // Fully mapped again: a later partial mapping starts a new poll.
        last.partial = None;
        if through_copy() {
            return with_title(self.memory, size, |tiled| {
                let hash = blake3::hash(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if !last.rehash(hash) {
                    return size;
                }
                self.detile(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = blake3::hash(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if !last.rehash(hash) {
            return size;
        }
        self.detile(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        size
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then nothing is taken and the texture
    /// is looked at again at its next refresh (what was learnt about writes
    /// to it is forgotten, so that it is not passed over as unwritten).
    /// Returns the bytes read.
    fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = with_read(size, |read| {
            if !crate::host::read_into(self.memory, read) {
                return false;
            }
            if last.rehash(blake3::hash(read)) {
                self.detile(read);
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            0
        }
    }

    /// Notes that late submission `submission` may still be reading this
    /// staging buffer on the GPU.
    pub(crate) fn mark_in_flight(&self, submission: u64) {
        self.in_flight
            .fetch_max(submission, std::sync::atomic::Ordering::Release);
    }

    /// The highest late submission number that may still be reading this
    /// staging buffer on the GPU (`0` if none).
    pub(crate) fn in_flight(&self) -> u64 {
        self.in_flight.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Detiles `tiled` (the texture's memory) into the staging buffer.
    fn detile(&self, tiled: &[u8]) {
        // A submission sent ahead may still be copying out of the staging
        // buffer: detiled over now, the texture would take part of the
        // newer contents (PalmVIDev fc836695).
        let fence = self.last_upload.swap(0, std::sync::atomic::Ordering::AcqRel);
        if fence != 0
            && let Some(host) = crate::host::host()
        {
            host.wait_for_staging(fence);
        }
        self.dirty.store(true, std::sync::atomic::Ordering::Release);
        #[cfg(feature = "diagnostics")]
        if tiled.iter().all(|&b| b == 0) {
            tracing::debug!(
                memory = ?self.memory,
                desc = ?self.layout.desc,
                "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
            );
        }
        for (i, (footprint, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
            let (mip, slice) = self.part(i);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = subresource_len(footprint.Offset, pitch, rows, f.Depth, self.bytes);
            // SAFETY: `subresource_len` clamps `len` to `self.bytes - footprint.Offset`,
            // keeping the slice strictly inside the mapped staging buffer even when
            // `GetCopyableFootprints` omits trailing row-pitch padding on the final row.
            let linear = unsafe {
                std::slice::from_raw_parts_mut(self.data.add(footprint.Offset as usize), len)
            };
            if let Err(e) = detile_wide(&self.layout, tiled, mip, slice, linear, pitch, rows) {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return;
            }
        }
    }
}

/// A subresource of at least this many bytes is detiled in bands on the
/// kept threads ([`crate::shadow::wide_run`]): one thread detiles some
/// 4.5 GB/s, and a 33-67 MB texture went 1.7-2 times as fast on four
/// (`victory-formats`' `detile_threads` benchmark).
const BAND_BYTES: usize = 4 << 20;

/// [`Layout::detile`](victory_formats::texture::Layout::detile) of one
/// subresource into `linear` (`rows` rows `pitch` bytes apart, depth slices
/// `pitch * rows` apart); a big one of one slice deep is cut into bands of
/// rows detiled on several threads.
fn detile_wide(
    layout: &victory_formats::texture::Layout,
    tiled: &[u8],
    mip: u32,
    slice: u32,
    linear: &mut [u8],
    pitch: usize,
    rows: u32,
) -> Result<(), victory_formats::texture::Error> {
    let height = layout.mips.get(mip as usize).map_or(0, |m| m.height);
    let deep = layout.subresource_depth(mip) != 1;
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::C::TexDetiled, 1);
        crate::copystat::add(crate::copystat::C::TexDetiledBytes, linear.len() as u64);
    }
    if deep
        || linear.len() < 2 * BAND_BYTES
        || pitch == 0
        || height < 2
        || height > rows
        || linear.len() < height as usize * pitch
    {
        return layout.detile(tiled, mip, slice, linear, pitch, pitch * rows as usize);
    }
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::add(crate::copystat::C::TexBanded, 1);
        crate::copystat::add(crate::copystat::C::TexBandedBytes, linear.len() as u64);
    }
    let band = (BAND_BYTES / pitch).clamp(1, height as usize) as u32;
    let failed = std::sync::Arc::new(Mutex::new(None));
    let (tiled_at, tiled_len) = (tiled.as_ptr() as usize, tiled.len());
    let layout_at = std::ptr::from_ref(layout) as usize;
    let jobs: Vec<Box<dyn FnOnce() + Send>> = linear[..height as usize * pitch]
        .chunks_mut(band as usize * pitch)
        .enumerate()
        .map(|(k, part)| {
            let y = k as u32 * band;
            let rows = y..(y + band).min(height);
            let (part_at, part_len) = (part.as_mut_ptr() as usize, part.len());
            let failed = failed.clone();
            Box::new(move || {
                // SAFETY: `wide_run` returns only when every job has run,
                // while the caller's borrows of the layout and both buffers
                // last; the bands are disjoint parts of `linear`.
                let (layout, tiled, part) = unsafe {
                    (
                        &*(layout_at as *const victory_formats::texture::Layout),
                        std::slice::from_raw_parts(tiled_at as *const u8, tiled_len),
                        std::slice::from_raw_parts_mut(part_at as *mut u8, part_len),
                    )
                };
                if let Err(e) = layout.detile_rows(tiled, mip, slice, part, pitch, rows) {
                    *failed.lock().unwrap_or_else(|e| e.into_inner()) = Some(e);
                }
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    crate::shadow::wide_run(jobs);
    match failed.lock().unwrap_or_else(|e| e.into_inner()).take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Bytes available in the staging buffer for a subresource at `offset`.
/// D3D12's `GetCopyableFootprints` omits trailing row-pitch padding on the
/// final row of the final subresource, so `pitch * rows * depth` can exceed
/// `total - offset`.
fn subresource_len(offset: u64, pitch: usize, rows: u32, depth: u32, total: u64) -> usize {
    let padded = pitch
        .saturating_mul(rows as usize)
        .saturating_mul(depth as usize);
    let remaining = usize::try_from(total.saturating_sub(offset)).unwrap_or(usize::MAX);
    padded.min(remaining)
}

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Has the next list that uploads a title texture with a staging buffer
/// copy it whole, changed or not since: what the check at a submission
/// finds changed is copied by the next list that samples the texture
/// through a table, and there may be none for one that shaders now pick by
/// index alone.
pub(crate) fn upload_again(resource: This) {
    let staging = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref().and_then(|map| map.get(&(resource as usize)).cloned())
    };
    if let Some(staging) = staging {
        staging.uploaded.store(false, std::sync::atomic::Ordering::Relaxed);
        staging.last.lock().unwrap_or_else(|e| e.into_inner()).partial = None;
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// A fingerprint of the title memory `[at, at + len)`: of all of it up to
/// 48 KiB, else of twelve pieces of 4 KiB spread evenly over it, the first
/// and the last included. Read through the kernel, so pages not there count
/// as zeros. (A texture whose change falls between the pieces is missed.)
pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    const PIECE: usize = 4 << 10;
    const PIECES: usize = 12;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(PIECES * PIECE, 0);
        let mut hasher = blake3::Hasher::new();
        let mut take = |from: usize, bytes: usize| {
            read[..bytes].fill(0);
            crate::host::copy_mapped(read.as_mut_ptr(), (at as usize + from) as *const u8, bytes, false);
            hasher.update(&read[..bytes]);
        };
        if len <= PIECES * PIECE {
            take(0, len);
        } else {
            for n in 0..PIECES - 1 {
                take(((len - PIECE) / (PIECES - 1) * n) & !0xfff, PIECE);
            }
            take(len - PIECE, PIECE);
        }
        let hash = hasher.finalize();
        let mut first = [0u8; 8];
        first.copy_from_slice(&hash.as_bytes()[..8]);
        u64::from_le_bytes(first)
    })
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref().is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, if the texture has been staged for
/// upload (without walking its pages).
pub(crate) fn staged_bytes(resource: This) -> Option<u64> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()?.get(&(resource as usize)).map(|s| s.layout.size)
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
pub(crate) fn staged(resource: This) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    Some((s.size as u64, committed(s.memory, s.size)))
}

/// The first mip a title texture's staging buffer holds; `u32::MAX` without
/// one.
fn staged_from(resource: This) -> u32 {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|map| map.get(&(resource as usize)))
        .map_or(u32::MAX, |s| s.first)
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if by_query() {
        return committed_by_query(at, len);
    }
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

/// Whether the two questions above and below are put to `VirtualQuery`, as
/// they were (`VICTORY_COMMITTED_QUERY=1`). `VirtualQuery` answers with the
/// length of the run of pages in the same state, which it finds by walking
/// the page tables to the run's end: 8.8 ms for one question in the title's
/// 1.1 GB block (round 6). The pass over the heap's views asks three or
/// more of them for every texture slot that is due, 3,000 slots a frame
/// when the card has no room (run 75): that pass then ran 208-264 ms, and
/// while it ran the submitting thread's write-watch askings waited behind
/// the walks (run 76: 8-22 askings a frame of 6-21 ms each, 46-172 ms).
fn by_query() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMMITTED_QUERY").is_some_and(|v| v == "1"))
}

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let Some(end_incl) = at.checked_add(len - 1) else {
        return (0, 1);
    };
    let (first, last) = (at / KERNEL_PAGE, end_incl / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

fn is_readable_commit(
    info: &windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION,
) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS};
    info.State == MEM_COMMIT
        && info.Protect != 0
        && (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0
}

fn committed_by_query(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut p = at as usize;
    let Some(end) = p.checked_add(len) else {
        return false;
    };
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || !is_readable_commit(&info) {
            return false;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= p {
            return false;
        }
        p = next;
    }
    true
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries for the
/// slots whose texture is away, which are asked again and again).
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let Some(end) = start.checked_add(len) else {
        return 0;
    };
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    if !by_query() {
        use windows_sys::Win32::System::ProcessStatus::{
            K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        static BY_PAGE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *BY_PAGE.get_or_init(|| std::env::var_os("VICTORY_MAPPED_BY_PAGE").is_some_and(|v| v == "1")) {
            // By page, without the walk: whole pages, cut to the range.
            let (there, _) = readable(start, len, false);
            return (there as u64 * 4096).min(len as u64);
        }
        // By 64 KiB block, one page asked of each: the title's memory is
        // mapped in blocks of that size (the console's page), and the
        // answer is a measure of how much of a texture has arrived, not a
        // promise that every byte can be read (the upload reads through the
        // kernel). By page, a texture half there cost a failed kernel read
        // for each of its missing pages, every frame it stayed due: 1,663
        // textures "uploaded in part" kept the pass over the heap's views at
        // 90-160 ms a frame (run 81). `VICTORY_MAPPED_BY_PAGE=1`: by page.
        const BLOCK: usize = 64 << 10;
        const KERNEL_PAGE: usize = 4096;
        let last_byte = start.saturating_add(len - 1);
        let (first, last) = (start / BLOCK, last_byte / BLOCK);
        // SAFETY: plain data.
        let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
        let mut there = 0u64;
        let mut block = first;
        while block <= last {
            let n = (last - block + 1).min(info.len());
            for (i, entry) in info[..n].iter_mut().enumerate() {
                let lo = ((block + i) * BLOCK).max(start);
                entry.VirtualAddress = (lo & !(KERNEL_PAGE - 1)) as *mut _;
            }
            // SAFETY: `n` entries of the size given; our own process.
            let asked = unsafe {
                K32QueryWorkingSetEx(
                    GetCurrentProcess(),
                    info.as_mut_ptr().cast(),
                    (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
                )
            } != 0;
            for (i, entry) in info[..n].iter().enumerate() {
                let base = (block + i) * BLOCK;
                let lo = base.max(start);
                let hi = base.saturating_add(BLOCK).min(end);
                let probe = (lo & !(KERNEL_PAGE - 1)) as *const u8;
                // SAFETY: plain data the query filled in.
                let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
                let mut byte = [0u8];
                if valid || crate::host::read_into(probe, &mut byte) {
                    there += (hi - lo) as u64;
                }
            }
            block += n;
        }
        return there;
    }
    let (mut p, mut there) = (start, 0u64);
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize).min(end);
        if n == 0 || next <= p {
            break;
        }
        if is_readable_commit(&info) {
            there += (next - p) as u64;
        }
        p = next;
    }
    there
}

/// The first mip a staging buffer holds and the bytes of title memory read
/// for it and the smaller ones, for a texture of `mips` mips a view shows
/// from `first` on: from `first` only where the layout can end behind the
/// smaller mips (one 2-D slice: `bytes_from` is the whole layout for any
/// other), else all of it.
fn staged_part(layout: &victory_formats::texture::Layout, mips: u32, first: u32) -> (u32, usize) {
    let first = if first < mips && layout.bytes_from(first) < layout.size { first } else { 0 };
    (first, layout.bytes_from(first) as usize)
}

/// The staging state of a title texture from mip `first` on, made on first
/// use (and made anew for larger mips than the one there holds).
fn staging(resource: This, texture: &ID3D12Resource, first: u32) -> Option<Arc<Staging>> {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize))
        && s.first <= first
    {
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let (first, size) = staged_part(&layout, u32::from(d.MipLevels), first);
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(d.MipLevels)
    } else {
        u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize) - first
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    let (buffer, data) = host.upload_buffer(total)?;
    crate::host::name(&buffer, || {
        format!(
            "staging of {resource:?} {}x{}x{} f{}",
            d.Width, d.Height, d.DepthOrArraySize, d.Format.0
        )
    });
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Staging {
        buffer,
        data,
        footprints,
        rows,
        layout,
        mips: u32::from(d.MipLevels),
        first,
        size,
        bytes: total,
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        upload_queued: std::sync::atomic::AtomicBool::new(false),
        last_upload: std::sync::atomic::AtomicU64::new(0),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        in_flight: std::sync::atomic::AtomicU64::new(0),
    });
    map.insert(resource as usize, s.clone());
    Some(s)
}

#[cfg(test)]
mod guard_tests {
    use super::{HASH_EVERY, Last, RECENTLY_CHANGED, guard_skips};

    /// A texture's first hash is not a change: only a hash that differs
    /// from an earlier one notes the frame that starts hashing at every
    /// check, so a static texture just read keeps the guard's cadence.
    #[test]
    fn only_a_second_differing_hash_is_a_change() {
        let (a, b) = (blake3::hash(b"a"), blake3::hash(b"b"));
        let mut last = Last::default();
        assert!(last.rehash(a), "a first hash is new contents to detile");
        assert_eq!(last.changed, None);
        assert!(!last.rehash(a));
        assert_eq!(last.changed, None);
        assert!(last.rehash(b));
        assert!(last.changed.is_some());
    }

    /// Of `frames`, the ones a guarded texture at `start` is hashed in.
    fn hashed(
        frames: std::ops::Range<u64>,
        unwritten: bool,
        start: usize,
        changed: Option<u64>,
    ) -> Vec<u64> {
        frames
            .filter(|&f| !guard_skips(unwritten, f, start, changed))
            .collect()
    }

    /// Unwritten and unchanged, a texture is hashed on its turn only, one
    /// frame in eight; a write the guard saw has it hashed at once.
    #[test]
    fn a_still_texture_takes_its_turn() {
        assert_eq!(hashed(100..132, true, 0x3_0000, None), [101, 109, 117, 125]);
        assert_eq!(hashed(100..132, true, 0x4_0000, None), [100, 108, 116, 124]);
        assert_eq!(hashed(100..108, false, 0x3_0000, None).len(), 8);
    }

    /// A texture a hash found changed is hashed at every check for the
    /// next 16 frames, so one rewritten every frame through another view
    /// (where the guard cannot see the writes) is never shown stale; after
    /// that it goes back to taking turns (#269).
    #[test]
    fn a_changing_texture_is_hashed_at_every_frame() {
        let changed = Some(101);
        let after = 101 + RECENTLY_CHANGED;
        assert_eq!(
            hashed(101..after, true, 0x3_0000, changed),
            (101..after).collect::<Vec<_>>()
        );
        let later = hashed(after..after + 2 * HASH_EVERY, true, 0x3_0000, changed);
        assert_eq!(later, [117, 125]);
        // A change noted in the frame counter's last values still counts.
        assert!(!guard_skips(true, 3, 0x3_0000, Some(u64::MAX - 2)));
    }
}

#[cfg(test)]
mod title_memory_tests {
    use super::{Last, with_title};

    #[test]
    fn repeated_sparse_guard_reports_do_not_bypass_partial_throttle() {
        let mut last = Last::default();
        let mut reads = Vec::new();
        // Every submission reaching the sparse read path (several times a
        // frame): one read per 30 frames.
        for frame in 100..191 {
            for _ in 0..32 {
                if last.partial_due(frame) {
                    reads.push(frame);
                    last.partial = Some(frame);
                }
            }
        }
        assert_eq!(reads, [100, 130, 160, 190]);
        // A fully mapped read clears the polling state.
        last.partial = None;
        assert!(last.partial_due(191));
    }

    #[test]
    fn skipped_zero_partial_read_does_not_replace_staged_hash() {
        let mut last = Last::default();
        let data = [0x51; 64];
        let zero = [0; 64];
        assert!(!last.accept_partial(&zero));
        assert_eq!(last.hash, None);
        assert!(last.accept_partial(&data));
        assert_eq!(last.hash, Some(blake3::hash(&data)));
        assert!(!last.accept_partial(&zero));
        assert_eq!(last.hash, Some(blake3::hash(&data)));
        // A later fully mapped zero texture must not be skipped as equal
        // to the nonzero contents still in staging.
        assert_ne!(last.hash, Some(blake3::hash(&zero)));
        assert!(!last.accept_partial(&data));
        assert!(last.accept_partial(&[0xa2; 64]));
    }

    /// Title memory whose tail is reserved and not committed reads through
    /// the copy as its bytes and then zeros, without a fault; so does
    /// memory a page of which is taken away between two reads, and the
    /// zeros are zeros whatever the read buffer held before.
    #[test]
    fn an_uncommitted_tail_reads_as_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const HEAD: usize = 0xb_0000;
        const SIZE: usize = 0x20_0000;
        // SAFETY: a private reservation of our own; only committed pages
        // are written in place, and nothing else reads them in place.
        unsafe {
            // The read buffer holds something else first.
            let other = vec![0x77u8; SIZE];
            with_title(other.as_ptr(), SIZE, |bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(VirtualAlloc(base.cast(), HEAD, MEM_COMMIT, PAGE_READWRITE), base.cast());
            base.write_bytes(0x5a, HEAD);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..HEAD].iter().all(|&b| b == 0x5a), "what is mapped");
                assert!(bytes[HEAD..].iter().all(|&b| b == 0), "what is not: zeros");
            });
            // The title takes a page in the middle away: zeros from then
            // on, the rest as before.
            assert_ne!(VirtualFree(base.add(0x4_0000).cast(), 0x1_0000, MEM_DECOMMIT), 0);
            with_title(base, SIZE, |bytes| {
                assert!(bytes[..0x4_0000].iter().all(|&b| b == 0x5a));
                assert!(bytes[0x4_0000..0x5_0000].iter().all(|&b| b == 0));
                assert!(bytes[0x5_0000..HEAD].iter().all(|&b| b == 0x5a));
                assert!(bytes[HEAD..].iter().all(|&b| b == 0));
            });
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn mapped_bytes_counts_sparse_blocks_across_batches() {
        use windows_sys::Win32::System::Memory::*;
        const BLOCK: usize = 64 << 10;
        const BLOCKS: usize = 270;
        // SAFETY: our own reservation; committed blocks are freed below.
        unsafe {
            let base =
                VirtualAlloc(std::ptr::null(), BLOCKS * BLOCK, MEM_RESERVE, PAGE_NOACCESS)
                    .cast::<u8>();
            assert!(!base.is_null());
            assert_eq!(super::mapped_bytes(base, BLOCKS * BLOCK), 0);

            for idx in [0, 130, 265] {
                let ptr = base.add(idx * BLOCK);
                assert_eq!(
                    VirtualAlloc(ptr.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE),
                    ptr.cast()
                );
                if idx == 130 {
                    ptr.write(1);
                }
            }
            let skip = 123usize;
            let cut = 500usize;
            assert_eq!(
                super::mapped_bytes(base.add(skip), BLOCKS * BLOCK - skip - cut),
                (3 * BLOCK - skip) as u64
            );
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// The texture both device-loss runs named last (16 texels wide, 4 or 8
    /// high, format 10, layout 0x100, console flags 0x300000; its memory
    /// began 0x300 into a page in run 73 and 0x700 in run 72, and here also
    /// 0xf00, so that a page line runs through it): what the detiling is
    /// given and what it writes are the same read in place and read through
    /// the copy, and the rows it writes end where the staging buffer the
    /// host sizes for it ends (896 bytes for 4 rows of 128 bytes 256 apart,
    /// 1,920 for 8).
    #[test]
    fn the_small_texture_of_runs_72_and_73_detiles_the_same_both_ways() {
        use windows_sys::Win32::System::Memory::*;
        for (height, within) in [(4u32, 0x300usize), (8, 0x700), (4, 0xf00), (8, 0xf00)] {
            // The description as the log printed it, word for word.
            let words: [u32; 14] = [3, 0, 0, 0, 16, 0, height, 65537, 10, 1, 0, 256, 3_145_728, 0];
            // SAFETY: fourteen words are a resource description (56 bytes,
            // plain numbers).
            let desc: crate::resource::ResourceDesc = unsafe { std::mem::transmute(words) };
            let layout = crate::resource::texture_layout(&desc)
                .expect("a console layout")
                .planes[0]
                .layout
                .clone();
            let size = layout.size as usize;
            let (row, pitch) = (16 * 8, 256usize);
            assert!(size >= row * height as usize, "the layout holds every texel");
            // Committed pages and a reserved one after them; the texture
            // begins `within` bytes into the first, as the title placed it.
            // SAFETY: our own reservation; the committed part is written
            // and read in place, by this thread alone.
            unsafe {
                let pages = size.div_ceil(4096) + 1;
                let base = VirtualAlloc(std::ptr::null(), (pages + 1) * 4096, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
                assert!(!base.is_null());
                assert_eq!(VirtualAlloc(base.cast(), pages * 4096, MEM_COMMIT, PAGE_READWRITE), base.cast());
                for i in 0..pages * 4096 {
                    base.add(i).write((i * 7 + i / 251) as u8);
                }
                let memory = base.add(within);
                let in_place = std::slice::from_raw_parts(memory, size);
                // The bytes: the same in place and through the copy.
                with_title(memory, size, |copied| assert_eq!(copied, in_place));
                // What the detiling writes: the same, and inside the bytes
                // the host's staging buffer for this texture has.
                let staged = (height as usize - 1) * pitch + row;
                assert_eq!(staged, if height == 4 { 896 } else { 1920 });
                let detile = |tiled: &[u8]| {
                    // The slice `Staging::detile` hands over: whole rows.
                    let mut linear = vec![0xeeu8; pitch * height as usize];
                    layout
                        .detile(tiled, 0, 0, &mut linear, pitch, pitch * height as usize)
                        .expect("detiled");
                    linear
                };
                let direct = detile(in_place);
                let through = with_title(memory, size, |copied| detile(copied));
                assert_eq!(direct, through);
                for y in 0..height as usize {
                    assert!(direct[y * pitch..][..row].iter().any(|&b| b != 0xee), "row {y} written");
                    assert!(direct[y * pitch + row..(y + 1) * pitch].iter().all(|&b| b == 0xee), "nothing past row {y}");
                }
                // A buffer of exactly the staged bytes is enough.
                let mut exact = vec![0u8; staged];
                layout
                    .detile(in_place, 0, 0, &mut exact, pitch, pitch * height as usize)
                    .expect("the staging buffer's bytes are enough");
                assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }

    #[test]
    fn subresource_len_stays_inside_staging_bytes() {
        // 4 rows, RowPitch=256, final row=128 -> total=896 (padded 1024 exceeds total).
        assert_eq!(super::subresource_len(0, 256, 4, 1, 896), 896);
        assert_eq!(super::subresource_len(512, 256, 4, 1, 896), 384);
        assert_eq!(super::subresource_len(0, 256, 4, 1, 2048), 1024);
        assert_eq!(super::subresource_len(1024, 256, 4, 1, 896), 0);
    }

    #[test]
    fn readable_and_query_reject_overflow_noaccess_and_guard_pages() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE,
            VirtualAlloc, VirtualFree,
        };
        // Address overflow must fail fast instead of saturating to usize::MAX or panicking.
        assert!(!super::committed(usize::MAX as *const u8, 64));
        assert!(!super::committed_by_query(usize::MAX as *const u8, 64));
        assert_eq!(super::readable(usize::MAX - 8, 64, true), (0, 1));
        assert_eq!(super::mapped_bytes(usize::MAX as *const u8, 64), 0);

        // SAFETY: private committed test pages allocated and freed within this test.
        unsafe {
            let noaccess =
                VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS);
            assert!(!noaccess.is_null());
            assert!(!super::committed(noaccess.cast::<u8>(), 4096));
            assert!(!super::committed_by_query(noaccess.cast::<u8>(), 4096));
            assert_eq!(super::mapped_bytes(noaccess.cast::<u8>(), 4096), 0);
            assert_ne!(VirtualFree(noaccess, 0, MEM_RELEASE), 0);

            let guard = VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE | PAGE_GUARD,
            );
            assert!(!guard.is_null());
            assert!(!super::committed_by_query(guard.cast::<u8>(), 4096));
            assert_ne!(VirtualFree(guard, 0, MEM_RELEASE), 0);

            // Negative control: readable committed page passes all paths.
            let rw = VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!rw.is_null());
            assert!(super::committed(rw.cast::<u8>(), 4096));
            assert!(super::committed_by_query(rw.cast::<u8>(), 4096));
            assert_eq!(super::mapped_bytes(rw.cast::<u8>(), 4096), 4096);
            assert_ne!(VirtualFree(rw, 0, MEM_RELEASE), 0);
        }
    }
    /// Creates a small committed 2D `R8G8B8A8_UNORM` linear texture backed by
    /// title memory, for exercising submission-time prelude uploads on the
    /// host D3D12 device.
    fn make_test_texture() -> (
        crate::object::This,
        *mut u8,
        usize,
        &'static windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    ) {
        let heap_words: [u32; 5] = [1, 0, 0, 1, 1];
        let desc_words: [u32; 14] = [3, 0, 0, 0, 16, 0, 4, 65537, 28, 1, 0, 256, 0, 0];
        // SAFETY: plain structs with exact repr(C) layouts.
        let (heap, desc) = unsafe {
            (
                std::mem::transmute::<[u32; 5], crate::resource::HeapProperties>(heap_words),
                std::mem::transmute::<[u32; 14], crate::resource::ResourceDesc>(desc_words),
            )
        };
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut resource = std::ptr::null();
        let hr = crate::resource::create_committed(
            std::ptr::null(),
            &heap,
            0,
            &desc,
            0,
            std::ptr::null(),
            &iid,
            &mut resource,
        );
        assert_eq!(hr, crate::object::S_OK);
        let (mem, d) = crate::resource::texture_memory(resource).expect("texture memory");
        let size = crate::resource::texture_layout(&d)
            .expect("console layout")
            .planes[0]
            .layout
            .size as usize;
        let host_tex = crate::resource::host_resource(resource).expect("host texture");
        (resource, mem.cast_mut(), size, host_tex)
    }

    fn read_texel_byte(
        host: &crate::host::Host,
        resource: crate::object::This,
        host_tex: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
        extra_list: bool,
    ) -> u8 {
        use windows::Win32::Graphics::Direct3D12::*;
        const COPY_SOURCE: u32 = 0x800;
        // SAFETY: a live host texture.
        let desc = unsafe { host_tex.GetDesc() };
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0u64;
        // SAFETY: single subresource query into our own stack outputs.
        unsafe {
            host.device.GetCopyableFootprints(
                &desc,
                0,
                1,
                0,
                Some(&mut footprint),
                None,
                None,
                Some(&mut total),
            );
        }
        let readback = host.read_back_buffer(total).expect("read-back buffer");
        let list = host.new_list().expect("host list");
        super::upload(&list, resource, host_tex);
        crate::list::ensure_state(&list, resource, COPY_SOURCE);
        let dst = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&readback) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let src = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(host_tex) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        // SAFETY: an open list and live resources in COPY_DEST / COPY_SOURCE.
        unsafe { list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
        list.close();
        if extra_list {
            let second = host.new_list().expect("second host list");
            super::upload(&second, resource, host_tex);
            crate::list::ensure_state(&second, resource, COPY_SOURCE);
            second.close();
            host.execute(&[&list, &second]);
        } else {
            host.execute(&[&list]);
        }
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the submission has finished; the read-back buffer is mapped
        // and unmapped within this scope.
        unsafe {
            readback.Map(0, None, Some(&mut mapped)).expect("map read-back");
            let byte = *(mapped as *const u8);
            readback.Unmap(0, None);
            byte
        }
    }

    /// A title-written texture (e.g. a ring-buffered movie frame) that is
    /// updated by the CPU after a clean submission must upload on that same
    /// submission, not a use late.
    #[test]
    fn a_changed_texture_uploads_on_the_same_submission() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let (resource, mem, size, host_tex) = make_test_texture();
        // Frame 1: initial contents upload on first submission.
        // SAFETY: `mem` points to `size` bytes of our committed resource.
        unsafe { mem.write_bytes(0x11, size) };
        assert_eq!(read_texel_byte(host, resource, host_tex, false), 0x11);
        // Frame 2: unchanged contents keep the texture as-is (clean state).
        assert_eq!(read_texel_byte(host, resource, host_tex, false), 0x11);
        // Frame 3: CPU writes new contents; the GPU must see them on this
        // same submission rather than sampling the stale previous frame.
        // SAFETY: as above.
        unsafe { mem.write_bytes(0x22, size) };
        assert_eq!(read_texel_byte(host, resource, host_tex, false), 0x22);
        // Release the test resource cleanly.
        let release = crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(
            resource, 0x10,
        );
        assert_eq!(release(resource), 0);
    }

    /// When two lists in the same submission sample a title-written texture,
    /// the second list must not clear `dirty` and cause the next submission
    /// after a CPU update to skip its upload.
    #[test]
    fn two_lists_in_one_submission_do_not_drop_the_next_upload() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let (resource, mem, size, host_tex) = make_test_texture();
        // SAFETY: `mem` points to `size` bytes of our committed resource.
        unsafe { mem.write_bytes(0x33, size) };
        assert_eq!(read_texel_byte(host, resource, host_tex, true), 0x33);
        // SAFETY: as above.
        unsafe { mem.write_bytes(0x44, size) };
        assert_eq!(read_texel_byte(host, resource, host_tex, false), 0x44);
        let release = crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(
            resource, 0x10,
        );
        assert_eq!(release(resource), 0);
    }
    #[test]
    fn staged_bytes_matches_staged_and_clears_on_unstage() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let (resource, _mem, _size, host_tex) = make_test_texture();
        assert_eq!(super::staged_bytes(resource), None);
        let list = host.new_list().expect("host list");
        super::upload(&list, resource, host_tex);
        let (expected, _) = super::staged(resource).expect("staged texture");
        assert_eq!(super::staged_bytes(resource), Some(expected));
        super::unstage(resource);
        assert_eq!(super::staged_bytes(resource), None);
        list.close();
        drop(list);
        let release = crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(
            resource, 0x10,
        );
        assert_eq!(release(resource), 0);
    }
}

#[cfg(test)]
mod detile_tests {
    use super::{BAND_BYTES, detile_wide};
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

    /// Big subresources detiled in bands on several threads, and small ones
    /// whole, give the rows of one whole detile, also with padded rows and
    /// in the mips of a big texture.
    #[test]
    fn a_texture_detiled_in_bands_is_the_one_detiled_whole() {
        let desc = |w, h, mips, bpe, block, swizzle| Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips,
            element_bytes: bpe,
            block,
            samples: 1,
            swizzle,
        };
        for d in [
            desc(2048, 1500, 3, 4, 1, Swizzle::SW_64KB_S),
            desc(4096, 4096, 2, 16, 4, Swizzle::SW_64KB_D),
            desc(1030, 2051, 1, 8, 1, Swizzle::SW_4KB_S),
            desc(256, 256, 1, 4, 1, Swizzle::SW_4KB_S),
        ] {
            let l = Layout::new(&d).unwrap();
            let tiled: Vec<u8> = (0..l.size as usize)
                .map(|i| (i * 7 + i / 4093) as u8)
                .collect();
            for mip in 0..d.mips {
                let m = &l.mips[mip as usize];
                let pitch = (m.width as usize * d.element_bytes as usize).next_multiple_of(256);
                let rows = m.height;
                let size = pitch * rows as usize;
                let mut whole = vec![0u8; size];
                l.detile(&tiled, mip, 0, &mut whole, pitch, size).unwrap();
                let mut banded = vec![0xA5u8; size];
                detile_wide(&l, &tiled, mip, 0, &mut banded, pitch, rows).unwrap();
                // Row padding is not written by either: compare the rows.
                let bytes = m.width as usize * d.element_bytes as usize;
                for y in 0..rows as usize {
                    assert_eq!(
                        banded[y * pitch..][..bytes],
                        whole[y * pitch..][..bytes],
                        "{d:?} mip {mip} row {y} ({} bands)",
                        size.div_ceil(BAND_BYTES)
                    );
                }
            }
        }
    }

    /// The detile of a submission's big texture whole on one thread and in
    /// bands on the kept threads (a benchmark: `cargo test --release -p
    /// victory-gpu detile_in_bands -- --ignored --nocapture`).
    #[test]
    #[ignore = "benchmark"]
    fn detile_in_bands() {
        for (w, h, bpe, swizzle) in [
            (3840u32, 2160u32, 4u32, Swizzle::SW_4KB_S),
            (4096, 4096, 4, Swizzle::SW_64KB_S),
            (2048, 2048, 16, Swizzle::SW_64KB_D),
            (1024, 1024, 4, Swizzle::SW_64KB_S),
        ] {
            let d = Desc {
                dimension: Dimension::Tex2d,
                width: w,
                height: h,
                depth: 1,
                mips: 1,
                element_bytes: bpe,
                block: 1,
                samples: 1,
                swizzle,
            };
            let l = Layout::new(&d).unwrap();
            let tiled: Vec<u8> = (0..l.size as usize).map(|i| i as u8).collect();
            let pitch = (w * bpe) as usize;
            let size = pitch * h as usize;
            let mut linear = vec![0u8; size];
            let mut fastest = |f: &mut dyn FnMut(&mut [u8])| {
                (0..7)
                    .map(|_| {
                        let started = std::time::Instant::now();
                        f(&mut linear);
                        started.elapsed().as_secs_f64()
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            let one = fastest(&mut |out| l.detile(&tiled, 0, 0, out, pitch, size).unwrap());
            let bands = fastest(&mut |out| detile_wide(&l, &tiled, 0, 0, out, pitch, h).unwrap());
            println!(
                "{w}x{h} {bpe} B {swizzle:?}, {:.1} MB: whole {:.2} ms, in bands {:.2} ms ({:.2}x)",
                size as f64 / 1e6,
                one * 1e3,
                bands * 1e3,
                one / bands
            );
        }
    }
}

#[cfg(test)]
mod first_mip_tests {
    use victory_formats::texture::{Dimension, Swizzle, Texture, TextureDesc};

    fn layout(depth_or_array: u32) -> victory_formats::texture::Layout {
        let desc = TextureDesc {
            dimension: Dimension::Tex2d,
            width: 1024,
            height: 1024,
            depth_or_array,
            mips: 9,
            format: 71,
            samples: 1,
            swizzle: Swizzle::SW_4KB_S,
        };
        Texture::new(&desc).unwrap().planes[0].layout.clone()
    }

    /// A view from mip 4 of a 1024x1024 BC1 texture of 9 mips stages mips
    /// 4 to 8 and reads only the memory they take; a view of all of it, an
    /// array's view, or a first mip past the chain stage all of it.
    #[test]
    fn a_view_of_the_smaller_mips_stages_only_their_memory() {
        let l = layout(1);
        assert_eq!(super::staged_part(&l, 9, 4), (4, l.bytes_from(4) as usize));
        assert!(l.bytes_from(4) < l.size);
        assert_eq!(super::staged_part(&l, 9, 0), (0, l.size as usize));
        assert_eq!(super::staged_part(&l, 9, 9), (0, l.size as usize), "past the chain");
        let array = layout(2);
        assert_eq!(super::staged_part(&array, 9, 4), (0, array.size as usize), "slices each hold their chain");
    }

    /// A 2-D view's first mip is its fifth word; other views show all mips.
    #[test]
    fn a_2d_view_names_its_first_mip() {
        assert_eq!(crate::resource::first_mip(&[71, 4, 0x1688, 0, 4, 5, 0, 0, 0, 0]), 4);
        assert_eq!(crate::resource::first_mip(&[71, 5, 0x1688, 0, 4, 5, 0, 0, 0, 0]), 0, "an array view");
        assert_eq!(crate::resource::first_mip(&[71, 4, 0x1688, 0, 99, 5, 0, 0, 0, 0]), 15);
    }
}
