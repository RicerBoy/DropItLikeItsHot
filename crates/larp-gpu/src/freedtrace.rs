//! `LARP_FREED_TRACE=1` (off by default; issue #444, AMD device removed with a page fault at
//! an address in no range the removal report knew): what the layer gave back of the card's
//! memory, kept in a bounded ring, so that the removal report can say which freed allocation
//! the faulting address lay in, when it went and which submissions were still in flight then.
//!
//! **What is recorded.**
//! - Objects destroyed ([`How::Gone`]): every host buffer, heap and texture the layer makes
//!   through its makers carries a private-data object of ours ([`track`], [`track_heap`]),
//!   which D3D12 releases when it destroys the object, whatever path let it go (a retirement
//!   behind a submission, a list's reset, a copy's end, a pool letting it go, a slab or heap
//!   emptied). Committed and reserved buffers by their card address and width; placed buffers
//!   too (their heap's memory stays while the heap lives, said so); heaps by the address of a
//!   probe buffer placed at their offset 0 (heaps that take buffers; others have no address);
//!   textures with no address (D3D12 gives a texture none), by their size.
//! - Ranges given back to a pool of ours whose memory stays mapped ([`How::RangeBack`]): upload
//!   buffers back to the upload pool, copy slab pieces back to their stock, pieces of the heaps
//!   of placed buffers given up by tile memory, ranges of ray tracing's prebuilt slabs and of
//!   the positions' pool.
//! - Chunks of reserved buffers mapped to NULL ([`How::Unmapped`]) on the graphics queue ahead
//!   of a submission.
//!
//! With each: the frame, the time, the submissions started and finished at that moment (the
//! graphics queue's fence counts) and the submission it was retired behind (`crate::host`'s
//! `retire`: the object dropped once that submission finished; "at once": none was in flight;
//! "directly": not through a retirement).
//!
//! **At a removal with a faulting address** ([`report`]): the freed ranges kept that hold it
//! (newest first) with when they went against the submissions in flight now, the live
//! allocations that hold it, the five nearest freed ranges, and the textures destroyed in the
//! last two seconds. A line every 30 s says what was recorded.
//!
//! Off, nothing is attached and every hook is one load of a flag read once.

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_HEAP_FLAG_DENY_BUFFERS, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Device, ID3D12Heap, ID3D12Object,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Releases kept under 1 MiB, the most recent.
const SMALL_KEPT: usize = 4096;
/// Releases of 1 MiB or more kept apart, so that a burst of small ones does not push them out.
const BIG_KEPT: usize = 1024;
/// What counts as big for [`BIG_KEPT`].
const BIG: u64 = 1 << 20;
/// Seconds between the stats lines.
const LINE_EVERY_S: u64 = 30;

/// `LARP_FREED_TRACE` (read once; off by default), said once when on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = dilih_core::switch::on("LARP_FREED_TRACE");
        if on {
            tracing::info!(
                "LARP_FREED_TRACE=1: the layer's releases of card memory are kept (the last {SMALL_KEPT} under 1 MiB, \
                 {BIG_KEPT} of 1 MiB or more) for a device removal's page fault report (#444); a line every \
                 {LINE_EVERY_S} s"
            );
        }
        on
    })
}

/// What a tracked object is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mem {
    /// A committed buffer: its memory goes with it.
    Committed,
    /// A buffer placed in a heap: the heap's memory stays while the heap lives.
    Placed,
    /// A reserved buffer: its address range goes with it (its tiles' memory goes apart).
    Reserved,
    /// A heap.
    Heap,
    /// A texture (no card address known).
    Texture,
}

impl Mem {
    fn word(self) -> &'static str {
        match self {
            Mem::Committed => "committed buffer",
            Mem::Placed => "placed buffer (its heap's memory stays while the heap lives)",
            Mem::Reserved => "reserved buffer",
            Mem::Heap => "heap",
            Mem::Texture => "texture",
        }
    }
}

/// How a range was given back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum How {
    /// The object was destroyed.
    Gone(Mem),
    /// A range back to a pool of ours; its memory stays mapped.
    RangeBack,
    /// A chunk of a reserved buffer mapped to NULL on the graphics queue ahead of the next
    /// submission (its memory goes back after that submission).
    Unmapped,
}

impl How {
    fn word(self) -> String {
        match self {
            How::Gone(m) => format!("destroyed {}", m.word()),
            How::RangeBack => "range back to a pool (memory still mapped)".to_owned(),
            How::Unmapped => "reserved chunk mapped to NULL".to_owned(),
        }
    }
}

/// The path a release came by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Via {
    /// Not through a retirement (a list's reset, a drop where the owner went).
    Direct,
    /// Through a retirement with no submission in flight: dropped at once.
    AtOnce,
    /// Retired behind this submission: dropped once it had finished.
    After(u64),
}

thread_local! {
    /// The retirement whose drop runs on this thread now ([`Tagged`]).
    static VIA: Cell<Via> = const { Cell::new(Via::Direct) };
}

/// An object retired behind a submission: its drop tells the releases under it which.
pub(crate) struct Tagged<T> {
    via: Via,
    inner: Option<T>,
}

impl<T> Tagged<T> {
    /// `object`, retired behind submission `at`.
    pub(crate) fn after(at: u64, object: T) -> Tagged<T> {
        Tagged { via: Via::After(at), inner: Some(object) }
    }
}

impl<T> Drop for Tagged<T> {
    fn drop(&mut self) {
        let before = VIA.with(|v| v.replace(self.via));
        drop(self.inner.take());
        VIA.with(|v| v.set(before));
    }
}

/// Drops `object` retired with no submission in flight ([`Via::AtOnce`] when on).
pub(crate) fn drop_at_once<T>(object: T) {
    if !on() {
        drop(object);
        return;
    }
    let before = VIA.with(|v| v.replace(Via::AtOnce));
    drop(object);
    VIA.with(|v| v.set(before));
}

/// A release kept in the ring.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Freed {
    pub(crate) seq: u64,
    /// The first byte's card address; 0: not known (a texture, a heap that takes no buffer).
    pub(crate) va: u64,
    pub(crate) len: u64,
    pub(crate) what: &'static str,
    pub(crate) detail: &'static str,
    pub(crate) how: How,
    /// The frame it was made in (`u64::MAX`: not known, a range).
    pub(crate) made_frame: u64,
    pub(crate) frame: u64,
    pub(crate) us: u64,
    /// Submissions started and finished at the release.
    pub(crate) started: u64,
    pub(crate) finished: u64,
    pub(crate) via: Via,
}

impl Freed {
    fn holds(&self, va: u64) -> bool {
        self.va != 0 && va >= self.va && va - self.va < self.len.max(1)
    }

    /// Bytes from the range to `va`: 0 inside.
    fn distance(&self, va: u64) -> u64 {
        if va < self.va {
            self.va - va
        } else if va - self.va < self.len.max(1) {
            0
        } else {
            va - self.va - self.len.max(1) + 1
        }
    }
}

/// An object alive and tracked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Live {
    pub(crate) va: u64,
    pub(crate) len: u64,
    pub(crate) what: &'static str,
    pub(crate) detail: &'static str,
    pub(crate) mem: Mem,
    pub(crate) frame: u64,
    /// A heap's object (for [`range_back_in_heap`]); 0 for others.
    pub(crate) heap: usize,
}

impl Live {
    fn holds(&self, va: u64) -> bool {
        self.va != 0 && va >= self.va && va - self.va < self.len.max(1)
    }
}

/// The moment of a lookup: frame, time, submissions started and finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Now {
    pub(crate) frame: u64,
    pub(crate) us: u64,
    pub(crate) started: u64,
    pub(crate) finished: u64,
}

impl Now {
    fn here() -> Now {
        let (started, finished) = crate::host::submissions();
        Now { frame: crate::frame::current(), us: crate::host::now_us(), started, finished }
    }
}

#[derive(Default)]
struct State {
    small: VecDeque<Freed>,
    big: VecDeque<Freed>,
    live: HashMap<u64, Live>,
    /// Heaps alive by their object: their first byte's card address.
    heap_base: HashMap<usize, u64>,
    seq: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(s.get_or_insert_with(State::default))
}

/// Since the start: releases recorded by [`How`] (gone, range back, unmapped), objects
/// tracked, objects that took no private data; and releases in the window of the line, those
/// with submissions in flight at the release, those through a retirement.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const C_GONE: usize = 0;
const C_RANGES: usize = 1;
const C_UNMAPS: usize = 2;
const C_TRACKED: usize = 3;
const C_UNTRACKED: usize = 4;
const C_WINDOW: usize = 5;
const C_WINDOW_FLIGHT: usize = 6;
const C_WINDOW_RETIRED: usize = 7;

fn record(va: u64, len: u64, what: &'static str, detail: &'static str, how: How, made_frame: u64) {
    let now = Now::here();
    let via = VIA.with(Cell::get);
    COUNTS[match how {
        How::Gone(_) => C_GONE,
        How::RangeBack => C_RANGES,
        How::Unmapped => C_UNMAPS,
    }]
    .fetch_add(1, Ordering::Relaxed);
    COUNTS[C_WINDOW].fetch_add(1, Ordering::Relaxed);
    if now.started > now.finished {
        COUNTS[C_WINDOW_FLIGHT].fetch_add(1, Ordering::Relaxed);
    }
    if matches!(via, Via::After(_)) {
        COUNTS[C_WINDOW_RETIRED].fetch_add(1, Ordering::Relaxed);
    }
    with_state(|s| {
        s.seq += 1;
        let f = Freed {
            seq: s.seq,
            va,
            len,
            what,
            detail,
            how,
            made_frame,
            frame: now.frame,
            us: now.us,
            started: now.started,
            finished: now.finished,
            via,
        };
        let (ring, most) = if len >= BIG { (&mut s.big, BIG_KEPT) } else { (&mut s.small, SMALL_KEPT) };
        if ring.len() >= most {
            ring.pop_front();
        }
        ring.push_back(f);
    });
}

/// `len` bytes at card address `va` given back to a pool of ours (memory still mapped).
pub(crate) fn range_back(va: u64, len: u64, what: &'static str, detail: &'static str) {
    if !on() || va == 0 {
        return;
    }
    record(va, len, what, detail, How::RangeBack, u64::MAX);
}

/// [`range_back`] of the `len` bytes at `at` of `buffer`.
pub(crate) fn range_back_of(buffer: &ID3D12Resource, at: u64, len: u64, what: &'static str, detail: &'static str) {
    if !on() {
        return;
    }
    // SAFETY: a plain query of a live buffer.
    let va = unsafe { buffer.GetGPUVirtualAddress() };
    range_back(va + at, len, what, detail);
}

/// [`range_back`] of the `len` bytes at `at` of `heap` (tracked by [`track_heap`]; nothing
/// for a heap whose address is not known).
pub(crate) fn range_back_in_heap(heap: &ID3D12Heap, at: u64, len: u64, what: &'static str, detail: &'static str) {
    if !on() {
        return;
    }
    let base = with_state(|s| s.heap_base.get(&(heap.as_raw() as usize)).copied());
    if let Some(base) = base {
        range_back(base + at, len, what, detail);
    }
}

/// `len` bytes at `at` of reserved `buffer` mapped to NULL ahead of the next submission.
pub(crate) fn unmapped(buffer: &ID3D12Resource, at: u64, len: u64, what: &'static str) {
    if !on() {
        return;
    }
    // SAFETY: a plain query of a live buffer.
    let va = unsafe { buffer.GetGPUVirtualAddress() };
    record(va + at, len, what, "", How::Unmapped, u64::MAX);
}

/// The key of a [`Tracker`] in an object's private data.
const KEY: GUID = GUID::from_u128(0x2b6e_41f0_8d3c_4a95_b7e2_6c1d_09f4_a733);

/// Whether `object` carries a [`Tracker`] already.
fn tracked(object: &ID3D12Object) -> bool {
    let mut size = 0u32;
    // SAFETY: a size query of a live object's private data (nothing copied, no reference taken).
    unsafe { object.GetPrivateData(&KEY, &mut size, None) }.is_ok() && size != 0
}

/// Gives `object` a [`Tracker`] for `live`: its destruction is recorded. False where it takes
/// no private data (counted).
fn attach(object: &ID3D12Object, live: Live) -> bool {
    let id = with_state(|s| {
        s.seq += 1;
        let id = s.seq;
        if live.heap != 0 && live.va != 0 {
            s.heap_base.insert(live.heap, live.va);
        }
        s.live.insert(id, live);
        id
    });
    let tracker = Box::into_raw(Box::new(Tracker { methods: &METHODS, refs: AtomicU32::new(1), id }));
    // SAFETY: a COM object of ours, its first field its method table; the `IUnknown` made here
    // owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(tracker.cast()) };
    // SAFETY: a plain call on a live object; the host takes a reference of its own and releases
    // it when it destroys the object.
    if unsafe { object.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // (`unknown` goes here: its release records a release that did not happen; undone)
        with_state(|s| s.live.remove(&id));
        std::mem::forget(unknown);
        // SAFETY: made by `Box::into_raw` above; no one else holds it.
        drop(unsafe { Box::from_raw(tracker) });
        COUNTS[C_UNTRACKED].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    COUNTS[C_TRACKED].fetch_add(1, Ordering::Relaxed);
    true
}

/// A buffer the layer made (`what` it is for, `size` bytes; `mem`: committed, placed or
/// reserved): its destruction is recorded with its card address. Nothing for one tracked
/// already (the first maker's word stays).
pub(crate) fn track(buffer: &ID3D12Resource, what: &'static str, detail: &'static str, mem: Mem, size: u64) {
    if !on() || tracked(buffer) {
        return;
    }
    // SAFETY: plain queries of a live buffer.
    let (va, width) = unsafe { (buffer.GetGPUVirtualAddress(), buffer.GetDesc().Width) };
    let live = Live { va, len: width.max(size), what, detail, mem, frame: crate::frame::current(), heap: 0 };
    attach(buffer, live);
}

/// A texture the layer made, of `size` bytes on the card: its destruction is recorded (with no
/// address: D3D12 gives a texture none).
pub(crate) fn track_texture(texture: &ID3D12Resource, what: &'static str, size: u64) {
    if !on() || tracked(texture) {
        return;
    }
    let live = Live { va: 0, len: size, what, detail: "", mem: Mem::Texture, frame: crate::frame::current(), heap: 0 };
    attach(texture, live);
}

/// A heap the layer made on `device`: its destruction is recorded with the card address of its
/// first byte, read from a buffer placed at its offset 0 for the purpose and let go at once
/// (none where the heap takes no buffer or the placement is refused).
pub(crate) fn track_heap(device: &ID3D12Device, heap: &ID3D12Heap, what: &'static str) {
    if !on() || tracked(heap) {
        return;
    }
    // SAFETY: a plain query of a live heap.
    let desc = unsafe { heap.GetDesc() };
    let va = if (desc.Flags & D3D12_HEAP_FLAG_DENY_BUFFERS).0 != 0 { 0 } else { probe(device, heap, &desc) };
    let live = Live {
        va,
        len: desc.SizeInBytes,
        what,
        detail: "",
        mem: Mem::Heap,
        frame: crate::frame::current(),
        heap: heap.as_raw() as usize,
    };
    attach(heap, live);
}

/// The card address of `heap`'s first byte: a 64 KiB buffer placed there, asked and let go.
fn probe(
    device: &ID3D12Device,
    heap: &ID3D12Heap,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_HEAP_DESC,
) -> u64 {
    let state = match desc.Properties.Type {
        D3D12_HEAP_TYPE_UPLOAD => D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_HEAP_TYPE_READBACK => D3D12_RESOURCE_STATE_COPY_DEST,
        _ => D3D12_RESOURCE_STATE_COMMON,
    };
    let rd = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: (64 << 10).min(desc.SizeInBytes.max(1)),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: a live heap of ours; the buffer is only asked its address and let go, nothing
    // reads or writes through it.
    let placed = unsafe { device.CreatePlacedResource(heap, 0, &rd, state, None, &mut r) };
    match placed.ok().and(r) {
        // SAFETY: a plain query of a live buffer.
        Some(r) => unsafe { r.GetGPUVirtualAddress() },
        None => 0,
    }
}

/// The private data of a tracked object: its release is the object's destruction. A minimal COM
/// object (its first field the table of `IUnknown`'s three methods), as `crate::host`'s `Gone`.
#[repr(C)]
struct Tracker {
    methods: &'static Methods,
    refs: AtomicU32,
    id: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut std::ffi::c_void, *const GUID, *mut *mut std::ffi::c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
}

static METHODS: Methods = Methods { query: Tracker::query, add_ref: Tracker::add_ref, release: Tracker::release };

impl Tracker {
    unsafe extern "system" fn query(
        this: *mut std::ffi::c_void,
        iid: *const GUID,
        out: *mut *mut std::ffi::c_void,
    ) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Tracker`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Tracker::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Tracker`.
        unsafe { &*this.cast::<Tracker>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Tracker`.
        let left = unsafe { &*this.cast::<Tracker>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `attach`.
            let tracker = unsafe { Box::from_raw(this.cast::<Tracker>()) };
            let live = with_state(|s| {
                let live = s.live.remove(&tracker.id);
                if let Some(l) = &live
                    && l.heap != 0
                {
                    s.heap_base.remove(&l.heap);
                }
                live
            });
            if let Some(l) = live {
                record(l.va, l.len, l.what, l.detail, How::Gone(l.mem), l.frame);
            }
        }
        left
    }
}

/// Once a second (`crate::host::meter`): every [`LINE_EVERY_S`] s, what was recorded.
pub(crate) fn line() {
    if !on() {
        return;
    }
    static SECONDS: AtomicU64 = AtomicU64::new(0);
    if SECONDS.fetch_add(1, Ordering::Relaxed) % LINE_EVERY_S != LINE_EVERY_S - 1 {
        return;
    }
    let c = |i: usize| COUNTS[i].load(Ordering::Relaxed);
    let [window, flight, retired] =
        [C_WINDOW, C_WINDOW_FLIGHT, C_WINDOW_RETIRED].map(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    let (small, big, live, live_mb, oldest) = with_state(|s| {
        let mb = s.live.values().filter(|l| l.mem != Mem::Placed).map(|l| l.len).sum::<u64>() >> 20;
        let oldest = s.small.front().map(|f| f.frame).into_iter().chain(s.big.front().map(|f| f.frame)).min();
        (s.small.len(), s.big.len(), s.live.len(), mb, oldest)
    });
    tracing::info!(
        "freed trace (LARP_FREED_TRACE) since the start: {} objects destroyed, {} ranges back to a pool, {} reserved \
         chunks unmapped; kept for a fault report {small} under 1 MiB + {big} of 1 MiB or more (oldest from frame {}); \
         tracked {} objects ({} took no private data), {live} alive ({live_mb} MB, placed buffers not counted); last \
         {LINE_EVERY_S} s: {window} releases, {flight} with submissions in flight, {retired} behind a retirement",
        c(C_GONE),
        c(C_RANGES),
        c(C_UNMAPS),
        oldest.map_or_else(|| "-".to_owned(), |f| f.to_string()),
        c(C_TRACKED),
        c(C_UNTRACKED),
    );
}

/// The removal report's part for a page fault at `va` ([`describe`] over what is kept now).
pub(crate) fn report(va: u64) -> String {
    if !on() {
        return String::new();
    }
    let now = Now::here();
    let (freed, live) = with_state(|s| {
        let freed: Vec<Freed> = s.small.iter().chain(s.big.iter()).cloned().collect();
        let live: Vec<Live> = s.live.values().cloned().collect();
        (freed, live)
    });
    describe(&freed, &live, va, now)
}

fn via_word(via: Via) -> String {
    match via {
        Via::Direct => "let go directly (not through a retirement)".to_owned(),
        Via::AtOnce => "retired with no submission in flight (dropped at once)".to_owned(),
        Via::After(at) => format!("retired behind submission {at}"),
    }
}

fn freed_word(f: &Freed, now: Now) -> String {
    let made = if f.made_frame == u64::MAX { String::new() } else { format!(", made in frame {}", f.made_frame) };
    let detail = if f.detail.is_empty() { String::new() } else { format!(" ({})", f.detail) };
    format!(
        "{}{detail} {:#x}+{:#x}: {} {} ms before the removal (frame {}{made}), submissions started {} finished {} then \
         ({} in flight), {}",
        f.what,
        f.va,
        f.len,
        f.how.word(),
        now.us.saturating_sub(f.us) / 1000,
        f.frame,
        f.started,
        f.finished,
        f.started.saturating_sub(f.finished),
        via_word(f.via),
    )
}

/// Of the submissions in flight at `f`'s release (`f.finished + 1 ..= f.started`), those still
/// not finished at `now`: the range, or `None`.
pub(crate) fn still_running(f: &Freed, now: Now) -> Option<(u64, u64)> {
    let from = f.finished.max(now.finished) + 1;
    (from <= f.started).then_some((from, f.started))
}

/// The freed ranges in `freed` that hold `va`, newest first.
pub(crate) fn containing(freed: &[Freed], va: u64) -> Vec<&Freed> {
    let mut v: Vec<&Freed> = freed.iter().filter(|f| f.holds(va)).collect();
    v.sort_by_key(|f| std::cmp::Reverse(f.seq));
    v
}

/// The `n` freed ranges with an address nearest `va` (those holding it first), nearest first,
/// newer first among equals.
pub(crate) fn nearest(freed: &[Freed], va: u64, n: usize) -> Vec<&Freed> {
    let mut v: Vec<&Freed> = freed.iter().filter(|f| f.va != 0).collect();
    v.sort_by_key(|f| (f.distance(va), std::cmp::Reverse(f.seq)));
    v.truncate(n);
    v
}

/// The live allocations in `live` that hold `va`, widest first (a heap before what is placed in
/// it).
pub(crate) fn live_containing(live: &[Live], va: u64) -> Vec<&Live> {
    let mut v: Vec<&Live> = live.iter().filter(|l| l.holds(va)).collect();
    v.sort_by_key(|l| (std::cmp::Reverse(l.len), l.va));
    v
}

/// The text of the removal report for a fault at `va`: what of `freed` holds it and how that
/// release stood to the submissions in flight `now`; the live allocations of `live` that hold
/// it (or the nearest below); the five nearest freed ranges; the textures destroyed in the last
/// two seconds; what the ring keeps.
pub(crate) fn describe(freed: &[Freed], live: &[Live], va: u64, now: Now) -> String {
    let mut text = format!(
        "; freed trace (LARP_FREED_TRACE) at {va:#x}, now frame {} submissions started {} finished {}",
        now.frame, now.started, now.finished
    );
    let held = containing(freed, va);
    if held.is_empty() {
        text.push_str(": in no freed range kept");
    }
    for f in held.iter().take(3) {
        text.push_str(&format!("; IN FREED {} (+{:#x})", freed_word(f, now), va - f.va));
        match still_running(f, now) {
            Some((a, b)) if f.how != How::RangeBack => text.push_str(&format!(
                "; submissions {a}..={b}, in flight at that release, have not finished: a use after free if they read it"
            )),
            Some((a, b)) => {
                text.push_str(&format!("; submissions {a}..={b}, in flight at that release, have not finished"));
            }
            None => text.push_str("; every submission in flight at that release has finished since"),
        }
    }
    if held.len() > 3 {
        text.push_str(&format!("; {} more freed ranges kept hold it", held.len() - 3));
    }
    let inside = live_containing(live, va);
    if inside.is_empty() {
        let below = live.iter().filter(|l| l.va != 0 && l.va <= va).max_by_key(|l| l.va);
        match below {
            Some(l) => text.push_str(&format!(
                "; in no live tracked allocation (nearest below: {} {:#x}+{:#x} {}, {:#x} past its end)",
                l.what,
                l.va,
                l.len,
                l.mem.word(),
                va - l.va - l.len.max(1) + 1
            )),
            None => text.push_str("; in no live tracked allocation"),
        }
    }
    for l in inside.iter().take(4) {
        let detail = if l.detail.is_empty() { String::new() } else { format!(" ({})", l.detail) };
        text.push_str(&format!(
            "; inside live {}{detail} {:#x}+{:#x} (+{:#x}), {} made in frame {}",
            l.what,
            l.va,
            l.len,
            va - l.va,
            l.mem.word(),
            l.frame
        ));
    }
    let near: Vec<String> = nearest(freed, va, 5)
        .into_iter()
        .map(|f| {
            let at = match f.distance(va) {
                0 => "holds it".to_owned(),
                d if va < f.va => format!("{d:#x} above it"),
                d => format!("{d:#x} below it"),
            };
            format!("[{at}] {}", freed_word(f, now))
        })
        .collect();
    if !near.is_empty() {
        text.push_str(&format!("; the 5 nearest freed ranges: {}", near.join(" | ")));
    }
    let recent: Vec<&Freed> =
        freed.iter().filter(|f| f.va == 0 && now.us.saturating_sub(f.us) <= 2_000_000).collect();
    if !recent.is_empty() {
        let mut big: Vec<&&Freed> = recent.iter().collect();
        big.sort_by_key(|f| std::cmp::Reverse(f.len));
        let named: Vec<String> = big
            .iter()
            .take(3)
            .map(|f| {
                let ms = now.us.saturating_sub(f.us) / 1000;
                format!("{} {:#x} bytes, {ms} ms before, {}", f.what, f.len, via_word(f.via))
            })
            .collect();
        text.push_str(&format!(
            "; objects with no card address destroyed in the last 2 s: {} (largest: {})",
            recent.len(),
            named.join(" | ")
        ));
    }
    let oldest = freed.iter().min_by_key(|f| f.seq);
    text.push_str(&format!(
        "; the ring keeps {} releases{}",
        freed.len(),
        oldest.map_or_else(String::new, |f| {
            format!(", the oldest {} ms before (frame {})", now.us.saturating_sub(f.us) / 1000, f.frame)
        })
    ));
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn freed(seq: u64, va: u64, len: u64, how: How, started: u64, finished: u64, via: Via) -> Freed {
        Freed {
            seq,
            va,
            len,
            what: "test",
            detail: "",
            how,
            made_frame: 1,
            frame: 10 + seq,
            us: seq * 1000,
            started,
            finished,
            via,
        }
    }

    fn live(va: u64, len: u64, mem: Mem) -> Live {
        Live { va, len, what: "alive", detail: "", mem, frame: 3, heap: 0 }
    }

    const NOW: Now = Now { frame: 100, us: 50_000, started: 40, finished: 38 };

    #[test]
    fn a_fault_inside_a_freed_block_names_it_newest_first() {
        let ring = [
            freed(1, 0x5bc000000, 0x100000, How::Gone(Mem::Committed), 30, 29, Via::After(30)),
            freed(2, 0x5bd000000, 0x100000, How::Gone(Mem::Committed), 31, 30, Via::Direct),
            freed(3, 0x5bc000000, 0x100000, How::RangeBack, 35, 34, Via::Direct),
        ];
        let got = containing(&ring, 0x5bc028000);
        assert_eq!(got.iter().map(|f| f.seq).collect::<Vec<_>>(), vec![3, 1]);
        assert!(containing(&ring, 0x5be000000).is_empty());
        // The end is outside, the last byte inside.
        assert!(containing(&ring, 0x5bd000000 + 0x100000).is_empty());
        assert_eq!(containing(&ring, 0x5bd000000 + 0xfffff).len(), 1);
    }

    #[test]
    fn unknown_addresses_never_match() {
        let ring = [freed(1, 0, 0x1000000, How::Gone(Mem::Texture), 1, 1, Via::Direct)];
        assert!(containing(&ring, 0x1000).is_empty());
        assert!(nearest(&ring, 0x1000, 5).is_empty());
    }

    #[test]
    fn the_nearest_are_by_distance_with_holders_first() {
        let ring = [
            freed(1, 0x10000000, 0x1000, How::RangeBack, 1, 1, Via::Direct),
            freed(2, 0x20000000, 0x1000, How::RangeBack, 1, 1, Via::Direct),
            freed(3, 0x18000000, 0x100000, How::RangeBack, 1, 1, Via::Direct),
            freed(4, 0x17ff0000, 0x1000, How::RangeBack, 1, 1, Via::Direct),
        ];
        let got: Vec<u64> = nearest(&ring, 0x18008000, 3).iter().map(|f| f.seq).collect();
        // (2 lies 0x7ff8000 above, 1 about 0x8007000 below)
        assert_eq!(got, vec![3, 4, 2]);
        assert_eq!(ring[0].distance(0x10001000), 1);
        assert_eq!(ring[0].distance(0x0fffffff), 1);
    }

    #[test]
    fn submissions_in_flight_at_the_release_that_still_run_are_named() {
        // Freed with 36..=37 in flight; 38 finished since: none runs.
        let f = freed(1, 0x1000, 0x1000, How::Gone(Mem::Committed), 37, 35, Via::Direct);
        assert_eq!(still_running(&f, NOW), None);
        // Freed with 37..=40 in flight; 38 finished: 39..=40 still run.
        let f = freed(1, 0x1000, 0x1000, How::Gone(Mem::Committed), 40, 36, Via::After(39));
        assert_eq!(still_running(&f, NOW), Some((39, 40)));
        // Nothing in flight at the release.
        let f = freed(1, 0x1000, 0x1000, How::Gone(Mem::Committed), 40, 40, Via::AtOnce);
        assert_eq!(still_running(&f, NOW), None);
    }

    #[test]
    fn live_containment_lists_the_heap_before_what_is_placed_in_it() {
        let alive = [
            live(0x50000000, 0x8000000, Mem::Heap),
            live(0x50100000, 0x100000, Mem::Placed),
            live(0x60000000, 0x1000, Mem::Committed),
            live(0, 0x1000000, Mem::Texture),
        ];
        let got: Vec<Mem> = live_containing(&alive, 0x50108000).iter().map(|l| l.mem).collect();
        assert_eq!(got, vec![Mem::Heap, Mem::Placed]);
        assert!(live_containing(&alive, 0x70000000).is_empty());
    }

    #[test]
    fn the_report_says_the_use_after_free_and_the_neighbours() {
        let ring = [
            freed(1, 0x5bc000000, 0x100000, How::Gone(Mem::Committed), 40, 37, Via::Direct),
            freed(2, 0x5bb000000, 0x100000, How::Gone(Mem::Placed), 33, 32, Via::After(33)),
            freed(3, 0, 0x400000, How::Gone(Mem::Texture), 39, 38, Via::Direct),
        ];
        let alive = [live(0x5a0000000, 0x1000, Mem::Committed)];
        let text = describe(&ring, &alive, 0x5bc028000, NOW);
        assert!(text.contains("IN FREED test 0x5bc000000+0x100000"), "{text}");
        assert!(text.contains("(+0x28000)"), "{text}");
        let uaf = "submissions 39..=40, in flight at that release, have not finished: a use after free";
        assert!(text.contains(uaf), "{text}");
        assert!(text.contains("in no live tracked allocation (nearest below: alive 0x5a0000000+0x1000"), "{text}");
        assert!(text.contains("the 5 nearest freed ranges: [holds it]"), "{text}");
        assert!(text.contains("objects with no card address destroyed in the last 2 s: 1"), "{text}");
        assert!(text.contains("the ring keeps 3 releases"), "{text}");
        let text = describe(&ring, &alive, 0x700000000, NOW);
        assert!(text.contains("in no freed range kept"), "{text}");
    }

    #[test]
    fn a_range_back_still_running_is_not_called_a_use_after_free() {
        let ring = [freed(1, 0x10000000, 0x10000, How::RangeBack, 40, 37, Via::Direct)];
        let text = describe(&ring, &[], 0x10000100, NOW);
        assert!(text.contains("have not finished"), "{text}");
        assert!(!text.contains("use after free"), "{text}");
    }

    #[test]
    fn a_tagged_drop_says_its_retirement_to_drops_under_it() {
        struct Probe(std::rc::Rc<Cell<Option<Via>>>);
        impl Drop for Probe {
            fn drop(&mut self) {
                self.0.set(Some(VIA.with(Cell::get)));
            }
        }
        let seen = std::rc::Rc::new(Cell::new(None));
        drop(Tagged::after(7, Probe(seen.clone())));
        assert_eq!(seen.get(), Some(Via::After(7)));
        assert_eq!(VIA.with(Cell::get), Via::Direct);
    }
}
