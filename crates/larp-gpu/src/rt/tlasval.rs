//! `LARP_RT_TLAS_VALIDATE` (on by default on AMD cards only, `=0` turns it off; issue #444 and #442, the AMD "device removed" with a
//! page fault inside a top-level build): a top level's build reads, for every instance, the bottom
//! level at the address the instance names (AMD's builder follows the offsets in its header), so
//! an address that is not a built bottom level in memory the card still has makes the card fault
//! at an address in no allocation. NVIDIA's builder passes over it. The switch has four parts,
//! each of which may be on alone ([`parts_from`]: `1` or `log` all of them, `log` also says the
//! first bad entries and instances; else `barriers`, `table`, `transform`, `keep` joined by commas),
//! so one build lets a run on an AMD card tell which part matters:
//!
//! - **`table`: the table at the submission.** The instance pass names a bottom level only through the
//!   table of (name, card address) made when the top level was recorded. When the top level's
//!   list is submitted every entry is checked again against the records and buffers alive then
//!   ([`verdict`]): an address not on 256 bytes; a record that ended, moved, or became a top level
//!   while its old place is a range of the title's arena (the title hands it out again); a record
//!   whose buffer is not the live block it lies in, or that runs past that buffer; one in a
//!   reserved block with no span of its bytes (not mapped); one whose bytes a later write of
//!   another record overlaps ([`overwritten`]). Such an entry's address is set to 0 in the table's
//!   upload memory (its instances get no structure: inactive), counted by why. An entry whose
//!   record ended or moved while its old place is memory the top level holds (a slab range, a
//!   block made for one structure) is kept: those bytes are still the structure.
//! - **`transform`: instances.** The instance pass makes an instance whose transform has a value that is not
//!   finite or of magnitude 1e8 or more inactive ([`PASS_BOUNDED`]; no instance the game places
//!   has one); the title's descriptions are sampled for the count ([`sample`]).
//! - **`barriers`: order.** A call with top levels never overlaps the work before it or after it: every stage
//!   before is waited for before its first top-level build (its bottom levels first, a barrier
//!   between), and every stage after waits for its builds (the scratch the title gave them is
//!   memory its later passes may use again).
//! - **`keep`: lifetime.** A bottom level's record that ends or moves keeps its memory past it,
//!   as `LARP_RT_TLAS_EXACT` does. With `table`, a bottom level that ends while the table of a
//!   submitted top level names it is counted (the title's frees racing the card).
//!
//! A line every 5 s while on (`acted (parts ...):` the parts on and each part's counts: top
//! levels checked and entries dropped, instances sampled and made inactive, build calls fenced,
//! memory kept; a warning when something bad was met), the totals in the device-removed report,
//! and the first drop of each kind said at once.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// The parts of the switch that are on (each alone, so one build lets a run tell which matters).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Parts {
    /// `barriers`: build calls with top levels fenced from the work before and after them.
    pub(crate) barriers: bool,
    /// `table`: each top level's table checked again at its submission.
    pub(crate) table: bool,
    /// `transform`: instances with a transform not finite or beyond 1e8 inactive.
    pub(crate) transform: bool,
    /// `keep`: ended or moved bottom levels keep their memory until the card is done.
    pub(crate) keep: bool,
    /// `log`: the first [`LOGGED`] bad entries and instances said each.
    pub(crate) log: bool,
}

impl Parts {
    pub(crate) const ALL: Parts = Parts { barriers: true, table: true, transform: true, keep: true, log: false };

    pub(crate) fn any(self) -> bool {
        self.barriers || self.table || self.transform || self.keep
    }

    /// The parts on, by name.
    pub(crate) fn names(self) -> String {
        let named = [(self.barriers, "barriers"), (self.table, "table"), (self.transform, "transform"), (self.keep, "keep")];
        let on: Vec<&str> = named.iter().filter(|p| p.0).map(|p| p.1).collect();
        if on.is_empty() { "none".to_owned() } else { on.join(",") }
    }
}

/// The switch's value read on a card of PCI vendor `vendor` (0: not known yet), and the words it
/// did not take. Unset or empty: every part on AMD cards (#444, #442: their builder faults where
/// NVIDIA's passes over), none on others. `0` or `off`: none. Else words joined by commas, plus
/// signs, semicolons or spaces: `1`, `on` or `all` every part; `barriers`, `table`, `transform`,
/// `keep` that part; `log` the lines (alone, or with `1`, `on` or `all`: every part too).
pub(crate) fn parts_from(value: Option<&str>, vendor: u32) -> (Parts, Vec<String>) {
    let v = value.map(|v| v.trim().to_ascii_lowercase()).unwrap_or_default();
    if v.is_empty() {
        return (if vendor == crate::vendor::AMD { Parts::ALL } else { Parts::default() }, Vec::new());
    }
    let mut p = Parts::default();
    let mut all = false;
    let mut unknown = Vec::new();
    for word in v.split([',', '+', ';', ' ']).filter(|w| !w.is_empty()) {
        match word {
            "0" | "off" => {}
            "1" | "on" | "all" => all = true,
            "log" => p.log = true,
            "barriers" => p.barriers = true,
            "table" => p.table = true,
            "transform" => p.transform = true,
            "keep" => p.keep = true,
            other => unknown.push(other.to_owned()),
        }
    }
    if all || (p.log && !p.any()) {
        p = Parts { log: p.log, ..Parts::ALL };
    }
    (p, unknown)
}

/// `LARP_RT_TLAS_VALIDATE` ([`parts_from`]), kept once the card is known (every part on AMD cards
/// unless set), said once when on.
pub(crate) fn parts() -> Parts {
    static PARTS: OnceLock<Parts> = OnceLock::new();
    if let Some(p) = PARTS.get() {
        return *p;
    }
    let value = dilih_core::env::var("LARP_RT_TLAS_VALIDATE").ok();
    let unset = value.as_deref().is_none_or(|v| v.trim().is_empty());
    let vendor = crate::vendor::vendor();
    let (parts, unknown) = parts_from(value.as_deref(), vendor);
    // (unset before the card is known: read again later, not kept)
    if unset && vendor == 0 {
        return parts;
    }
    *PARTS.get_or_init(|| {
        if !unknown.is_empty() {
            tracing::warn!(?unknown, "LARP_RT_TLAS_VALIDATE: words it does not take, left out (barriers, table, transform, keep, log, 1, 0)");
        }
        if parts.any() {
            tracing::warn!(
                parts = parts.names(),
                log = parts.log,
                amd_default = unset,
                "host ray tracing: LARP_RT_TLAS_VALIDATE (every part by default on AMD cards, =0 turns it off): barriers, top-level \
                 builds fenced from the work around them; table, every top level's table of bottom levels checked again at its \
                 submission (unaligned, ended, moved, no live buffer, past its buffer, unmapped, overwritten entries get no \
                 structure); transform, instances with a transform not finite or beyond 1e8 inactive; keep, ended or moved \
                 bottom levels' memory kept until the card is done; an acted: line every 5 s"
            );
        }
        parts
    })
}

/// Any part on.
pub(crate) fn on() -> bool {
    parts().any()
}

pub(crate) fn table_on() -> bool {
    parts().table
}

pub(crate) fn keep_on() -> bool {
    parts().keep
}

fn logging() -> bool {
    parts().log
}

/// The instance pass's flag for the `transform` part (bit 1; bit 0 is `LARP_RT_BLAS_VALID`'s): an instance
/// with a transform value not finite or of magnitude 1e8 ([`LIMIT_BITS`]) or more names no structure.
pub(crate) const PASS_BOUNDED: u32 = 2;

/// The largest magnitude a transform value of an active instance may have (1e8, as f32 bits
/// 0x4CBEBC20; the instance pass compares the bits without the sign). No instance the game places
/// is near it; a builder bounding an instance with a larger one may overflow to infinity.
pub(crate) const LIMIT_BITS: u32 = 0x4CBE_BC20;

/// Why an entry of a top level's table names no structure at the submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Its address is not on 256 bytes (D3D12's alignment of a structure).
    Unaligned,
    /// Its record ended, and its place is a range of the title's arena.
    Ended,
    /// Its name is a top level now, at the same place.
    Top,
    /// Its record moved, and its old place is a range of the title's arena.
    Moved,
    /// Its record's buffer is not the live block its address lies in.
    NoBuffer,
    /// It runs past its block's buffer or its slab range.
    PastBuffer,
    /// It lies in a reserved block with no span of its bytes (not mapped for it).
    Unmapped,
    /// A later write of another record overlaps its bytes.
    Overwritten,
}

impl Why {
    pub(crate) const ALL: [Why; 8] =
        [Why::Unaligned, Why::Ended, Why::Top, Why::Moved, Why::NoBuffer, Why::PastBuffer, Why::Unmapped, Why::Overwritten];

    fn index(self) -> usize {
        Why::ALL.iter().position(|w| *w == self).unwrap_or(0)
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Why::Unaligned => "unaligned",
            Why::Ended => "ended",
            Why::Top => "now a top level",
            Why::Moved => "moved",
            Why::NoBuffer => "no live buffer",
            Why::PastBuffer => "past its buffer",
            Why::Unmapped => "unmapped",
            Why::Overwritten => "overwritten",
        }
    }
}

/// What a checked entry keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Keep {
    /// No structure named (address 0): nothing to check.
    Empty,
    /// The record's place as it stands.
    Current,
    /// Its record ended; its place is memory the top level holds.
    EndedHeld,
    /// Its record moved; its old place is memory the top level holds.
    MovedHeld,
}

/// A record of [`super::MAP`] as [`verdict`] reads it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RecView {
    pub(crate) gpu: u64,
    pub(crate) size: u64,
    pub(crate) top: bool,
    /// Its range of a slab (card address, bytes); `None` for one in a block.
    pub(crate) lease: Option<(u64, u64)>,
    /// Its buffer (the raw interface pointer).
    pub(crate) resource: usize,
    /// It holds a span of its bytes in a reserved block.
    pub(crate) spanned: bool,
    /// A later write of another record overlaps it ([`overwritten`]).
    pub(crate) overwritten: bool,
}

/// A live block of the title's structure memory as [`verdict`] reads it.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BlockView {
    pub(crate) base: u64,
    /// Its buffer's bytes.
    pub(crate) width: u64,
    pub(crate) resource: usize,
    pub(crate) reserved: bool,
    /// The title's arena lies over it (its ranges are handed out again).
    pub(crate) arena: bool,
}

/// The block of `blocks` (by base, in order) whose buffer holds card address `gpu`.
pub(crate) fn block_at(blocks: &[BlockView], gpu: u64) -> Option<&BlockView> {
    let i = blocks.partition_point(|b| b.base <= gpu);
    let b = blocks.get(i.checked_sub(1)?)?;
    (gpu < b.base.saturating_add(b.width)).then_some(b)
}

/// What a top level's entry naming card address `gpu` keeps when its list is submitted: the
/// record now at the entry's name (`rec`, `None` once it ended) and the live block `gpu` lies in.
pub(crate) fn verdict(gpu: u64, rec: Option<&RecView>, block: Option<&BlockView>) -> Result<Keep, Why> {
    if gpu == 0 {
        return Ok(Keep::Empty);
    }
    if !gpu.is_multiple_of(256) {
        return Err(Why::Unaligned);
    }
    // (a place in the arena is the title's to hand out again: no hold keeps its bytes)
    let in_arena = block.is_some_and(|b| b.arena);
    let Some(r) = rec else {
        return if in_arena { Err(Why::Ended) } else { Ok(Keep::EndedHeld) };
    };
    if r.gpu != gpu {
        return if in_arena { Err(Why::Moved) } else { Ok(Keep::MovedHeld) };
    }
    if r.top {
        return Err(Why::Top);
    }
    match r.lease {
        Some((at, len)) => {
            if gpu < at || gpu - at + r.size > len {
                return Err(Why::PastBuffer);
            }
        }
        None => {
            let Some(b) = block.filter(|b| b.resource == r.resource) else { return Err(Why::NoBuffer) };
            if gpu.saturating_add(r.size) > b.base.saturating_add(b.width) {
                return Err(Why::PastBuffer);
            }
            if b.reserved && !r.spanned {
                return Err(Why::Unmapped);
            }
        }
    }
    if r.overwritten {
        return Err(Why::Overwritten);
    }
    Ok(Keep::Current)
}

/// A record's bytes for [`overwritten`]: start, end, its write's number, its name, and its slab
/// range's address (0 for none: records of one slab range are one structure kept under several
/// names, `LARP_RT_STRUCT_CACHE`).
pub(crate) type Extent = (u64, u64, u64, u64, u64);

/// The names of the records whose bytes a later write (a higher number) of another record
/// overlaps. `extents` is sorted here.
pub(crate) fn overwritten(extents: &mut [Extent]) -> HashSet<u64> {
    extents.sort_unstable_by_key(|e| (e.0, e.2));
    let mut out = HashSet::new();
    // (the extents begun so far whose end is past the current start)
    let mut open: Vec<Extent> = Vec::new();
    for &e in extents.iter() {
        if e.1 <= e.0 {
            continue;
        }
        open.retain(|o| o.1 > e.0);
        for o in &open {
            if o.4 != 0 && o.4 == e.4 {
                continue;
            }
            let older = if o.2 < e.2 { o.3 } else { e.3 };
            out.insert(older);
        }
        open.push(e);
    }
    out
}

/// Whether the 64-byte instance description `d` names a bottom level with a transform value not
/// finite or of magnitude 1e8 or more (as the instance pass tests it).
pub(crate) fn transform_bad(d: &[u32; 16]) -> bool {
    (d[14] != 0 || d[15] != 0) && d[..12].iter().any(|&w| w & 0x7FFF_FFFF >= LIMIT_BITS)
}

// ---- counts ----

const C_TOPS: usize = 0;
const C_ENTRIES: usize = 1;
const C_DROPPED: usize = 2;
const C_WHY: usize = 3;
const C_ENDED_HELD: usize = C_WHY + Why::ALL.len();
const C_MOVED_HELD: usize = C_ENDED_HELD + 1;
const C_NAMING: usize = C_MOVED_HELD + 1;
const C_UNREAD: usize = C_NAMING + 1;
const C_SAMPLED: usize = C_UNREAD + 1;
const C_BAD_TRANSFORMS: usize = C_SAMPLED + 1;
const C_ENDED_IN_FLIGHT: usize = C_BAD_TRANSFORMS + 1;
const C_FENCED: usize = C_ENDED_IN_FLIGHT + 1;
const C_KEPT: usize = C_FENCED + 1;
const COUNTS: usize = C_KEPT + 1;

/// Since the last line, and since the start.
static C: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static TOTAL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

fn add(i: usize, n: u64) {
    if n != 0 {
        C[i].fetch_add(n, Ordering::Relaxed);
        TOTAL[i].fetch_add(n, Ordering::Relaxed);
    }
}

/// Lines a kind of `log` line says at most.
const LOGGED: u32 = 32;

/// Whether one more line of a kind counted by `said` may be said.
fn may_say(said: &AtomicU32, most: u32) -> bool {
    said.fetch_add(1, Ordering::Relaxed) < most
}

/// One entry of a submission's table checked and dropped: its index, name, address, why.
pub(crate) type Dropped = (u32, u64, u64, Why);

/// A submission's table checked: `entries` entries, those `dropped`, those kept held
/// (`ended_held`, `moved_held`); the title's descriptions (`instances`: title address, count) for
/// the count of instances naming a dropped entry.
pub(crate) fn checked(entries: usize, dropped: &[Dropped], ended_held: u64, moved_held: u64, instances: Option<(u64, u32)>) {
    add(C_TOPS, 1);
    add(C_ENTRIES, entries as u64);
    add(C_ENDED_HELD, ended_held);
    add(C_MOVED_HELD, moved_held);
    if dropped.is_empty() {
        return;
    }
    add(C_DROPPED, dropped.len() as u64);
    static FIRST: [AtomicU32; 8] = [const { AtomicU32::new(0) }; 8];
    static SAID: AtomicU32 = AtomicU32::new(0);
    for &(index, name, gpu, why) in dropped {
        add(C_WHY + why.index(), 1);
        // (the first of each kind said at once: a crash may come before the next line)
        if FIRST[why.index()].fetch_add(1, Ordering::Relaxed) == 0 || (logging() && may_say(&SAID, LOGGED)) {
            tracing::warn!(
                entry = index,
                name = format_args!("{name:#x}"),
                at = format_args!("{gpu:#x}"),
                why = why.name(),
                "host ray tracing: LARP_RT_TLAS_VALIDATE acted: a top level's entry names no structure at its submission"
            );
        }
    }
    let mut names: Vec<(u64, Why)> = dropped.iter().map(|d| (d.1, d.3)).collect();
    names.sort_unstable_by_key(|n| n.0);
    names.dedup_by_key(|n| n.0);
    let Some(descs) = instances.and_then(|(at, count)| read_instances(at, count)) else {
        add(C_UNREAD, 1);
        return;
    };
    static SAID_INSTANCES: AtomicU32 = AtomicU32::new(0);
    let mut naming = 0;
    for (i, d) in descs.iter().enumerate() {
        let name = u64::from(d[14]) | u64::from(d[15]) << 32;
        if name == 0 {
            continue;
        }
        if let Ok(k) = names.binary_search_by_key(&name, |n| n.0) {
            naming += 1;
            if logging() && may_say(&SAID_INSTANCES, LOGGED) {
                tracing::warn!(
                    instance = i,
                    name = format_args!("{name:#x}"),
                    why = names[k].1.name(),
                    "host ray tracing: LARP_RT_TLAS_VALIDATE acted: an instance names a dropped entry (inactive)"
                );
            }
        }
    }
    add(C_NAMING, naming);
}

/// The title's instance descriptions at `at`, `count` of them (at most 65536), as title memory
/// holds them now; `None` where not readable.
fn read_instances(at: u64, count: u32) -> Option<Vec<[u32; 16]>> {
    if at == 0 || count == 0 {
        return None;
    }
    let mut d = vec![[0u32; 16]; count.min(1 << 16) as usize];
    // SAFETY: plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<u8>(), d.len() * 64) };
    crate::host::read_title(at as *const u8, bytes).then_some(d)
}

/// The next time (µs, `crate::host::now_us`) a top level's instances are sampled.
static NEXT_SAMPLE: AtomicU64 = AtomicU64::new(0);
/// At most one sample this often (µs).
const SAMPLE_US: u64 = 100_000;

/// A top level being recorded (`instances`: the title's descriptions, title address and count):
/// at most every [`SAMPLE_US`], its instances counted, and those with a transform the instance
/// pass makes inactive ([`transform_bad`]; the first said with `log`).
pub(crate) fn sample(instances: Option<(u64, u32)>) {
    let now = crate::host::now_us();
    let next = NEXT_SAMPLE.load(Ordering::Relaxed);
    if now < next || NEXT_SAMPLE.compare_exchange(next, now + SAMPLE_US, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let Some(descs) = instances.and_then(|(at, count)| read_instances(at, count)) else { return };
    add(C_SAMPLED, descs.len() as u64);
    static FIRST: AtomicU32 = AtomicU32::new(0);
    static SAID: AtomicU32 = AtomicU32::new(0);
    let mut bad = 0;
    for (i, d) in descs.iter().enumerate().filter(|(_, d)| transform_bad(d)) {
        bad += 1;
        if FIRST.fetch_add(1, Ordering::Relaxed) == 0 || (logging() && may_say(&SAID, LOGGED)) {
            let name = u64::from(d[14]) | u64::from(d[15]) << 32;
            let value = d[..12].iter().find(|&&w| w & 0x7FFF_FFFF >= LIMIT_BITS).map_or(0.0, |&w| f32::from_bits(w));
            tracing::warn!(
                instance = i,
                name = format_args!("{name:#x}"),
                value,
                "host ray tracing: LARP_RT_TLAS_VALIDATE acted: an instance's transform is not finite or beyond 1e8 (inactive)"
            );
        }
    }
    add(C_BAD_TRANSFORMS, bad);
}

/// A build call with top levels was fenced from the work around it.
pub(crate) fn fenced() {
    add(C_FENCED, 1);
}

/// An ended or moved bottom level's memory was kept past its record.
pub(crate) fn kept() {
    add(C_KEPT, 1);
}

// ---- top levels in flight ----

/// The tables of top levels submitted whose lists are not reset yet (the token the list holds
/// alive): what a bottom level that ends now may still be read by.
type Flight = (Weak<()>, Arc<super::Live>);
static FLIGHTS: Mutex<Vec<Flight>> = Mutex::new(Vec::new());
/// The most tables kept (the oldest go first).
const FLIGHTS_MOST: usize = 256;

/// A top level's list was submitted with the table `live`; `token` lives until the list is reset.
pub(super) fn flying(token: Weak<()>, live: Arc<super::Live>) {
    let gone: Vec<Flight> = {
        let mut f = FLIGHTS.lock().unwrap_or_else(|e| e.into_inner());
        let mut gone: Vec<Flight> = Vec::new();
        f.retain(|e| {
            let alive = e.0.strong_count() > 0;
            if !alive {
                gone.push(e.clone());
            }
            alive
        });
        if f.len() >= FLIGHTS_MOST {
            let over = f.len() + 1 - FLIGHTS_MOST;
            gone.extend(f.drain(..over));
        }
        f.push((token, live));
        gone
    };
    // (dropped with no lock of this module held)
    drop(gone);
}

/// The bottom level named `name` ended (its record left the map): counted when a top level
/// submitted and not yet done may still name it (the first said with `log`). Called under the
/// map's lock: takes only this module's.
pub(crate) fn ended(name: u64) {
    let hit = {
        let f = FLIGHTS.lock().unwrap_or_else(|e| e.into_inner());
        f.iter().filter(|e| e.0.strong_count() > 0).any(|e| names_sorted(&e.1.table, name))
    };
    if hit {
        add(C_ENDED_IN_FLIGHT, 1);
        static SAID: AtomicU32 = AtomicU32::new(0);
        if logging() && may_say(&SAID, LOGGED) {
            tracing::warn!(
                name = format_args!("{name:#x}"),
                "host ray tracing: LARP_RT_TLAS_VALIDATE: a bottom level ended while a submitted top level naming it may still run"
            );
        }
    }
}

/// Whether the table `pairs` (name, address, in the order of the names) has an entry for `name`
/// that names a structure.
fn names_sorted(pairs: &[u64], name: u64) -> bool {
    let (mut lo, mut hi) = (0usize, pairs.len() / 2);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if pairs[2 * mid] < name {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo < pairs.len() / 2 && pairs[2 * lo] == name && pairs[2 * lo + 1] != 0
}

// ---- lines ----

/// The counts `c` as the line says them.
fn said(c: &[u64]) -> String {
    let whys: Vec<String> = Why::ALL.iter().map(|w| format!("{} {}", w.name(), c[C_WHY + w.index()])).collect();
    format!(
        "top levels checked at their submission {} ({} entries); entries dropped {} ({}); kept, their memory held: ended {}, \
         moved {}; instances naming a dropped entry {} (submissions not readable {}); instances sampled {}, with a \
         transform not finite or beyond 1e8 {} (inactive); bottom levels ended while the table of a submitted top level \
         whose list is not done names them {}; build calls with top levels fenced {}; ended or moved bottom levels' memory kept {}",
        c[C_TOPS],
        c[C_ENTRIES],
        c[C_DROPPED],
        whys.join(", "),
        c[C_ENDED_HELD],
        c[C_MOVED_HELD],
        c[C_NAMING],
        c[C_UNREAD],
        c[C_SAMPLED],
        c[C_BAD_TRANSFORMS],
        c[C_ENDED_IN_FLIGHT],
        c[C_FENCED],
        c[C_KEPT],
    )
}

/// Whether counts `c` show it acted on something bad.
fn fired(c: &[u64]) -> bool {
    [C_DROPPED, C_BAD_TRANSFORMS, C_ENDED_IN_FLIGHT].iter().any(|&i| c[i] != 0)
}

/// Every 5 s while on: the counts since the last line (`acted:`), a warning when it acted on
/// something bad (the minimal log keeps both once the world runs).
pub(crate) fn log() {
    if !on() {
        return;
    }
    let c: Vec<u64> = C.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
    if c.iter().all(|&n| n == 0) {
        return;
    }
    let line = format!("LARP_RT_TLAS_VALIDATE acted (parts {}): in the last 5 s {}", parts().names(), said(&c));
    if fired(&c) {
        tracing::warn!("{line}");
    } else {
        tracing::info!("{line}");
    }
}

/// For the device-removed report: the counts since the start (empty with the switch off).
pub(crate) fn report() -> String {
    if !on() {
        return String::new();
    }
    let c: Vec<u64> = TOTAL.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    format!("; LARP_RT_TLAS_VALIDATE (parts {}) since the start: {}", parts().names(), said(&c))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARENA: BlockView = BlockView { base: 0x10_0000, width: 0x10_0000, resource: 7, reserved: true, arena: true };
    const WHOLE: BlockView = BlockView { base: 0x40_0000, width: 0x1000, resource: 9, reserved: false, arena: false };

    fn rec(gpu: u64, size: u64) -> RecView {
        RecView { gpu, size, top: false, lease: None, resource: 7, spanned: true, overwritten: false }
    }

    #[test]
    fn the_switch_reads_parts_log_and_off() {
        use crate::vendor::{AMD, INTEL, NVIDIA};
        let p = |v: Option<&str>, vendor: u32| parts_from(v, vendor).0;
        let all = Parts::ALL;
        let logged = Parts { log: true, ..Parts::ALL };
        for v in [NVIDIA, AMD, INTEL, 0] {
            assert_eq!(p(Some("0"), v), Parts::default());
            assert_eq!(p(Some(" off "), v), Parts::default());
            assert_eq!(p(Some("1"), v), all);
            assert_eq!(p(Some("ON"), v), all);
            assert_eq!(p(Some(" Log"), v), logged);
            assert_eq!(p(Some("1,log"), v), logged);
        }
        // (unset: every part on AMD cards alone)
        assert_eq!(p(None, AMD), all);
        assert_eq!(p(Some(" "), AMD), all);
        assert_eq!(p(None, NVIDIA), Parts::default());
        assert_eq!(p(None, INTEL), Parts::default());
        assert_eq!(p(None, 0), Parts::default());
        // (each part alone, and combined)
        assert_eq!(p(Some("barriers"), NVIDIA), Parts { barriers: true, ..Parts::default() });
        assert_eq!(p(Some("table"), AMD), Parts { table: true, ..Parts::default() });
        assert_eq!(p(Some("transform"), AMD), Parts { transform: true, ..Parts::default() });
        assert_eq!(p(Some("keep"), AMD), Parts { keep: true, ..Parts::default() });
        assert_eq!(p(Some("Barriers, keep"), AMD), Parts { barriers: true, keep: true, ..Parts::default() });
        assert_eq!(p(Some("table+log"), AMD), Parts { table: true, log: true, ..Parts::default() });
        assert_eq!(p(Some("barriers,keep"), AMD).names(), "barriers,keep");
        assert_eq!(Parts::default().names(), "none");
        // (other words left out, said)
        let (q, unknown) = parts_from(Some("table,yes please"), AMD);
        assert_eq!(q, Parts { table: true, ..Parts::default() });
        assert_eq!(unknown, vec!["yes".to_owned(), "please".to_owned()]);
        assert!(!p(Some("yes"), AMD).any());
    }

    #[test]
    fn a_sound_entry_is_kept_as_it_stands() {
        let r = rec(0x10_0100, 0x400);
        assert_eq!(verdict(0x10_0100, Some(&r), Some(&ARENA)), Ok(Keep::Current));
        assert_eq!(verdict(0, None, None), Ok(Keep::Empty));
    }

    #[test]
    fn an_unaligned_address_is_dropped() {
        let r = rec(0x10_0180, 0x100);
        assert_eq!(verdict(0x10_0180, Some(&r), Some(&ARENA)), Err(Why::Unaligned));
    }

    #[test]
    fn an_ended_or_moved_record_is_dropped_in_the_arena_and_kept_where_its_memory_is_held() {
        assert_eq!(verdict(0x10_0100, None, Some(&ARENA)), Err(Why::Ended));
        assert_eq!(verdict(0x40_0000, None, Some(&WHOLE)), Ok(Keep::EndedHeld));
        // (a slab range: in no block)
        assert_eq!(verdict(0x900_0000, None, None), Ok(Keep::EndedHeld));
        let moved = rec(0x10_2000, 0x100);
        assert_eq!(verdict(0x10_0100, Some(&moved), Some(&ARENA)), Err(Why::Moved));
        let mut leased = moved;
        leased.lease = Some((0x900_1000, 0x1000));
        leased.gpu = 0x900_1000;
        assert_eq!(verdict(0x900_0000, Some(&leased), None), Ok(Keep::MovedHeld));
    }

    #[test]
    fn a_name_that_is_a_top_level_now_is_dropped() {
        let mut r = rec(0x10_0100, 0x400);
        r.top = true;
        assert_eq!(verdict(0x10_0100, Some(&r), Some(&ARENA)), Err(Why::Top));
    }

    #[test]
    fn the_buffer_must_be_the_live_block_and_hold_the_whole_structure() {
        let mut other = rec(0x10_0100, 0x400);
        other.resource = 8;
        assert_eq!(verdict(0x10_0100, Some(&other), Some(&ARENA)), Err(Why::NoBuffer));
        assert_eq!(verdict(0x10_0100, Some(&rec(0x10_0100, 0x400)), None), Err(Why::NoBuffer));
        let long = rec(0x1F_FF00, 0x200);
        assert_eq!(verdict(0x1F_FF00, Some(&long), Some(&ARENA)), Err(Why::PastBuffer));
        let mut leased = rec(0x900_1100, 0x100);
        leased.lease = Some((0x900_1000, 0x180));
        assert_eq!(verdict(0x900_1100, Some(&leased), None), Err(Why::PastBuffer));
        leased.lease = Some((0x900_1000, 0x200));
        assert_eq!(verdict(0x900_1100, Some(&leased), None), Ok(Keep::Current));
    }

    #[test]
    fn a_reserved_block_needs_the_structures_span() {
        let mut r = rec(0x10_0100, 0x400);
        r.spanned = false;
        assert_eq!(verdict(0x10_0100, Some(&r), Some(&ARENA)), Err(Why::Unmapped));
        let mut whole = r;
        whole.resource = 9;
        whole.gpu = 0x40_0000;
        whole.size = 0x800;
        assert_eq!(verdict(0x40_0000, Some(&whole), Some(&WHOLE)), Ok(Keep::Current));
    }

    #[test]
    fn an_overwritten_record_is_dropped() {
        let mut r = rec(0x10_0100, 0x400);
        r.overwritten = true;
        assert_eq!(verdict(0x10_0100, Some(&r), Some(&ARENA)), Err(Why::Overwritten));
    }

    #[test]
    fn the_block_of_an_address_is_found_by_its_buffer() {
        let blocks = [ARENA, WHOLE];
        assert_eq!(block_at(&blocks, 0x10_0000).map(|b| b.resource), Some(7));
        assert_eq!(block_at(&blocks, 0x1F_FFFF).map(|b| b.resource), Some(7));
        assert!(block_at(&blocks, 0x20_0000).is_none());
        assert_eq!(block_at(&blocks, 0x40_0FFF).map(|b| b.resource), Some(9));
        assert!(block_at(&blocks, 0x40_1000).is_none());
        assert!(block_at(&blocks, 0xF_FFFF).is_none());
    }

    #[test]
    fn the_older_of_two_overlapping_records_is_overwritten() {
        let mut e = vec![
            (0x1000, 0x1400, 5, 0xa, 0),
            (0x1400, 0x1800, 1, 0xb, 0),
            // (written after 0xa, over its end)
            (0x1300, 0x1500, 9, 0xc, 0),
            (0x2000, 0x2100, 2, 0xd, 0),
            // (one structure under two names: not overwritten)
            (0x3000, 0x3100, 3, 0xe, 0x3000),
            (0x3000, 0x3100, 4, 0xf, 0x3000),
            // (empty)
            (0x2000, 0x2000, 8, 0x10, 0),
        ];
        let o = overwritten(&mut e);
        let mut names: Vec<u64> = o.into_iter().collect();
        names.sort_unstable();
        assert_eq!(names, vec![0xa, 0xb]);
    }

    #[test]
    fn records_side_by_side_do_not_overlap() {
        let mut e: Vec<Extent> = (0..100).map(|i| (0x1000 + i * 0x100, 0x1100 + i * 0x100, 100 - i, i, 0)).collect();
        assert!(overwritten(&mut e).is_empty());
    }

    #[test]
    fn transforms_not_finite_or_beyond_the_limit_are_bad_for_named_instances_only() {
        let desc = |x: f32, name: u64| {
            let mut d = [0u32; 16];
            d[0] = 1.0f32.to_bits();
            d[3] = x.to_bits();
            d[14] = name as u32;
            d[15] = (name >> 32) as u32;
            d
        };
        assert!(!transform_bad(&desc(-12_000.5, 0x1_0000_0100)));
        assert!(!transform_bad(&desc(9.9e7, 0x100)));
        assert!(transform_bad(&desc(1e8, 0x100)));
        assert!(transform_bad(&desc(-3e9, 0x100)));
        assert!(transform_bad(&desc(f32::NAN, 0x100)));
        assert!(transform_bad(&desc(f32::NEG_INFINITY, 0x100)));
        assert!(!transform_bad(&desc(f32::NAN, 0)));
        assert_eq!(f32::from_bits(LIMIT_BITS), 1e8);
    }

    #[test]
    fn a_table_names_only_its_entries_with_an_address() {
        let pairs = [0x100, 0x5000, 0x200, 0, 0x300, 0x6000];
        assert!(names_sorted(&pairs, 0x100) && names_sorted(&pairs, 0x300));
        assert!(!names_sorted(&pairs, 0x200) && !names_sorted(&pairs, 0x250) && !names_sorted(&pairs, 0x400));
    }

    #[test]
    fn the_line_warns_only_when_it_acted_on_something_bad() {
        let mut c = vec![0u64; COUNTS];
        c[C_TOPS] = 40;
        c[C_ENTRIES] = 4000;
        c[C_ENDED_HELD] = 3;
        c[C_FENCED] = 40;
        assert!(!fired(&c));
        c[C_DROPPED] = 1;
        c[C_WHY + Why::Overwritten.index()] = 1;
        assert!(fired(&c));
        assert!(said(&c).contains("overwritten 1"));
    }
}
