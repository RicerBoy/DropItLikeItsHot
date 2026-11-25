//! Split memory mode, stage 2: shaders report exactly what they write
//! (`VICTORY_DIRTY_BITMAP=1`, off by default; umbrella #48).
//!
//! Without it, after a submission the thread that copies back compares
//! every byte its lists declared written ([`crate::shadow::Shadow::gpu_writes`])
//! with the snapshot taken before (~110 MB in ~330 ranges a frame in the
//! world, ~40 ms of that thread), and only then knows the few pieces the
//! card changed. With it, the translator makes every store and atomic
//! operation through an unordered buffer view of the view heap also mark
//! the 64 KiB title pages it writes (`victory_shader::emit::SLOT_DIRTY`):
//!
//! - each host view heap keeps a dirty table, two dwords per slot, from the
//!   view the slot holds ([`entry`]): the title page of the view's first
//!   byte, its offset in the page and the bytes per element. Every write of
//!   a slot first makes it [`DIRTY_NONE`] (`HostHeap::cpu`), so a slot
//!   whose entry the host did not write says "unknown", never another
//!   view's page;
//! - each host list that binds a marking shader takes a bitmap from a pool
//!   ([`bind`]): a dword set by stores through unknown slots, a summary of
//!   a bit per 1024 pages, and a bit per page of title memory below
//!   128 GiB;
//! - lists declare what such shaders write as marked ([`Step::GpuWrite`]'s
//!   flag, `crate::draw`); when a submission lands with the relay, its
//!   lists' bitmaps are read and cleared ([`Landing`]) and of the declared
//!   ranges only the marked pages are compared ([`to_compare`]), except
//!   where some list of the landing declared the range unmarked (root
//!   views, title memory by address, our own work), which is compared
//!   whole as before.
//!
//! Whenever the marks cannot be trusted the landing compares everything,
//! as without the switch: a store through an unknown slot, a page past
//! the bitmap, a list sent again before it was reset, a bitmap that could
//! not be had. The snapshot is still taken before the submission, so the
//! merge of what the card changed stays byte-exact; dropping the snapshot
//! for marked pages is the next step (it needs the title's first write to
//! a page in flight saved by the guard, as upstream Marvisak cd94d353
//! does).
//!
//! [`Step::GpuWrite`]: crate::host
//! [`DIRTY_NONE`]: victory_shader::emit::DIRTY_NONE

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::emit::{
    DIRTY_BITS_AT, DIRTY_DROP, DIRTY_DWORDS, DIRTY_GROUP_PAGES, DIRTY_NONE, DIRTY_PAGE_SHIFT,
    DIRTY_PAGES, DIRTY_SUMMARY_AT,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, ID3D12GraphicsCommandList, ID3D12Resource,
};

use crate::host::host;

// The phase of an entry has 16 bits.
const _: () = assert!(DIRTY_PAGE_SHIFT <= 16);
// The summary fits between the flag and the page bits.
const _: () = assert!(DIRTY_SUMMARY_AT + DIRTY_PAGES / DIRTY_GROUP_PAGES / 32 <= DIRTY_BITS_AT);

/// Bytes of a dirty page.
pub(crate) const PAGE: usize = 1 << DIRTY_PAGE_SHIFT;

/// Whether shaders mark the pages they write and landings compare only
/// those (`VICTORY_DIRTY_BITMAP=1`): the translator's own switch, so both
/// sides agree.
pub(crate) fn on() -> bool {
    victory_shader::emit::dirty_marks()
}

/// The dirty table entry (`victory_shader::emit::SLOT_DIRTY`) of an
/// unordered buffer view of title memory `[address, address + len)` with
/// `element` bytes per element: its first byte's page, and that byte's
/// offset in the page with the element size above it. A view that reaches
/// the bitmap's last page or past it is unknown ([`DIRTY_NONE`]): stores
/// through it make the landing compare everything.
pub(crate) fn entry(address: u64, len: u64, element: u32) -> [u32; 2] {
    let last = address.saturating_add(len.max(1) - 1) >> DIRTY_PAGE_SHIFT;
    if last >= u64::from(DIRTY_PAGES - 1) {
        return [DIRTY_NONE, u32::MAX];
    }
    let phase = (address & (PAGE as u64 - 1)) as u32;
    [
        (address >> DIRTY_PAGE_SHIFT) as u32,
        phase | element.min(0xFFFF) << 16,
    ]
}

/// The entry of a slot that holds no unordered buffer view: stores through
/// it go nowhere.
pub(crate) const DROP: [u32; 2] = [DIRTY_DROP, 0];

/// A list's bitmap: the shaders mark `card` (the card's memory: their
/// loads and atomics stay off PCIe), the list's close copies it into
/// `buffer` (a read back, mapped as `data`) and clears it ([`close`]);
/// `gpu` is `card`'s address.
pub(crate) struct Bitmap {
    buffer: ID3D12Resource,
    card: ID3D12Resource,
    data: *mut u32,
    gpu: u64,
}

// SAFETY: D3D12 resources are free-threaded; the mapping is read and
// cleared only by the list's owner once the card is done with it.
unsafe impl Send for Bitmap {}

impl Bitmap {
    fn new() -> Option<Bitmap> {
        let bytes = u64::from(DIRTY_DWORDS) * 4;
        let host = host()?;
        // Without the clears' source no close could read the marks: no
        // bitmap (the landings compare everything).
        zeroes()?;
        // Made zeroed, and cleared again by every close.
        let card = host.uav_buffer(bytes)?;
        let buffer = host.read_back_buffer(bytes)?;
        crate::host::name(&card, || "dirty pages of a list".to_owned());
        crate::host::name(&buffer, || "dirty pages of a list, read back".to_owned());
        let mut data = std::ptr::null_mut();
        // SAFETY: a read back mapped for good (read only after the
        // submissions that copy into it have finished); live buffers.
        let gpu = unsafe {
            buffer.Map(0, None, Some(&mut data)).ok()?;
            std::ptr::write_bytes(data.cast::<u8>(), 0, bytes as usize);
            card.GetGPUVirtualAddress()
        };
        BITMAPS.fetch_add(1, Ordering::Relaxed);
        Some(Bitmap {
            buffer,
            card,
            data: data.cast(),
            gpu,
        })
    }

    /// Reads and clears the bits (the card is done with them), appending
    /// the marked pages to `pages`. False if they cannot be trusted.
    fn take(&mut self, pages: &mut Vec<u32>) -> bool {
        // SAFETY: the mapping holds `DIRTY_DWORDS` dwords, and nothing else
        // touches it now.
        let words = unsafe { std::slice::from_raw_parts_mut(self.data, DIRTY_DWORDS as usize) };
        take_bits(words, pages)
    }
}

/// [`Bitmap::take`] on its dwords: the flag, then the page words of every
/// group the summary marks (a page's bit is set only with its group's: the
/// marking code sets them in that order). False if a store went through an
/// unknown slot or a page landed in the last one (past the bitmap).
fn take_bits(words: &mut [u32], pages: &mut Vec<u32>) -> bool {
    let mut trusted = std::mem::take(&mut words[0]) == 0;
    let groups = (DIRTY_PAGES / DIRTY_GROUP_PAGES) as usize;
    let per_group = (DIRTY_GROUP_PAGES / 32) as usize;
    for s in 0..groups / 32 {
        let mut summary = std::mem::take(&mut words[DIRTY_SUMMARY_AT as usize + s]);
        while summary != 0 {
            let group = s * 32 + summary.trailing_zeros() as usize;
            summary &= summary - 1;
            let first = DIRTY_BITS_AT as usize + group * per_group;
            for w in first..first + per_group {
                let mut bits = std::mem::take(&mut words[w]);
                while bits != 0 {
                    let page = ((w - DIRTY_BITS_AT as usize) * 32) as u32 + bits.trailing_zeros();
                    bits &= bits - 1;
                    if page == DIRTY_PAGES - 1 {
                        trusted = false;
                    } else {
                        pages.push(page);
                    }
                }
            }
        }
    }
    trusted
}

/// Idle bitmaps.
static POOL: Mutex<Vec<Bitmap>> = Mutex::new(Vec::new());
/// Bitmaps kept idle at most (256 KiB each).
const POOL_MOST: usize = 256;

fn give_back(mut bitmap: Bitmap) {
    let mut scratch = Vec::new();
    bitmap.take(&mut scratch);
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.len() < POOL_MOST {
        pool.push(bitmap);
    } else {
        BITMAPS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Where a list's marks stand.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    /// No marking shader bound since the list was reset.
    #[default]
    Unbound,
    /// A bitmap bound, not yet read.
    Bound,
    /// Read when its submission landed: a later landing of the same
    /// recording (sent again before a reset) finds its marks gone.
    Spent,
    /// No bitmap could be had: the shaders mark a sink.
    Lost,
}

/// A host list's marks ([`bind`], [`take`]): its bitmap and its state.
#[derive(Default)]
pub(crate) struct ListMarks {
    bitmap: Option<Bitmap>,
    state: State,
}

impl ListMarks {
    /// The list was reset: its bitmap, cleared, goes back to the pool.
    pub(crate) fn reset(&mut self) {
        if let Some(bitmap) = self.bitmap.take() {
            give_back(bitmap);
        }
        self.state = State::Unbound;
    }
}

impl Drop for ListMarks {
    fn drop(&mut self) {
        self.reset();
    }
}

/// A buffer every list that could not have a bitmap marks, never read.
fn sink() -> Option<u64> {
    static SINK: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SINK.get_or_init(|| {
        let b = Bitmap::new()?;
        let gpu = b.gpu;
        // Kept for good.
        std::mem::forget(b);
        Some(gpu)
    })
}

/// The GPU address of the bitmap the marking shaders of the list whose
/// marks are `marks` write (taken from the pool on first use since the
/// list was reset); the list must keep `keep`'s resource. None if not even
/// a sink could be had (the draw cannot run).
pub(crate) fn bind(marks: &mut ListMarks) -> Option<(u64, Option<ID3D12Resource>)> {
    if let Some(b) = &marks.bitmap {
        return Some((b.gpu, None));
    }
    if marks.state == State::Unbound {
        let pooled = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(b) = pooled.or_else(Bitmap::new) {
            let gpu = b.gpu;
            let keep = b.card.clone();
            marks.bitmap = Some(b);
            marks.state = State::Bound;
            return Some((gpu, Some(keep)));
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!("no dirty bitmap for a host list: its landings compare everything")
        });
        marks.state = State::Lost;
    }
    sink().map(|gpu| (gpu, None))
}

/// Records at the end of an open host list whose marks are `marks`: its
/// bitmap's bits copied into the read back, then cleared on the card for
/// the next run. Nothing if no marking shader was bound.
pub(crate) fn close(marks: &ListMarks, list: &ID3D12GraphicsCommandList) {
    let Some(b) = marks.bitmap.as_ref() else {
        return;
    };
    // Every bitmap was made after them ([`Bitmap::new`]).
    let Some(zero) = zeroes() else {
        return;
    };
    let bytes = u64::from(DIRTY_DWORDS) * 4;
    // SAFETY: an open list; live buffers of `bytes` bytes, the bitmap in
    // the common state (shaders mark it through a root view) until the
    // copy promotes it.
    unsafe {
        // What the list's shaders marked, first.
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        }]);
        list.CopyBufferRegion(&b.buffer, 0, &b.card, 0, bytes);
        list.ResourceBarrier(&[crate::host::transition(
            &b.card,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        list.CopyBufferRegion(&b.card, 0, zero, 0, bytes);
    }
}

/// A zeroed buffer in the card's memory the size of a bitmap, the source
/// of [`close`]'s clears.
fn zeroes() -> Option<&'static ID3D12Resource> {
    struct Zeroes(Option<ID3D12Resource>);
    // SAFETY: D3D12 resources are free-threaded; never written.
    unsafe impl Send for Zeroes {}
    // SAFETY: as above.
    unsafe impl Sync for Zeroes {}
    static ZEROES: std::sync::OnceLock<Zeroes> = std::sync::OnceLock::new();
    ZEROES
        .get_or_init(|| {
            let b = host().and_then(|h| h.uav_buffer(u64::from(DIRTY_DWORDS) * 4));
            if let Some(b) = &b {
                crate::host::name(b, || "zeroes for dirty bitmaps".to_owned());
            }
            Zeroes(b)
        })
        .0
        .as_ref()
}

/// What a landing knows of its lists' marks ([`Landing::add`]).
#[derive(Default)]
pub(crate) struct Landing {
    /// Whether the marks can be trusted (then of a range declared marked
    /// only its marked pages are compared).
    pub(crate) trusted: bool,
    /// Why not, for the counts ([`WHY`]).
    why: Option<usize>,
    /// Marked pages, sorted and each once ([`Landing::done`]).
    pages: Vec<u32>,
    /// Ranges some list declared unmarked, per copy (address, end).
    unmarked: Vec<(usize, Vec<(usize, usize)>)>,
}

/// Why a landing compared everything: a store through an unknown slot or
/// past the bitmap, a list sent again before its reset, no bitmap.
const WHY: [&str; 3] = [
    "a store through a slot of unknown view or past the bitmap",
    "a list sent again",
    "no bitmap",
];

impl Landing {
    pub(crate) fn new() -> Landing {
        Landing {
            trusted: true,
            ..Default::default()
        }
    }

    /// The marks of a list of the landing, read and cleared.
    pub(crate) fn add(&mut self, marks: &mut ListMarks) {
        let why = match marks.state {
            State::Unbound => return,
            State::Bound => {
                marks.state = State::Spent;
                match marks.bitmap.as_mut().map(|b| b.take(&mut self.pages)) {
                    Some(true) => return,
                    Some(false) => 0,
                    None => 2,
                }
            }
            State::Spent => 1,
            State::Lost => 2,
        };
        self.trusted = false;
        self.why.get_or_insert(why);
    }

    /// A range of `copy` (its `Arc` pointer) a list of the landing declared
    /// written and unmarked.
    pub(crate) fn unmarked(&mut self, copy: usize, address: usize, end: usize) {
        match self.unmarked.iter_mut().find(|(c, _)| *c == copy) {
            Some((_, ranges)) => ranges.push((address, end)),
            None => self.unmarked.push((copy, vec![(address, end)])),
        }
    }

    /// Every list added: the pages sorted, the unmarked ranges joined.
    pub(crate) fn done(&mut self) {
        self.pages.sort_unstable();
        self.pages.dedup();
        for (_, ranges) in &mut self.unmarked {
            *ranges = joined(std::mem::take(ranges));
        }
        COUNTS[if self.trusted { 0 } else { 1 }].fetch_add(1, Ordering::Relaxed);
        if let Some(why) = self.why {
            COUNTS[4 + why].fetch_add(1, Ordering::Relaxed);
        }
        COUNTS[2].fetch_add(self.pages.len() as u64, Ordering::Relaxed);
    }

    /// Of `spans` (a copy's declared ranges, sorted and joined), what is to
    /// be compared ([`to_compare`]); everything if the marks cannot be
    /// trusted.
    pub(crate) fn filter(&self, copy: usize, spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        let declared: usize = spans.iter().map(|&(a, b)| b - a).sum();
        COUNTS[3].fetch_add(declared as u64, Ordering::Relaxed);
        if !self.trusted {
            COUNTS[7].fetch_add(declared as u64, Ordering::Relaxed);
            return spans;
        }
        let unmarked = self
            .unmarked
            .iter()
            .find(|(c, _)| *c == copy)
            .map_or(&[][..], |(_, r)| &r[..]);
        let out: Vec<(usize, usize)> = spans
            .into_iter()
            .flat_map(|(a, b)| to_compare(a, b, unmarked, &self.pages))
            .collect();
        COUNTS[7].fetch_add(
            out.iter().map(|&(a, b)| (b - a) as u64).sum(),
            Ordering::Relaxed,
        );
        out
    }
}

/// `ranges` sorted and joined where they touch or overlap.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Of the declared range `[from, to)` of title memory, what a landing
/// compares: all of it where `unmarked` (sorted, joined) holds it, and
/// elsewhere the parts in marked pages (`pages`: sorted page numbers), in
/// order and joined.
pub(crate) fn to_compare(
    from: usize,
    to: usize,
    unmarked: &[(usize, usize)],
    pages: &[u32],
) -> Vec<(usize, usize)> {
    if from >= to {
        return Vec::new();
    }
    let mut parts: Vec<(usize, usize)> = unmarked
        .iter()
        .filter(|&&(a, b)| a < to && b > from)
        .map(|&(a, b)| (a.max(from), b.min(to)))
        .collect();
    let (first, last) = (from >> DIRTY_PAGE_SHIFT, (to - 1) >> DIRTY_PAGE_SHIFT);
    let start = pages.partition_point(|&p| (p as usize) < first);
    for &p in pages[start..].iter().take_while(|&&p| p as usize <= last) {
        let page = (p as usize) << DIRTY_PAGE_SHIFT;
        parts.push((page.max(from), (page + PAGE).min(to)));
    }
    joined(parts)
}

/// Since the last frame-rate line: landings with marks trusted and not,
/// pages marked, bytes declared, the three whys ([`WHY`]), bytes compared.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// Bitmaps made and not dropped.
static BITMAPS: AtomicU64 = AtomicU64::new(0);

/// For the frame-rate line: what the marks saved per frame.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let c: Vec<f64> = COUNTS
        .iter()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    tracing::info!(
        "dirty pages per frame (VICTORY_DIRTY_BITMAP=1): {:.1} landings by marks, {:.1} comparing everything \
         ({:.1} {}, {:.1} {}, {:.1} {}); {:.0} pages marked; of {:.1} MB declared written {:.1} MB compared; {} bitmaps",
        c[0],
        c[1],
        c[4],
        WHY[0],
        c[5],
        WHY[1],
        c[6],
        WHY[2],
        c[2],
        c[3] / 1e6,
        c[7] / 1e6,
        BITMAPS.load(Ordering::Relaxed),
    );
}

/// A dirty table every entry of which is unknown, for a marking shader
/// with no view heap bound (its stores can only reach unknown slots).
pub(crate) fn unknown_table() -> Option<(u64, ID3D12Resource)> {
    static TABLE: std::sync::OnceLock<Option<(u64, ID3D12Resource)>> = std::sync::OnceLock::new();
    TABLE
        .get_or_init(|| {
            let bytes = u64::from(victory_shader::emit::SLOT_STRIDES_COUNT) * 8;
            let (buffer, data) = host()?.upload_buffer(bytes)?;
            crate::host::name(&buffer, || "dirty table of unknown slots".to_owned());
            // SAFETY: our fresh mapping of `bytes` bytes; a live buffer.
            let gpu = unsafe {
                std::ptr::write_bytes(data, 0xFF, bytes as usize);
                buffer.GetGPUVirtualAddress()
            };
            Some((gpu, buffer))
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words() -> Vec<u32> {
        vec![0; DIRTY_DWORDS as usize]
    }

    /// Sets page `n` as the marking code does: its bit, then its group's.
    fn mark(words: &mut [u32], n: u32) {
        words[(DIRTY_BITS_AT + n / 32) as usize] |= 1 << (n % 32);
        let g = n / DIRTY_GROUP_PAGES;
        words[(DIRTY_SUMMARY_AT + g / 32) as usize] |= 1 << (g % 32);
    }

    #[test]
    fn marked_pages_are_read_once_and_cleared() {
        let mut w = words();
        for n in [5, 6, 1023, 1024, 70_000, DIRTY_PAGES - 2] {
            mark(&mut w, n);
        }
        let mut pages = Vec::new();
        assert!(take_bits(&mut w, &mut pages));
        assert_eq!(pages, [5, 6, 1023, 1024, 70_000, DIRTY_PAGES - 2]);
        assert!(w.iter().all(|&x| x == 0), "every bit cleared");
        pages.clear();
        assert!(
            take_bits(&mut w, &mut pages) && pages.is_empty(),
            "nothing the second time"
        );
    }

    #[test]
    fn unknown_slots_and_the_last_page_distrust_the_marks() {
        let mut w = words();
        w[0] = 1;
        mark(&mut w, 9);
        let mut pages = Vec::new();
        assert!(
            !take_bits(&mut w, &mut pages),
            "a store through an unknown slot"
        );
        assert_eq!(pages, [9]);
        assert!(w.iter().all(|&x| x == 0));
        mark(&mut w, DIRTY_PAGES - 1);
        pages.clear();
        assert!(!take_bits(&mut w, &mut pages), "a page past the bitmap");
        assert!(pages.is_empty());
    }

    #[test]
    fn entries_carry_page_phase_and_element() {
        assert_eq!(entry(0x7_0001_2344, 64, 16), [0x7_0001, 0x2344 | 16 << 16]);
        assert_eq!(entry(0x5a85_0000, 0x10_0000, 4), [0x5a85, 4 << 16]);
        // Reaching the last page (or past the bitmap) is unknown.
        let last = u64::from(DIRTY_PAGES - 1) << DIRTY_PAGE_SHIFT;
        assert_eq!(entry(last - 16, 32, 4)[0], DIRTY_NONE);
        assert_eq!(
            entry(last - 16, 16, 4)[0],
            (last >> DIRTY_PAGE_SHIFT) as u32 - 1
        );
        assert_eq!(entry(1 << 40, 4, 4)[0], DIRTY_NONE);
        assert_eq!(
            entry(0x1000, 0, 4),
            [0, 0x1000 | 4 << 16],
            "an empty view is its first byte"
        );
    }

    #[test]
    fn only_marked_pages_of_marked_ranges_are_compared() {
        let page = |n: usize| n * PAGE;
        // Pages 1 and 3 marked; a declared range over pages 0-4 from mid-page.
        let pages = [1, 3, 9];
        let from = page(0) + 100;
        let to = page(4) + 200;
        assert_eq!(
            to_compare(from, to, &[], &pages),
            [(page(1), page(2)), (page(3), page(4))]
        );
        // A range declared unmarked over part of page 0 and page 1: compared whole there, joined with page 1.
        let unmarked = [(page(0) + 50, page(1) + 10)];
        assert_eq!(
            to_compare(from, to, &unmarked, &pages),
            [(from, page(2)), (page(3), page(4))]
        );
        // The ends of the range cut the pages.
        assert_eq!(
            to_compare(page(1) + 8, page(1) + 16, &[], &pages),
            [(page(1) + 8, page(1) + 16)]
        );
        assert_eq!(
            to_compare(page(2), page(3), &[], &pages),
            [],
            "no mark, nothing"
        );
        assert_eq!(to_compare(page(3), page(3), &[], &pages), [], "empty");
    }

    #[test]
    fn landings_distrust_lists_sent_again_and_lost() {
        let mut spent = ListMarks {
            bitmap: None,
            state: State::Spent,
        };
        let mut l = Landing::new();
        l.add(&mut ListMarks::default());
        assert!(l.trusted, "a list that bound no marking shader");
        l.add(&mut spent);
        assert!(
            !l.trusted && l.why == Some(1),
            "a list sent again before its reset"
        );
        let mut lost = ListMarks {
            bitmap: None,
            state: State::Lost,
        };
        let mut l = Landing::new();
        l.add(&mut lost);
        assert!(!l.trusted && l.why == Some(2));
        // Untrusted: every declared byte is compared.
        assert_eq!(l.filter(1, vec![(0, 3 * PAGE)]), [(0, 3 * PAGE)]);
        // Trusted with unmarked ranges joined per copy.
        let mut l = Landing::new();
        l.unmarked(7, 10, 20);
        l.unmarked(7, 15, 40);
        l.unmarked(8, 0, 4);
        l.pages = vec![2, 1];
        l.done();
        assert_eq!(l.pages, [1, 2]);
        assert_eq!(
            l.filter(7, vec![(0, 4 * PAGE)]),
            [(10, 40), (PAGE, 3 * PAGE)]
        );
        assert_eq!(
            l.filter(9, vec![(0, PAGE)]),
            [],
            "another copy, nothing marked there"
        );
    }

    /// The bitmap is marked in the card's memory: the list's close copies
    /// the marks into the read back and clears them for the bitmap's next
    /// list.
    #[test]
    fn a_close_reads_the_card_marks_back_and_clears_them() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COMMON;
        let Some(host) = host() else { return };
        let bytes = u64::from(DIRTY_DWORDS) * 4;
        let mut w = words();
        for n in [3, 4096, DIRTY_PAGES - 2] {
            mark(&mut w, n);
        }
        let (upload, data) = host.upload_buffer(bytes).expect("upload buffer");
        // SAFETY: a fresh mapping of `bytes` bytes.
        unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), data.cast::<u32>(), w.len()) };

        let run = |marked: bool| {
            let list = host.new_list().expect("list");
            let (gpu, _keep) = bind(&mut list.dirty()).expect("bitmap");
            if marked {
                let card = list.dirty().bitmap.as_ref().expect("bound").card.clone();
                // SAFETY: GetGPUVirtualAddress of a live buffer.
                assert_eq!(gpu, unsafe { card.GetGPUVirtualAddress() });
                // The shaders' marks, as a copy into the card's bitmap.
                // SAFETY: an open list; live buffers of `bytes` bytes.
                unsafe {
                    list.list.CopyBufferRegion(&card, 0, &upload, 0, bytes);
                    list.list.ResourceBarrier(&[crate::host::transition(
                        &card,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COMMON,
                    )]);
                }
            }
            list.close();
            host.execute(&[&list]);
            let mut landing = Landing::new();
            landing.add(&mut list.dirty());
            landing.done();
            list.dirty().reset();
            (landing.trusted, landing.pages)
        };
        assert_eq!(run(true), (true, vec![3, 4096, DIRTY_PAGES - 2]));
        // The pooled bitmap again: cleared on the card by the close.
        assert_eq!(run(false), (true, vec![]));
        // SAFETY: plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
}
