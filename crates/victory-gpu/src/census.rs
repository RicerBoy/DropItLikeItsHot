//! `VICTORY_CENSUS=1`: a census of the title buffers whose host copies are in
//! the card's memory (`crate::shadow::cards`), written to the log every
//! `VICTORY_CENSUS_SECONDS` (10). Logging only: nothing here changes what
//! is copied, when, or where.
//!
//! Per copy: the title range, the `XMemVirtualAlloc` reservation it lies in
//! with the flags the title asked for (the runtime drops write-combining,
//! uncached and the GPU access bits; they are kept here), how much of the
//! range is physical-page views and how much of that shows a page at more
//! than one address, and per frame the bytes sent up to the card and the
//! bytes fetched back from it. A copy the title only writes (sent up,
//! nothing fetched), in memory it asked write-combining, at one address, is
//! the kind that could live in the card's memory with the CPU writing it
//! through the BAR instead of a copy.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Whether the census is on (`VICTORY_CENSUS=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CENSUS").is_some_and(|v| v == "1"))
}

fn period() -> Duration {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_secs(*S.get_or_init(|| {
        std::env::var("VICTORY_CENSUS_SECONDS").ok().and_then(|v| v.trim().parse().ok()).filter(|&s| s > 0).unwrap_or(10)
    }))
}

/// A reservation of `XMemVirtualAlloc`, as the title asked for it.
struct Reservation {
    len: usize,
    kind: u32,
    flags: u64,
    protect: u32,
}

static RESERVATIONS: Mutex<BTreeMap<usize, Reservation>> = Mutex::new(BTreeMap::new());

/// The runtime reserved `[at, at + len)` for the title (`XMemVirtualAlloc`
/// at an address of its choice), with the title's own `kind`, XMem `flags`
/// and console `protect` (before the runtime cleans them).
pub fn title_memory_reserved(at: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    if !(on() || skip_wc_back()) || at == 0 || len == 0 {
        return;
    }
    RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, Reservation { len, kind, flags, protect });
}

/// `VICTORY_SKIP_WC_BACK=1`, an EXPERIMENT, not a fix: what shaders wrote
/// to a card copy of title memory the title reserved write-combining is not
/// fetched back into title memory. It tests whether the title's CPU reads
/// that memory at all (the census found 97 of 100 MB a frame fetched back
/// from it). Expect artifacts where the title's CPU writes part of a
/// 64 KiB piece the card wrote: the next upload sends the stale bytes there.
pub(crate) fn skip_wc_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_SKIP_WC_BACK").is_some_and(|v| v == "1");
        let on = skip_wc_compare() || split_wc() || asked;
        // Under stage 1 (the default) the merge closes the hazard: no warning.
        if on && !split_wc() {
            tracing::warn!("VICTORY_SKIP_WC_BACK=1: shader writes to write-combining title memory are NOT copied back (experiment)");
        }
        on
    })
}

/// Split memory stage 1 (#48; on by default, `VICTORY_SPLIT_MEM_WC=0` turns
/// it off):
/// what shaders wrote to a card copy of write-combining title memory stays
/// on the card, as with [`skip_wc_back`] (which it turns on), and the
/// stale-bytes hazard of that experiment is closed on the card: such a copy
/// keeps a twin of the bytes last sent up (`Card::sent`), and a range the
/// CPU's side sends up is merged into the card's side by `CARD_MERGE`
/// ([`merge_rule`]) instead of copied over it, so only the bytes the CPU
/// changed land and the card's own writes around them survive.
///
/// On by default since the read check (`crate::wccheck`) found no CPU read
/// of those bytes on the prison route but the copy's own merged refresh,
/// and the bench measured it ~20 ms a frame faster (#48).
pub(crate) fn split_wc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = split_wc_from(std::env::var_os("VICTORY_SPLIT_MEM_WC").as_deref());
        if on {
            tracing::info!("split memory stage 1: shader writes to write-combining title memory stay on the card; the CPU's changes are merged in there (VICTORY_SPLIT_MEM_WC=0 turns it off)");
        } else {
            tracing::warn!("VICTORY_SPLIT_MEM_WC=0: shader writes to write-combining title memory are copied back (split memory stage 1 off)");
        }
        on
    })
}

/// [`split_wc`] from the switch's value: on unless it is `0`.
fn split_wc_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// With [`split_wc`]: ranges merged on the card, their bytes, and twins
/// made (each with one plain send, the bytes before being unknown).
pub(crate) static MERGED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The merge rule of [`split_wc`], byte by byte, as `CARD_MERGE` applies it
/// on the card to one range sent up: where the CPU's side `now` holds
/// another byte than was last sent (`sent`), the card takes the CPU's byte
/// and the twin notes it as sent; elsewhere the card keeps its own (maybe
/// written by a shader). The reference the tests hold `CARD_MERGE` to.
#[cfg(test)]
pub(crate) fn merge_rule(now: &[u8], sent: &mut [u8], card: &mut [u8]) {
    for ((n, s), c) in now.iter().zip(sent.iter_mut()).zip(card.iter_mut()) {
        if n != s {
            *c = *n;
            *s = *n;
        }
    }
}

/// `VICTORY_SKIP_WC_COMPARE=1`, the second half of the same EXPERIMENT
/// (it implies [`skip_wc_back`]): the card does not hash or compare the
/// declared writes of copies of write-combining title memory at all, since
/// nothing of them is fetched back. The CPU's changes are still sent up.
pub(crate) fn skip_wc_compare() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_SKIP_WC_COMPARE").is_some_and(|v| v == "1");
        if on {
            tracing::warn!("VICTORY_SKIP_WC_COMPARE=1: copies of write-combining title memory are not hashed or compared on the card (experiment)");
        }
        on
    })
}

/// Whether the title buffer at `start` lies in memory the title reserved
/// write-combining (needs the census or a skip switch on, which record the
/// reservations).
pub(crate) fn is_wc(start: u64) -> bool {
    RESERVATIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range(..=start as usize)
        .next_back()
        .is_some_and(|(base, r)| *base + r.len > start as usize && r.protect & 0x400 != 0)
}

/// Declared ranges left out of the compare by [`skip_wc_compare`].
pub(crate) static UNCOMPARED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Pieces left out by [`skip_wc_back`]: count and bytes.
pub(crate) static SKIPPED: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// With [`skip_wc_back`]: whether a piece of `bytes` at offset `lo` of the
/// copy of the title buffer at `start` is left on the card (counted, and
/// shut for `crate::wccheck` when that check is on).
pub(crate) fn skip_back(start: u64, lo: u64, bytes: u64) -> bool {
    if !skip_wc_back() {
        return false;
    }
    let wc = is_wc(start);
    if wc {
        use std::sync::atomic::Ordering;
        crate::wccheck::left_on_card(start as usize, (start + lo) as usize, bytes as usize);
        let n = SKIPPED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let b = SKIPPED[1].fetch_add(bytes, Ordering::Relaxed) + bytes;
        if n.is_power_of_two() {
            tracing::info!("VICTORY_SKIP_WC_BACK: {n} pieces ({} MB) of write-combining memory left on the card so far", b >> 20);
            if split_wc() {
                tracing::info!(
                    "VICTORY_SPLIT_MEM_WC: {} ranges ({} MB) merged on the card so far, {} twins made",
                    MERGED[0].load(Ordering::Relaxed),
                    MERGED[1].load(Ordering::Relaxed) >> 20,
                    MERGED[2].load(Ordering::Relaxed)
                );
            }
        }
    }
    wc
}

/// Host resources made, by where: count and bytes ([`made`]).
const KINDS: [&str; 9] = ["read-back", "upload", "shared", "uav", "texture", "reserved texture", "depth twin", "placed in title memory", "host list"];
static MADE: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];
static MADE_LAST: Mutex<[u64; 18]> = Mutex::new([0; 18]);

/// With the census on: a host resource of kind `kind` ([`KINDS`]) and
/// `bytes` (0 when not known) was asked of the device.
pub(crate) fn made(kind: usize, bytes: u64) {
    if on() && kind < KINDS.len() {
        use std::sync::atomic::Ordering;
        MADE[kind * 2].fetch_add(1, Ordering::Relaxed);
        MADE[kind * 2 + 1].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Counters of one copy, by the title address it starts at.
#[derive(Default, Clone, Copy)]
struct Copy {
    len: u64,
    made_frame: u64,
    sent: u64,
    sent_ranges: u64,
    compared: u64,
    fetched: u64,
    fetched_pieces: u64,
}

struct Census {
    copies: BTreeMap<u64, Copy>,
    /// The counters at the last report, to print per-frame rates.
    last: BTreeMap<u64, Copy>,
    last_at: Option<(Instant, u64)>,
}

static CENSUS: Mutex<Census> = Mutex::new(Census { copies: BTreeMap::new(), last: BTreeMap::new(), last_at: None });

fn census() -> std::sync::MutexGuard<'static, Census> {
    CENSUS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A copy of the title buffer at `start` of `len` bytes was made in the
/// card's memory.
pub(crate) fn copy_made(start: u64, len: u64) {
    if !on() {
        return;
    }
    let frame = crate::frame::current();
    let mut c = census();
    let e = c.copies.entry(start).or_default();
    e.len = len;
    e.made_frame = frame;
}

/// `bytes` of the copy at `start` were sent up to the card in `ranges` ranges.
pub(crate) fn sent(start: u64, bytes: u64, ranges: u64) {
    if !on() {
        return;
    }
    {
        let mut c = census();
        let e = c.copies.entry(start).or_default();
        e.sent += bytes;
        e.sent_ranges += ranges;
    }
    report_if_due();
}

/// `pieces` 64 KiB pieces of the copy at `start` were compared on the card.
pub(crate) fn compared(start: u64, pieces: u64) {
    if on() {
        census().copies.entry(start).or_default().compared += pieces;
    }
}

/// `bytes` of the copy at `start` were fetched back from the card, in one piece.
pub(crate) fn fetched(start: u64, bytes: u64) {
    if !on() {
        return;
    }
    {
        let mut c = census();
        let e = c.copies.entry(start).or_default();
        e.fetched += bytes;
        e.fetched_pieces += 1;
    }
    report_if_due();
}

/// The console protection bits the runtime drops, spelled out.
fn protect_words(p: u32) -> String {
    let mut w = Vec::new();
    if p & 0x400 != 0 {
        w.push("WC");
    }
    if p & 0x200 != 0 {
        w.push("uncached");
    }
    if p & 0x100 != 0 {
        w.push("guard");
    }
    let gpu = p & 0x7_f800;
    let mut s = w.join("+");
    if gpu != 0 {
        if !s.is_empty() {
            s.push('+');
        }
        s.push_str(&format!("gpu{gpu:#x}"));
    }
    if s.is_empty() { "-".to_owned() } else { s }
}

fn report_if_due() {
    let frame = crate::frame::current();
    let now = Instant::now();
    let mut c = match CENSUS.try_lock() {
        Ok(c) => c,
        Err(_) => return,
    };
    let Some((then, then_frame)) = c.last_at else {
        c.last_at = Some((now, frame));
        return;
    };
    if now.duration_since(then) < period() {
        return;
    }
    let frames = frame.saturating_sub(then_frame).max(1) as f64;
    let secs = now.duration_since(then).as_secs_f64();
    c.last_at = Some((now, frame));
    let copies = c.copies.clone();
    let last = std::mem::replace(&mut c.last, copies.clone());
    drop(c);

    let reservations = RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
    let mb = |b: u64| b as f64 / 1e6;
    struct Row {
        start: u64,
        len: u64,
        sent: f64,
        ranges: f64,
        compared: f64,
        fetched: f64,
        pieces: f64,
        res: String,
        words: String,
        wc: bool,
        in_views: usize,
        multi: usize,
    }
    let mut rows: Vec<Row> = copies
        .iter()
        .map(|(&start, now_)| {
            let was = last.get(&start).copied().unwrap_or_default();
            let res = reservations
                .range(..=start as usize)
                .next_back()
                .filter(|(base, r)| *base + r.len > start as usize);
            let (res_s, words, wc) = match res {
                Some((base, r)) => (
                    format!("{base:#x}+{}MB kind {:#x} flags {:#x} protect {:#x}", r.len >> 20, r.kind, r.flags, r.protect),
                    protect_words(r.protect),
                    r.protect & 0x400 != 0,
                ),
                None => ("not in a recorded reservation".to_owned(), "?".to_owned(), false),
            };
            let (in_views, multi) = crate::inplace::view_census(start as usize, now_.len as usize);
            Row {
                start,
                len: now_.len,
                sent: mb(now_.sent - was.sent) / frames,
                ranges: (now_.sent_ranges - was.sent_ranges) as f64 / frames,
                compared: (now_.compared - was.compared) as f64 / frames,
                fetched: mb(now_.fetched - was.fetched) / frames,
                pieces: (now_.fetched_pieces - was.fetched_pieces) as f64 / frames,
                res: res_s,
                words,
                wc,
                in_views,
                multi,
            }
        })
        .collect();
    drop(reservations);
    rows.sort_by(|a, b| (b.fetched + b.sent).total_cmp(&(a.fetched + a.sent)));

    let total = |f: &dyn Fn(&Row) -> f64| rows.iter().map(f).sum::<f64>();
    let only_written = rows.iter().filter(|r| r.sent > 0.0 && r.fetched == 0.0).count();
    let fetched_wc = total(&|r| if r.wc { r.fetched } else { 0.0 });
    let fetched_multi = total(&|r| if r.multi > 0 { r.fetched } else { 0.0 });
    tracing::info!(
        target: "census",
        "census over {secs:.1} s, {frames:.0} frames: {} copies on the card, {:.0} MB; per frame {:.1} MB sent up, {:.1} MB fetched back \
         ({:.1} MB of it from write-combining memory, {:.1} MB from copies with multi-address pages), {:.0} pieces compared; \
         {only_written} copies only sent up (CPU writes, nothing fetched); {} copies with multi-address pages",
        rows.len(),
        mb(rows.iter().map(|r| r.len).sum()),
        total(&|r| r.sent),
        total(&|r| r.fetched),
        fetched_wc,
        fetched_multi,
        total(&|r| r.compared),
        rows.iter().filter(|r| r.multi > 0).count(),
    );
    {
        use std::sync::atomic::Ordering;
        let mut last = MADE_LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now_made: [u64; 18] = std::array::from_fn(|i| MADE[i].load(Ordering::Relaxed));
        let parts: Vec<String> = KINDS
            .iter()
            .enumerate()
            .map(|(k, name)| {
                let n = (now_made[k * 2] - last[k * 2]) as f64 / frames;
                let b = (now_made[k * 2 + 1] - last[k * 2 + 1]) as f64 / frames / 1e6;
                format!("{name} {n:.1} ({b:.1} MB)")
            })
            .collect();
        let total: u64 = (0..KINDS.len()).map(|k| now_made[k * 2] - last[k * 2]).sum();
        *last = now_made;
        tracing::info!(
            target: "census",
            "census resources made per frame: {:.1} in all; {}",
            total as f64 / frames,
            parts.join(", ")
        );
    }
    for r in rows.iter().take(48) {
        tracing::info!(
            target: "census",
            "census copy {:#x}+{:.1}MB: per frame sent {:.2} MB in {:.1} ranges, compared {:.0} pieces, fetched {:.2} MB in {:.1} pieces; \
             views {:.1} MB, multi-address {:.1} MB; {} [{}]",
            r.start,
            mb(r.len),
            r.sent,
            r.ranges,
            r.compared,
            r.fetched,
            r.pieces,
            mb(r.in_views as u64),
            mb(r.multi as u64),
            r.words,
            r.res
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_1_is_on_unless_switched_off() {
        use std::ffi::OsStr;
        assert!(split_wc_from(None));
        assert!(split_wc_from(Some(OsStr::new("1"))));
        assert!(!split_wc_from(Some(OsStr::new("0"))));
    }

    #[test]
    fn the_merge_keeps_the_cards_writes_where_the_cpu_changed_nothing() {
        // Last sent: 0..8. The card's shaders wrote bytes 1 and 5; the CPU
        // then changed bytes 5 and 6 of its side.
        let now = [0u8, 1, 2, 3, 4, 50, 60, 7];
        let mut sent = [0u8, 1, 2, 3, 4, 5, 6, 7];
        let mut card = [0u8, 91, 2, 3, 4, 95, 6, 7];
        merge_rule(&now, &mut sent, &mut card);
        // The card's write at 1 survives; the CPU's 5 and 6 land (it wrote
        // after the shader there).
        assert_eq!(card, [0, 91, 2, 3, 4, 50, 60, 7]);
        assert_eq!(sent, now);
        // Sent again unchanged: nothing moves, the card's write still holds.
        merge_rule(&now, &mut sent, &mut card);
        assert_eq!(card, [0, 91, 2, 3, 4, 50, 60, 7]);
    }

    /// `CARD_MERGE`'s steps on the CPU: dwords from `lo` rounded down to 16,
    /// a byte mask per dword of the bytes that changed inside `[lo, hi)`.
    fn card_merge_words(now: &[u8], sent: &mut [u8], card: &mut [u8], lo: usize, hi: usize) {
        let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let mut at = lo & !15;
        while at < hi {
            for at in (at..at + 16).step_by(4) {
                let (n, o, c) = (word(now, at), word(sent, at), word(card, at));
                let d = n ^ o;
                let mut m = 0u32;
                for b in 0..4 {
                    let x = at + b;
                    if (d >> (b * 8)) & 0xFF != 0 && x >= lo && x < hi {
                        m |= 0xFF << (b * 8);
                    }
                }
                card[at..at + 4].copy_from_slice(&((n & m) | (c & !m)).to_le_bytes());
                sent[at..at + 4].copy_from_slice(&((n & m) | (o & !m)).to_le_bytes());
            }
            at += 16;
        }
    }

    #[test]
    fn the_cards_merge_by_words_is_the_rule_inside_its_range_and_leaves_the_rest() {
        let size = 64;
        let now: Vec<u8> = (0..size).map(|i| (i * 7 % 251) as u8).collect();
        let sent: Vec<u8> = (0..size).map(|i| if i % 3 == 0 { (i * 7 % 251) as u8 } else { 200 }).collect();
        let card: Vec<u8> = (0..size).map(|i| (255 - i) as u8).collect();
        for (lo, hi) in [(0, 64), (5, 23), (16, 32), (17, 18), (60, 64)] {
            let (mut want_sent, mut want_card) = (sent.clone(), card.clone());
            merge_rule(&now[lo..hi], &mut want_sent[lo..hi], &mut want_card[lo..hi]);
            let (mut got_sent, mut got_card) = (sent.clone(), card.clone());
            card_merge_words(&now, &mut got_sent, &mut got_card, lo, hi);
            assert_eq!(got_card, want_card, "card, range {lo}..{hi}");
            assert_eq!(got_sent, want_sent, "twin, range {lo}..{hi}");
        }
    }

    #[test]
    fn the_cards_merge_compiles() {
        crate::host::compile(crate::host::CARD_MERGE, windows::core::s!("main"), windows::core::s!("cs_5_1")).expect("CARD_MERGE compiles");
    }

    #[test]
    fn write_combining_is_found_by_the_reservation_a_buffer_lies_in() {
        {
            let mut r = RESERVATIONS.lock().unwrap_or_else(|e| e.into_inner());
            // PAGE_READWRITE | PAGE_WRITECOMBINE, then plain PAGE_READWRITE.
            r.insert(0x7_0000_0000, Reservation { len: 0x20_0000, kind: 0x1000, flags: 0, protect: 0x404 });
            r.insert(0x7_0020_0000, Reservation { len: 0x1_0000, kind: 0x1000, flags: 0, protect: 0x04 });
        }
        assert!(is_wc(0x7_0000_0000));
        assert!(is_wc(0x7_001F_FFFF));
        assert!(!is_wc(0x7_0020_0000));
        assert!(!is_wc(0x7_0021_0000));
        assert!(!is_wc(0x6_FFFF_FFFF));
    }
}
