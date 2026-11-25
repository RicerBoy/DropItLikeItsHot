//! `VICTORY_SPLIT_MEM_WC_CHECK=1` (with `VICTORY_SPLIT_MEM_WC=1`; issue #48),
//! a diagnostic of split memory stage 1, off by default: does anything on
//! the CPU read the bytes shaders wrote to write-combining title memory,
//! which stage 1 leaves on the card (`crate::census::split_wc`)?
//!
//! Each whole 4 KiB title page of a part the card wrote and stage 1 left on
//! the card is made inaccessible at landing (only plain read-write pages).
//! The CPU's first touch of it faults here: the page is opened again as it
//! was, and the touch counted by its access type (a read or a write) and by
//! who made it (code in our own executable, or elsewhere: the title or a
//! system library). Nothing is fetched: a read sees the older bytes, as it
//! does with the switch on and this check off. Only the first touch of a
//! page after each landing is seen, so a read after a write to the same page
//! is not counted, nor a touch through another address of the same bytes.
//!
//! The check changes what the title sees while a page is shut: the kernel
//! refuses to read out of it (a `WriteFile` from it fails without a fault),
//! and a query of the page reports it inaccessible. A diagnostic only.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, PAGE_READWRITE};

/// The page size the check protects by.
pub(crate) const PAGE: usize = 4096;

/// Whether the check is on (`VICTORY_SPLIT_MEM_WC_CHECK=1` with stage 1 on).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var_os("VICTORY_SPLIT_MEM_WC_CHECK").is_some_and(|v| v == "1");
        let on = asked && crate::census::split_wc();
        if on {
            tracing::warn!("VICTORY_SPLIT_MEM_WC_CHECK=1: card-written write-combining title pages are shut to count the CPU's reads (diagnostic, slow)");
        } else if asked {
            tracing::warn!("VICTORY_SPLIT_MEM_WC_CHECK=1 needs VICTORY_SPLIT_MEM_WC=1; the check is off");
        }
        on
    })
}

/// Shut pages, by page number (address / [`PAGE`]), with the protection
/// they had and the title address of the copy whose card side wrote them.
static SHUT: Mutex<Option<HashMap<usize, (u32, usize)>>> = Mutex::new(None);

fn with_shut<R>(f: impl FnOnce(&mut HashMap<usize, (u32, usize)>) -> R) -> R {
    f(SHUT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new))
}

/// Since the last frame line: pages shut, reads by our code, reads by other
/// code, writes by our code, writes by other code, pages opened before a
/// kernel write, and VirtualProtect calls.
/// Of our reads (by the copy refreshing on the reading thread, see
/// [`refreshing`]): the copy that wrote the page refreshing itself, another
/// copy write-watched, another copy not write-watched (copied whole), and
/// no refresh known.
pub(crate) static STATS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
const BY_OWN: usize = 7;
const BY_OTHER_WATCHED: usize = 8;
const BY_OTHER_WHOLE: usize = 9;
const BY_NONE: usize = 10;

thread_local! {
    /// The copy this thread refreshes now: its title address and whether
    /// the write watch tracks it ([`refreshing`]).
    static REFRESHING: std::cell::Cell<Option<(usize, bool)>> = const { std::cell::Cell::new(None) };
}

/// Clears [`REFRESHING`] when dropped.
pub(crate) struct Refreshing(bool);

impl Drop for Refreshing {
    fn drop(&mut self) {
        if self.0 {
            REFRESHING.set(None);
        }
    }
}

/// The copy of the title buffer at `start` copies title memory into its
/// CPU's side on this thread until what this returns is dropped (`watched`:
/// whether the write watch tracks it), so a read of a shut page meanwhile is
/// counted by whose refresh it was.
pub(crate) fn refreshing(start: usize, watched: bool) -> Refreshing {
    if !on() {
        return Refreshing(false);
    }
    REFRESHING.set(Some((start, watched)));
    Refreshing(true)
}

/// Which of the `BY_*` counters a read of a page the copy at `owner` wrote
/// goes to, with `reader` the refresh on the reading thread.
fn by_whom(owner: usize, reader: Option<(usize, bool)>) -> usize {
    match reader {
        Some((start, _)) if start == owner => BY_OWN,
        Some((_, true)) => BY_OTHER_WATCHED,
        Some((_, false)) => BY_OTHER_WHOLE,
        None => BY_NONE,
    }
}
const SHUT_N: usize = 0;
const READ_OURS: usize = 1;
const READ_OTHER: usize = 2;
const WRITE_OURS: usize = 3;
const WRITE_OTHER: usize = 4;
const KERNEL: usize = 5;
const CALLS: usize = 6;

/// All reads seen, by our code and by other code (never reset).
static READS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The code addresses of the first distinct reads by other code, logged once
/// each on the frame line (up to [`SAMPLES`]).
const SAMPLES: usize = 16;
/// Return addresses into our executable found on a faulting stack, kept per
/// sample (the callers of `victory_try_copy` and theirs).
const TRAIL: usize = 6;
const SLOT: usize = 3 + TRAIL;
static SAMPLE: [AtomicU64; SAMPLES * SLOT] = [const { AtomicU64::new(0) }; SAMPLES * SLOT];
static SAMPLED: AtomicU64 = AtomicU64::new(0);
static SAMPLE_LOGGED: AtomicU64 = AtomicU64::new(0);

/// The whole pages `[at, at + len)` holds.
pub(crate) fn whole_pages(at: usize, len: usize) -> std::ops::Range<usize> {
    let first = at.div_ceil(PAGE);
    let end = at.saturating_add(len) / PAGE;
    first..end.max(first)
}

/// At landing: `[at, at + len)` of title memory, which the card side of the
/// copy at `copy` wrote, stays on the card (stage 1). Its whole plain read-write pages are shut.
pub(crate) fn left_on_card(copy: usize, at: usize, len: usize) {
    if on() {
        install();
        shut(copy, at, len);
    }
}

/// [`left_on_card`]'s work, whether or not the check is on.
fn shut(copy: usize, at: usize, len: usize) {
    let pages = whole_pages(at, len);
    with_shut(|shut| {
        let mut page = pages.start;
        while page < pages.end {
            // One region of the same protection at a time, by one call.
            let Some((protect, region_end)) = region(page * PAGE) else {
                page += 1;
                continue;
            };
            let end = pages.end.min(region_end / PAGE).max(page + 1);
            if protect & 0xFF == PAGE_NOACCESS {
                // Shut still (by us, or by someone else: left alone).
                page = end;
                continue;
            }
            // Opened since by someone else (`crate::watch` guards and opens
            // whole blocks): no longer ours, shut again below if it can be.
            for p in page..end {
                shut.remove(&p);
            }
            if is_plain_read_write(protect) {
                match set_protection(page, end - page, PAGE_NOACCESS) {
                    Some(old) if old == protect => {
                        for p in page..end {
                            shut.insert(p, (protect, copy));
                        }
                        STATS[SHUT_N].fetch_add((end - page) as u64, Ordering::Relaxed);
                    }
                    // Changed between the query and the call (a guard of
                    // `crate::watch`): put back as it was then.
                    Some(old) => {
                        set_protection(page, end - page, old);
                    }
                    None => {}
                }
            }
            page = end;
        }
    });
}

/// Before the kernel writes into title memory `[at, at + len)` for the title
/// (it does not fault into a handler): its shut pages are opened.
pub(crate) fn kernel_writing(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let first = at / PAGE;
    let end = at.saturating_add(len).div_ceil(PAGE);
    with_shut(|shut| {
        let pages: Vec<(usize, u32)> = if end - first <= shut.len() {
            (first..end).filter_map(|p| shut.remove(&p).map(|o| (p, o.0))).collect()
        } else {
            let found: Vec<usize> = shut.keys().copied().filter(|p| (first..end).contains(p)).collect();
            found.into_iter().map(|p| (p, shut.remove(&p).map_or(PAGE_READWRITE, |o| o.0))).collect()
        };
        for (page, old) in pages {
            set_protection(page, 1, old);
            STATS[KERNEL].fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// `[at, at + len)` of title memory is freed or remapped: its pages are no
/// longer shut by us (the protection is the title's or the runtime's now).
pub(crate) fn forget(at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let range = at / PAGE..at.saturating_add(len).div_ceil(PAGE);
    with_shut(|shut| shut.retain(|p, _| !range.contains(p)));
}

/// What a fault came to.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Touch {
    /// Not at a page shut here.
    NotOurs,
    /// Opened (now or by another thread); retry the access.
    Opened,
}

/// A fault at `at` (a write or not) by code at `rip` with the stack at `rsp`
/// (0 when not known): if the page is shut here it is opened as it was and
/// the touch counted, as ours when `rip` or the word on top of the stack
/// (the return address when `rip` is in a leaf such as the C runtime's
/// `memcpy`) is in our executable.
pub(crate) fn touched(at: usize, write: bool, rip: usize, rsp: usize) -> Touch {
    if !on() {
        return Touch::NotOurs;
    }
    touch(at, write, rip, || (stack_top(rsp), trail(rsp)))
}

/// [`touched`]'s work, whether or not the check is on; `stack` reads the
/// faulting stack (the word on top and the [`trail`]), only for a page shut
/// here.
fn touch(at: usize, write: bool, rip: usize, stack: impl FnOnce() -> (usize, [usize; TRAIL])) -> Touch {
    let page = at / PAGE;
    let opened = with_shut(|shut| {
        let (old, owner) = shut.remove(&page)?;
        // Changed by someone else since it was shut: theirs now.
        if region(page * PAGE).map(|r| r.0) != Some(PAGE_NOACCESS) {
            return Some(None);
        }
        if set_protection(page, 1, old).is_none() {
            // Cannot be opened: kept, and the fault left to the others.
            shut.insert(page, (old, owner));
            return Some(None);
        }
        Some(Some(owner))
    });
    match opened {
        Some(Some(owner)) => {
            let (caller, trail) = stack();
            let ours = in_our_image(rip) || in_our_image(caller);
            let i = match (write, ours) {
                (false, true) => READ_OURS,
                (false, false) => READ_OTHER,
                (true, true) => WRITE_OURS,
                (true, false) => WRITE_OTHER,
            };
            STATS[i].fetch_add(1, Ordering::Relaxed);
            if !write {
                READS[usize::from(!ours)].fetch_add(1, Ordering::Relaxed);
                if ours {
                    STATS[by_whom(owner, REFRESHING.get())].fetch_add(1, Ordering::Relaxed);
                }
                sample(rip, caller, at, trail);
            }
            Touch::Opened
        }
        // Not ours, unless another thread opened it since this one faulted.
        _ if region(at).is_some_and(|(p, _)| allows(p, write)) => Touch::Opened,
        _ => Touch::NotOurs,
    }
}

/// Notes the code address of a read (ours or not) the first time it is seen.
fn sample(rip: usize, caller: usize, at: usize, trail: [usize; TRAIL]) {
    // Keyed by the code address and the trail (one copy routine has many
    // callers); never 0.
    let key = trail.iter().fold(rip as u64, |k, &t| k.rotate_left(7) ^ t as u64) | 1;
    for i in 0..SAMPLES {
        let slot = &SAMPLE[i * SLOT];
        match slot.compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => {
                let s = &SAMPLE[i * SLOT + 1..(i + 1) * SLOT];
                s[0].store(rip as u64, Ordering::Relaxed);
                s[1].store(at as u64, Ordering::Relaxed);
                s[2].store(caller as u64, Ordering::Relaxed);
                for (d, &t) in s[3..].iter().zip(&trail) {
                    d.store(t as u64, Ordering::Relaxed);
                }
                SAMPLED.fetch_add(1, Ordering::Relaxed);
                return;
            }
            Err(k) if k == key => return,
            Err(_) => {}
        }
    }
}

/// This thread's stack, `(StackLimit, StackBase)` from its TEB (gs:[0x10]
/// and gs:[0x8]); a fault handler runs on the thread that faulted.
fn stack_bounds() -> (usize, usize) {
    let (limit, base): (usize, usize);
    // SAFETY: reads two words of this thread's TEB.
    unsafe {
        std::arch::asm!("mov {}, gs:[0x10]", out(reg) limit, options(nostack, readonly, preserves_flags));
        std::arch::asm!("mov {}, gs:[0x8]", out(reg) base, options(nostack, readonly, preserves_flags));
    }
    (limit, base)
}

/// Whether `rsp` is an aligned word inside this thread's committed stack
/// (not a stack the title switched to itself).
fn on_stack(rsp: usize) -> bool {
    let (limit, base) = stack_bounds();
    rsp != 0 && rsp.is_multiple_of(8) && rsp >= limit && rsp + 8 <= base
}

/// The first [`TRAIL`] words at or above `rsp`, within the next 4 KiB of the
/// thread's stack, that point into our executable: likely return addresses.
fn trail(rsp: usize) -> [usize; TRAIL] {
    let mut found = [0; TRAIL];
    if !on_stack(rsp) {
        return found;
    }
    let (_, base) = stack_bounds();
    let end = base.min(rsp.saturating_add(4096));
    let mut n = 0;
    let mut at = rsp;
    while at + 8 <= end && n < TRAIL {
        // SAFETY: between the stack pointer and the stack's base, mapped.
        let word = unsafe { *(at as *const usize) };
        if in_our_image(word) {
            found[n] = word;
            n += 1;
        }
        at += 8;
    }
    found
}

/// Sets the protection of `n` title pages from `page`; the one the first had.
fn set_protection(page: usize, n: usize, to: u32) -> Option<u32> {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    let mut old = 0;
    STATS[CALLS].fetch_add(1, Ordering::Relaxed);
    // SAFETY: whole committed pages of title memory, found plain read-write
    // (or shut by us) a moment ago.
    (unsafe { VirtualProtect((page * PAGE) as *const _, n * PAGE, to, &mut old) } != 0).then_some(old)
}

/// The protection of the committed memory at `at` and where the region of
/// that protection ends.
fn region(at: usize) -> Option<(u32, usize)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: all-zero is a valid MEMORY_BASIC_INFORMATION.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a plain query into a local.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
    (n != 0 && info.State == MEM_COMMIT).then(|| (info.Protect, info.BaseAddress as usize + info.RegionSize))
}

/// Read-write, with no guard (nor the read-only guards of `crate::watch`).
fn is_plain_read_write(p: u32) -> bool {
    use windows_sys::Win32::System::Memory::PAGE_GUARD;
    p & PAGE_GUARD == 0 && p & 0xFF == PAGE_READWRITE
}

/// Whether protection `p` allows a read, or (`write`) a write.
fn allows(p: u32, write: bool) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READONLY, PAGE_WRITECOPY,
    };
    if p & PAGE_GUARD != 0 {
        return false;
    }
    let base = p & 0xFF;
    [PAGE_READWRITE, PAGE_WRITECOPY, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY].contains(&base)
        || (!write && [PAGE_READONLY, PAGE_EXECUTE_READ].contains(&base))
}

/// Our own executable's image, from its headers: `(start, end)`.
fn our_image() -> (usize, usize) {
    static IMAGE: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *IMAGE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        // SAFETY: our own executable's handle is its loaded image base.
        let base = unsafe { GetModuleHandleW(std::ptr::null()) } as usize;
        if base == 0 {
            return (0, 0);
        }
        // SAFETY: a loaded PE image: e_lfanew at 0x3C, then the PE32+
        // optional header's SizeOfImage at 0x50 from the NT headers.
        let size = unsafe {
            let nt = base + (*((base + 0x3C) as *const u32)) as usize;
            *((nt + 0x50) as *const u32) as usize
        };
        (base, base + size)
    })
}

/// The word on top of the faulting thread's stack at `rsp` (0 if unaligned).
pub(crate) fn stack_top(rsp: usize) -> usize {
    if !on_stack(rsp) {
        return 0;
    }
    // SAFETY: the faulting thread's stack pointer, at a mapped stack word.
    unsafe { *(rsp as *const usize) }
}

/// The file name of the module holding code address `at` and its offset in
/// it (for the frame line; not in a fault handler: it takes the loader's lock).
fn module_of(at: usize) -> String {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: a lookup by address into a local; no reference is taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            at as *const u16,
            &mut module,
        )
    } != 0;
    if !found || module.is_null() {
        return format!("{at:#x} (no module)");
    }
    let mut name = [0u16; 260];
    // SAFETY: the buffer holds `name.len()` characters.
    let n = unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&name[..n.min(name.len())]);
    let file = path.rsplit(['\\', '/']).next().unwrap_or("?").to_string();
    format!("{file}+{:#x}", at - module as usize)
}

fn in_our_image(rip: usize) -> bool {
    let (start, end) = our_image();
    (start..end).contains(&rip)
}

/// Registers the handler that takes touches of shut pages, once, ahead of
/// the others.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_touch(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        const EXECUTE: usize = 8;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] == EXECUTE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: `ContextRecord` is valid during dispatch.
        let (rip, rsp) = unsafe { ((*(*info).ContextRecord).Rip as usize, (*(*info).ContextRecord).Rsp as usize) };
        match touched(r.ExceptionInformation[1], r.ExceptionInformation[0] == WRITE, rip, rsp) {
            Touch::Opened => EXCEPTION_CONTINUE_EXECUTION,
            Touch::NotOurs => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches this module's state and pages it shut.
    ONCE.call_once(|| unsafe {
        our_image();
        AddVectoredExceptionHandler(1, Some(on_touch));
    });
}

/// The frame line's part: per frame, pages shut, the CPU's first touches of
/// them by kind, and the code addresses of reads not seen before.
pub(crate) fn report(frames: f64) -> Option<String> {
    if !on() {
        return None;
    }
    let s = STATS.each_ref().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames);
    let mut line = format!(
        "split memory check per frame (VICTORY_SPLIT_MEM_WC_CHECK=1): {:.1} card-written pages shut ({:.1} calls), CPU reads of them \
         {:.1} by the title/system code and {:.1} by ours, first writes {:.1} by the title/system and {:.1} by ours, {:.1} opened for \
         the kernel; our reads by refresh: {:.1} the writing copy itself, {:.1} another copy write-watched, {:.1} another copy copied whole, {:.1} no refresh; {} pages shut now; reads in all {} title/system and {} ours",
        s[SHUT_N],
        s[CALLS],
        s[READ_OTHER],
        s[READ_OURS],
        s[WRITE_OTHER],
        s[WRITE_OURS],
        s[KERNEL],
        s[BY_OWN],
        s[BY_OTHER_WATCHED],
        s[BY_OTHER_WHOLE],
        s[BY_NONE],
        with_shut(|shut| shut.len()),
        READS[1].load(Ordering::Relaxed),
        READS[0].load(Ordering::Relaxed),
    );
    let have = SAMPLED.load(Ordering::Relaxed) as usize;
    let logged = SAMPLE_LOGGED.swap(have as u64, Ordering::Relaxed) as usize;
    for i in logged..have.min(SAMPLES) {
        let s = &SAMPLE[i * SLOT + 1..(i + 1) * SLOT];
        let [rip, at, caller] = [0, 1, 2].map(|k| s[k].load(Ordering::Relaxed) as usize);
        let trail: Vec<String> =
            s[3..].iter().map(|t| t.load(Ordering::Relaxed) as usize).filter(|&t| t != 0).map(module_of).collect();
        line += &format!(
            "; new read site {} (stack top {}) at {at:#x}, called from {}",
            module_of(rip),
            module_of(caller),
            trail.join(" < ")
        );
    }
    Some(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_whole_pages_of_a_part_are_shut() {
        let base = 0x1_0000_0000;
        assert_eq!(whole_pages(base, 3 * PAGE), base / PAGE..base / PAGE + 3);
        // A part that starts or ends inside a page leaves that page alone.
        assert_eq!(whole_pages(base + 16, 3 * PAGE), base / PAGE + 1..base / PAGE + 3);
        assert_eq!(whole_pages(base, PAGE - 1), base / PAGE..base / PAGE);
        assert!(whole_pages(base + 1, 10).is_empty());
    }

    #[test]
    fn protections_allow_reads_and_writes_as_windows_does() {
        use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READONLY, PAGE_WRITECOMBINE};
        assert!(allows(PAGE_READWRITE, true));
        assert!(allows(PAGE_READWRITE | PAGE_WRITECOMBINE, true));
        assert!(allows(PAGE_READONLY, false));
        assert!(!allows(PAGE_READONLY, true));
        assert!(!allows(PAGE_NOACCESS, false));
        assert!(!allows(PAGE_READWRITE | PAGE_GUARD, false));
        assert!(is_plain_read_write(PAGE_READWRITE));
        assert!(is_plain_read_write(PAGE_READWRITE | PAGE_WRITECOMBINE));
        assert!(!is_plain_read_write(PAGE_READONLY));
        assert!(!is_plain_read_write(PAGE_READWRITE | PAGE_GUARD));
    }

    #[test]
    fn a_shut_page_is_opened_by_its_first_touch_and_counted() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, VirtualAlloc};
        // SAFETY: a plain allocation of two test pages.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(at, 0);
        let ours = a_shut_page_is_opened_by_its_first_touch_and_counted as *const () as usize;
        // A part covering the first page and half the second: one page shut.
        shut(at, at, PAGE + PAGE / 2);
        assert_eq!(region(at).map(|r| r.0), Some(PAGE_NOACCESS));
        assert_eq!(region(at + PAGE).map(|r| r.0), Some(PAGE_READWRITE));
        // Shut again: nothing changes.
        shut(at, at, PAGE);
        with_shut(|s| assert!(s.contains_key(&(at / PAGE)) && !s.contains_key(&(at / PAGE + 1))));
        let reads = READS[0].load(Ordering::Relaxed);
        // A read by our code opens it read-write and counts it as ours.
        assert_eq!(touch(at + 8, false, ours, || (0, [0; TRAIL])), Touch::Opened);
        assert_eq!(region(at).map(|r| r.0), Some(PAGE_READWRITE));
        assert!(READS[0].load(Ordering::Relaxed) > reads);
        // A second touch (another thread faulted meanwhile): retried, not counted.
        let reads = READS[0].load(Ordering::Relaxed);
        assert_eq!(touch(at + 8, true, ours, || (0, [0; TRAIL])), Touch::Opened);
        assert_eq!(READS[0].load(Ordering::Relaxed), reads);
        // A page shut by someone else is not ours.
        assert!(set_protection(at / PAGE + 1, 1, PAGE_NOACCESS).is_some());
        assert_eq!(touch(at + PAGE, false, ours, || (0, [0; TRAIL])), Touch::NotOurs);
        // Read by a leaf outside our image called from ours: ours (stack top).
        shut(at, at, PAGE);
        assert_eq!(touch(at, false, 0x10, || (ours, [0; TRAIL])), Touch::Opened);
        // Freed by the title: forgotten, not opened.
        shut(at, at, PAGE);
        with_shut(|s| assert!(s.contains_key(&(at / PAGE))));
        let range = at / PAGE..at / PAGE + 2;
        with_shut(|s| s.retain(|p, _| !range.contains(p)));
        assert_eq!(touch(at, false, ours, || (0, [0; TRAIL])), Touch::NotOurs);
        set_protection(at / PAGE, 2, PAGE_READWRITE);
    }

    #[test]
    fn reads_are_told_apart_by_whose_refresh_they_were() {
        let owner = 0x1_0000_0000;
        assert_eq!(by_whom(owner, Some((owner, true))), BY_OWN);
        assert_eq!(by_whom(owner, Some((owner, false))), BY_OWN);
        assert_eq!(by_whom(owner, Some((owner + PAGE, true))), BY_OTHER_WATCHED);
        assert_eq!(by_whom(owner, Some((owner - PAGE, false))), BY_OTHER_WHOLE);
        assert_eq!(by_whom(owner, None), BY_NONE);
    }

    #[test]
    fn our_own_code_is_in_our_image() {
        let here = our_own_code_is_in_our_image as *const () as usize;
        assert!(in_our_image(here));
        assert!(!in_our_image(0x10));
        assert!(module_of(here).contains(".exe+"));
        // This test's own stack holds return addresses into the test binary.
        let rsp: usize;
        // SAFETY: reads the stack pointer only.
        unsafe { std::arch::asm!("mov {}, rsp", out(reg) rsp, options(nomem, nostack, preserves_flags)) };
        assert!(trail(rsp).iter().any(|&t| t != 0));
    }
}
