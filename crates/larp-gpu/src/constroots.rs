//! `LARP_CS_CONST_ROOTS` (on by default since 1.5 RC5, a translation switch): the host's side of the root
//! constant buffers a compute program reads its tables' constant views through
//! (`larp_shader::emit::HostShader::const_roots`, `larp-shader` `emit/lower/roots.rs`).
//!
//! At each bind (`crate::draw`, `State::const_roots`) the list word of the view's table entry
//! says where its constants lie: in the heap view (the title's graphics heap fed in the card's
//! memory, `larp_shader::emit::CONSTANTS_IN_HEAP`), or at the raw view the bind made of them
//! (`HostHeap::raw_at`). The root constant buffer is bound at that address taken down to 256
//! bytes, and the view's user-data dword says the rows to skip to its first byte and the rows
//! the program may read ([`place`]). Where neither is known (a null view, a table entry with no
//! constants, a view off 16 bytes) it is bound at 64 KiB of zeros, which is what the raw view the
//! program reads otherwise shows there.
//!
//! The idea is larp-more-better v0.4.1's promoted constant buffers (`crates/larp-gpu/src/draw.rs`
//! `promoted_va`, commit 97d0b6f, GPL-3.0-or-later); the bounds and the zero rows are ours.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// The rows a root constant buffer shows: 64 KiB.
const WINDOW_ROWS: u64 = 4096;

/// Where to bind the root constant buffer of a view whose first byte is at GPU address `gpu`,
/// with `len` bytes of it to read and `room` bytes of memory from there: the address (on 256
/// bytes) and the view's user-data dword (`larp_shader::emit::USER_CONST_ROOT`: the rows to
/// skip, bits 0..4; the rows the program may read from the view's first byte, bits 4..17, at
/// least 1). None where the view does not begin on 16 bytes or nothing of it may be read.
pub(crate) fn place(gpu: u64, len: u64, room: u64) -> Option<(u64, u32)> {
    if gpu == 0 || !gpu.is_multiple_of(16) {
        return None;
    }
    let bound = gpu & !255;
    let skip = (gpu - bound) / 16;
    let rows = (len.min(room) / 16).min(WINDOW_ROWS - skip);
    (rows > 0).then_some((bound, skip as u32 | (rows as u32) << 4))
}

/// Where the view at list word `word` of a table in `heap` is bound ([`place`]).
pub(crate) fn of_word(heap: &crate::descriptor::host::HostHeap, word: u32) -> Option<(u64, u32)> {
    if word & larp_shader::emit::CONSTANTS_IN_HEAP != 0 {
        // (the shader takes the offset as the word's low 28 bits, in units of 16 bytes)
        let (gpu, room) = heap.heap_view_place(u64::from(word & 0x0fff_ffff) * 16)?;
        return place(gpu, room, room);
    }
    let (gpu, len, room) = heap.raw_place(word)?;
    place(gpu, len, room)
}

/// The 64 KiB of zeros a view no bytes are known for is bound at, and its dword (no rows to
/// skip, every row readable).
pub(crate) fn zeros() -> Option<(u64, u32)> {
    static ZEROS: std::sync::OnceLock<Option<(ID3D12Resource, u64)>> = std::sync::OnceLock::new();
    let made = ZEROS.get_or_init(|| {
        let bytes = WINDOW_ROWS * 16;
        let (buffer, data) = crate::host::host()?.upload_buffer(crate::hostmem::Pool::Bind, bytes)?;
        crate::host::name(&buffer, || "root constant buffer zeros (LARP_CS_CONST_ROOTS)".to_owned());
        // SAFETY: the buffer's whole mapping; a live buffer.
        let gpu = unsafe {
            std::ptr::write_bytes(data, 0, bytes as usize);
            buffer.GetGPUVirtualAddress()
        };
        Some((buffer, gpu))
    });
    made.as_ref().map(|(_, gpu)| (*gpu, zeros_dword()))
}

/// The user-data dword of the zeros ([`zeros`]): no rows to skip, every row readable.
fn zeros_dword() -> u32 {
    (WINDOW_ROWS as u32) << 4
}

/// `LARP_CONST_ROOT_HOST_BOUNDS` (`larp_shader::emit::const_root_host_bounds`): whether a view
/// bound with user-data dword `dword` ([`place`], [`zeros`]) is short of what a program whose
/// reads of it end at byte `max_bytes` reads: the rows it may be read at do not reach the
/// program's last row. Such a program, translated with no bound of its own, would read past
/// them (the root constant buffer has no size), where its bounded form reads 0: the dispatch
/// runs that form instead (`crate::draw`, `State::bind`).
pub(crate) fn short(dword: u32, max_bytes: u32) -> bool {
    let rows = dword >> 4 & 0x1fff;
    rows < max_bytes.div_ceil(16)
}

/// `LARP_CONST_ROOT_HOST_BOUNDS`: dispatches whose root constant buffers were checked, those
/// with a view short of what the program reads (run with its bounded form), and those refused
/// (no bounded form could be made: the dispatch is dropped, said once), since the start.
static BOUNDS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// One more dispatch checked ([`BOUNDS`]): `short`, and if so whether it was `refused`.
pub(crate) fn count_bounds(short: bool, refused: bool) {
    BOUNDS[0].fetch_add(1, Relaxed);
    if short {
        BOUNDS[1].fetch_add(1, Relaxed);
    }
    if refused {
        BOUNDS[2].fetch_add(1, Relaxed);
    }
}

/// [`BOUNDS`] since the start: checked, short, refused.
pub(crate) fn bounds_counts() -> [u64; 3] {
    BOUNDS.each_ref().map(|c| c.load(Relaxed))
}

/// Views bound at their bytes and at zeros since the start.
static BOUND: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// One more view bound (`at_bytes`: at its bytes, else at zeros); a line every 2^20 of them.
pub(crate) fn count(at_bytes: bool) {
    let n = BOUND[usize::from(!at_bytes)].fetch_add(1, Relaxed) + 1;
    let (bytes, zeros) = (BOUND[0].load(Relaxed), BOUND[1].load(Relaxed));
    if ((bytes + zeros).is_power_of_two() && bytes + zeros >= 1 << 10) || n == 1 {
        tracing::info!(
            at_bytes = bytes,
            at_zeros = zeros,
            "root constant buffers (LARP_CS_CONST_ROOTS): views bound at their bytes, and at zeros (a null view, or none \
             known) since the start"
        );
    }
}

/// `LARP_COMPOSITE_LEAN`: a draw's views (a composite pixel program's) bound at their bytes and
/// at zeros since the start.
static DRAW_BOUND: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// One more view of a draw bound ([`DRAW_BOUND`]; `at_bytes`: at its bytes, else at zeros).
pub(crate) fn count_draw(at_bytes: bool) {
    DRAW_BOUND[usize::from(!at_bytes)].fetch_add(1, Relaxed);
}

/// [`DRAW_BOUND`] since the start: at their bytes, at zeros.
pub(crate) fn draw_counts() -> [u64; 2] {
    DRAW_BOUND.each_ref().map(|c| c.load(Relaxed))
}

/// `LARP_GFX_ROOTS_TARGETED`: draws whose root constant buffers (read with no bound) were checked,
/// those with a view short of what a program reads (drawn with the pipeline's bounded form),
/// and those refused (no bounded form could be made: the draw is dropped), since the start.
static DRAW_BOUNDS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// One more draw checked ([`DRAW_BOUNDS`]): `short`, and if so whether it was `refused`.
pub(crate) fn count_draw_bounds(short: bool, refused: bool) {
    DRAW_BOUNDS[0].fetch_add(1, Relaxed);
    if short {
        DRAW_BOUNDS[1].fetch_add(1, Relaxed);
    }
    if refused {
        DRAW_BOUNDS[2].fetch_add(1, Relaxed);
    }
}

/// [`DRAW_BOUNDS`] since the start: checked, short, refused.
pub(crate) fn draw_bounds_counts() -> [u64; 3] {
    DRAW_BOUNDS.each_ref().map(|c| c.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::place;

    #[test]
    fn a_view_is_bound_on_256_bytes_with_its_rows_to_skip_and_read() {
        // on 256 bytes: nothing to skip, 512 bytes readable
        assert_eq!(place(0x1_0000, 512, 4096), Some((0x1_0000, 32 << 4)));
        // 48 bytes in: 3 rows to skip; room shorter than the view holds the rows
        assert_eq!(place(0x1_0030, 4096, 160), Some((0x1_0000, 3 | 10 << 4)));
        // the 64 KiB window minus the rows skipped
        assert_eq!(place(0x1_00f0, 1 << 20, 1 << 20), Some((0x1_0000, 15 | (4096 - 15) << 4)));
        // off 16 bytes, at 0, or nothing to read: none
        assert_eq!(place(0x1_0004, 512, 512), None);
        assert_eq!(place(0, 512, 512), None);
        assert_eq!(place(0x1_0000, 8, 4096), None);
    }

    #[test]
    fn a_view_is_short_where_its_rows_end_before_the_programs_last_row() {
        use super::{short, zeros_dword};
        // 32 readable rows: 512 bytes are covered, 513 are not
        let (_, dword) = place(0x1_0000, 512, 4096).expect("placed");
        assert!(!short(dword, 512));
        assert!(!short(dword, 4));
        assert!(short(dword, 513));
        // 3 rows skipped, 10 readable: the program's rows count from the view's first byte
        let (_, dword) = place(0x1_0030, 4096, 160).expect("placed");
        assert!(!short(dword, 160));
        assert!(short(dword, 161));
        // the zeros cover every row a program reads through one (CONST_ROOT_REACH)
        assert!(!short(zeros_dword(), larp_shader::emit::CONST_ROOT_REACH));
        // a view as large as the window less its skipped rows covers the reach too
        let (_, dword) = place(0x1_00f0, 1 << 20, 1 << 20).expect("placed");
        assert!(!short(dword, larp_shader::emit::CONST_ROOT_REACH));
    }

    #[test]
    fn a_root_constant_buffer_is_on_256_bytes_and_its_readable_rows_stay_in_the_memory_given() {
        use super::{WINDOW_ROWS, zeros_dword};
        // (D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT: some cards fault on another address)
        for gpu in (0x4_0000u64..0x4_0400).step_by(16) {
            for room in [16u64, 48, 256, 4096, 65_520, 65_536, 1 << 20] {
                for len in [16u64, 1352, 65_536, 1 << 30] {
                    let Some((bound, dword)) = place(gpu, len, room) else { continue };
                    let (skip, rows) = (u64::from(dword & 15), u64::from(dword >> 4 & 0x1fff));
                    assert_eq!(bound % 256, 0, "{gpu:#x}");
                    assert!(bound <= gpu && gpu - bound < 256);
                    assert_eq!(bound + skip * 16, gpu);
                    // every row a program may read (bounded: up to the last readable one;
                    // unbounded: only where they cover what it reads) lies in the bytes given
                    assert!(rows * 16 <= room.min(len), "{gpu:#x} {len} {room}");
                    assert!(skip + rows <= WINDOW_ROWS);
                }
            }
        }
        // the zeros: their own 64 KiB, every row of the window readable
        assert_eq!(u64::from(zeros_dword() >> 4), WINDOW_ROWS);
    }

    #[test]
    fn the_dword_fits_the_bits_the_shader_reads() {
        for (gpu, len) in [(0x2_0000u64, 1u64 << 30), (0x2_00f0, 1 << 30), (0x2_0010, 16)] {
            let (bound, dword) = place(gpu, len, len).expect("placed");
            let (skip, rows) = (dword & 15, dword >> 4 & 0x1fff);
            assert_eq!(dword >> 17, 0);
            assert_eq!(bound + u64::from(skip) * 16, gpu);
            assert!(rows >= 1 && u64::from(skip + rows) <= 4096);
        }
    }
}
