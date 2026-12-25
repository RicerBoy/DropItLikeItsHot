//! `LARP_RQ_DEAD_LDS=1` (off): the group memory a ray-query program no longer reads.
//!
//! The title's trace programs keep the stack of their inlined structure walks in LDS: the code
//! before each walk fills it with the empty mark (`ds_write_b32` of -1 at the lane's slots), the
//! walk pushes and pops nodes there. Where [`super::sites`] replaces every walk of a program by
//! a host ray query, the walks' own accesses go with them, but the fills before the walks stay,
//! and with them the console's whole allocation (512 dwords in b58eb3ca / 6d7fe774): the host
//! sets aside group memory for a stack nothing reads.
//!
//! With the switch, a compute program whose sites were substituted and in which, after the
//! substitution, no instruction reads LDS (every LDS access left is a plain `ds_write*`; no
//! read, no atomic, no `src2` form, no GDS, no load into LDS) loses those writes and its LDS
//! allocation (the program's header, so the lowering sizes its group memory from its own
//! dwords only). Exact by construction: memory no instruction reads cannot change a result,
//! and a write that writes no register leaves no value behind; the address arithmetic that fed
//! only those writes is dead code the clean-up passes take. A program with any other LDS access,
//! with an LDS size of its own by hash (`by_hash::LDS_BYTES`), or not of the compute stage, is
//! left as it was.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::gfx10::Fields;
use crate::ir::{Inst, Program};
use crate::native::{NativeProgram, StageIo};

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the switch is on (read once).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| dilih_core::switch::on("LARP_RQ_DEAD_LDS"))
}

/// Programs stripped, LDS bytes freed, writes removed, over this process's translations.
static PROGRAMS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);

/// [`PROGRAMS`], [`BYTES`], [`WRITES`].
pub(crate) fn counts() -> [u64; 3] {
    [PROGRAMS.load(Relaxed), BYTES.load(Relaxed), WRITES.load(Relaxed)]
}

/// What an instruction is to the program's LDS.
#[derive(Debug, PartialEq, Eq)]
enum Access {
    /// No LDS access (cross-lane `ds_swizzle` / `ds_permute` / `ds_bpermute` among them: they
    /// move registers between lanes and touch no memory).
    None,
    /// A plain write of registers to LDS that writes no register.
    Write,
    /// Anything that reads LDS or may (reads, atomics, `src2` forms, GDS, append/consume,
    /// GWS, loads into LDS, `ds_nop`).
    Other,
}

fn access(inst: &Inst) -> Access {
    let name = inst.name();
    match &inst.fields {
        Fields::Ds { .. } if name.starts_with("ds_swizzle") || name.contains("permute") => Access::None,
        Fields::Ds { gds: false, dst: None, .. }
            if name.starts_with("ds_write") && !name.contains("src2") && inst.writes.is_empty() =>
        {
            Access::Write
        }
        Fields::Ds { .. } => Access::Other,
        Fields::Buffer { lds: true, .. } | Fields::Flat { lds: true, .. } => Access::Other,
        // (a pixel program's interpolation reads LDS: not of the compute stage, refused below;
        // an `lds_direct` operand the lowering refuses, so no translated program has one)
        Fields::Vintrp { .. } => Access::Other,
        _ => Access::None,
    }
}

/// `native` and `q` (`native`'s program with its sites substituted) without LDS: the header's
/// allocation cleared and every LDS write removed, with the bytes freed; `None` where some
/// instruction of `q` may read LDS, none writes it, the program has none, or it is not a
/// compute program.
pub(crate) fn strip(native: &NativeProgram, q: &Program) -> Option<(NativeProgram, Program, u32)> {
    let StageIo::Cs(cs) = native.io else { return None };
    let bytes = cs.lds_bytes();
    // (a size by hash is the program's own: left as it is)
    if bytes == 0 || super::by_hash::lds_bytes(&native.code, &cs) != bytes {
        return None;
    }
    let mut writes = 0u64;
    for inst in q.blocks.iter().flat_map(|b| &b.insts) {
        match access(inst) {
            Access::None => {}
            Access::Write => writes += 1,
            Access::Other => return None,
        }
    }
    // (no write left: the walks took them all, and the clean-up drops the unused array)
    if writes == 0 {
        return None;
    }
    let mut out = q.clone();
    for b in &mut out.blocks {
        b.insts.retain(|i| access(i) != Access::Write);
    }
    let mut n = native.clone();
    let mut io = cs;
    // (`COMPUTE_PGM_RSRC2.LDS_SIZE`, bits 15..23: `ComputeIo::lds_bytes`)
    io.rsrc2 &= !(0x1FF << 15);
    n.io = StageIo::Cs(io);
    PROGRAMS.fetch_add(1, Relaxed);
    BYTES.fetch_add(u64::from(bytes), Relaxed);
    WRITES.fetch_add(writes, Relaxed);
    Some((n, out, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10::{Encoding, Instruction, Operand};

    const V0: Operand = Operand::Vector { reg: 0, dwords: 1 };

    /// An LDS instruction `name` (by the opcode table) with `dst` and `gds`.
    fn ds(name: &'static str, dst: Option<Operand>, gds: bool) -> Inst {
        let machine = (0..256u16)
            .map(|opcode| Instruction { offset: 0, encoding: Encoding::Ds, opcode, words: Vec::new() })
            .find(|m| m.name() == Some(name))
            .unwrap_or_else(|| panic!("{name}: not in the table"));
        let writes = dst.map(|_| vec![(crate::ir::Reg::V(0), crate::ir::Value(1))]).unwrap_or_default();
        Inst {
            machine,
            fields: Fields::Ds { dst, addr: None, data: Vec::new(), offset0: 0, offset1: 0, gds },
            reads: Vec::new(),
            writes,
        }
    }

    #[test]
    fn only_plain_writes_count_as_writes() {
        assert_eq!(access(&ds("ds_write_b32", None, false)), Access::Write);
        assert_eq!(access(&ds("ds_write2_b64", None, false)), Access::Write);
        assert_eq!(access(&ds("ds_write_b32", None, true)), Access::Other);
        assert_eq!(access(&ds("ds_write_src2_b32", None, false)), Access::Other);
        assert_eq!(access(&ds("ds_read_b32", Some(V0), false)), Access::Other);
        assert_eq!(access(&ds("ds_add_u32", None, false)), Access::Other);
        assert_eq!(access(&ds("ds_wrxchg_rtn_b32", Some(V0), false)), Access::Other);
        assert_eq!(access(&ds("ds_swizzle_b32", Some(V0), false)), Access::None);
        assert_eq!(access(&ds("ds_bpermute_b32", Some(V0), false)), Access::None);
    }
}
