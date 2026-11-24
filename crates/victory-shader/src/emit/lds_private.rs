//! Wave64-to-Wave32 lane-private LDS analysis: detects compute programs whose
//! every LDS access addresses only words derived from per-lane entry VGPRs
//! (thread ID), uniforms, and constants — never from memory or shared LDS.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};

/// Whether every LDS access's address derives only from per-lane values
/// (the entry VGPRs, which hold the thread's id) and uniforms and
/// constants, never from memory or another lane's LDS word. Such accesses
/// need no ordering between the host waves: each console lane touches only
/// the words its own address names, and the thread relabelling gives each
/// host wave its own console lanes' words. `VICTORY_WAVE_LDS_ASSUME=1`
/// assumes this for every program.
pub(super) fn lds_lane_private(p: &Program) -> bool {
    if std::env::var_os("VICTORY_WAVE_LDS_ASSUME").is_some_and(|v| v == "1") {
        return true;
    }
    let mut def: HashMap<Value, &Inst> = HashMap::new();
    for block in &p.blocks {
        for inst in &block.insts {
            for &(_, v) in &inst.writes {
                def.insert(v, inst);
            }
        }
    }
    let inputs: HashMap<Value, Reg> = p.inputs.iter().cloned().map(|(r, v)| (v, r)).collect();
    // Taint bits: 1 = per-lane (entry VGPR), 2 = uniform, 4 = unknown (memory/LDS/cycle).
    fn taint(
        v: Value,
        def: &HashMap<Value, &Inst>,
        inputs: &HashMap<Value, Reg>,
        seen: &mut HashSet<Value>,
    ) -> u8 {
        if !seen.insert(v) {
            return 4;
        }
        if let Some(&reg) = inputs.get(&v) {
            return match reg {
                Reg::V(_) => 1,
                _ => 2,
            };
        }
        let Some(inst) = def.get(&v) else { return 4 };
        let name = inst.name();
        // A read of memory or of shared LDS is not provably per-lane.
        if matches!(inst.fields, Fields::Buffer { .. } | Fields::Smem { .. })
            || (matches!(inst.fields, Fields::Ds { .. })
                && !name.starts_with("ds_swizzle")
                && !name.contains("permute"))
        {
            return 4;
        }
        let mut t = 2u8;
        for &(reg, sv) in &inst.reads {
            if matches!(
                reg,
                Reg::Scc | Reg::S(106..=107) | Reg::S(crate::ir::EXEC..=127)
            ) {
                continue; // vcc/exec are wave-wide bookkeeping, not address data
            }
            t |= taint(sv, def, inputs, seen);
        }
        t
    }
    for block in &p.blocks {
        for inst in &block.insts {
            let name = inst.name();
            if !matches!(inst.fields, Fields::Ds { .. })
                || name.starts_with("ds_swizzle")
                || name.contains("permute")
            {
                continue;
            }
            let Fields::Ds { addr, .. } = &inst.fields else {
                continue;
            };
            let Some(Operand::Vector { reg, dwords }) = addr else {
                return false;
            };
            let values: Vec<Value> = inst
                .reads
                .iter()
                .filter(|&(r, _)| *r == Reg::V(*reg))
                .map(|&(_, v)| v)
                .take(*dwords as usize)
                .collect();
            if values.is_empty() {
                return false;
            }
            for v in values {
                let mut seen = HashSet::new();
                let t = taint(v, &def, &inputs, &mut seen);
                // Must depend on per-lane entry VGPRs and not on unknown/memory data.
                if (t & 1) == 0 || (t & 4) != 0 {
                    return false;
                }
            }
        }
    }
    true
}
