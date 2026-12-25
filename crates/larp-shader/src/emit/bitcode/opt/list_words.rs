//! `LARP_LIST_WORDS_EARLY` (on by default since 1.5 RC11, `=0` turns it off;
//! [`Module::hoist_list_words`]): the reads of the
//! stage's table lists (`t<SLOT_TABLES>`, the dword of each view a program takes from a table)
//! made in the entry block, where their places are known there, instead of in the block that
//! uses the view.
//!
//! The lowering reads a view's list dword right before the view's first use, so in a program
//! with many views behind branches (a full-screen composite: some 30 textures and a constant
//! view, each behind its own feature test) every sample waits for a read of the list, then for
//! the descriptor that read names, inside the branch. Read in the entry block, all the list
//! reads are made at once, before the first branch, and reads of the same dword in blocks that
//! do not lie one above the other become one (the merge rounds after this pass: one value for
//! one sum, one read for one place of a buffer the program cannot change).
//!
//! Exact:
//!
//! - the lists are the host's own: written into the list's scratch while it is recorded, before
//!   the draw or dispatch, read through a raw view of that scratch (a range of one view in the
//!   view heap, `larp-gpu` `draw.rs` "the stage's table lists"); no view of the title's lies in
//!   them and no program writes them, so a read gives the same dword wherever it is made;
//! - that view has a size: D3D12 bounds every raw read through it, a read past its end gives 0
//!   and never faults, so a read made where the program would not have made it is harmless
//!   (the raw views read through root parameters, `t<SLOT_SHIFTS>` and `t<SLOT_STRIDES>`, have
//!   no bounds and are left where they are);
//! - what moves with a read is the arithmetic of its place (no division, no memory, no call
//!   but those without any effect), made of values the entry block has: the same values
//!   wherever it is made;
//! - nothing that reads a moved value moves, and the entry block lies above every block.
//!
//! At most [`MOST`] reads move in a program.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::super::{Attr, Bin, Const, Module, Op, V, for_each_operand};
use super::Effect;
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_TABLES};

/// The most reads one program moves.
const MOST: usize = 64;
/// The deepest chain of arithmetic a read's place may need moved with it.
const DEPTH: u32 = 12;

/// Over this process's translations: programs whose list reads moved, the reads moved, the
/// arithmetic moved with them.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[cfg(test)]
thread_local! {
    /// The reads moved on this thread since a test set it (a translation's, the corpus test).
    pub(super) static MOVED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// [`COUNTS`]: programs changed, reads moved, arithmetic moved with them.
pub(crate) fn counts() -> [u64; 3] {
    COUNTS.each_ref().map(|c| c.load(Relaxed))
}

impl Module {
    /// Whether `h` is the annotated handle of `t<SLOT_TABLES>` (an SRV in [`ROOT_CBV_SPACE`]),
    /// as `Shader::root_srv_handle` makes it.
    fn is_table_lists_handle(&self, h: V) -> bool {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(i) = v else { return None };
            let Op::Call(f, args) = &self.insts[i as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let binding = || -> Option<bool> {
            let annotated = call(h, "dx.op.annotateHandle")?;
            let made = call(*annotated.get(1)?, "dx.op.createHandleFromBinding")?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            Some(
                field(0)? == u64::from(SLOT_TABLES)
                    && field(1)? == u64::from(SLOT_TABLES)
                    && field(2)? == u64::from(ROOT_CBV_SPACE)
                    && field(3)? == 0,
            )
        };
        binding().unwrap_or(false)
    }

    /// A read of the table lists: a `rawBufferLoad` through [`Self::is_table_lists_handle`]'s
    /// handle.
    fn is_table_lists_read(&self, i: u32) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.")
            && args.get(1).is_some_and(|&h| self.is_table_lists_handle(h))
    }

    /// See the module's text. Returns the reads moved.
    pub(in crate::emit::bitcode) fn hoist_list_words(&mut self) -> u32 {
        if self.blocks.len() < 2 {
            return 0;
        }
        let reached = self.reached();
        let effects = self.effects();
        let mut walk = Walk {
            block_of: vec![usize::MAX; self.insts.len()],
            join: vec![false; self.insts.len()],
            known: vec![0u8; self.insts.len()],
            movable: vec![false; self.insts.len()],
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                walk.block_of[p as usize] = b;
                walk.join[p as usize] = true;
            }
            for &i in &blk.body {
                walk.block_of[i as usize] = b;
                // Arithmetic that may be made where it was not.
                walk.movable[i as usize] = match &self.insts[i as usize].op {
                    Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) | Op::Load(_) | Op::Phi(_) => false,
                    Op::Call(f, _) => self.funcs[*f as usize].attr == Some(Attr::ReadNone),
                    _ => self.class(&effects, i) == Effect::Pure,
                };
            }
        }
        let mut moved: Vec<u32> = Vec::new();
        let mut reads = 0u32;
        let mut arithmetic = 0u64;
        for b in 1..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            for k in 0..self.blocks[b].body.len() {
                if reads as usize >= MOST {
                    break;
                }
                let i = self.blocks[b].body[k];
                if !self.is_table_lists_read(i) {
                    continue;
                }
                let mut operands = Vec::new();
                for_each_operand(&self.insts[i as usize].op, |o| operands.push(o));
                let mut plan = Vec::new();
                if !operands.into_iter().all(|o| walk.reach(self, o, DEPTH, &mut plan)) {
                    // (arithmetic planned for this read alone is unknown again)
                    for p in plan {
                        walk.known[p as usize] = 0;
                    }
                    continue;
                }
                arithmetic += plan.len() as u64;
                moved.extend(plan);
                moved.push(i);
                reads += 1;
            }
        }
        if reads == 0 {
            return 0;
        }
        let set: std::collections::HashSet<u32> = moved.iter().copied().collect();
        for blk in self.blocks.iter_mut().skip(1) {
            blk.body.retain(|i| !set.contains(i));
        }
        self.blocks[0].body.extend_from_slice(&moved);
        COUNTS[0].fetch_add(1, Relaxed);
        COUNTS[1].fetch_add(u64::from(reads), Relaxed);
        COUNTS[2].fetch_add(arithmetic, Relaxed);
        #[cfg(test)]
        MOVED.set(MOVED.get() + reads);
        reads
    }
}

/// What [`Module::hoist_list_words`] knows of the instructions.
struct Walk {
    /// The block each is made in (`usize::MAX`: in no block reached).
    block_of: Vec<usize>,
    /// A join (made where ways meet: never moved).
    join: Vec<bool>,
    /// 1: the entry block has it or will; 2: it cannot be had there; 0: not looked at.
    known: Vec<u8>,
    /// Arithmetic that may be made where it was not (no division, no memory, a call only
    /// without any effect).
    movable: Vec<bool>,
}

impl Walk {
    /// Whether `v` can be had in the entry block; the arithmetic to move for it is added to
    /// `plan`, operands first.
    fn reach(&mut self, m: &Module, v: V, depth: u32, plan: &mut Vec<u32>) -> bool {
        let V::Inst(i) = v else { return true };
        let at = i as usize;
        if self.block_of[at] == 0 && !self.join[at] {
            return true;
        }
        match self.known[at] {
            1 => return true,
            2 => return false,
            _ => {}
        }
        if self.block_of[at] == usize::MAX || self.join[at] || !self.movable[at] {
            self.known[at] = 2;
            return false;
        }
        if depth == 0 {
            return false;
        }
        let mut operands = Vec::new();
        for_each_operand(&m.insts[at].op, |o| operands.push(o));
        for o in operands {
            if !self.reach(m, o, depth - 1, plan) {
                // (not "cannot": a shallower walk may still find it within its depth)
                return false;
            }
        }
        self.known[at] = 1;
        plan.push(i);
        true
    }
}

#[cfg(test)]
#[path = "list_words_tests.rs"]
mod tests;
