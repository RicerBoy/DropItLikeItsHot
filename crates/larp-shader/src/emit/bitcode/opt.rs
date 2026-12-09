//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`LICM`]: loop-invariant code motion moves pure computations and
//!   non-speculative unchanging reads (descriptor handles, constant-buffer
//!   loads, resource dimensions, [`FIXED`] reads) out of natural loops into
//!   a loop preheader (splitting a guarded entry edge when needed so nothing
//!   is speculated when the loop runs zero times).
//!
//! Which passes run is `emit::shader_opt()` (`LARP_SHADER_OPT`), part of
//! the translation and so of the shader cache's key.

use std::collections::HashMap;

use super::{
    Attr, Bin, Cast, Const, Func, MdDef, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred,
    successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// Loop-invariant code motion (opt-in bit `128`, not in [`MODULE`]/[`ALL`]
/// by default because hoisting values across large loops can raise VGPR
/// pressure on NVIDIA GPUs).
pub const LICM: u32 = 128;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED;
/// Every pass enabled by default.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

/// What makes two instructions without an effect the same value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Key {
    Bin(u8, u8, V, V),
    Cast(u8, Ty, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    Gep(Ty, V, Vec<V>),
    Load(V),
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Dominator-tree DFS entry/exit timestamps (`0` for unreachable blocks).
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl Tree {
    #[inline]
    fn dominates(&self, a: usize, b: usize) -> bool {
        self.tin[a] != 0
            && self.tin[b] != 0
            && self.tin[a] <= self.tin[b]
            && self.tout[b] <= self.tout[a]
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there,
/// and comparisons (by their operands) with a known outcome.
#[derive(Default)]
struct Facts {
    bits: HashMap<V, bool>,
    compares: HashMap<(u8, V, V), bool>,
}

/// The facts a block added, to forget when its part of the tree is done.
#[derive(Default)]
struct Learned {
    bits: Vec<V>,
    compares: Vec<(u8, V, V)>,
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED | LICM) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..6 {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
                }
                if passes & LICM != 0 {
                    changed |= self.licm(passes);
                }
                if !changed {
                    break;
                }
            }
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        let mut tin = vec![0u32; n];
        let mut tout = vec![0u32; n];
        if n > 0 {
            let mut timer = 0u32;
            let mut dfs = vec![(0usize, false)];
            while let Some((b, leaving)) = dfs.pop() {
                if leaving {
                    tout[b] = timer;
                } else {
                    timer += 1;
                    tin[b] = timer;
                    dfs.push((b, true));
                    for &c in children[b].iter().rev() {
                        dfs.push((c, false));
                    }
                }
            }
        }
        Tree {
            order,
            children,
            preds,
            tin,
            tout,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, learned: &mut Learned, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits.contains_key(&v) {
            return;
        }
        facts.bits.insert(v, holds);
        learned.bits.push(v);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, learned, depth - 1);
                self.learn(b, true, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, learned, depth - 1);
                self.learn(b, false, facts, learned, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, learned, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    learned.compares.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The value of a 32-bit float that is a constant, given as one or as a
    /// cast of an integer constant.
    pub(crate) fn float_k(&self, v: V) -> Option<f32> {
        let (v, cast) = match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, x) => (x, true),
                _ => return None,
            },
            _ => (v, false),
        };
        let V::Const(i) = v else { return None };
        match &self.consts[i as usize].1 {
            Const::Float(bits) if !cast => Some(f32::from_bits(*bits)),
            Const::Int(_) if cast => {
                let (bits, x) = self.int_k(v)?;
                (bits == 32).then_some(f32::from_bits(x as u32))
            }
            _ => None,
        }
    }

    /// Whether `v` is taken as a number and no infinity (`LARP_LEGACY_FINITE`, from Darner's
    /// `assumed_finite`): a finite constant, a constant buffer, texture or buffer read, a sum,
    /// product or select of such values (an overflow to infinity taken not to happen), or
    /// another lane's copy of one; `depth` instructions deep at most. An assumption, not a
    /// proof: a float texture or buffer can hold an infinity or NaN.
    pub(crate) fn assumed_finite(&self, v: V, depth: u32) -> bool {
        if self.float_k(v).is_some_and(f32::is_finite) {
            return true;
        }
        let (Some(depth), V::Inst(i)) = (depth.checked_sub(1), v) else { return false };
        let of = |x: V| self.assumed_finite(x, depth);
        let opcode = |args: &[V]| args.first().and_then(|a| self.int_k(*a)).map(|k| k.1);
        let inst = &self.insts[i as usize];
        // (integer arithmetic on a float's bits makes any bits)
        let float = self.int_bits(inst.ty).is_none();
        match &inst.op {
            Op::Cast(Cast::Bitcast, x) => of(*x),
            Op::Extract(V::Inst(j), _) => match &self.insts[*j as usize].op {
                // cbufferLoadLegacy; sample, load and gather; bufferLoad, rawBufferLoad
                Op::Call(_, args) => matches!(opcode(args), Some(59..=66 | 73 | 68 | 139)),
                _ => false,
            },
            Op::Bin(Bin::Mul | Bin::Add | Bin::Sub, a, b) if float => of(*a) && of(*b),
            Op::Select(_, a, b) => of(*a) && of(*b),
            // WaveReadLaneAt/First, QuadReadLaneAt, QuadOp: a lane read moves a value, it makes none.
            Op::Call(_, args) if args.len() >= 2 && matches!(opcode(args), Some(117 | 118 | 122 | 123)) => {
                of(args[1])
            }
            _ => false,
        }
    }

    /// An upper bound on the unsigned value of the 32-bit integer `v` (`u32::MAX` where
    /// none is known), from constants, clamps (`UMin`), masks, bit field extracts, thread
    /// numbers and the shifts, sums and products of those that cannot wrap: what
    /// `LARP_CLAMP_RANGE` takes a buffer offset's clamp as already done by
    /// (`shader::Shader::op`); `depth` instructions deep at most. A join is unknown (its
    /// operands may come later).
    pub(crate) fn upper_bound(&self, v: V, depth: u32) -> u64 {
        const ANY: u64 = 0xFFFF_FFFF;
        if let Some((_, k)) = self.int_k(v) {
            return k;
        }
        let (Some(depth), V::Inst(i)) = (depth.checked_sub(1), v) else { return ANY };
        let ub = |x: V| self.upper_bound(x, depth);
        let fit = |b: u64| b.min(ANY);
        let k = |x: V| self.int_k(x).map(|k| k.1);
        let inst = &self.insts[i as usize];
        if self.int_bits(inst.ty) != Some(32) {
            return ANY;
        }
        match &inst.op {
            Op::Bin(op, a, b) => match op {
                Bin::And => ub(*a).min(ub(*b)),
                // (a | b and a ^ b are at most a + b; a bound past 2^32 - 1 is none)
                Bin::Add | Bin::Or | Bin::Xor => fit(ub(*a) + ub(*b)),
                Bin::Mul => fit(ub(*a) * ub(*b)),
                Bin::Shl => match k(*b) {
                    Some(s) if s < 32 => fit(ub(*a) << s),
                    _ => ANY,
                },
                Bin::LShr => match k(*b) {
                    Some(s) if s < 32 => ub(*a) >> s,
                    _ => ANY,
                },
                Bin::UDiv => ub(*a),
                Bin::URem => match k(*b) {
                    Some(d) if d > 0 => ub(*a).min(d - 1),
                    _ => ANY,
                },
                _ => ANY,
            },
            Op::Select(_, a, b) => ub(*a).max(ub(*b)),
            Op::Cast(Cast::ZExt, x) => self.int_bits(self.type_of(*x)).map_or(ANY, |bits| ub(*x).min(mask(bits))),
            Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.") => {
                match args.first().and_then(|a| k(*a)) {
                    // UMax(a, b)
                    Some(39) if args.len() == 3 => ub(args[1]).max(ub(args[2])),
                    // UMin(a, b)
                    Some(40) if args.len() == 3 => ub(args[1]).min(ub(args[2])),
                    // Ubfe(width, offset, value): the width taken mod 32, 0 giving 0
                    Some(52) if args.len() == 4 => k(args[1]).map_or(ANY, |w| (1u64 << (w & 31)) - 1),
                    // ThreadIdInGroup, FlattenedThreadIdInGroup: below a group's 1,024 threads
                    Some(95 | 96) => 1023,
                    // LegacyF32ToF16: low 16 bits hold the half, high 16 bits are zero
                    Some(130) => 0xFFFF,
                    _ => ANY,
                }
            }
            _ => ANY,
        }
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let fmf = self.insts[i as usize].fmf;
                // Fast-math float constant folding & identities (only when `fmf != 0`,
                // so strict IEEE ops like `intersect.rs` and `legacy_mul` stay untouched).
                if matches!(self.types[ty.0 as usize], TypeDef::Float) {
                    if fmf == 0 {
                        return None;
                    }
                    let (fa, fb) = (self.float_k(a), self.float_k(b));
                    if let (Some(x), Some(y)) = (fa, fb) {
                        let r = match op {
                            Bin::Add => x + y,
                            Bin::Sub => x - y,
                            Bin::Mul => x * y,
                            Bin::SDiv if y != 0.0 => x / y,
                            _ => return None,
                        };
                        if r.is_finite() {
                            return Some(self.f32(r.to_bits()));
                        }
                    }
                    if fmf & super::fmf::NO_SIGNED_ZEROS != 0 {
                        let is_zero = |k: Option<f32>| k.is_some_and(|v| v == 0.0);
                        let is_one = |k: Option<f32>| k.is_some_and(|v| v == 1.0);
                        if let Some(simple) = match op {
                            Bin::Add if is_zero(fb) => Some(a),
                            Bin::Add if is_zero(fa) => Some(b),
                            Bin::Sub if is_zero(fb) => Some(a),
                            Bin::Mul if is_one(fb) => Some(a),
                            Bin::Mul if is_one(fa) => Some(b),
                            Bin::SDiv if is_one(fb) => Some(a),
                            _ => None,
                        } {
                            return Some(simple);
                        }
                        // Double negation: `(-0.0 - (-0.0 - x))` -> `x`.
                        if op == Bin::Sub
                            && fa.is_some_and(|v| v == 0.0)
                            && let V::Inst(bi) = b
                            && self.insts[bi as usize].fmf & super::fmf::NO_SIGNED_ZEROS != 0
                            && let Op::Bin(Bin::Sub, p, q) = self.insts[bi as usize].op
                            && self.float_k(p).is_some_and(|v| v == 0.0)
                        {
                            return Some(q);
                        }
                    }
                    return None;
                }
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                if let Some(simple) = match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
                    _ => None,
                } {
                    return Some(simple);
                }
                // Redundant low-bit mask: `val & m == val` when `upper_bound(val) <= m`
                // for a contiguous low-bit mask `m` (e.g. `0xFFFF`, `0xFF`, `0x3FF`, `1`).
                // Also collapses disjoint bit-pack masks: `((old & ~m) | x) & m` -> `x & m`.
                if op == Bin::And {
                    let (val, m) = match (ka, kb) {
                        (None, Some(m)) => (a, m),
                        (Some(m), None) => (b, m),
                        _ => (a, 0),
                    };
                    if m != 0 {
                        if let V::Inst(vi) = val
                            && let Op::Cast(Cast::ZExt, src) = self.insts[vi as usize].op
                            && let Some(src_bits) = self.int_bits(self.type_of(src))
                            && (m & mask(src_bits)) == mask(src_bits)
                        {
                            return Some(val);
                        }
                        if bits == 32 && (m & (m + 1)) == 0 && self.upper_bound(val, 4) <= m {
                            return Some(val);
                        }
                        if let V::Inst(vi) = val
                            && let Op::Bin(Bin::Or, p, q) = self.insts[vi as usize].op
                        {
                            let disjoint = |x: V| -> bool {
                                if let V::Inst(xi) = x {
                                    match self.insts[xi as usize].op {
                                        Op::Bin(Bin::And, r, s) => {
                                            self.int_k(r).is_some_and(|k| (k.1 & m) == 0)
                                                || self.int_k(s).is_some_and(|k| (k.1 & m) == 0)
                                        }
                                        Op::Bin(Bin::Shl, _, s) => self.int_k(s).is_some_and(|k| {
                                            k.1 < u64::from(bits) && (((all << k.1) & all) & m) == 0
                                        }),
                                        _ => false,
                                    }
                                } else {
                                    false
                                }
                            };
                            if disjoint(p) {
                                let mk = self.k(ty, bits, m);
                                self.insts[i as usize].op = Op::Bin(Bin::And, q, mk);
                                *changed = true;
                                return None;
                            }
                            if disjoint(q) {
                                let mk = self.k(ty, bits, m);
                                self.insts[i as usize].op = Op::Bin(Bin::And, p, mk);
                                *changed = true;
                                return None;
                            }
                        }
                    }
                }
                // High-half unpack: `((low_val) | hi) >> s` -> `hi >> s` when `low_val < (1 << s)`.
                if op == Bin::LShr
                    && bits == 32
                    && let (V::Inst(ai), Some(s)) = (a, kb)
                    && s > 0
                    && s < 32
                    && let Op::Bin(Bin::Or, p, q) = self.insts[ai as usize].op
                {
                    let limit = 1u64 << s;
                    if self.upper_bound(p, 3) < limit {
                        self.insts[i as usize].op = Op::Bin(Bin::LShr, q, b);
                        *changed = true;
                        return None;
                    }
                    if self.upper_bound(q, 3) < limit {
                        self.insts[i as usize].op = Op::Bin(Bin::LShr, p, b);
                        *changed = true;
                        return None;
                    }
                }
                // Bitwise/boolean complement, absorption, and idempotence:
                // `a & !a -> 0`, `a | !a -> all`, `a & (a | b) -> a`, `a | (a & b) -> a`,
                // `(a & b) & a -> a & b`, `(a | b) | a -> a | b`.
                if matches!(op, Bin::And | Bin::Or) {
                    let is_not = |x: V, y: V| -> bool {
                        if let V::Inst(yi) = y
                            && let Op::Bin(Bin::Xor, p, q) = self.insts[yi as usize].op
                        {
                            (p == x && self.int_k(q).is_some_and(|k| k.1 == all))
                                || (q == x && self.int_k(p).is_some_and(|k| k.1 == all))
                        } else {
                            false
                        }
                    };
                    if is_not(a, b) || is_not(b, a) {
                        return Some(self.k(ty, bits, if op == Bin::And { 0 } else { all }));
                    }
                    let check_pair = |x: V, y: V| -> Option<V> {
                        if let V::Inst(yi) = y
                            && let Op::Bin(op2, p, q) = self.insts[yi as usize].op
                            && (p == x || q == x)
                        {
                            if op2 == op {
                                // `(x op z) op x` -> `x op z`
                                return Some(y);
                            }
                            if matches!((op, op2), (Bin::And, Bin::Or) | (Bin::Or, Bin::And)) {
                                // `x & (x | z)` -> `x`, `x | (x & z)` -> `x`
                                return Some(x);
                            }
                        }
                        None
                    };
                    if let Some(r) = check_pair(a, b).or_else(|| check_pair(b, a)) {
                        return Some(r);
                    }
                }
                // Distributive bitwise merge: `(x & c1) | (x & c2) -> x & (c1 | c2)` and
                // `(x & c1) ^ (x & c2) -> x & (c1 ^ c2)`.
                if matches!(op, Bin::Or | Bin::Xor)
                    && let (V::Inst(ai), V::Inst(bi)) = (a, b)
                    && let Op::Bin(Bin::And, p1, q1) = self.insts[ai as usize].op
                    && let Op::Bin(Bin::And, p2, q2) = self.insts[bi as usize].op
                {
                    let split = |p: V, q: V| match (self.int_k(p), self.int_k(q)) {
                        (None, Some((_, c))) => Some((p, c)),
                        (Some((_, c)), None) => Some((q, c)),
                        _ => None,
                    };
                    if let (Some((x1, c1)), Some((x2, c2))) = (split(p1, q1), split(p2, q2))
                        && x1 == x2
                    {
                        let merged = if op == Bin::Or { c1 | c2 } else { c1 ^ c2 };
                        let mk = self.k(ty, bits, merged);
                        self.insts[i as usize].op = Op::Bin(Bin::And, x1, mk);
                        *changed = true;
                        return None;
                    }
                }
                // Modular 2's-complement add/sub cancellation:
                // `(x + y) - y -> x`, `(x + y) - x -> y`, `x - (x - y) -> y`,
                // `(x - y) + y -> x`, `y + (x - y) -> x`.
                if op == Bin::Sub {
                    if let V::Inst(ai) = a
                        && let Op::Bin(Bin::Add, x, y) = self.insts[ai as usize].op
                    {
                        if b == y {
                            return Some(x);
                        }
                        if b == x {
                            return Some(y);
                        }
                    }
                    if let V::Inst(bi) = b
                        && let Op::Bin(Bin::Sub, x, y) = self.insts[bi as usize].op
                        && a == x
                    {
                        return Some(y);
                    }
                } else if op == Bin::Add {
                    if let V::Inst(ai) = a
                        && let Op::Bin(Bin::Sub, x, y) = self.insts[ai as usize].op
                        && b == y
                    {
                        return Some(x);
                    }
                    if let V::Inst(bi) = b
                        && let Op::Bin(Bin::Sub, x, y) = self.insts[bi as usize].op
                        && a == y
                    {
                        return Some(x);
                    }
                }
                // Constant reassociation & shift-mask idioms when RHS is a constant.
                if let (V::Inst(ai), Some(c2)) = (a, kb) {
                    let inner = self.insts[ai as usize].op.clone();
                    match (op, inner) {
                        // `(x << s) >> s` -> `x & (all >> s)` (unsigned)
                        (Bin::LShr, Op::Bin(Bin::Shl, x, s1))
                            if c2 < u64::from(bits) && self.int_k(s1).is_some_and(|k| k.1 == c2) =>
                        {
                            let m = self.k(ty, bits, all >> c2);
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                            *changed = true;
                            return None;
                        }
                        // `(x >> s) << s` -> `x & (all << s)` (unsigned alignment mask)
                        (Bin::Shl, Op::Bin(Bin::LShr, x, s1))
                            if c2 < u64::from(bits) && self.int_k(s1).is_some_and(|k| k.1 == c2) =>
                        {
                            let m = self.k(ty, bits, (all << c2) & all);
                            self.insts[i as usize].op = Op::Bin(Bin::And, x, m);
                            *changed = true;
                            return None;
                        }
                        // `(x << s1) << s2` or `(x >> s1) >> s2`
                        (Bin::Shl | Bin::LShr, Op::Bin(op2, x, s1))
                            if op2 == op
                                && c2 < u64::from(bits)
                                && let Some((_, c1)) = self.int_k(s1)
                                && c1 < u64::from(bits) =>
                        {
                            let total = c1 + c2;
                            if total >= u64::from(bits) {
                                return Some(self.k(ty, bits, 0));
                            }
                            let k = self.k(ty, bits, total);
                            self.insts[i as usize].op = Op::Bin(op, x, k);
                            *changed = true;
                            return None;
                        }
                        // Associative ops: `(x op c1) op c2` -> `x op (c1 op c2)`
                        (Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor, Op::Bin(op2, ix, iy))
                            if op2 == op =>
                        {
                            let pair = match (self.int_k(ix), self.int_k(iy)) {
                                (None, Some((_, c1))) => Some((ix, c1)),
                                (Some((_, c1)), None) => Some((iy, c1)),
                                _ => None,
                            };
                            if let Some((x, c1)) = pair {
                                let c = match op {
                                    Bin::Add => c1.wrapping_add(c2) & all,
                                    Bin::Mul => c1.wrapping_mul(c2) & all,
                                    Bin::And => c1 & c2,
                                    Bin::Or => c1 | c2,
                                    Bin::Xor => c1 ^ c2,
                                    _ => unreachable!(),
                                };
                                let k = self.k(ty, bits, c);
                                self.insts[i as usize].op = Op::Bin(op, x, k);
                                *changed = true;
                                return None;
                            }
                        }
                        // `(x + c1) - c2` -> `x + (c1 - c2)`
                        (Bin::Sub, Op::Bin(Bin::Add, ix, iy)) => {
                            let pair = match (self.int_k(ix), self.int_k(iy)) {
                                (None, Some((_, c1))) => Some((ix, c1)),
                                (Some((_, c1)), None) => Some((iy, c1)),
                                _ => None,
                            };
                            if let Some((x, c1)) = pair {
                                let k = self.k(ty, bits, c1.wrapping_sub(c2) & all);
                                self.insts[i as usize].op = Op::Bin(Bin::Add, x, k);
                                *changed = true;
                                return None;
                            }
                        }
                        // `(x - c1) - c2` -> `x - (c1 + c2)`
                        (Bin::Sub, Op::Bin(Bin::Sub, x, iy))
                            if let Some((_, c1)) = self.int_k(iy) =>
                        {
                            let k = self.k(ty, bits, c1.wrapping_add(c2) & all);
                            self.insts[i as usize].op = Op::Bin(Bin::Sub, x, k);
                            *changed = true;
                            return None;
                        }
                        // `(x - c1) + c2` -> `x + (c2 - c1)`
                        (Bin::Add, Op::Bin(Bin::Sub, x, iy))
                            if let Some((_, c1)) = self.int_k(iy) =>
                        {
                            let k = self.k(ty, bits, c2.wrapping_sub(c1) & all);
                            self.insts[i as usize].op = Op::Bin(Bin::Add, x, k);
                            *changed = true;
                            return None;
                        }
                        _ => {}
                    }
                }
                None
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                // `(x + c1) == c2` -> `x == (c2 - c1)`, `(x - c1) == c2` -> `x == (c2 + c1)`,
                // `(x ^ c1) == c2` -> `x == (c2 ^ c1)` (and `!=`).
                if matches!(p, pred::EQ | pred::NE)
                    && let (V::Inst(ai), Some((bits, c2))) = (a, self.int_k(b))
                {
                    let all = mask(bits);
                    let a_ty = self.type_of(a);
                    let new_cmp = match self.insts[ai as usize].op {
                        Op::Bin(Bin::Add, ix, iy) => match (self.int_k(ix), self.int_k(iy)) {
                            (None, Some((_, c1))) => Some((ix, c2.wrapping_sub(c1) & all)),
                            (Some((_, c1)), None) => Some((iy, c2.wrapping_sub(c1) & all)),
                            _ => None,
                        },
                        Op::Bin(Bin::Sub, x, iy) => self.int_k(iy).map(|(_, c1)| (x, c2.wrapping_add(c1) & all)),
                        Op::Bin(Bin::Xor, ix, iy) => match (self.int_k(ix), self.int_k(iy)) {
                            (None, Some((_, c1))) => Some((ix, c2 ^ c1)),
                            (Some((_, c1)), None) => Some((iy, c2 ^ c1)),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some((x, nc)) = new_cmp {
                        let k = self.k(a_ty, bits, nc);
                        self.insts[i as usize].op = Op::Cmp(p, x, k);
                        *changed = true;
                        return None;
                    }
                }
                // Unsigned 32-bit comparisons decided by an exact upper bound on the LHS.
                if let Some((32, kb)) = self.int_k(b) {
                    let ub = self.upper_bound(a, 8);
                    match p {
                        pred::IULT if ub < kb => return Some(self.bool(true)),
                        pred::IULE if ub <= kb => return Some(self.bool(true)),
                        pred::IUGT if ub <= kb => return Some(self.bool(false)),
                        pred::IUGE if ub < kb => return Some(self.bool(false)),
                        pred::EQ if ub < kb => return Some(self.bool(false)),
                        pred::NE if ub < kb => return Some(self.bool(true)),
                        _ => {}
                    }
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c)) = self.int_k(c) {
                    return Some(if c != 0 { t } else { f });
                }
                // `select(!c, t, f)` -> `select(c, f, t)`.
                let mut inner = false;
                if let V::Inst(cx) = c
                    && let Op::Bin(Bin::Xor, xa, xb) = self.insts[cx as usize].op
                {
                    if self.int_k(xb).is_some_and(|k| k == (1, 1)) {
                        (c, t, f, inner) = (xa, f, t, true);
                    } else if self.int_k(xa).is_some_and(|k| k == (1, 1)) {
                        (c, t, f, inner) = (xb, f, t, true);
                    }
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    let kt = self.int_k(t).map(|k| k.1);
                    let kf = self.int_k(f).map(|k| k.1);
                    if kt == Some(1) && kf == Some(0) {
                        return Some(c);
                    }
                    if kf == Some(0) {
                        // `select(c, t, false)` -> `c & t` (feeds FACTS / boolean folding)
                        self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                        *changed = true;
                        return None;
                    }
                    if kt == Some(1) {
                        // `select(c, true, f)` -> `c | f` (feeds FACTS / boolean folding)
                        self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                        *changed = true;
                        return None;
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // `bitcast(select(c, bitcast(a), bitcast(b)))` -> `select(c, a, b)`
                        // (eliminates bitcast wrappers around `v_cndmask_b32` float selects).
                        if let V::Inst(xi) = x
                            && let Op::Select(c, t, f) = self.insts[xi as usize].op
                        {
                            let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                            let to_i32 = self.int_bits(ty) == Some(32);
                            let mut unwrap = |v: V| -> Option<V> {
                                match v {
                                    V::Inst(vi) => match self.insts[vi as usize].op {
                                        Op::Cast(Cast::Bitcast, z) if self.type_of(z) == ty => Some(z),
                                        _ => None,
                                    },
                                    V::Const(ci) => match self.consts[ci as usize].1 {
                                        Const::Int(bits)
                                            if to_float && self.int_bits(from) == Some(32) =>
                                        {
                                            Some(self.f32(bits as u32))
                                        }
                                        Const::Float(bits) if to_i32 => {
                                            Some(self.int_const(ty, i64::from(bits as i32)))
                                        }
                                        _ => None,
                                    },
                                    _ => None,
                                }
                            };
                            if let (Some(ta), Some(fa)) = (unwrap(t), unwrap(f)) {
                                self.insts[i as usize].op = Op::Select(c, ta, fa);
                                *changed = true;
                                return None;
                            }
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Chained casts: `zext(zext x) -> zext x`, `sext(zext x) -> zext x`,
                        // `trunc(trunc x) -> trunc x`.
                        if let Some((op2, z)) = through {
                            match (op, op2) {
                                (Cast::ZExt, Cast::ZExt) | (Cast::SExt, Cast::ZExt) => {
                                    self.insts[i as usize].op = Op::Cast(Cast::ZExt, z);
                                    *changed = true;
                                    return None;
                                }
                                (Cast::Trunc, Cast::Trunc) => {
                                    self.insts[i as usize].op = Op::Cast(Cast::Trunc, z);
                                    *changed = true;
                                    return None;
                                }
                                _ => {}
                            }
                        }
                        // `trunc(x & m)` -> `trunc(x)` when `m` keeps all low `to` bits.
                        if op == Cast::Trunc
                            && let V::Inst(xi) = x
                            && let Op::Bin(Bin::And, p, q) = self.insts[xi as usize].op
                        {
                            let low = mask(to);
                            let keep = if self.int_k(q).is_some_and(|k| (k.1 & low) == low) {
                                Some(p)
                            } else if self.int_k(p).is_some_and(|k| (k.1 & low) == low) {
                                Some(q)
                            } else {
                                None
                            };
                            if let Some(src) = keep {
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, src);
                                *changed = true;
                                return None;
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(func, ref args) => {
                let fname = self.funcs[func as usize].name.as_str();
                let bits = self.int_bits(ty)?;
                let all = mask(bits);
                let opcode = args.first().and_then(|&a| self.int_k(a)).map(|k| k.1)?;
                if fname.starts_with("dx.op.binary.") && args.len() == 3 {
                    let (a, b) = (args[1], args[2]);
                    let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                    match opcode {
                        // UMin(a, b)
                        40 => {
                            if let (Some(x), Some(y)) = (ka, kb) {
                                return Some(self.k(ty, bits, x.min(y)));
                            }
                            if a == b {
                                return Some(a);
                            }
                            if kb == Some(0) {
                                return Some(b);
                            }
                            if ka == Some(0) {
                                return Some(a);
                            }
                            if kb == Some(all) {
                                return Some(a);
                            }
                            if ka == Some(all) {
                                return Some(b);
                            }
                            // Check `UMin(x, k2)` (or `UMin(k2, x)`): nested UMin & exact upper bounds.
                            let (val, k2) = match (ka, kb) {
                                (None, Some(k)) => (a, k),
                                (Some(k), None) => (b, k),
                                _ => return None,
                            };
                            if bits == 32 && self.upper_bound(val, 8) <= k2 {
                                return Some(val);
                            }
                            if let V::Inst(vi) = val {
                                match &self.insts[vi as usize].op {
                                    Op::Call(f2, iargs)
                                        if self.funcs[*f2 as usize].name.starts_with("dx.op.binary.")
                                            && iargs.len() == 3
                                            && self.int_k(iargs[0]).is_some_and(|k| k.1 == 40) =>
                                    {
                                        let inner_pair = match (self.int_k(iargs[1]), self.int_k(iargs[2])) {
                                            (None, Some((_, k1))) => Some((iargs[1], k1)),
                                            (Some((_, k1)), None) => Some((iargs[2], k1)),
                                            _ => None,
                                        };
                                        if let Some((x, k1)) = inner_pair {
                                            if k1 <= k2 {
                                                return Some(val);
                                            }
                                            let op0 = args[0];
                                            let km = self.k(ty, bits, k2);
                                            self.insts[i as usize].op = Op::Call(func, vec![op0, x, km]);
                                            *changed = true;
                                            return None;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            None
                        }
                        // UMax(a, b)
                        39 => {
                            if let (Some(x), Some(y)) = (ka, kb) {
                                return Some(self.k(ty, bits, x.max(y)));
                            }
                            if a == b {
                                return Some(a);
                            }
                            if kb == Some(0) {
                                return Some(a);
                            }
                            if ka == Some(0) {
                                return Some(b);
                            }
                            if kb == Some(all) {
                                return Some(b);
                            }
                            if ka == Some(all) {
                                return Some(a);
                            }
                            None
                        }
                        // IMin(a, b)
                        38 => {
                            if let (Some(x), Some(y)) = (ka, kb) {
                                return Some(self.k(ty, bits, signed(bits, x).min(signed(bits, y)) as u64));
                            }
                            if a == b {
                                return Some(a);
                            }
                            None
                        }
                        // IMax(a, b)
                        37 => {
                            if let (Some(x), Some(y)) = (ka, kb) {
                                return Some(self.k(ty, bits, signed(bits, x).max(signed(bits, y)) as u64));
                            }
                            if a == b {
                                return Some(a);
                            }
                            None
                        }
                        _ => None,
                    }
                } else if fname.starts_with("dx.op.tertiary.") && opcode == 52 && bits == 32 && args.len() == 4 {
                    // Ubfe(width, offset, val)
                    let w = self.int_k(args[1]).map(|k| k.1 & 31)?;
                    if w == 0 {
                        return Some(self.k(ty, 32, 0));
                    }
                    let off = self.int_k(args[2]).map(|k| k.1 & 31)?;
                    let val = self.int_k(args[3]).map(|k| k.1)?;
                    let r = (val >> off) & ((1u64 << w) - 1);
                    Some(self.k(ty, 32, r))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            let Op::Call(f, _) = &self.insts[i as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("bufferStore") || name.starts_with("rawBufferStore") || name.starts_with("atomic")
        })
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool) -> bool {
        let call = |v: V, name: &str| -> Option<&[V]> {
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (self.funcs[*f as usize].name == name).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = self.funcs[*f as usize].name.as_str();
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        if !(name.starts_with("rawBufferLoad") || name.starts_with("bufferLoad")) {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, "dx.op.annotateHandle")?;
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
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    fn key(&self, i: u32) -> Option<Key> {
        let inst = &self.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                // Integer sums, products and bit operations whichever way
                // round; fast-math float add/mul also commute.
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && (self.int_bits(inst.ty).is_some()
                        || (inst.fmf != 0 && matches!(op, Bin::Add | Bin::Mul)));
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, inst.fmf, a, b)
            }
            Op::Cast(op, v) => Key::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (p, a, b) = if b < a {
                    match *p {
                        pred::EQ | pred::NE | pred::OEQ | pred::ONE | pred::UEQ | pred::UNE => (*p, *b, *a),
                        pred::IULT => (pred::IUGT, *b, *a),
                        pred::IUGT => (pred::IULT, *b, *a),
                        pred::IULE => (pred::IUGE, *b, *a),
                        pred::IUGE => (pred::IULE, *b, *a),
                        pred::SLT => (pred::SGT, *b, *a),
                        pred::SGT => (pred::SLT, *b, *a),
                        pred::SLE => (pred::SGE, *b, *a),
                        pred::SGE => (pred::SLE, *b, *a),
                        _ => (*p, *a, *b),
                    }
                } else {
                    (*p, *a, *b)
                };
                Key::Cmp(p, a, b)
            }
            Op::Select(c, t, f) => Key::Select(*c, *t, *f),
            Op::Extract(a, n) => Key::Extract(*a, *n),
            Op::Call(f, args) => {
                let mut key_args = args.clone();
                if key_args.len() == 3
                    && self.funcs[*f as usize].name.starts_with("dx.op.binary.")
                    && self.int_k(key_args[0]).is_some_and(|k| matches!(k.1, 37..=40))
                    && key_args[2] < key_args[1]
                {
                    key_args.swap(1, 2);
                }
                Key::Call(*f, key_args)
            }
            Op::Gep(ty, p, idx) => Key::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => Key::Load(*p),
            _ => return None,
        })
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let fixed = (passes & FIXED != 0).then(|| !self.stores_to_buffers());
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known: HashMap<Key, V> = HashMap::new();
        // The reads of the block being walked since its last store.
        let mut read: HashMap<Key, V> = HashMap::new();
        let mut facts = Facts::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(Vec<Key>, Learned),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(keys, learned) => {
                    for k in keys {
                        known.remove(&k);
                    }
                    for v in learned.bits {
                        facts.bits.remove(&v);
                    }
                    for k in learned.compares {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let mut added = Vec::new();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            let mut learned = Learned::default();
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, &mut learned, 8);
            }
            let known_bit = |facts: &Facts, v: V| match facts.bits.get(&v) {
                Some(true) => yes,
                Some(false) => no,
                None => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                let mut joins: HashMap<Vec<(usize, V)>, V> = HashMap::new();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = incoming
                        .iter()
                        .map(|&(v, from)| (from, resolve(&repl, v)))
                        .collect();
                    key.sort();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    let bit = known_bit(&facts, v);
                    changed |= bit != v;
                    bit
                });
                if let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed.is_some_and(|every| self.fixed_read(i, every)),
                    _ => false,
                };
                if unchanging && let Some(key) = self.key(i) {
                    if let Some(&first) = known.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    known.insert(key.clone(), V::Inst(i));
                    added.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Some(key) = self.key(i)
                {
                    if let Some(&first) = read.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    read.insert(key, V::Inst(i));
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = known_bit(&facts, resolve(&repl, c));
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(added, learned));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`LICM`]: hoists loop-invariant descriptor handles, unchanging reads
    /// (`cbufferLoadLegacy`, `getDimensions`, [`FIXED`] reads, constant-table
    /// loads), and bounded pure ALU out of natural loops into a loop preheader.
    /// Splits a guarded single-entry edge (`CondBr`) only when hoisting happens,
    /// so nothing is speculated if a loop executes zero times.
    fn licm(&mut self, passes: u32) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        // Cap pure-ALU hoists per loop so VGPR live ranges do not inflate
        // across large loops; uniform handles/cbuffers/fixed reads hoist freely.
        const MAX_ALU_HOISTS_PER_LOOP: usize = 24;
        const MAX_UNIFORM_HOISTS_PER_LOOP: usize = 64;

        let effects = self.effects();
        let fixed = (passes & FIXED != 0).then(|| !self.stores_to_buffers());
        let mut any_changed = false;

        // Re-scan if splitting a guarded edge adds a preheader block so the
        // dominator tree stays exact for outer/sibling loops.
        for _round in 0..8 {
            let tree = self.dominator_tree();
            let n = self.blocks.len();

            // Natural loops: back-edges `u -> h` where `h` dominates `u`.
            let mut latches_by_header: Vec<Vec<usize>> = vec![Vec::new(); n];
            for &u in &tree.order {
                for &h in successors(self.blocks[u].term).iter() {
                    if tree.dominates(h, u) {
                        latches_by_header[h].push(u);
                    }
                }
            }
            let mut loops: Vec<(usize, Vec<bool>, Vec<usize>)> = Vec::new();
            for h in 0..n {
                if latches_by_header[h].is_empty() {
                    continue;
                }
                let mut in_loop = vec![false; n];
                in_loop[h] = true;
                let mut work = Vec::new();
                for &u in &latches_by_header[h] {
                    if !in_loop[u] {
                        in_loop[u] = true;
                        work.push(u);
                    }
                }
                while let Some(x) = work.pop() {
                    for &p in &tree.preds[x] {
                        if !in_loop[p] {
                            in_loop[p] = true;
                            work.push(p);
                        }
                    }
                }
                let blocks: Vec<usize> = tree.order.iter().copied().filter(|&b| in_loop[b]).collect();
                loops.push((h, in_loop, blocks));
            }
            if loops.is_empty() {
                break;
            }
            // Innermost loops first so values hoisted out of an inner loop can
            // continue hoisting out of enclosing loops.
            loops.sort_by_key(|&(h, _, ref blocks)| (blocks.len(), h));

            let mut def_block = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    def_block[i as usize] = b;
                }
            }

            let mut split_created = false;
            for (h, in_loop, loop_blocks) in loops {
                // Require a unique reachable outside predecessor `pre` of `h`.
                let mut outside: Vec<usize> = tree.preds[h]
                    .iter()
                    .copied()
                    .filter(|&p| !in_loop[p])
                    .collect();
                outside.sort_unstable();
                outside.dedup();
                let [pre] = outside[..] else {
                    continue;
                };
                if !tree.dominates(pre, h) {
                    continue;
                }
                let direct_preheader = matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == h);
                let splittable_edge = matches!(
                    self.blocks[pre].term,
                    Some(Term::CondBr(_, t, f)) if t != f && (t == h || f == h)
                );
                if !direct_preheader && !splittable_edge {
                    continue;
                }

                // Blocks guaranteed to execute unconditionally on iteration 1
                // once the preheader enters `h`.
                let mut must_exec = vec![false; n];
                let mut cur = h;
                while !must_exec[cur] {
                    must_exec[cur] = true;
                    match self.blocks[cur].term {
                        Some(Term::Br(next)) if in_loop[next] => cur = next,
                        _ => break,
                    }
                }

                // Determine which instructions in `loop_blocks` can hoist.
                // `hoisted_set` lets later instructions in the same loop see
                // operands that we already chose to hoist into the preheader.
                let mut hoisted: Vec<(usize, u32)> = Vec::new();
                let mut alu_count = 0usize;
                let mut uniform_count = 0usize;

                for &b in &loop_blocks {
                    let is_must = must_exec[b];
                    for &i in &self.blocks[b].body {
                        let inst = &self.insts[i as usize];
                        enum Kind {
                            Uniform,
                            Alu,
                        }
                        let kind = match &inst.op {
                            // Never speculate integer div/rem (div-by-zero is UB).
                            Op::Bin(Bin::UDiv | Bin::URem, ..) => continue,
                            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => Kind::Alu,
                            Op::Gep(..) => Kind::Uniform,
                            Op::Extract(agg, _) => {
                                // Only hoist Extract when its aggregate is already outside/hoisted.
                                if let V::Inst(ai) = *agg
                                    && def_block[ai as usize] == pre
                                {
                                    Kind::Uniform
                                } else {
                                    Kind::Alu
                                }
                            }
                            Op::Load(_) => {
                                if !is_must || self.class(&effects, i) != Effect::Pure {
                                    continue;
                                }
                                Kind::Uniform
                            }
                            Op::Call(f, _) => {
                                let eff = effects[*f as usize];
                                let raw_name = self.funcs[*f as usize].name.as_str();
                                let name = raw_name.strip_prefix("dx.op.").unwrap_or(raw_name);
                                match eff {
                                    Effect::Pure => {
                                        if name == "createHandleFromBinding"
                                            || name == "annotateHandle"
                                        {
                                            Kind::Uniform
                                        } else if name == "createHandleFromHeap"
                                            || name.starts_with("cbufferLoadLegacy")
                                            || name.starts_with("getDimensions")
                                        {
                                            if !is_must {
                                                continue;
                                            }
                                            Kind::Uniform
                                        } else if name.starts_with("unary.") {
                                            // Exclude screen-space quad derivatives (83..=86)
                                            // from hoisting across control flow.
                                            let Op::Call(_, args) = &inst.op else {
                                                continue;
                                            };
                                            if args
                                                .first()
                                                .and_then(|&a| self.int_k(a))
                                                .is_some_and(|k| matches!(k.1, 83..=86))
                                            {
                                                continue;
                                            }
                                            Kind::Alu
                                        } else {
                                            Kind::Alu
                                        }
                                    }
                                    Effect::Reads => {
                                        if !is_must
                                            || !fixed.is_some_and(|every| self.fixed_read(i, every))
                                        {
                                            continue;
                                        }
                                        Kind::Uniform
                                    }
                                    Effect::Lanes | Effect::Writes => continue,
                                }
                            }
                            Op::Phi(_) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                                continue;
                            }
                        };

                        match kind {
                            Kind::Uniform if uniform_count >= MAX_UNIFORM_HOISTS_PER_LOOP => {
                                continue;
                            }
                            Kind::Alu if alu_count >= MAX_ALU_HOISTS_PER_LOOP => continue,
                            _ => {}
                        }

                        // Every SSA operand must be defined outside the loop and
                        // dominate `pre` (or have already been selected to hoist).
                        let mut invariant = true;
                        for_each_operand(&inst.op, |v| {
                            if let V::Inst(op_i) = v {
                                let db = def_block[op_i as usize];
                                if db == usize::MAX || in_loop[db] || !tree.dominates(db, pre) {
                                    invariant = false;
                                }
                            }
                        });
                        if !invariant {
                            continue;
                        }

                        // Tentatively mark `def_block[i] = pre` so dependent
                        // loop-invariant instructions in this loop also hoist in
                        // topological order.
                        def_block[i as usize] = pre;
                        hoisted.push((b, i));
                        match kind {
                            Kind::Uniform => uniform_count += 1,
                            Kind::Alu => alu_count += 1,
                        }
                    }
                }

                if hoisted.is_empty() {
                    continue;
                }

                // Choose or create the target preheader block.
                let target = if direct_preheader {
                    pre
                } else {
                    let ph = self.new_block();
                    self.terminate(ph, Term::Br(h));
                    if let Some(Term::CondBr(c, t, f)) = self.blocks[pre].term {
                        self.blocks[pre].term = Some(Term::CondBr(
                            c,
                            if t == h { ph } else { t },
                            if f == h { ph } else { f },
                        ));
                    }
                    for &p in &self.blocks[h].phis {
                        if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                            for entry in incoming.iter_mut() {
                                if entry.1 == pre {
                                    entry.1 = ph;
                                }
                            }
                        }
                    }
                    split_created = true;
                    ph
                };

                // Remove hoisted instructions from their loop blocks and append
                // them in exact topological order to `target`.
                let mut removed = vec![false; self.insts.len()];
                for &(_, i) in &hoisted {
                    removed[i as usize] = true;
                    self.blocks[target].body.push(i);
                }
                for &b in &loop_blocks {
                    self.blocks[b].body.retain(|&i| !removed[i as usize]);
                }
                any_changed = true;

                // If we inserted a new preheader block, rebuild the dominator
                // tree before handling any enclosing/sibling loops.
                if split_created {
                    break;
                }
            }

            if !split_created {
                break;
            }
        }

        any_changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                for_each_operand(&inst.op, |v| u.int64 |= wide(self.type_of(v)));
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                let name = name.strip_prefix("dx.op.").unwrap_or(name);
                if name.starts_with("wave") || name.starts_with("quad") {
                    u.wave_ops = true;
                } else if name == "createHandleFromHeap" {
                    match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    }
                } else if name.starts_with("atomic") && name.ends_with(".i64") {
                    u.atomic64 = true;
                } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                    u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                        |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                    );
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number: nothing
        // reads them again.
        for inst in &mut self.insts {
            if let Op::Call(f, _) = &mut inst.op
                && used[*f as usize]
            {
                *f = new[*f as usize];
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::{RAW_LAST, Shader};

    #[test]
    fn simplify_algebraic_and_umin_clamps() {
        let mut s = Shader::new(false);
        let (b, i32t) = (s.entry, s.t.i32);
        let x = s.m.undef(i32t);
        let k16 = s.m.i32(16);
        let k32 = s.m.i32(32);
        let k255 = s.m.i32(255);
        let k4 = s.m.i32(4);
        let k_raw = s.m.i32(RAW_LAST);

        // x - x -> 0, x ^ x -> 0
        let sub_self = s.m.bin(b, Bin::Sub, x, x);
        let xor_self = s.m.bin(b, Bin::Xor, x, x);
        // (x + 16) + 32 -> x + 48
        let add1 = s.m.bin(b, Bin::Add, x, k16);
        let add2 = s.m.bin(b, Bin::Add, add1, k32);
        // (x >> 4) << 4 -> x & 0xffff_fff0
        let shr = s.m.bin(b, Bin::LShr, x, k4);
        let shl = s.m.bin(b, Bin::Shl, shr, k4);
        // UMin(32, RAW_LAST) -> 32
        let umin_const = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[k32, k_raw]);
        // UMin(x & 255, RAW_LAST) -> x & 255
        let masked = s.m.bin(b, Bin::And, x, k255);
        let umin_masked = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[masked, k_raw]);
        // UMin(tid, RAW_LAST) -> tid
        let tid = s.op(b, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let umin_tid = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[tid, k_raw]);
        // Nested UMin(UMin(x, 32), RAW_LAST) -> UMin(x, 32)
        let umin_inner = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[x, k32]);
        let umin_outer = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[umin_inner, k_raw]);
        // select(!c, 16, 32) -> select(c, 32, 16)
        let c = s.m.cmp(b, pred::IULT, x, k32);
        let k_true = s.m.bool(true);
        let not_c = s.m.bin(b, Bin::Xor, c, k_true);
        let sel = s.m.select(b, not_c, k16, k32);

        // Keep all results live via an add chain before ret_void? Use a sink call or check simplify directly.
        let mut changed = false;
        let V::Inst(i_sub) = sub_self else { unreachable!() };
        assert_eq!(s.m.simplify(i_sub, &mut changed).and_then(|v| s.m.int_k(v)), Some((32, 0)));
        let V::Inst(i_xor) = xor_self else { unreachable!() };
        assert_eq!(s.m.simplify(i_xor, &mut changed).and_then(|v| s.m.int_k(v)), Some((32, 0)));
        let V::Inst(i_add2) = add2 else { unreachable!() };
        assert!(s.m.simplify(i_add2, &mut changed).is_none());
        assert!(changed);
        if let Op::Bin(Bin::Add, lhs, rhs) = s.m.insts[i_add2 as usize].op {
            assert_eq!(lhs, x);
            assert_eq!(s.m.int_k(rhs), Some((32, 48)));
        } else {
            panic!("expected reassociated Add");
        }
        let V::Inst(i_shl) = shl else { unreachable!() };
        changed = false;
        assert!(s.m.simplify(i_shl, &mut changed).is_none());
        assert!(changed);
        if let Op::Bin(Bin::And, lhs, rhs) = s.m.insts[i_shl as usize].op {
            assert_eq!(lhs, x);
            assert_eq!(s.m.int_k(rhs), Some((32, 0xffff_fff0)));
        } else {
            panic!("expected alignment mask And");
        }
        let V::Inst(i_uc) = umin_const else { unreachable!() };
        assert_eq!(s.m.simplify(i_uc, &mut changed).and_then(|v| s.m.int_k(v)), Some((32, 32)));
        let V::Inst(i_um) = umin_masked else { unreachable!() };
        assert_eq!(s.m.simplify(i_um, &mut changed), Some(masked));
        let V::Inst(i_ut) = umin_tid else { unreachable!() };
        assert_eq!(s.m.simplify(i_ut, &mut changed), Some(tid));
        let V::Inst(i_uo) = umin_outer else { unreachable!() };
        assert_eq!(s.m.simplify(i_uo, &mut changed), Some(umin_inner));
        let V::Inst(i_sel) = sel else { unreachable!() };
        changed = false;
        assert!(s.m.simplify(i_sel, &mut changed).is_none());
        assert!(changed);
        assert!(matches!(s.m.insts[i_sel as usize].op, Op::Select(sc, st, sf) if sc == c && st == k32 && sf == k16));

        // Multi-hop upper_bound UMin folding: UMin((tid << 2) + 16, RAW_LAST) -> (tid << 2) + 16
        let k2 = s.m.i32(2);
        let tid_scaled = s.m.bin(b, Bin::Shl, tid, k2);
        let tid_off = s.m.bin(b, Bin::Add, tid_scaled, k16);
        let umin_multi = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[tid_off, k_raw]);
        let V::Inst(i_umulti) = umin_multi else { unreachable!() };
        assert_eq!(s.m.simplify(i_umulti, &mut changed), Some(tid_off));

        // Upper-bound Cmp folding: (x & 255) < 300 -> true, (x & 255) == 300 -> false
        let k300 = s.m.i32(300);
        let cmp_lt = s.m.cmp(b, pred::IULT, masked, k300);
        let cmp_eq = s.m.cmp(b, pred::EQ, masked, k300);
        let V::Inst(i_clt) = cmp_lt else { unreachable!() };
        let V::Inst(i_ceq) = cmp_eq else { unreachable!() };
        assert_eq!(s.m.simplify(i_clt, &mut changed).and_then(|v| s.m.int_k(v)), Some((1, 1)));
        assert_eq!(s.m.simplify(i_ceq, &mut changed).and_then(|v| s.m.int_k(v)), Some((1, 0)));

        // Commutative CSE key canonicalization: (x < tid) == (tid > x), UMin(x, tid) == UMin(tid, x)
        let c1 = s.m.cmp(b, pred::IULT, x, tid);
        let c2 = s.m.cmp(b, pred::IUGT, tid, x);
        let V::Inst(ic1) = c1 else { unreachable!() };
        let V::Inst(ic2) = c2 else { unreachable!() };
        assert_eq!(s.m.key(ic1), s.m.key(ic2));
        let u1 = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[x, tid]);
        let u2 = s.op(b, "binary.i32", Attr::ReadNone, i32t, 40, &[tid, x]);
        let V::Inst(iu1) = u1 else { unreachable!() };
        let V::Inst(iu2) = u2 else { unreachable!() };
        assert_eq!(s.m.key(iu1), s.m.key(iu2));

        // Boolean complement, absorption, select->and, cmp-offset, trunc-mask
        let and_not = s.m.bin(b, Bin::And, c, not_c);
        let or_not = s.m.bin(b, Bin::Or, c, not_c);
        let or_c = s.m.bin(b, Bin::Or, c, c1);
        let absorb = s.m.bin(b, Bin::And, c, or_c);
        let k_false = s.m.bool(false);
        let sel_and = s.m.select(b, c, c1, k_false);
        let k48 = s.m.i32(48);
        let cmp_off = s.m.cmp(b, pred::EQ, add1, k48);
        let V::Inst(i_an) = and_not else { unreachable!() };
        let V::Inst(i_on) = or_not else { unreachable!() };
        let V::Inst(i_ab) = absorb else { unreachable!() };
        let V::Inst(i_sa) = sel_and else { unreachable!() };
        let V::Inst(i_co) = cmp_off else { unreachable!() };
        assert_eq!(s.m.simplify(i_an, &mut changed).and_then(|v| s.m.int_k(v)), Some((1, 0)));
        assert_eq!(s.m.simplify(i_on, &mut changed).and_then(|v| s.m.int_k(v)), Some((1, 1)));
        assert_eq!(s.m.simplify(i_ab, &mut changed), Some(c));
        changed = false;
        assert!(s.m.simplify(i_sa, &mut changed).is_none());
        assert!(changed);
        assert!(matches!(s.m.insts[i_sa as usize].op, Op::Bin(Bin::And, a, b) if a == c && b == c1));
        changed = false;
        assert!(s.m.simplify(i_co, &mut changed).is_none());
        assert!(changed);
        if let Op::Cmp(pred::EQ, lhs, rhs) = s.m.insts[i_co as usize].op {
            assert_eq!(lhs, x);
            assert_eq!(s.m.int_k(rhs), Some((32, 32)));
        } else {
            panic!("expected simplified Cmp");
        }
    }

    #[test]
    fn simplify_bitpack_and_fast_float() {
        use crate::emit::shader::Shader;
        let mut s = Shader::new(false);
        let (b, i32t, f32t) = (s.entry, s.t.i32, s.t.f32);
        let old = s.m.undef(i32t);
        let fx = s.m.undef(f32t);
        let h = s.op(b, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[fx]);
        let (k16, klo, khi) = (s.m.i32(16), s.m.i32(0xFFFF), s.m.i32(0xFFFF_0000));

        // Low-half pack+unpack: `((old & 0xFFFF0000) | h) & 0xFFFF` -> `h & 0xFFFF` -> `h`.
        let keep_hi = s.m.bin(b, Bin::And, old, khi);
        let pack_lo = s.m.bin(b, Bin::Or, keep_hi, h);
        let unpack_lo = s.m.bin(b, Bin::And, pack_lo, klo);
        let V::Inst(i_ulo) = unpack_lo else { unreachable!() };
        let mut changed = false;
        assert!(s.m.simplify(i_ulo, &mut changed).is_none());
        assert!(changed);
        assert_eq!(s.m.simplify(i_ulo, &mut changed), Some(h));

        // High-half pack+unpack: `((old & 0xFFFF) | (h << 16)) >> 16` -> `(h << 16) >> 16` -> `h & 0xFFFF` -> `h`.
        let keep_lo = s.m.bin(b, Bin::And, old, klo);
        let sh_hi = s.m.bin(b, Bin::Shl, h, k16);
        let pack_hi = s.m.bin(b, Bin::Or, keep_lo, sh_hi);
        let unpack_hi = s.m.bin(b, Bin::LShr, pack_hi, k16);
        let V::Inst(i_uhi) = unpack_hi else { unreachable!() };
        changed = false;
        assert!(s.m.simplify(i_uhi, &mut changed).is_none());
        assert!(changed);
        assert!(s.m.simplify(i_uhi, &mut changed).is_none());
        assert_eq!(s.m.simplify(i_uhi, &mut changed), Some(h));

        // Fast-math float identities fold only when `NO_SIGNED_ZEROS` is set; strict IEEE (`fmf == 0`) stays untouched.
        let f0 = s.m.f32(0);
        let f1 = s.m.f32(1.0f32.to_bits());
        let fn0 = s.m.f32(0x8000_0000);
        let strict_add = s.m.bin(b, Bin::Add, fx, f0);
        let fast_add = s.m.bin_fmf(b, Bin::Add, fx, f0, super::super::fmf::NO_SIGNED_ZEROS);
        let fast_mul1 = s.m.bin_fmf(b, Bin::Mul, fx, f1, super::super::fmf::NO_SIGNED_ZEROS);
        let fast_mul0 = s.m.bin_fmf(b, Bin::Mul, fx, f0, super::super::fmf::NO_SIGNED_ZEROS);
        let neg1 = s.m.bin_fmf(b, Bin::Sub, fn0, fx, super::super::fmf::NO_SIGNED_ZEROS);
        let neg2 = s.m.bin_fmf(b, Bin::Sub, fn0, neg1, super::super::fmf::NO_SIGNED_ZEROS);
        let V::Inst(i_sa) = strict_add else { unreachable!() };
        let V::Inst(i_fa) = fast_add else { unreachable!() };
        let V::Inst(i_fm1) = fast_mul1 else { unreachable!() };
        let V::Inst(i_fm0) = fast_mul0 else { unreachable!() };
        let V::Inst(i_n2) = neg2 else { unreachable!() };
        assert_eq!(s.m.simplify(i_sa, &mut changed), None);
        assert_eq!(s.m.simplify(i_fa, &mut changed), Some(fx));
        assert_eq!(s.m.simplify(i_fm1, &mut changed), Some(fx));
        // `x * 0.0` must NOT fold away (Inf * 0.0 = NaN must be preserved).
        assert_eq!(s.m.simplify(i_fm0, &mut changed), None);
        assert_eq!(s.m.simplify(i_n2, &mut changed), Some(fx));
    }

    #[test]
    fn simplify_wave13b_exact_folds() {
        let mut s = Shader::new(false);
        let (b, i32t, f32t) = (s.entry, s.t.i32, s.t.f32);
        let x = s.m.undef(i32t);
        let y = s.m.undef(i32t);
        let fa = s.m.undef(f32t);
        let fb = s.m.undef(f32t);
        let c = s.m.undef(s.t.i1);

        // `bitcast(select(c, bitcast(fa), bitcast(fb)))` -> `select(c, fa, fb)`
        let ba = s.m.cast(b, Cast::Bitcast, fa, i32t);
        let bb = s.m.cast(b, Cast::Bitcast, fb, i32t);
        let sel_i = s.m.select(b, c, ba, bb);
        let bc_out = s.m.cast(b, Cast::Bitcast, sel_i, f32t);
        let V::Inst(i_bc) = bc_out else { unreachable!() };
        let mut changed = false;
        assert!(s.m.simplify(i_bc, &mut changed).is_none());
        assert!(changed);
        assert!(matches!(
            s.m.insts[i_bc as usize].op,
            Op::Select(sc, st, sf) if sc == c && st == fa && sf == fb
        ));

        // `(x & 0x0F) | (x & 0xF0)` -> `x & 0xFF`; `(x & 0xFF) ^ (x & 0x0F)` -> `x & 0xF0`
        let k0f = s.m.i32(0x0F);
        let kf0 = s.m.i32(0xF0);
        let kff = s.m.i32(0xFF);
        let m1 = s.m.bin(b, Bin::And, x, k0f);
        let m2 = s.m.bin(b, Bin::And, x, kf0);
        let m3 = s.m.bin(b, Bin::And, x, kff);
        let or_m = s.m.bin(b, Bin::Or, m1, m2);
        let xor_m = s.m.bin(b, Bin::Xor, m3, m1);
        let V::Inst(i_or) = or_m else { unreachable!() };
        let V::Inst(i_xor) = xor_m else { unreachable!() };
        changed = false;
        assert!(s.m.simplify(i_or, &mut changed).is_none());
        assert!(changed);
        assert!(matches!(
            s.m.insts[i_or as usize].op,
            Op::Bin(Bin::And, lx, rk) if lx == x && s.m.int_k(rk) == Some((32, 0xFF))
        ));
        changed = false;
        assert!(s.m.simplify(i_xor, &mut changed).is_none());
        assert!(changed);
        assert!(matches!(
            s.m.insts[i_xor as usize].op,
            Op::Bin(Bin::And, lx, rk) if lx == x && s.m.int_k(rk) == Some((32, 0xF0))
        ));

        // 2's-complement add/sub cancellation
        let add_xy = s.m.bin(b, Bin::Add, x, y);
        let sub_xy = s.m.bin(b, Bin::Sub, x, y);
        let c1 = s.m.bin(b, Bin::Sub, add_xy, y);
        let c2 = s.m.bin(b, Bin::Sub, add_xy, x);
        let c3 = s.m.bin(b, Bin::Sub, x, sub_xy);
        let c4 = s.m.bin(b, Bin::Add, sub_xy, y);
        let c5 = s.m.bin(b, Bin::Add, y, sub_xy);
        for (inst_v, expected) in [(c1, x), (c2, y), (c3, y), (c4, x), (c5, x)] {
            let V::Inst(idx) = inst_v else { unreachable!() };
            assert_eq!(s.m.simplify(idx, &mut changed), Some(expected));
        }

        // Low-half unpack: `((y << 16) | (x & 0xFFFF)) & 0xFFFF` -> `x & 0xFFFF`
        let k16 = s.m.i32(16);
        let klo = s.m.i32(0xFFFF);
        let hi = s.m.bin(b, Bin::Shl, y, k16);
        let lo = s.m.bin(b, Bin::And, x, klo);
        let packed = s.m.bin(b, Bin::Or, hi, lo);
        let unpacked = s.m.bin(b, Bin::And, packed, klo);
        let V::Inst(i_unp) = unpacked else { unreachable!() };
        changed = false;
        assert!(s.m.simplify(i_unp, &mut changed).is_none());
        assert!(changed);
        assert_eq!(s.m.simplify(i_unp, &mut changed), Some(lo));
    }

    #[test]
    fn licm_hoists_invariants_and_splits_guarded_preheader() {
        let mut s = Shader::new(false);
        let (entry, i32t) = (s.entry, s.t.i32);
        let header = s.m.new_block();
        let exit = s.m.new_block();

        let tid = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k4 = s.m.i32(4);
        let k10 = s.m.i32(10);
        let guard = s.m.cmp(entry, pred::NE, tid, k0);
        // Guarded entry into loop (`CondBr`): LICM must split the edge into a dedicated
        // preheader block so nothing is speculated when `guard == false`.
        s.m.terminate(entry, Term::CondBr(guard, header, exit));

        let iv = s.m.phi(header, i32t);
        // Loop-invariant chain inside header: `inv1 = tid << 2`, `inv2 = inv1 + 4`,
        // plus a heap handle creation (must_exec in header!).
        let k2 = s.m.i32(2);
        let inv1 = s.m.bin(header, Bin::Shl, tid, k2);
        let inv2 = s.m.bin(header, Bin::Add, inv1, k4);
        let h = s.heap_handle(header, inv2, false, false, (11, 0));
        // Loop-variant op: must stay in `header`.
        let next_iv = s.m.bin(header, Bin::Add, iv, k1);
        let cond = s.m.cmp(header, pred::IULT, next_iv, k10);
        s.m.set_phi(iv, vec![(k0, entry), (next_iv, header)]);
        s.m.terminate(header, Term::CondBr(cond, header, exit));

        // Keep `h` live via a rawBufferStore in `header` (has effect).
        let undef = s.m.undef(i32t);
        let mask1 = s.m.i8(1);
        let void = s.t.void;
        s.op(
            header,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[h, next_iv, undef, inv2, undef, undef, undef, mask1, k4],
        );
        s.m.terminate(exit, Term::Ret);

        let before_blocks = s.m.blocks.len();
        s.m.optimise(ALL | LICM);

        // A dedicated preheader block was created so `entry` still branches on `guard`.
        assert_eq!(s.m.blocks.len(), before_blocks + 1);
        let Some(Term::CondBr(_, ph, ex)) = s.m.blocks[entry].term else {
            panic!("expected entry CondBr");
        };
        assert_eq!(ex, exit);
        assert_ne!(ph, header);
        assert!(matches!(s.m.blocks[ph].term, Some(Term::Br(t)) if t == header));

        // `inv1`, `inv2`, `createHandleFromHeap`, and `annotateHandle` must all be in `ph`,
        // while `next_iv`, `cond`, and `rawBufferStore` stay in `header`.
        let V::Inst(i_inv1) = inv1 else { unreachable!() };
        let V::Inst(i_inv2) = inv2 else { unreachable!() };
        let V::Inst(i_h) = h else { unreachable!() };
        let V::Inst(i_next) = next_iv else { unreachable!() };
        assert!(s.m.blocks[ph].body.contains(&i_inv1));
        assert!(s.m.blocks[ph].body.contains(&i_inv2));
        assert!(s.m.blocks[ph].body.contains(&i_h));
        assert!(!s.m.blocks[header].body.contains(&i_inv1));
        assert!(!s.m.blocks[header].body.contains(&i_inv2));
        assert!(!s.m.blocks[header].body.contains(&i_h));
        assert!(s.m.blocks[header].body.contains(&i_next));

        // Header phi must now reference the new preheader `ph` instead of `entry`.
        let V::Inst(i_iv) = iv else { unreachable!() };
        let Op::Phi(ref inc) = s.m.insts[i_iv as usize].op else {
            panic!("expected phi");
        };
        assert!(inc.iter().any(|&(_, from)| from == ph));
        assert!(!inc.iter().any(|&(_, from)| from == entry));
    }

    #[test]
    fn licm_keeps_wave_ops_and_div_inside_loop() {
        let mut s = Shader::new(false);
        let (entry, i32t) = (s.entry, s.t.i32);
        let header = s.m.new_block();
        let exit = s.m.new_block();

        let tid = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k4 = s.m.i32(4);
        let k10 = s.m.i32(10);
        s.m.terminate(entry, Term::Br(header));

        let iv = s.m.phi(header, i32t);
        // Wave op (Effect::Lanes) and UDiv (potential div-by-zero) MUST NOT hoist.
        let wave = s.op(header, "waveReadLaneFirst.i32", Attr::ReadOnly, i32t, 118, &[tid]);
        let div = s.m.bin(header, Bin::UDiv, tid, tid);
        let sum = s.m.bin(header, Bin::Add, wave, div);
        let next_iv = s.m.bin(header, Bin::Add, iv, k1);
        let cond = s.m.cmp(header, pred::IULT, next_iv, k10);
        s.m.set_phi(iv, vec![(k0, entry), (next_iv, header)]);
        s.m.terminate(header, Term::CondBr(cond, header, exit));

        let h = s.heap_handle(header, k0, false, false, (11, 0));
        let undef = s.m.undef(i32t);
        let mask1 = s.m.i8(1);
        let void = s.t.void;
        s.op(
            header,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[h, next_iv, undef, sum, undef, undef, undef, mask1, k4],
        );
        s.m.terminate(exit, Term::Ret);

        s.m.optimise(ALL | LICM);

        let V::Inst(i_wave) = wave else { unreachable!() };
        let V::Inst(i_div) = div else { unreachable!() };
        let V::Inst(i_h) = h else { unreachable!() };
        // Handle hoists into `entry`; wave op and div stay in `header`.
        assert!(s.m.blocks[entry].body.contains(&i_h));
        assert!(s.m.blocks[header].body.contains(&i_wave));
        assert!(s.m.blocks[header].body.contains(&i_div));
    }
}
