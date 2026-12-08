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
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// The passes over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED;
/// Every pass.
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
    Bin(u8, V, V),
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
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            for _ in 0..6 {
                let mut changed = self.merge(passes);
                if passes & FOLD != 0 {
                    changed |= self.prune();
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
        Tree {
            order,
            children,
            preds,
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
                    // UMin(a, b)
                    Some(40) if args.len() == 3 => ub(args[1]).min(ub(args[2])),
                    // Ubfe(width, offset, value): the width taken mod 32, 0 giving 0
                    Some(52) if args.len() == 4 => k(args[1]).map_or(ANY, |w| (1u64 << (w & 31)) - 1),
                    // ThreadIdInGroup, FlattenedThreadIdInGroup: below a group's 1,024 threads
                    Some(95 | 96) => 1023,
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
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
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
                // Redundant mask on a zero-extended narrower integer: `(zext x) & m == zext x`.
                if op == Bin::And {
                    let (val, m) = match (ka, kb) {
                        (None, Some(m)) => (a, m),
                        (Some(m), None) => (b, m),
                        _ => (a, 0),
                    };
                    if m != 0
                        && let V::Inst(vi) = val
                        && let Op::Cast(Cast::ZExt, src) = self.insts[vi as usize].op
                        && let Some(src_bits) = self.int_bits(self.type_of(src))
                        && (m & mask(src_bits)) == mask(src_bits)
                    {
                        return Some(val);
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
                    // `(x & m1) | (x & m2)` -> `x & (m1 | m2)`
                    if op == Bin::Or
                        && let (V::Inst(ai), V::Inst(bi)) = (a, b)
                        && let (Op::Bin(Bin::And, ax, ay), Op::Bin(Bin::And, bx, by)) =
                            (self.insts[ai as usize].op.clone(), self.insts[bi as usize].op.clone())
                    {
                        let p1 = match (self.int_k(ax), self.int_k(ay)) {
                            (None, Some((_, m))) => Some((ax, m)),
                            (Some((_, m)), None) => Some((ay, m)),
                            _ => None,
                        };
                        let p2 = match (self.int_k(bx), self.int_k(by)) {
                            (None, Some((_, m))) => Some((bx, m)),
                            (Some((_, m)), None) => Some((by, m)),
                            _ => None,
                        };
                        if let (Some((x1, m1)), Some((x2, m2))) = (p1, p2)
                            && x1 == x2
                        {
                            let k = self.k(ty, bits, m1 | m2);
                            self.insts[i as usize].op = Op::Bin(Bin::And, x1, k);
                            *changed = true;
                            return None;
                        }
                    }
                }
                // Constant reassociation & shift-mask idioms when RHS is a constant.
                if let (V::Inst(ai), Some(c2)) = (a, kb) {
                    let inner = self.insts[ai as usize].op.clone();
                    match (op, inner) {
                        // `(x | m1) & m2`: if `(m1 & m2) == 0` -> `x & m2`; if `(m1 & m2) == m2` -> `m2`.
                        (Bin::And, Op::Bin(Bin::Or, ix, iy)) => {
                            let pair = match (self.int_k(ix), self.int_k(iy)) {
                                (None, Some((_, m1))) => Some((ix, m1)),
                                (Some((_, m1)), None) => Some((iy, m1)),
                                _ => None,
                            };
                            if let Some((x, m1)) = pair {
                                if (m1 & c2) == 0 {
                                    self.insts[i as usize].op = Op::Bin(Bin::And, x, b);
                                    *changed = true;
                                    return None;
                                }
                                if (m1 & c2) == c2 {
                                    return Some(b);
                                }
                            }
                        }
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
                // A bit widened and tested again is the bit (or its negation).
                if let Some((bits, kb)) = self.int_k(b) {
                    let all = mask(bits);
                    if let V::Inst(z) = a {
                        match self.insts[z as usize].op {
                            Op::Cast(Cast::ZExt, x) if self.type_of(x) == ty => {
                                if (p == pred::NE && kb == 0) || (p == pred::EQ && kb == 1) {
                                    return Some(x);
                                }
                                if (p == pred::EQ && kb == 0) || (p == pred::NE && kb == 1) {
                                    let yes = self.bool(true);
                                    self.insts[i as usize].op = Op::Bin(Bin::Xor, x, yes);
                                    *changed = true;
                                    return None;
                                }
                            }
                            Op::Cast(Cast::SExt, x) if self.type_of(x) == ty => {
                                if (p == pred::NE && kb == 0) || (p == pred::EQ && kb == all) {
                                    return Some(x);
                                }
                                if (p == pred::EQ && kb == 0) || (p == pred::NE && kb == all) {
                                    let yes = self.bool(true);
                                    self.insts[i as usize].op = Op::Bin(Bin::Xor, x, yes);
                                    *changed = true;
                                    return None;
                                }
                            }
                            // `cmp(select(c, k1, k2), k3)` -> `c`, `!c`, `true`, or `false`.
                            Op::Select(c, t, f) => {
                                if let (Some((_, kt)), Some((_, kf))) = (self.int_k(t), self.int_k(f)) {
                                    let th = holds(kt, kb, bits);
                                    let fh = holds(kf, kb, bits);
                                    if th == fh {
                                        return Some(self.bool(th));
                                    }
                                    if th {
                                        return Some(c);
                                    }
                                    let yes = self.bool(true);
                                    self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                                    *changed = true;
                                    return None;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // Non-wrapping `(x + y) < y` (unsigned 32-bit wrap test, e.g. `Lower::shifted`):
                // when `upper_bound(x) + upper_bound(y) <= 0xFFFF_FFFF`, the sum cannot wrap.
                if p == pred::IULT
                    && self.int_bits(self.type_of(a)) == Some(32)
                    && let V::Inst(ai) = a
                    && let Op::Bin(Bin::Add, ax, ay) = self.insts[ai as usize].op
                {
                    let other = if ay == b {
                        Some(ax)
                    } else if ax == b {
                        Some(ay)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && self.upper_bound(other, 8) + self.upper_bound(b, 8) <= 0xFFFF_FFFF
                    {
                        return Some(self.bool(false));
                    }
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
                    if t == c {
                        self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                        *changed = true;
                        return None;
                    }
                    if f == c {
                        self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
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
                let bits = self.int_bits(ty)?;
                let all = mask(bits);
                let fname = self.funcs[func as usize].name.as_str();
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
                // round; float ones as written (which NaN an operation of
                // two NaNs gives is the hardware's choice by operand).
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && self.int_bits(inst.ty).is_some();
                let (a, b) = if commutes && b < a {
                    (*b, *a)
                } else {
                    (*a, *b)
                };
                Key::Bin(*op as u8, a, b)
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
        let (yes, no) = (self.bool(true), self.bool(false));
        // Edge-specific FACTS on Phi incoming values: when predecessor `from` ends in
        // `CondBr(c, t, f)` with `t != f`, `c` is known on the edge `from -> b`.
        if passes & FACTS != 0 {
            for &b in &tree.order {
                for &p in &self.blocks[b].phis {
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut updates: Vec<(usize, V)> = Vec::new();
                    for (idx, &(v, from)) in incoming.iter().enumerate() {
                        if let Some(Term::CondBr(c, t, f)) = self.blocks[from].term
                            && t != f
                            && (t == b || f == b)
                        {
                            let taken = t == b;
                            if v == c {
                                updates.push((idx, if taken { yes } else { no }));
                            } else if let V::Inst(vi) = v
                                && let Op::Select(sc, st, sf) = self.insts[vi as usize].op
                                && sc == c
                            {
                                updates.push((idx, if taken { st } else { sf }));
                            }
                        }
                    }
                    if !updates.is_empty()
                        && let Op::Phi(incoming) = &mut self.insts[p as usize].op
                    {
                        for (idx, nv) in updates {
                            incoming[idx].0 = nv;
                        }
                        changed = true;
                    }
                }
            }
        }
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
                        let mut saw_undef = false;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            if let V::Const(ci) = v
                                && matches!(self.consts[ci as usize].1, Const::Undef)
                            {
                                saw_undef = true;
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one)
                            && (!saw_undef || matches!(v, V::Const(_)))
                        {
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

        // Wave 8: cmp(select(c, 1, 0), 0) != -> c, non-wrapping (tid + 12) < 12 -> false,
        // (x | 16) & 15 -> x & 15, (x & 3) | (x & 12) -> x & 15
        let k1 = s.m.i32(1);
        let k0 = s.m.i32(0);
        let k12 = s.m.i32(12);
        let k15 = s.m.i32(15);
        let k3 = s.m.i32(3);
        let sel01 = s.m.select(b, c, k1, k0);
        let cmp_sel = s.m.cmp(b, pred::NE, sel01, k0);
        let V::Inst(i_cs) = cmp_sel else { unreachable!() };
        assert_eq!(s.m.simplify(i_cs, &mut changed), Some(c));

        let tid_plus = s.m.bin(b, Bin::Add, tid, k12);
        let wrap_chk = s.m.cmp(b, pred::IULT, tid_plus, k12);
        let V::Inst(i_wc) = wrap_chk else { unreachable!() };
        assert_eq!(s.m.simplify(i_wc, &mut changed).and_then(|v| s.m.int_k(v)), Some((1, 0)));

        let or16 = s.m.bin(b, Bin::Or, x, k16);
        let and15 = s.m.bin(b, Bin::And, or16, k15);
        let V::Inst(i_a15) = and15 else { unreachable!() };
        changed = false;
        assert!(s.m.simplify(i_a15, &mut changed).is_none());
        assert!(changed);
        assert!(matches!(s.m.insts[i_a15 as usize].op, Op::Bin(Bin::And, lhs, rhs) if lhs == x && rhs == k15));

        let a3 = s.m.bin(b, Bin::And, x, k3);
        let a12 = s.m.bin(b, Bin::And, x, k12);
        let or_masks = s.m.bin(b, Bin::Or, a3, a12);
        let V::Inst(i_om) = or_masks else { unreachable!() };
        changed = false;
        assert!(s.m.simplify(i_om, &mut changed).is_none());
        assert!(changed);
        if let Op::Bin(Bin::And, lhs, rhs) = s.m.insts[i_om as usize].op {
            assert_eq!(lhs, x);
            assert_eq!(s.m.int_k(rhs), Some((32, 15)));
        } else {
            panic!("expected merged mask And");
        }
    }
}
