//! [`super::SPREAD`] (`LARP_SPREAD_SERIAL`, off by default): serial work of one thread of a
//! compute group, between two group barriers, spread over the group's threads.
//!
//! A console program often has one thread of its group clear a stretch of group memory, or add
//! up counts the waves left there, while every other thread waits at the next barrier (or has
//! ended). The pass looks at each stretch after a group barrier (`dx.op.barrier` with the group
//! wait and the group memory fence) up to the next one, or to the program's end, and takes it
//! when:
//!
//! - the stretch has one way in (its first barrier) and one way out (its second barrier, or
//!   the program's end on every way), and the group comes to its first barrier together (that
//!   barrier's block lies on every way from the entry to a return, or no branch the group may
//!   take apart stands before it: `d2`'s uniformity);
//! - every store and atomic in it is behind a branch on a test that holds for exactly one
//!   thread of the group (`v0 == 0`, or lane 0 of wave 0, as the lowering makes them: tests of
//!   the thread's numbers that are worked out here for every thread), the same thread for all;
//! - it has no other effect: only stores to group memory, atomic adds to it whose old value is
//!   not used, and stores of single dwords to a raw buffer through one handle the whole group
//!   has alike (made of constants, of values every thread holds alike and of reads of memory
//!   the program cannot change); no other call with an effect;
//! - what that one thread does is known: walked through as it runs (its branches and its loop
//!   counts known), each store is of a constant or of a sum of group memory dwords read in the
//!   stretch (32-bit integer adds, wrapping, which give the same sum in any order; nothing
//!   made of a float), at a known place;
//! - nothing made in the stretch is used after it;
//! - the sums' places and the dwords they read form runs this pass can write as loops.
//!
//! The stretch is then rewritten for every thread: the constants are stored by the threads in
//! turn (`i = thread; i < n; i += group size`), each sum by a thread of its own (or, for a
//! long sum to group memory, in parts, each part added to its place by an atomic add after the
//! place is set to its constant and a group barrier), and where the sums read places the
//! stretch writes, every sum is read first and stored after a group barrier. The barriers
//! around the stretch stay. Every place ends with the value it had after the one thread's
//! work, whatever order the threads run in. (A stretch that ends the program leaves nothing
//! in group memory that anyone reads: only its buffer stores are made.) Anything else is left as it is; a stretch with a one-thread store that is
//! not taken says why in a line (`SPREAD-SERIAL <hash>: left as it is: ...`).

use std::collections::{BTreeMap, HashMap, HashSet};

use super::super::{Attr, Bin, Cast, Module, Op, Rmw, Term, Ty, TypeDef, V, for_each_operand, pred, successors};
use super::{Effect, OptContext, mask, signed};

/// `dx.op.barrier`'s mode bits: the group wait and the group memory fence.
const SYNC: u64 = 1;
const GROUP_FENCE: u64 = 8;
/// Work of fewer group memory reads and stores than this is left as it is.
const MIN_WORK: usize = 8;
/// The most instructions the walk of the one thread runs.
const MAX_STEPS: usize = 4_000_000;
/// The most blocks a stretch may have.
const MAX_BLOCKS: usize = 50_000;
/// A sum of up to this many dwords is added up by one thread; a longer one in parts of
/// [`PART`] dwords, each part by a thread of its own.
const ONE_THREAD_TERMS: u32 = 64;
const PART: u32 = 8;
/// The most runs of sums ([`Family`]) and of constants a stretch may have.
const MAX_FAMILIES: usize = 64;
const MAX_RUNS: usize = 256;
/// A sum this short is written out, not as a loop.
const UNROLL: u32 = 4;
/// The raw buffer store the pass takes.
const RAW_STORE: &str = "dx.op.rawBufferStore.i32";
const TOO_LITTLE: &str = "too little work";
/// The most group memory a program may have (32 KiB).
const MAX_LDS_DWORDS: u32 = 8192;

/// What became of one stretch (for the tests).
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Seen {
    Taken(String),
    Left(String),
}

#[cfg(test)]
thread_local! {
    pub(crate) static SEEN: std::cell::RefCell<Vec<Seen>> = const { std::cell::RefCell::new(Vec::new()) };
    /// With `Some`, each module the pass changes, before and after (a test runs both).
    pub(crate) static KEEP: std::cell::RefCell<Option<Vec<(Module, Module)>>> = const { std::cell::RefCell::new(None) };
}

/// Over this process's translations: stretches spread over the group, stretches with a
/// one-thread store left as they were.
static COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`COUNTS`]: stretches spread, stretches left.
pub(crate) fn counts() -> [u64; 2] {
    COUNTS.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}

fn say(taken: bool, text: &str) {
    let hash = crate::emit::by_hash::current_hash();
    COUNTS[usize::from(!taken)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if taken {
        eprintln!("SPREAD-SERIAL {hash:016x}: spread over the group: {text}");
    } else {
        eprintln!("SPREAD-SERIAL {hash:016x}: left as it is: {text}");
    }
    say_seen(taken, text);
}

#[cfg_attr(not(test), allow(unused_variables))]
fn say_seen(taken: bool, text: &str) {
    #[cfg(test)]
    SEEN.with(|s| s.borrow_mut().push(if taken { Seen::Taken(text.into()) } else { Seen::Left(text.into()) }));
}

/// A stretch between two group barriers.
struct Stretch {
    /// The first barrier: `blocks[x].body[k]`.
    x: usize,
    k: usize,
    /// The second: `blocks[y].body[j]` (`y` is `usize::MAX` where the stretch ends the program).
    y: usize,
    j: usize,
    /// The stretch ends the program (every way out of it returns).
    ret: bool,
    /// Its blocks, `x` and `y` among them.
    blocks: Vec<usize>,
    /// The instructions made in it (phis of its blocks but `x`, the bodies between the
    /// barriers).
    made: Vec<u32>,
    /// Its instructions with an effect, with their blocks.
    effects: Vec<(usize, u32)>,
}

/// How the threads of the group are numbered: a group of `dims`, host waves of `wave` lanes,
/// and, for the numbering the host waves make themselves by an atomic add, the waves in turn
/// from the first or from the last.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Model {
    dims: [u32; 3],
    wave: u32,
    reverse: bool,
}

/// The value of a thread's numbers: what an instruction made only of them, of constants and
/// of the group's own numbering gives in each thread.
struct Threads<'a> {
    m: &'a Module,
    model: Model,
    groups: u32,
    look: &'a Look,
    memo: HashMap<(u32, u32), Option<u64>>,
    /// Per atomic add of a numbering: its old value in the first lane of each wave.
    numbering: HashMap<u32, Option<Vec<u64>>>,
    /// The thread's own number (`flattenedThreadIdInGroup`, `threadIdInGroup`) was read.
    own: bool,
    /// A number the waves gave themselves was read.
    order: bool,
    /// The phis being worked out (a join that only goes round itself keeps the one value that
    /// comes in from outside its round).
    round: HashSet<u32>,
    /// In the walk of the one thread (this thread): the tests that let it in, as they hold.
    assume: Option<(u32, HashMap<V, bool>)>,
}

impl<'a> Threads<'a> {
    fn new(m: &'a Module, model: Model, look: &'a Look) -> Self {
        let groups = model.dims.iter().product();
        Self {
            m,
            model,
            groups,
            look,
            memo: HashMap::new(),
            numbering: HashMap::new(),
            own: false,
            order: false,
            round: HashSet::new(),
            assume: None,
        }
    }

    fn func_name(&self, f: u32) -> &str {
        self.m.funcs[f as usize].name.as_str()
    }

    /// `v` in thread `t`, if it is made of the thread's numbers and constants alone.
    fn value(&mut self, v: V, t: u32, depth: u32) -> Option<u64> {
        if let Some((at, map)) = &self.assume
            && *at == t
            && let Some(&h) = map.get(&v)
        {
            return Some(u64::from(h));
        }
        let m = self.m;
        match v {
            V::Const(_) => m.int_k(v).map(|(_, x)| x),
            V::Inst(i) => {
                if let Some(&r) = self.memo.get(&(i, t)) {
                    return r;
                }
                if depth > 48 {
                    return None;
                }
                let r = self.made(i, t, depth + 1);
                // (a phi's value found inside its own round is not kept: it stood on the round)
                if self.round.is_empty() {
                    self.memo.insert((i, t), r);
                }
                r
            }
            _ => None,
        }
    }

    fn made(&mut self, i: u32, t: u32, depth: u32) -> Option<u64> {
        let m = self.m;
        let inst = &m.insts[i as usize];
        let bits = m.int_bits(inst.ty);
        match &inst.op {
            Op::Bin(op, a, b) => {
                let bits = bits?;
                let (a, b) = (self.value(*a, t, depth)?, self.value(*b, t, depth)?);
                int_bin(*op, bits, a, b)
            }
            Op::Cmp(p, a, b) => {
                let wide = m.int_bits(m.type_of(*a))?;
                let (a, b) = (self.value(*a, t, depth)?, self.value(*b, t, depth)?);
                int_cmp(*p, wide, a, b).map(u64::from)
            }
            Op::Select(c, x, y) => {
                if self.value(*c, t, depth)? != 0 {
                    self.value(*x, t, depth)
                } else {
                    self.value(*y, t, depth)
                }
            }
            Op::Cast(op, x) => {
                let (from, to) = (m.int_bits(m.type_of(*x))?, bits?);
                let x = self.value(*x, t, depth)?;
                int_cast(*op, from, to, x)
            }
            // A join whose incoming values, but those from its own round of joins, are one value
            // in this thread: that value (a loop's register that only goes round, the lowering's
            // lane masks carried through a loop).
            Op::Phi(inc) => {
                if !self.round.insert(i) {
                    return None;
                }
                let mut one: Option<u64> = None;
                let mut ok = true;
                for &(o, _) in inc {
                    if let V::Inst(p) = o
                        && self.round.contains(&p)
                    {
                        continue;
                    }
                    match self.value(o, t, depth) {
                        Some(x) if one.is_none_or(|y| y == x) => one = Some(x),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                self.round.remove(&i);
                if ok { one } else { self.joined(i, inc, t, depth) }
            }
            Op::Call(f, args) => {
                let name = self.func_name(*f);
                let [x, y, _] = self.model.dims;
                match name {
                    "dx.op.flattenedThreadIdInGroup.i32" => {
                        self.own = true;
                        Some(u64::from(t))
                    }
                    "dx.op.threadIdInGroup.i32" => {
                        self.own = true;
                        let axis = m.int_k(*args.get(1)?)?.1;
                        Some(u64::from(match axis {
                            0 => t % x,
                            1 => t / x % y,
                            _ => t / (x * y),
                        }))
                    }
                    "dx.op.waveGetLaneIndex" => Some(u64::from(t % self.model.wave)),
                    "dx.op.waveGetLaneCount" => Some(u64::from(self.model.wave)),
                    // (in the entry block, where every lane of a wave runs, the wave's first
                    // lane is the wave's lane 0)
                    "dx.op.waveReadLaneFirst.i32" if self.look.block_of.get(i as usize) == Some(&0) => {
                        let arg = *args.get(1)?;
                        let first = t - t % self.model.wave;
                        if let V::Inst(a) = arg
                            && let Op::AtomicRmw(..) = m.insts[a as usize].op
                        {
                            return self.numbered(a, first);
                        }
                        self.value(arg, first, depth)
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// A join after a branch on a value of the thread's numbers: the value that comes in from
    /// the side the thread takes. The branch is the join's block's immediate dominator, each
    /// side has the branch as its only way in, no way from a side comes back to the branch
    /// before the join, and each way into the join is the branch's or lies on one side alone.
    fn joined(&mut self, i: u32, inc: &[(V, usize)], t: u32, depth: u32) -> Option<u64> {
        let look = self.look;
        let m = self.m;
        let j = *look.block_of.get(i as usize)?;
        let h = *look.tree.idom.get(j)?;
        if h == j || h == usize::MAX {
            return None;
        }
        let Some(Term::CondBr(c, a, b)) = m.blocks[h].term else { return None };
        if a == b {
            return None;
        }
        for side in [a, b] {
            if side != j && look.tree.preds[side].as_slice() != [h] {
                return None;
            }
            // (no way from the side back to the branch before the join)
            let mut stack = vec![side];
            let mut seen = HashSet::new();
            while let Some(u) = stack.pop() {
                if u == j || !seen.insert(u) {
                    continue;
                }
                if u == h || seen.len() > 4096 {
                    return None;
                }
                stack.extend(successors(m.blocks[u].term).iter().copied());
            }
        }
        let on = |p: usize, side: usize| if side == j { p == h } else { look.tree.dominates(side, p) };
        if inc.iter().any(|&(_, p)| !on(p, a) && !on(p, b)) {
            return None;
        }
        let side = if self.value(c, t, depth)? != 0 { a } else { b };
        let mut one: Option<u64> = None;
        for &(o, p) in inc {
            if !on(p, side) {
                continue;
            }
            let x = self.value(o, t, depth)?;
            if one.is_some_and(|y| y != x) {
                return None;
            }
            one = Some(x);
        }
        one
    }

    /// The old value an atomic add of the entry block gives the first lane of the wave of
    /// thread `first`: the host waves numbering themselves (`lower::wave_base`). Its place is
    /// set to 0 and the group meets before it; within a wave only the first lane adds
    /// something, the same amount in every wave, so the waves get 0, that amount, twice it
    /// ... in the order they come to the add, which the model gives.
    fn numbered(&mut self, a: u32, first: u32) -> Option<u64> {
        if !self.numbering.contains_key(&a) {
            let made = self.numbering_of(a);
            self.numbering.insert(a, made);
        }
        self.order = true;
        let wave = (first / self.model.wave) as usize;
        self.numbering.get(&a)?.as_ref()?.get(wave).copied()
    }

    fn numbering_of(&mut self, a: u32) -> Option<Vec<u64>> {
        let m = self.m;
        if self.look.block_of.get(a as usize) != Some(&0) {
            return None;
        }
        let Op::AtomicRmw(Rmw::Add, ptr, add) = m.insts[a as usize].op else { return None };
        if m.int_bits(m.insts[a as usize].ty) != Some(32) {
            return None;
        }
        let place = m.lds_place(ptr)?;
        // In the entry block before the add: the place set to 0, then a group barrier, and
        // nothing else touching it.
        let body = &m.blocks[0].body;
        let at = body.iter().position(|&i| i == a)?;
        let mut met = false;
        let mut zeroed = false;
        for &i in body[..at].iter().rev() {
            match &m.insts[i as usize].op {
                Op::Call(..) if m.group_barrier(i) => met = true,
                Op::Store(p, x) if m.lds_place(*p).is_none_or(|q| q == place) => {
                    zeroed = met && m.lds_place(*p) == Some(place) && m.int_k(*x).is_some_and(|k| k.1 == 0);
                    break;
                }
                Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) if m.lds_place(*p).is_none_or(|q| q == place) => return None,
                _ => {}
            }
        }
        if !zeroed {
            return None;
        }
        let w = self.model.wave;
        let waves = self.groups.div_ceil(w);
        let mut each = Vec::with_capacity(waves as usize);
        for wv in 0..waves {
            let lanes = (wv * w..((wv + 1) * w).min(self.groups)).collect::<Vec<_>>();
            let firsts = self.value(add, lanes[0], 0)?;
            for &l in &lanes[1..] {
                if self.value(add, l, 0)? != 0 {
                    return None;
                }
            }
            each.push(firsts);
        }
        if each.windows(2).any(|p| p[0] != p[1]) {
            return None;
        }
        let mut out = vec![0u64; waves as usize];
        let mut sum = 0u64;
        let order: Vec<usize> =
            if self.model.reverse { (0..waves as usize).rev().collect() } else { (0..waves as usize).collect() };
        for wv in order {
            out[wv] = sum & mask(32);
            sum = sum.wrapping_add(each[wv]);
        }
        Some(out)
    }
}

fn int_bin(op: Bin, bits: u32, a: u64, b: u64) -> Option<u64> {
    let wide = u64::from(bits);
    let r = match op {
        Bin::Add => a.wrapping_add(b),
        Bin::Sub => a.wrapping_sub(b),
        Bin::Mul => a.wrapping_mul(b),
        Bin::UDiv => a.checked_div(b)?,
        Bin::URem => a.checked_rem(b)?,
        Bin::SDiv => {
            let (x, y) = (signed(bits, a), signed(bits, b));
            if y == 0 || (y == -1 && x == signed(bits, 1 << (bits - 1))) {
                return None;
            }
            (x / y) as u64
        }
        Bin::Shl if b < wide => a << b,
        Bin::LShr if b < wide => a >> b,
        Bin::AShr if b < wide => (signed(bits, a) >> b) as u64,
        Bin::Shl | Bin::LShr | Bin::AShr => return None,
        Bin::And => a & b,
        Bin::Or => a | b,
        Bin::Xor => a ^ b,
    };
    Some(r & mask(bits))
}

fn int_cmp(p: u8, bits: u32, a: u64, b: u64) -> Option<bool> {
    let (sa, sb) = (signed(bits, a), signed(bits, b));
    Some(match p {
        pred::EQ => a == b,
        pred::NE => a != b,
        pred::IUGT => a > b,
        pred::IUGE => a >= b,
        pred::IULT => a < b,
        pred::IULE => a <= b,
        pred::SGT => sa > sb,
        pred::SGE => sa >= sb,
        pred::SLT => sa < sb,
        pred::SLE => sa <= sb,
        _ => return None,
    })
}

fn int_cast(op: Cast, from: u32, to: u32, x: u64) -> Option<u64> {
    match op {
        Cast::Trunc | Cast::ZExt => Some(x & mask(to)),
        Cast::SExt => Some(signed(from, x) as u64 & mask(to)),
        Cast::Bitcast if from == to => Some(x),
        _ => None,
    }
}

/// A 32-bit sum of group memory dwords as they were when the stretch began, and a constant.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Sum {
    k: u32,
    /// Place, how many times.
    terms: BTreeMap<u32, u32>,
}

impl Sum {
    fn plus(mut self, other: &Sum) -> Sum {
        self.k = self.k.wrapping_add(other.k);
        for (&p, &n) in &other.terms {
            *self.terms.entry(p).or_insert(0) += n;
        }
        self
    }
}

/// What a value is in the one thread's walk.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Val {
    /// A known integer (its bits).
    K(u64),
    /// A 32-bit integer sum (or its bits as a float, unchanged).
    Sum(Sum),
    /// The address of a group memory dword.
    Place(u32),
    /// Anything else.
    Un,
}

/// How to make a value again in the new code: as it is (made before the stretch, alike in
/// every thread), as a constant (its value in the one thread, made of its numbers), or as
/// the instruction `inst` of the stretch again over the ones before it in the list.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Again {
    Same(V),
    K(Ty, u64),
    Inst(u32, Vec<usize>),
}

/// What the one thread did: each group memory place it wrote and what it holds at the end, and
/// each byte of the buffer it stored to (through the one handle `handle`, the last of its
/// list, by the function `store`) with what it holds.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Walked {
    end: BTreeMap<u32, Sum>,
    buf: BTreeMap<u64, Sum>,
    handle: Option<Vec<Again>>,
    store: Option<u32>,
    stores: usize,
    /// The group memory reads and stores the thread made.
    work: usize,
    /// The values the joins of the second barrier's block take as the thread comes to it.
    joins: Vec<(u32, Val)>,
}

/// Where a walk of the one thread starts and ends.
struct Route<'a> {
    start: usize,
    from: usize,
    /// The block before the start (for the start's joins when `start_phis`).
    prev: usize,
    start_phis: bool,
    /// The second barrier (block, place), if the walk ends at one.
    stop: Option<(usize, usize)>,
    /// The block the walk ends at the start of (a region's join).
    join: Option<usize>,
    /// The walk ends with the program.
    ret: bool,
    made: &'a HashSet<u32>,
    /// The blocks only the one thread runs: a wave operation there is of its lane alone.
    lone: &'a HashSet<usize>,
    /// The tests that let the one thread in, as they hold in it (and their `and`ed terms).
    assume: &'a HashMap<V, bool>,
}

/// Where an output goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dest {
    /// A group memory dword.
    Lds,
    /// A byte offset of the raw buffer, a dword.
    Buf,
}

impl Dest {
    /// The step between two dwords' places.
    fn step(self) -> u32 {
        match self {
            Dest::Lds => 1,
            Dest::Buf => 4,
        }
    }
}

/// Sums of the same length and constant whose places and dwords step evenly: sum `c` (of
/// `count`) goes to `out0 + c * out_step` and is `k` plus the dwords `in0 + c * in_step + j *
/// term_step` for `j` below `n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Family {
    count: u32,
    n: u32,
    k: u32,
    out0: u32,
    out_step: i64,
    in0: u32,
    in_step: i64,
    term_step: i64,
}

impl Family {
    fn parts(&self) -> u32 {
        if self.n <= ONE_THREAD_TERMS { 1 } else { self.n.div_ceil(PART) }
    }
}

/// The rewrite of a stretch.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Plan {
    /// Places in a row (a dword apart) set to one constant: where, first, how many, the
    /// constant.
    runs: Vec<(Dest, u32, u32, u32)>,
    families: Vec<(Dest, Family)>,
    /// The sums read places the stretch writes: all are read before a group barrier.
    reads_first: bool,
}

impl Take {
    fn text(&self) -> String {
        let (ret, place) = match &self.at {
            At::Stretch(s) => (s.ret, String::new()),
            At::Region(r) => (
                false,
                format!(
                    "; a region of {} blocks inside a longer stretch, done before its test{}",
                    r.blocks.len(),
                    if r.close { " and a group barrier" } else { "" }
                ),
            ),
        };
        format!(
            "{}{}{place}{}",
            self.plan.text(&self.walked, ret),
            if self.wave { "; shared over the lanes of the one thread's wave (some threads may have left)" } else { "" },
            if self.joins.is_empty() { String::new() } else { format!("; {} registers made again", self.joins.len()) }
        )
    }
}

impl Plan {
    fn text(&self, w: &Walked, ret: bool) -> String {
        let consts: u32 = self.runs.iter().map(|r| r.2).sum();
        let sums: u32 = self.families.iter().map(|f| f.1.count).sum();
        let terms: u32 = self.families.iter().map(|f| f.1.count * f.1.n).sum();
        let parted = self.families.iter().filter(|f| f.1.parts() > 1).count();
        let to_buffer: u32 = self.families.iter().filter(|f| f.0 == Dest::Buf).map(|f| f.1.count).sum::<u32>()
            + self.runs.iter().filter(|r| r.0 == Dest::Buf).map(|r| r.2).sum::<u32>();
        format!(
            "{} stores of the one thread as {consts} constant dwords in {} runs and {sums} sums of {terms} dwords in {} runs \
             ({parted} added in parts){}; {to_buffer} of them to a buffer{}",
            w.stores,
            self.runs.len(),
            self.families.len(),
            if self.reads_first { ", read before a barrier" } else { "" },
            if ret { "; the stretch ends the program" } else { "" }
        )
    }
}

/// A test that lets one thread alone into a block: the thread in each model, whether the test
/// read both the thread's own number and the waves' numbering, the condition and the side it
/// holds on.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Guard {
    threads: Vec<u32>,
    both: bool,
    c: V,
    holds: bool,
    /// The test holds for exactly that thread; else for it or for none (one of its terms holds
    /// for that thread alone; the work is then shared over its wave's lanes only if it holds).
    exact: bool,
}

/// [`Module::one_thread`]'s answer: the thread per model, whether the test read both kinds of
/// numbers, whether it holds for exactly that thread (else for it or none).
#[derive(Debug, Clone, PartialEq, Eq)]
struct One {
    threads: Vec<u32>,
    both: bool,
    exact: bool,
}

/// Where the work taken stands: a stretch between barriers (rewritten whole), or a region
/// behind the one thread's test inside a longer stretch (its effects taken out, the work put
/// before the test).
enum At {
    Stretch(Stretch),
    Region(Region),
}

/// A region only the one thread runs: the test's block `head`, its blocks, its effects, and
/// whether the new code closes with a group barrier.
struct Region {
    head: usize,
    blocks: Vec<usize>,
    effects: Vec<(usize, u32)>,
    /// The new code ends with a group barrier (code after the join touches memory).
    close: bool,
}

/// What the pass takes: where, the rewrite, the walk; `wave`: shared out over the lanes of the
/// one thread's wave that come to it (some threads of the group may not), else over the group;
/// the one thread's test; the joins made again (join, the one thread's constant, the others'
/// value).
struct Take {
    at: At,
    plan: Plan,
    walked: Walked,
    wave: bool,
    guard: Guard,
    joins: Vec<(u32, u64, V)>,
}

/// The models of the thread numbers a program may run with: its wave size (or every size a
/// host may have), the waves' own numbering in either order.
fn models_of(ctx: &OptContext, dims: [u32; 3]) -> Vec<Model> {
    let waves: Vec<u32> = match ctx.wave_size {
        Some(w) => vec![w],
        None => vec![4, 8, 16, 32, 64, 128],
    };
    waves.iter().flat_map(|&wave| [false, true].map(|reverse| Model { dims, wave, reverse })).collect()
}

/// What the pass knows of a module while it looks.
struct Look {
    /// The blocks of the chains of regions looked at (a chain's later regions are not looked at
    /// again on their own).
    covered: std::cell::RefCell<HashSet<usize>>,
    /// [`Module::one_thread`]'s answers.
    ones: std::cell::RefCell<HashMap<(V, bool), Option<One>>>,
    reached: Vec<bool>,
    tree: super::Tree,
    idom: Vec<usize>,
    preds: Vec<Vec<usize>>,
    block_of: Vec<usize>,
    live: Vec<bool>,
    uses_of_result: Vec<bool>,
    ipdom: Vec<usize>,
    effects: Vec<Effect>,
}

impl Module {
    /// The group memory dword `ptr` points to, if it is a known one of a group memory array.
    fn lds_place(&self, ptr: V) -> Option<u32> {
        let V::Inst(i) = ptr else { return None };
        let Op::Gep(_, base, idx) = &self.insts[i as usize].op else { return None };
        let V::Global(g) = *base else { return None };
        let gl = &self.globals[g as usize];
        if gl.space != 3 || gl.init.is_some() || idx.len() != 2 || self.int_k(idx[0])?.1 != 0 {
            return None;
        }
        Some(self.int_k(idx[1])?.1 as u32)
    }

    /// Whether instruction `i` is a group barrier: a wait of the group with the group memory
    /// fence.
    fn group_barrier(&self, i: u32) -> bool {
        self.barrier_bits(i).is_some_and(|mode| mode & (SYNC | GROUP_FENCE) == SYNC | GROUP_FENCE)
    }

    /// A `dx.op.barrier` call's mode (`Some(u64::MAX)` when it is not a constant).
    fn barrier_bits(&self, i: u32) -> Option<u64> {
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        if self.funcs[*f as usize].name != "dx.op.barrier" {
            return None;
        }
        Some(args.get(1).and_then(|&a| self.int_k(a)).map_or(u64::MAX, |k| k.1))
    }

    fn effect_of(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    fn look(&self) -> Look {
        let tree = self.dominator_tree();
        let reached = self.reached();
        let effects = self.effects();
        let mut block_of = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if reached[b] {
                for &i in blk.phis.iter().chain(&blk.body) {
                    block_of[i as usize] = b;
                }
            }
        }
        // What `drop_dead` keeps: the effects, the branch conditions, what they read.
        let mut live = vec![false; self.insts.len()];
        let mut work = Vec::new();
        let mark = |live: &mut Vec<bool>, work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        let mut uses_of_result = vec![false; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                if self.effect_of(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses_of_result[u as usize] = true;
                    }
                });
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
                if let V::Inst(u) = c {
                    uses_of_result[u as usize] = true;
                }
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| mark(&mut live, &mut work, v));
        }
        let ipdom = self.post_dominators(&reached);
        Look {
            ones: std::cell::RefCell::new(HashMap::new()),
            covered: std::cell::RefCell::new(HashSet::new()),
            reached,
            idom: tree.idom.clone(),
            preds: tree.preds.clone(),
            tree,
            block_of,
            live,
            uses_of_result,
            ipdom,
            effects,
        }
    }

    /// [`super::SPREAD`]: every stretch this pass can take, taken. Whether one was.
    pub(in crate::emit::bitcode) fn spread_serial(&mut self, ctx: &OptContext) -> bool {
        let Some(dims) = ctx.threads else { return false };
        if !ctx.is_compute || ctx.is_mesh || self.blocks.is_empty() || dims.iter().product::<u32>() < 2 {
            return false;
        }
        if !self.func_ids.contains_key("dx.op.barrier") {
            return false;
        }
        let mut tried: HashSet<u32> = HashSet::new();
        let mut tried_regions: HashSet<(usize, usize)> = HashSet::new();
        // (each reason said once, with how many times)
        let mut left: Vec<String> = Vec::new();
        let mut changed = false;
        #[cfg(test)]
        let before = KEEP.with(|k| k.borrow().is_some()).then(|| self.clone());
        // (each rewrite changes the blocks: look again, a bounded number of times)
        for _ in 0..64 {
            let seen = self.look();
            let mut took = false;
            let firsts: Vec<(usize, usize, u32)> = (0..self.blocks.len())
                .filter(|&b| seen.reached[b])
                .flat_map(|b| {
                    self.blocks[b].body.iter().enumerate().filter(|(_, i)| self.group_barrier(**i)).map(move |(k, &i)| (b, k, i))
                })
                .collect();
            for (x, k, id) in firsts {
                if !tried.insert(id) {
                    continue;
                }
                match self.consider(&seen, ctx, dims, x, k) {
                    None => {}
                    Some(Err(why)) => left.push(why),
                    Some(Ok(take)) => {
                        let text = take.text();
                        self.rewrite(&take, dims.iter().product());
                        say(true, &text);
                        changed = true;
                        took = true;
                        break;
                    }
                }
            }
            if !took {
                // Regions behind the one thread's test inside longer stretches.
                let heads: Vec<(usize, usize)> = seen
                    .tree
                    .order
                    .iter()
                    .copied()
                    .filter_map(|b| match self.blocks[b].term {
                        Some(Term::CondBr(_, t, f)) if t != f => Some([(b, t), (b, f)]),
                        _ => None,
                    })
                    .flatten()
                    .filter(|&(h, e)| seen.preds[e].as_slice() == [h])
                    .collect();
                for (h, e) in heads {
                    if !tried_regions.insert((h, e)) {
                        continue;
                    }
                    match self.consider_region(&seen, ctx, dims, h, e) {
                        None => {}
                        Some(Err(why)) => left.push(format!("a region: {why}")),
                        Some(Ok(take)) => {
                            let text = take.text();
                            self.rewrite(&take, dims.iter().product());
                            say(true, &text);
                            changed = true;
                            took = true;
                            break;
                        }
                    }
                }
            }
            if !took {
                break;
            }
        }
        let mut counted: Vec<(String, usize)> = Vec::new();
        for why in left {
            match counted.iter_mut().find(|c| c.0 == why) {
                Some(c) => c.1 += 1,
                None => counted.push((why, 1)),
            }
        }
        for (why, n) in counted {
            if n == 1 {
                say(false, &why);
            } else {
                say(false, &format!("{why} ({n} times)"));
            }
        }
        if changed {
            self.drop_unused_functions();
        }
        #[cfg(test)]
        if changed && let Some(before) = before {
            let after = self.clone();
            KEEP.with(|k| k.borrow_mut().as_mut().map(|all| all.push((before, after))));
        }
        changed
    }

    /// The stretch after the group barrier `blocks[x].body[k]`: `None` when it is not one of
    /// one thread's work, why not when it looked like one.
    fn consider(&self, seen: &Look, ctx: &OptContext, dims: [u32; 3], x: usize, k: usize) -> Option<Result<Take, String>> {
        let (stretch, broken) = self.stretch_after(seen, x, k);
        if stretch.effects.is_empty() {
            return None;
        }
        let models = models_of(ctx, dims);
        // Per block of the stretch, the one thread the tests on the way to it let in alone.
        let mut guards: HashMap<usize, Option<Guard>> = HashMap::new();
        for &b in &stretch.blocks {
            let g = self.guard_of(seen, &stretch.blocks, stretch.x, b, &models);
            guards.insert(b, g);
        }
        let made: HashSet<u32> = stretch.made.iter().copied().collect();
        let mut one: Option<Guard> = None;
        let mut unguarded = 0usize;
        for &(b, _) in &stretch.effects {
            match &guards[&b] {
                None => unguarded += 1,
                Some(g) => match &one {
                    None => one = Some(g.clone()),
                    Some(o) if o.threads != g.threads => return Some(Err("stores behind tests of different threads".into())),
                    // (the test the new code can make again)
                    Some(o) if !self.can_make_again(o.c, &made, 0) && self.can_make_again(g.c, &made, 0) => one = Some(g.clone()),
                    Some(_) => {}
                },
            }
        }
        let guard = one?;
        // From here on: a stretch with work one thread does.
        if self.lds_array().is_none() {
            return Some(Err("not one group memory array of dwords".into()));
        }
        if let Some(why) = broken {
            return Some(Err(format!("{why} ({})", self.shape(seen, &stretch))));
        }
        if unguarded > 0 {
            let first = stretch.effects.iter().find(|e| guards[&e.0].is_none()).expect("one");
            return Some(Err(format!(
                "{unguarded} of {} effects not behind the one thread's test (the first: {}; {})",
                stretch.effects.len(),
                self.describe(V::Inst(first.1), 2),
                self.test_above(seen, &stretch, first.0, &models[0])
            )));
        }
        if guard.both {
            return Some(Err("the test reads both the thread's own number and the numbers the waves gave themselves".into()));
        }
        if let Some(why) = self.kinds_of(seen, &stretch.effects) {
            return Some(Err(why));
        }
        let uni = self.uniformity(&seen.tree, ctx);
        // The whole group comes to the first barrier (it lies on every way from the entry out,
        // or no branch the group may take apart stands before it), or the work is shared out
        // over the lanes of the one thread's wave that come to it.
        let exact = guards.values().flatten().all(|g| g.exact);
        let wave = !exact || !self.together(seen, x, &uni.val_group, &models);
        let assume = self.assumed(guards.values().flatten().map(|g| (g.c, g.holds)));
        if !self.can_make_again(guard.c, &made, 0) {
            return Some(Err("the one thread's test is made in the stretch of what cannot be made again".into()));
        }
        // What is made in the stretch and used after it: only joins of the second barrier's
        // block, made again as the one thread's constant or the others' value.
        let rebuilt = match self.used_after(seen, &stretch, &guards) {
            Ok(r) => r,
            Err(why) => return Some(Err(why)),
        };
        let lone: HashSet<usize> = guards.iter().filter(|g| g.1.is_some()).map(|g| *g.0).collect();
        let route = Route {
            start: x,
            from: k + 1,
            prev: usize::MAX,
            start_phis: false,
            stop: (!stretch.ret).then_some((stretch.y, stretch.j)),
            join: None,
            ret: stretch.ret,
            made: &made,
            lone: &lone,
            assume: &assume,
        };
        let walked = match self.walk_all(seen, &route, &models, &guard.threads, &uni.val_group) {
            Ok(w) => w,
            Err(why) => return Some(Err(why)),
        };
        let mut joins = Vec::new();
        for (phi, other) in rebuilt {
            match walked.joins.iter().find(|j| j.0 == phi) {
                Some((_, Val::K(k))) if self.int_bits(self.insts[phi as usize].ty).is_some() => joins.push((phi, *k, other)),
                _ => return Some(Err("a value the one thread leaves in a register is not a constant".into())),
            }
        }
        let groups = dims.iter().product();
        let p = match plan(&walked, self.lds_dwords(&stretch), groups, stretch.ret) {
            Ok(p) => p,
            Err(why) => return Some(Err(why)),
        };
        Some(Ok(Take { at: At::Stretch(stretch), plan: p, walked, wave, guard, joins }))
    }

    /// The region behind the branch of block `h` into `e`, if only one thread takes that way:
    /// `None` when it is not one thread's work, why not when it looked like one.
    /// The blocks `e` dominates, and the blocks outside them their ways lead to.
    fn one_thread_region(&self, seen: &Look, e: usize) -> Option<(Vec<usize>, Vec<usize>)> {
        let mut blocks = vec![e];
        let mut inside = HashSet::from([e]);
        let mut exits: Vec<usize> = Vec::new();
        let mut at = 0;
        while at < blocks.len() {
            let b = blocks[at];
            at += 1;
            for &n in successors(self.blocks[b].term).iter() {
                if inside.contains(&n) {
                    continue;
                }
                if seen.tree.dominates(e, n) {
                    inside.insert(n);
                    blocks.push(n);
                    if blocks.len() > MAX_BLOCKS {
                        return None;
                    }
                } else if !exits.contains(&n) {
                    exits.push(n);
                }
            }
        }
        Some((blocks, exits))
    }

    /// From the join `j` of a region the one thread `threads` runs alone, the regions behind
    /// the same thread's test that follow it straight on (as the lowering leaves a console
    /// wave run as two host waves: each store behind a test of its own, the code between
    /// them every thread's): the blocks between them (every thread's, without effects), the
    /// regions' blocks, and the join after the last.
    fn chain_after(&self, seen: &Look, j: usize, threads: &[u32], models: &[Model]) -> (Vec<usize>, Vec<usize>, usize, Vec<(V, bool)>) {
        let (mut between, mut regions, mut tests) = (Vec::new(), Vec::new(), Vec::new());
        // (after the last region taken: how many blocks between, and the join)
        let mut kept = (0, j);
        let mut j = j;
        while between.len() < MAX_BLOCKS {
            let blk = &self.blocks[j];
            if blk.body.iter().any(|&i| self.effect_of(&seen.effects, i)) || between.contains(&j) {
                break;
            }
            match blk.term {
                Some(Term::CondBr(c, t, f)) if t != f => {
                    let mut next = None;
                    for (side, other) in [(t, f), (f, t)] {
                        if seen.preds[side].as_slice() != [j]
                            || self.one_thread(seen, c, side == t, models).is_none_or(|o| o.threads != threads)
                        {
                            continue;
                        }
                        if let Some((blocks, exits)) = self.one_thread_region(seen, side)
                            && exits.as_slice() == [other]
                            && !blocks.iter().any(|&b| matches!(self.blocks[b].term, Some(Term::Ret) | None))
                        {
                            next = Some((blocks, other));
                            break;
                        }
                    }
                    let Some((blocks, other)) = next else { break };
                    tests.push((c, other == f));
                    between.push(j);
                    regions.extend(blocks);
                    j = other;
                    kept = (between.len(), j);
                }
                // (straight on, kept only if a region follows)
                Some(Term::Br(n)) if seen.preds[n].as_slice() == [j] && n != j => {
                    between.push(j);
                    j = n;
                }
                _ => break,
            }
        }
        between.truncate(kept.0);
        (between, regions, kept.1, tests)
    }

    fn consider_region(&self, seen: &Look, ctx: &OptContext, dims: [u32; 3], h: usize, e: usize) -> Option<Result<Take, String>> {
        let Some(Term::CondBr(c, t, _)) = self.blocks[h].term else { return None };
        if seen.covered.borrow().contains(&h) {
            return None;
        }
        let holds = t == e;
        // its blocks: those `e` dominates
        let (mut blocks, exits) = self.one_thread_region(seen, e)?;
        let effects: Vec<(usize, u32)> = blocks
            .iter()
            .flat_map(|&b| self.blocks[b].body.iter().map(move |&i| (b, i)))
            .filter(|&(_, i)| self.effect_of(&seen.effects, i))
            .collect();
        if effects.is_empty() || effects.iter().all(|&(_, i)| self.barrier_bits(i).is_some()) {
            return None;
        }
        let models = models_of(ctx, dims);
        let One { threads, both, exact } = self.one_thread(seen, c, holds, &models)?;
        // From here on: a region only one thread runs.
        let [join] = exits.as_slice() else {
            return Some(Err(format!("{} ways out of the region", exits.len())));
        };
        let mut join = *join;
        // the regions behind the same test that follow it
        let mut lone: HashSet<usize> = blocks.iter().copied().collect();
        let (between, more, last, mut tests) = self.chain_after(seen, join, &threads, &models);
        tests.push((c, holds));
        let exact = exact && tests.iter().all(|&(t, h)| self.one_thread(seen, t, h, &models).is_some_and(|o| o.exact));
        if !more.is_empty() {
            lone.extend(&more);
            blocks.extend(&between);
            blocks.extend(&more);
            join = last;
        }
        let inside: HashSet<usize> = blocks.iter().copied().collect();
        // (the chain's later tests are not looked at again on their own)
        seen.covered.borrow_mut().extend(&between);
        let effects: Vec<(usize, u32)> = blocks
            .iter()
            .flat_map(|&b| self.blocks[b].body.iter().map(move |&i| (b, i)))
            .filter(|&(_, i)| self.effect_of(&seen.effects, i))
            .collect();
        if effects.iter().any(|&(_, i)| self.barrier_bits(i).is_some()) {
            return Some(Err("a barrier in the region".into()));
        }
        if blocks.iter().any(|&b| matches!(self.blocks[b].term, Some(Term::Ret) | None)) {
            return Some(Err("the one thread leaves in the region".into()));
        }
        if self.lds_array().is_none() {
            return Some(Err("not one group memory array of dwords".into()));
        }
        if both {
            return Some(Err("the test reads both the thread's own number and the numbers the waves gave themselves".into()));
        }
        if let Some(why) = self.kinds_of(seen, &effects) {
            return Some(Err(why));
        }
        let made: HashSet<u32> = blocks.iter().flat_map(|&b| self.blocks[b].phis.iter().chain(&self.blocks[b].body)).copied().collect();
        let assume = self.assumed(tests.iter().copied());
        let route = Route {
            start: e,
            from: 0,
            prev: h,
            start_phis: true,
            stop: None,
            join: Some(join),
            ret: false,
            made: &made,
            lone: &lone,
            assume: &assume,
        };
        let uni = self.uniformity(&seen.tree, ctx);
        let walked = match self.walk_all(seen, &route, &models, &threads, &uni.val_group) {
            Ok(w) => w,
            // (a region of a few stores, such as one store behind its own test, says nothing)
            Err(why) if why.ends_with(TOO_LITTLE) => return None,
            Err(why) => return Some(Err(why)),
        };
        // The other code between the barriers around the region must not touch memory. After
        // the join it may, where the test's block holds a group barrier (every thread that comes
        // to the test met there): the new code then ends with a group barrier of its own.
        if let Some(why) = self.phase_touches(seen, &inside, h, join, true, &walked.end) {
            return Some(Err(why));
        }
        let close = match self.phase_touches(seen, &inside, h, join, false, &walked.end) {
            None => false,
            Some(_) if self.blocks[h].body.iter().any(|&i| self.group_barrier(i)) => true,
            Some(why) => return Some(Err(why)),
        };
        // What the region makes and is used after it stays (the one thread still runs the
        // region, without its effects, after the work): it must not stand on memory the work
        // changes.
        if let Some(why) = self.region_used_after(seen, &inside, &made, &walked) {
            return Some(Err(why));
        }
        let wave = !exact || !self.together(seen, h, &uni.val_group, &models);
        let groups = dims.iter().product();
        let p = match plan(&walked, self.lds_array().map_or(0, |a| a.1), groups, false) {
            Ok(p) => p,
            Err(why) => return Some(Err(why)),
        };
        // (the group meets in the new code: every thread that comes to the test must)
        let meets = p.reads_first || p.families.iter().any(|f| f.1.parts() > 1);
        if meets && wave && !self.blocks[h].body.iter().any(|&i| self.group_barrier(i)) {
            return Some(Err("work that needs the group to meet, where not every thread may come to the test".into()));
        }
        let guard = Guard { threads, both, c, holds, exact };
        Some(Ok(Take { at: At::Region(Region { head: h, blocks, effects, close }), plan: p, walked, wave, guard, joins: Vec::new() }))
    }

    /// Why other code between the barriers around the region (before its test, beside it,
    /// after its join) is in the way: it writes group memory, reads a dword the work writes (or
    /// one not known), has an effect, or goes round to the region.
    fn phase_touches(
        &self,
        seen: &Look,
        region: &HashSet<usize>,
        h: usize,
        join: usize,
        before: bool,
        written: &BTreeMap<u32, Sum>,
    ) -> Option<String> {
        let mut code: Vec<u32> = Vec::new();
        // back from the test to the barrier before it (or the entry)
        let mut stack = if before { vec![(h, self.blocks[h].body.len())] } else { Vec::new() };
        let mut back = HashSet::from([h]);
        while let Some((b, end)) = stack.pop() {
            let body = &self.blocks[b].body[..end];
            match body.iter().rposition(|&i| self.group_barrier(i)) {
                Some(n) => code.extend(&body[n + 1..]),
                None => {
                    code.extend(body);
                    code.extend(&self.blocks[b].phis);
                    for &p in &seen.preds[b] {
                        if region.contains(&p) || p == join {
                            return Some("the region's test is in a loop of its stretch".into());
                        }
                        if back.insert(p) {
                            if back.len() > MAX_BLOCKS {
                                return Some("too many blocks".into());
                            }
                            stack.push((p, self.blocks[p].body.len()));
                        }
                    }
                }
            }
        }
        // on from the join (and the test's other way) to the barriers after it
        let Some(Term::CondBr(_, t, f)) = self.blocks[h].term else { return Some("no test".into()) };
        let mut stack = if before { Vec::new() } else { vec![join] };
        if !before {
            stack.extend([t, f].into_iter().filter(|&n| !region.contains(&n) && n != join));
        }
        let mut on: HashSet<usize> = stack.iter().copied().collect();
        while let Some(b) = stack.pop() {
            let blk = &self.blocks[b];
            match blk.body.iter().position(|&i| self.group_barrier(i)) {
                Some(n) => {
                    code.extend(&blk.phis);
                    code.extend(&blk.body[..n]);
                }
                None => {
                    code.extend(&blk.phis);
                    code.extend(&blk.body);
                    if matches!(blk.term, Some(Term::Ret) | None) {
                        return Some("the program can end after the region before a barrier".into());
                    }
                    for &n in successors(blk.term).iter() {
                        if region.contains(&n) || n == h {
                            return Some("the region is in a loop of its stretch".into());
                        }
                        if on.insert(n) {
                            if on.len() > MAX_BLOCKS {
                                return Some("too many blocks".into());
                            }
                            stack.push(n);
                        }
                    }
                }
            }
        }
        for i in code {
            let touches = match &self.insts[i as usize].op {
                // (a read of a dword the work does not write sees the same in any order)
                Op::Load(p) => self.is_lds_ptr(*p) && self.lds_place(*p).is_none_or(|q| written.contains_key(&q)),
                Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => self.is_lds_ptr(*p),
                Op::Call(..) => self.effect_of(&seen.effects, i) && self.barrier_bits(i).is_none(),
                _ => false,
            };
            if touches {
                return Some(format!(
                    "other code between the barriers around the region touches memory: {}",
                    self.describe(V::Inst(i), 1)
                ));
            }
        }
        None
    }

    /// Why a value the region makes is used after it, if it stands on memory the work changes:
    /// a group memory read at a place the region writes (or not known), or any other read of
    /// memory or atomic.
    fn region_used_after(&self, seen: &Look, region: &HashSet<usize>, made: &HashSet<u32>, walked: &Walked) -> Option<String> {
        let mut cone: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !seen.reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                if made.contains(&i) || !seen.live[i as usize] {
                    continue;
                }
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v
                        && made.contains(&u)
                    {
                        cone.push(u);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term
                && made.contains(&c)
                && !region.contains(&b)
            {
                cone.push(c);
            }
        }
        let mut seen_i = HashSet::new();
        while let Some(i) = cone.pop() {
            if !seen_i.insert(i) {
                continue;
            }
            let op = &self.insts[i as usize].op;
            match op {
                Op::Load(p) => match self.lds_place(*p) {
                    Some(q) if !walked.end.contains_key(&q) => {}
                    _ => return Some("a value the region makes of group memory it writes is used after it".into()),
                },
                Op::AtomicRmw(..) | Op::CmpXchg(..) => return Some("a value the region makes by an atomic is used after it".into()),
                Op::Call(f, _) if matches!(seen.effects[*f as usize], Effect::Reads | Effect::Writes) => {
                    return Some("a value the region makes of a memory read is used after it".into());
                }
                _ => {}
            }
            for_each_operand(op, |v| {
                if let V::Inst(u) = v
                    && made.contains(&u)
                {
                    cone.push(u);
                }
            });
        }
        None
    }

    /// The one thread's walk in every model (the same in each).
    fn walk_all(&self, seen: &Look, route: &Route, models: &[Model], threads: &[u32], uniform: &[bool]) -> Result<Walked, String> {
        let mut walked: Option<Walked> = None;
        for (model, &t) in models.iter().zip(threads) {
            let mut th = Threads::new(self, *model, seen);
            th.assume = Some((t, route.assume.clone()));
            let w = self.walk(route, &mut th, t, &seen.effects, uniform)?;
            if th.order && th.own {
                return Err("the work reads both the thread's own number and the numbers the waves gave themselves".into());
            }
            match &walked {
                None => walked = Some(w),
                Some(first) if *first != w => return Err("the work differs by how the waves are numbered".into()),
                Some(_) => {}
            }
        }
        let walked = walked.ok_or("no model")?;
        if walked.work < MIN_WORK {
            return Err(format!("{} reads and stores: {TOO_LITTLE}", walked.work));
        }
        Ok(walked)
    }

    /// Why the effects are not all ones the pass takes: stores to group memory, atomic adds
    /// whose old value is not used, raw buffer stores.
    fn kinds_of(&self, seen: &Look, effects: &[(usize, u32)]) -> Option<String> {
        for &(_, i) in effects {
            match &self.insts[i as usize].op {
                Op::Store(..) => {}
                Op::AtomicRmw(Rmw::Add, ..) if !seen.uses_of_result[i as usize] => {}
                Op::AtomicRmw(..) => return Some("an atomic other than an add whose old value goes unused".into()),
                Op::CmpXchg(..) => return Some("a compare-exchange".into()),
                Op::Call(f, _) if self.funcs[*f as usize].name == RAW_STORE => {}
                Op::Call(f, _) => return Some(format!("an effect other than group memory: {}", self.funcs[*f as usize].name)),
                _ => return Some("an effect other than group memory".into()),
            }
        }
        None
    }

    /// Whether every thread of the group comes to block `x` when one does: it lies on every
    /// way from the entry out, or no branch the group may take apart stands before it.
    fn together(&self, seen: &Look, x: usize, uniform: &[bool], models: &[Model]) -> bool {
        let exit = self.blocks.len();
        let mut b = 0usize;
        let mut hops = 0;
        while b != x && b != exit && hops < self.blocks.len() + 1 {
            b = seen.ipdom[b];
            hops += 1;
        }
        b == x || self.apart_before(seen, x, uniform, models).is_none()
    }

    /// The tests as they hold in the one thread, and the terms of those that hold (`and`ed).
    fn assumed(&self, tests: impl Iterator<Item = (V, bool)>) -> HashMap<V, bool> {
        let mut out = HashMap::new();
        for (c, holds) in tests {
            out.insert(c, holds);
            if holds {
                let mut terms = Vec::new();
                self.conjuncts(c, &mut terms, 0);
                for t in terms {
                    out.insert(t, true);
                }
            }
        }
        out
    }

    /// Whether `v` can be made again after the stretch (made before it, or made in it of such
    /// values by instructions without an effect that read no memory).
    fn can_make_again(&self, v: V, made: &HashSet<u32>, depth: u32) -> bool {
        let V::Inst(i) = v else { return true };
        if !made.contains(&i) {
            return true;
        }
        if depth > 32 {
            return false;
        }
        let op = &self.insts[i as usize].op;
        let pure = match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => true,
            Op::Call(f, _) => self.funcs[*f as usize].attr == Some(Attr::ReadNone),
            _ => false,
        };
        let mut ok = pure;
        for_each_operand(op, |o| ok = ok && self.can_make_again(o, made, depth + 1));
        ok
    }

    /// `v` made again at the end of `at` (see [`Self::can_make_again`]).
    fn make_pure_again(&mut self, at: usize, v: V, made: &HashSet<u32>, done: &mut HashMap<u32, V>) -> V {
        let V::Inst(i) = v else { return v };
        if !made.contains(&i) {
            return v;
        }
        if let Some(&d) = done.get(&i) {
            return d;
        }
        let mut op = self.insts[i as usize].op.clone();
        let ty = self.insts[i as usize].ty;
        let mut operands = Vec::new();
        for_each_operand(&op, |o| operands.push(o));
        let again: Vec<V> = operands.into_iter().map(|o| self.make_pure_again(at, o, made, done)).collect();
        let mut n = 0;
        super::super::map_operands(&mut op, |o| {
            *o = again[n];
            n += 1;
        });
        let id = self.insts.len() as u32;
        self.insts.push(super::super::Inst { ty, op });
        self.blocks[at].body.push(id);
        done.insert(i, V::Inst(id));
        V::Inst(id)
    }

    /// A value as the instructions that make it, `depth` deep (for a refusal's line).
    fn describe(&self, v: V, depth: u32) -> String {
        match v {
            V::Const(_) => self.int_k(v).map_or_else(|| "k".into(), |k| format!("{}", k.1 as i64)),
            V::Global(g) => format!("@{}", self.globals[g as usize].name),
            V::Func(_) => "fn".into(),
            V::Inst(i) => {
                if depth == 0 {
                    return format!("%{i}");
                }
                let d = |o: V| self.describe(o, depth - 1);
                match &self.insts[i as usize].op {
                    Op::Bin(op, a, b) => format!("{op:?}({}, {})", d(*a), d(*b)),
                    Op::Cmp(p, a, b) => format!("cmp{p}({}, {})", d(*a), d(*b)),
                    Op::Select(c, a, b) => format!("select({}, {}, {})", d(*c), d(*a), d(*b)),
                    Op::Cast(op, a) => format!("{op:?}({})", d(*a)),
                    Op::Extract(a, k) => format!("extract{k}({})", d(*a)),
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.trim_start_matches("dx.op.");
                        let args: Vec<String> = args.iter().skip(1).take(4).map(|&a| d(a)).collect();
                        format!("{name}({})", args.join(", "))
                    }
                    Op::Phi(inc) => {
                        let ins: Vec<String> = inc
                            .iter()
                            .take(4)
                            .map(|&(o, b)| if o == v { format!("b{b}: self") } else { format!("b{b}: {}", d(o)) })
                            .collect();
                        format!("phi%{i}[{}]", ins.join(", "))
                    }
                    Op::Gep(_, b, idx) => format!("{}[{}]", d(*b), idx.last().map_or(String::new(), |&x| d(x))),
                    Op::Load(p) => format!("load({})", d(*p)),
                    Op::Store(p, x) => format!("store({}, {})", d(*p), d(*x)),
                    Op::AtomicRmw(op, p, x) => format!("atomic{op:?}({}, {})", d(*p), d(*x)),
                    Op::CmpXchg(p, ..) => format!("cmpxchg({})", d(*p)),
                }
            }
        }
    }

    /// The nearest test above block `b` in the stretch and in how many threads it lets `b` in
    /// (for a refusal's line).
    fn test_above(&self, seen: &Look, s: &Stretch, b: usize, model: &Model) -> String {
        let mut at = b;
        for _ in 0..64 {
            if at == s.x {
                break;
            }
            if let [p] = seen.preds[at].as_slice()
                && let Some(Term::CondBr(c, t, f)) = self.blocks[*p].term
                && t != f
            {
                let holds = t == at;
                let mut th = Threads::new(self, *model, seen);
                let n = (0..th.groups).map(|t| th.value(c, t, 0).map(|v| (v != 0) == holds)).collect::<Option<Vec<bool>>>();
                let count = n.map_or("not known".into(), |n| n.iter().filter(|&&h| h).count().to_string());
                return format!("the test above it: {} == {holds}, holds in {count} threads", self.describe(c, 4));
            }
            let up = seen.idom[at];
            if up == at || up == usize::MAX {
                break;
            }
            at = up;
        }
        "no test above it in the stretch".into()
    }

    /// A branch the group may take apart before block `x` (`x` lies in its region: after it,
    /// before the block every way from it comes to): one on a value not alike in every thread
    /// (`uniform`, `d2`'s) and not one the threads' numbers give alike in every thread, in each
    /// model. `None`: the group comes to `x` together.
    fn apart_before(&self, seen: &Look, x: usize, uniform: &[bool], models: &[Model]) -> Option<String> {
        let n = self.blocks.len();
        for &d in &seen.tree.order {
            let Some(Term::CondBr(c, t, f)) = self.blocks[d].term else { continue };
            if t == f || d == x || matches!(c, V::Inst(i) if uniform.get(i as usize).copied().unwrap_or(false)) {
                continue;
            }
            if !matches!(c, V::Inst(_)) {
                continue;
            }
            let stop = seen.ipdom[d];
            let mut stack = vec![t, f];
            let mut seen_b = vec![false; n];
            let mut hit = false;
            while let Some(u) = stack.pop() {
                if u == stop || u >= n || seen_b[u] {
                    continue;
                }
                seen_b[u] = true;
                if u == x {
                    hit = true;
                    break;
                }
                stack.extend(successors(self.blocks[u].term).iter().copied());
            }
            if !hit {
                continue;
            }
            // alike in every thread by the threads' numbers?
            let alike = models.iter().all(|model| {
                let mut th = Threads::new(self, *model, seen);
                let first = th.value(c, 0, 0);
                first.is_some() && (1..th.groups).all(|t| th.value(c, t, 0) == first)
            });
            if alike {
                continue;
            }
            let returns = [t, f].iter().any(|&s| self.empty_return(s) || matches!(self.blocks[s].term, Some(Term::Ret)));
            return Some(format!(
                "block {d} branches on {} (joins {}{})",
                self.describe(c, 4),
                if stop >= n { "at the end".to_string() } else { format!("at block {stop}") },
                if returns { ", one way returns" } else { "" }
            ));
        }
        None
    }

    /// What a stretch holds, in a few words (for a refusal's line).
    fn shape(&self, seen: &Look, s: &Stretch) -> String {
        let mut stores = 0;
        let mut adds = 0;
        let mut other: BTreeMap<String, usize> = BTreeMap::new();
        for &(_, i) in &s.effects {
            match &self.insts[i as usize].op {
                Op::Store(p, _) if self.lds_place(*p).is_some() || self.is_lds_ptr(*p) => stores += 1,
                Op::AtomicRmw(_, p, _) if self.is_lds_ptr(*p) => adds += 1,
                Op::Call(f, _) => *other.entry(self.funcs[*f as usize].name.clone()).or_default() += 1,
                o => *other.entry(format!("{o:?}").chars().take(24).collect()).or_default() += 1,
            }
        }
        let rets = s.blocks.iter().filter(|&&b| matches!(self.blocks[b].term, Some(Term::Ret) | None)).count();
        let ins = s.blocks.iter().filter(|&&b| b != s.x && seen.preds[b].iter().any(|p| !s.blocks.contains(p))).count();
        format!(
            "{} blocks, {} instructions, {stores} group memory stores, {adds} group memory atomics, other effects {other:?}, \
             {rets} returns, {ins} blocks entered from outside, ends at {}",
            s.blocks.len(),
            s.made.len(),
            if s.y == usize::MAX { "no barrier".to_string() } else { format!("block {} ({} after)", s.y, self.blocks[s.y].body.len() - s.j) }
        )
    }

    /// The module's group memory array, if it has one (and only one), and its dwords.
    fn lds_array(&self) -> Option<(V, u32)> {
        let mut found = None;
        for (g, gl) in self.globals.iter().enumerate() {
            if gl.space == 3 && gl.init.is_none() {
                let TypeDef::Array(n, e) = self.types[gl.ty.0 as usize] else { return None };
                if found.is_some() || self.types[e.0 as usize] != TypeDef::Int(32) {
                    return None;
                }
                found = Some((V::Global(g as u32), n));
            }
        }
        found
    }

    fn lds_dwords(&self, _stretch: &Stretch) -> u32 {
        self.lds_array().map_or(0, |a| a.1)
    }

    /// The stretch from the group barrier `blocks[x].body[k]` to the next ones, and why it is
    /// not one way in and one way out, if it is not.
    fn stretch_after(&self, seen: &Look, x: usize, k: usize) -> (Stretch, Option<String>) {
        let mut s = Stretch { x, k, y: usize::MAX, j: 0, ret: false, blocks: vec![x], made: Vec::new(), effects: Vec::new() };
        let mut broken: Option<String> = None;
        let mut visited = HashSet::from([x]);
        let mut exits: Vec<(usize, usize)> = Vec::new();
        let mut returns = 0usize;
        let mut stack = vec![(x, k + 1)];
        while let Some((b, from)) = stack.pop() {
            let blk = &self.blocks[b];
            if b != x {
                s.made.extend(&blk.phis);
            }
            let mut ended = false;
            for (n, &i) in blk.body.iter().enumerate().skip(from) {
                if self.barrier_bits(i).is_some() {
                    exits.push((b, n));
                    ended = true;
                    break;
                }
                s.made.push(i);
                if self.effect_of(&seen.effects, i) {
                    s.effects.push((b, i));
                }
            }
            if ended {
                continue;
            }
            match blk.term {
                Some(Term::Ret) | None => returns += 1,
                t => {
                    for &n in successors(t).iter() {
                        if n == x {
                            broken.get_or_insert_with(|| "the stretch goes round to its first barrier".into());
                        } else if self.empty_return(n) {
                            // (an empty block that returns, maybe shared with ways that do not
                            // pass the stretch: the program's end, not the stretch's)
                            returns += 1;
                        } else if visited.insert(n) {
                            if visited.len() > MAX_BLOCKS {
                                broken.get_or_insert_with(|| "too many blocks".into());
                                continue;
                            }
                            s.blocks.push(n);
                            stack.push((n, 0));
                        }
                    }
                }
            }
        }
        exits.sort_unstable();
        exits.dedup();
        match exits.as_slice() {
            _ if returns > 0 && !exits.is_empty() => {
                broken.get_or_insert_with(|| "some threads leave between the barriers, some meet at the second".into());
            }
            [] if returns > 0 => s.ret = true,
            [(y, j)] => {
                s.y = *y;
                s.j = *j;
                let i = self.blocks[*y].body[*j];
                if !self.group_barrier(i) && broken.is_none() {
                    broken = Some("the stretch ends at a barrier without the group's wait and fence".into());
                }
            }
            [] => {
                broken.get_or_insert_with(|| "no barrier after the stretch".into());
            }
            _ => {
                broken.get_or_insert_with(|| format!("{} barriers end the stretch", exits.len()));
            }
        }
        // One way in: every block's ways in are the stretch's.
        if broken.is_none() {
            for &b in &s.blocks {
                if b == x {
                    continue;
                }
                if seen.preds[b].iter().any(|p| !visited.contains(p) || (*p == x && s.y == x && !s.ret)) {
                    broken = Some("a way into the stretch from outside it".into());
                    break;
                }
            }
        }
        (s, broken)
    }

    /// Whether block `b` holds nothing but a return.
    fn empty_return(&self, b: usize) -> bool {
        let blk = &self.blocks[b];
        blk.phis.is_empty() && blk.body.is_empty() && matches!(blk.term, Some(Term::Ret))
    }

    /// The test on the way to block `b` (in `blocks`, below `x`) that lets the one thread in
    /// alone, if there is one: the first one up the dominator tree.
    fn guard_of(&self, seen: &Look, blocks: &[usize], x: usize, b: usize, models: &[Model]) -> Option<Guard> {
        let mut at = b;
        let inside: HashSet<usize> = blocks.iter().copied().collect();
        loop {
            if at == x || !inside.contains(&at) {
                return None;
            }
            if let [p] = seen.preds[at].as_slice()
                && let Some(Term::CondBr(c, t, f)) = self.blocks[*p].term
                && t != f
                && inside.contains(p)
            {
                let holds = t == at;
                if let Some(One { threads, both, exact }) = self.one_thread(seen, c, holds, models) {
                    return Some(Guard { threads, both, c, holds, exact });
                }
            }
            let up = seen.idom[at];
            if up == at || up == usize::MAX {
                return None;
            }
            at = up;
        }
    }

    /// The one thread for which `c` is `holds`, in each model (and whether `c` read both the
    /// thread's own number and the waves' numbering), if there is exactly one in each.
    fn one_thread(&self, seen: &Look, c: V, holds: bool, models: &[Model]) -> Option<One> {
        if let Some(r) = seen.ones.borrow().get(&(c, holds)) {
            return r.clone();
        }
        let r = self.one_thread_of(seen, c, holds, models).map(|(threads, both)| One { threads, both, exact: true }).or_else(|| {
            // A test that holds where one of its terms (`and`ed) holds for one thread alone holds
            // for that thread or for none (its other terms: lanes left, flags of the lowering).
            if !holds {
                return None;
            }
            let mut terms = Vec::new();
            self.conjuncts(c, &mut terms, 0);
            terms.into_iter().filter(|&d| d != c).find_map(|d| {
                self.one_thread_of(seen, d, true, models).map(|(threads, both)| One { threads, both, exact: false })
            })
        });
        seen.ones.borrow_mut().insert((c, holds), r.clone());
        r
    }

    /// The terms `c` is the `and` of (`x ^ 1 ^ 1` as `x`), `c` among them.
    fn conjuncts(&self, c: V, out: &mut Vec<V>, depth: u32) {
        let c = self.not_not(c);
        out.push(c);
        if depth > 8 || self.int_bits(self.type_of(c)) != Some(1) {
            return;
        }
        if let V::Inst(i) = c
            && let Op::Bin(Bin::And, a, b) = self.insts[i as usize].op
        {
            self.conjuncts(a, out, depth + 1);
            self.conjuncts(b, out, depth + 1);
        }
    }

    /// `x ^ 1 ^ 1` (booleans) as `x`.
    fn not_not(&self, mut c: V) -> V {
        let is_true = |v: V| self.int_k(v) == Some((1, 1));
        while let V::Inst(i) = c
            && let Op::Bin(Bin::Xor, a, b) = self.insts[i as usize].op
            && is_true(b)
            && let V::Inst(j) = a
            && let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op
            && is_true(y)
        {
            c = x;
        }
        c
    }

    fn one_thread_of(&self, seen: &Look, c: V, holds: bool, models: &[Model]) -> Option<(Vec<u32>, bool)> {
        let mut found = Vec::with_capacity(models.len());
        let mut both = false;
        for model in models {
            let mut th = Threads::new(self, *model, seen);
            let mut one = None;
            for t in 0..th.groups {
                let v = th.value(c, t, 0)?;
                if (v != 0) == holds {
                    if one.is_some() {
                        return None;
                    }
                    one = Some(t);
                }
            }
            both |= th.own && th.order;
            found.push(one?);
        }
        Some((found, both))
    }

    /// What is made in the stretch and used after it: the joins of the second barrier's block
    /// a live instruction reads, each with the value the others bring to it (one value made
    /// before the stretch, on every way in that the one thread's test keeps it from); why not
    /// where anything else is used after it.
    fn used_after(&self, seen: &Look, stretch: &Stretch, guards: &HashMap<usize, Option<Guard>>) -> Result<Vec<(u32, V)>, String> {
        let made: HashSet<u32> = stretch.made.iter().copied().collect();
        let inside: HashSet<usize> = stretch.blocks.iter().copied().collect();
        let joins: HashSet<u32> =
            if stretch.ret { HashSet::new() } else { self.blocks[stretch.y].phis.iter().copied().collect() };
        let mut used: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !seen.reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                if made.contains(&i) || !seen.live[i as usize] {
                    continue;
                }
                let mut bad = false;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v
                        && made.contains(&u)
                    {
                        if joins.contains(&u) {
                            used.push(u);
                        } else {
                            bad = true;
                        }
                    }
                });
                if bad {
                    return Err("a value made in the stretch is used after it".into());
                }
            }
            // (the terminator of a block of the stretch is the stretch's, unless the stretch
            // ends in that block)
            let ours = inside.contains(&b) && b != stretch.y;
            if !ours
                && let Some(Term::CondBr(V::Inst(c), ..)) = blk.term
                && made.contains(&c)
            {
                return Err("a branch after the stretch on a value made in it".into());
            }
        }
        used.sort_unstable();
        used.dedup();
        let mut out = Vec::new();
        for phi in used {
            let Op::Phi(inc) = &self.insts[phi as usize].op else { return Err("a join".into()) };
            let mut others: Vec<V> = inc.iter().filter(|e| guards.get(&e.1).is_none_or(|g| g.is_none())).map(|e| e.0).collect();
            others.sort_unstable();
            others.dedup();
            match others.as_slice() {
                [v] if !matches!(v, V::Inst(u) if made.contains(u)) => out.push((phi, *v)),
                _ => return Err("a value the stretch leaves in a register comes from more than one place".into()),
            }
        }
        Ok(out)
    }

    /// The one thread `t`'s run through the stretch.
    fn walk(&self, r: &Route, th: &mut Threads, t: u32, effects: &[Effect], uniform: &[bool]) -> Result<Walked, String> {
        let made = r.made;
        let mut vals: HashMap<u32, Val> = HashMap::new();
        let mut joins: Vec<(u32, Val)> = Vec::new();
        let mut end: BTreeMap<u32, Sum> = BTreeMap::new();
        let mut buf: BTreeMap<u64, Sum> = BTreeMap::new();
        let mut handle: Option<(V, Vec<Again>)> = None;
        let mut store_fn: Option<u32> = None;
        let mut stores = 0usize;
        let mut reads = 0usize;
        let mut steps = 0usize;
        let lds = self.lds_array().map_or(0, |a| a.1);
        let (mut b, mut from, mut prev) = (r.start, r.from, r.prev);
        let get = |vals: &HashMap<u32, Val>, th: &mut Threads, v: V| -> Val {
            if let Some(&h) = r.assume.get(&v) {
                return Val::K(u64::from(h));
            }
            match v {
                V::Const(_) => self.int_k(v).map_or(Val::Un, |k| Val::K(k.1)),
                V::Inst(i) if made.contains(&i) => vals.get(&i).cloned().unwrap_or(Val::Un),
                V::Inst(_) => th.value(v, t, 0).map_or(Val::Un, Val::K),
                _ => Val::Un,
            }
        };
        let as_sum = |v: &Val| -> Option<Sum> {
            match v {
                Val::K(k) => Some(Sum { k: *k as u32, terms: BTreeMap::new() }),
                Val::Sum(s) => Some(s.clone()),
                _ => None,
            }
        };
        loop {
            let blk = &self.blocks[b];
            if from == 0 && (b != r.start || r.start_phis) {
                let joined: Vec<(u32, Val)> = blk
                    .phis
                    .iter()
                    .map(|&p| {
                        let Op::Phi(inc) = &self.insts[p as usize].op else { return (p, Val::Un) };
                        let v = inc.iter().find(|e| e.1 == prev).map_or(Val::Un, |e| get(&vals, th, e.0));
                        (p, v)
                    })
                    .collect();
                vals.extend(joined);
            }
            if let Some((y, _)) = r.stop
                && b == y
                && from == 0
            {
                // the values the joins of the second barrier's block take as the thread arrives
                joins = blk.phis.iter().map(|&p| (p, vals.get(&p).cloned().unwrap_or(Val::Un))).collect();
            }
            let stop = match r.stop {
                Some((y, j)) if b == y => j,
                _ => blk.body.len(),
            };
            for &i in &blk.body[from..stop] {
                steps += 1;
                if steps > MAX_STEPS {
                    return Err("the one thread's work is too long to walk".into());
                }
                let inst = &self.insts[i as usize];
                let bits = self.int_bits(inst.ty);
                let r = match &inst.op {
                    Op::Bin(op, a, c) => {
                        let (a, c) = (get(&vals, th, *a), get(&vals, th, *c));
                        match (bits, a, c) {
                            (Some(bits), Val::K(a), Val::K(c)) => int_bin(*op, bits, a, c).map_or(Val::Un, Val::K),
                            (Some(32), a, c) if *op == Bin::Add => match (as_sum(&a), as_sum(&c)) {
                                (Some(a), Some(c)) => Val::Sum(a.plus(&c)),
                                _ => Val::Un,
                            },
                            (Some(32), Val::Sum(a), Val::K(c)) if *op == Bin::Sub => {
                                Val::Sum(Sum { k: a.k.wrapping_sub(c as u32), terms: a.terms })
                            }
                            _ => Val::Un,
                        }
                    }
                    Op::Cmp(p, a, c) => {
                        let wide = self.int_bits(self.type_of(*a));
                        match (wide, get(&vals, th, *a), get(&vals, th, *c)) {
                            (Some(w), Val::K(a), Val::K(c)) => int_cmp(*p, w, a, c).map_or(Val::Un, |h| Val::K(u64::from(h))),
                            _ => Val::Un,
                        }
                    }
                    Op::Select(c, x, y) => match get(&vals, th, *c) {
                        Val::K(c) => get(&vals, th, if c != 0 { *x } else { *y }),
                        _ => Val::Un,
                    },
                    Op::Cast(op, x) => {
                        let from_ty = self.type_of(*x);
                        match (get(&vals, th, *x), self.int_bits(from_ty), bits) {
                            (Val::K(v), Some(f), Some(to)) => int_cast(*op, f, to, v).map_or(Val::Un, Val::K),
                            // the same 32 bits, as a float and back
                            (v @ (Val::K(_) | Val::Sum(_)), _, _)
                                if *op == Cast::Bitcast && self.dword(from_ty) && self.dword(inst.ty) =>
                            {
                                v
                            }
                            _ => Val::Un,
                        }
                    }
                    Op::Gep(_, V::Global(gl), idx)
                        if self.globals[*gl as usize].space == 3 && self.globals[*gl as usize].init.is_none() && idx.len() == 2 =>
                    {
                        match (get(&vals, th, idx[0]), get(&vals, th, idx[1])) {
                            (Val::K(0), Val::K(q)) if q <= u64::from(u32::MAX) => Val::Place(q as u32),
                            _ => Val::Un,
                        }
                    }
                    Op::Gep(..) => Val::Un,
                    Op::Load(p) => match get(&vals, th, *p) {
                        Val::Place(q) if q < lds => {
                            reads += 1;
                            match end.get(&q) {
                                Some(sum) => Val::Sum(sum.clone()),
                                None => Val::Sum(Sum { k: 0, terms: BTreeMap::from([(q, 1)]) }),
                            }
                        }
                        _ => Val::Un,
                    },
                    Op::Store(p, v) => {
                        let Val::Place(q) = get(&vals, th, *p) else {
                            return Err(format!("a store to a place the walk does not know: {}", self.describe(*p, 3)));
                        };
                        if q >= lds {
                            return Err("a store past the group memory".into());
                        }
                        let Some(sum) = as_sum(&get(&vals, th, *v)) else {
                            return Err(format!(
                                "a store of a value that is neither a constant nor an integer sum of group memory: {}",
                                self.describe(*v, 3)
                            ));
                        };
                        end.insert(q, sum);
                        stores += 1;
                        Val::Un
                    }
                    Op::AtomicRmw(Rmw::Add, p, v) => {
                        let Val::Place(q) = get(&vals, th, *p) else {
                            return Err("an atomic add to a place the walk does not know".into());
                        };
                        if q >= lds {
                            return Err("an atomic add past the group memory".into());
                        }
                        let Some(sum) = as_sum(&get(&vals, th, *v)) else {
                            return Err("an atomic add of a value that is neither a constant nor an integer sum".into());
                        };
                        let old = end.get(&q).cloned().unwrap_or(Sum { k: 0, terms: BTreeMap::from([(q, 1)]) });
                        end.insert(q, old.plus(&sum));
                        stores += 1;
                        Val::Un
                    }
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => return Err("an atomic the walk does not take".into()),
                    Op::Call(f, args) if self.funcs[*f as usize].name == RAW_STORE => {
                        // rawBufferStore(op, handle, byte, undef, v0, v1, v2, v3, mask, align)
                        let [_, h, at, off, v0, v1, v2, v3, which, _] = args.as_slice() else {
                            return Err("a buffer store of another form".into());
                        };
                        if !self.undef_const(*off) {
                            return Err("a buffer store with an element offset".into());
                        }
                        let Val::K(at) = get(&vals, th, *at) else {
                            return Err("a buffer store at a place the walk does not know".into());
                        };
                        let Some((_, bits)) = self.int_k(*which) else {
                            return Err("a buffer store of a mask the walk does not know".into());
                        };
                        match &handle {
                            Some((v, _)) if *v != *h => return Err("buffer stores through more than one handle".into()),
                            Some(_) => {}
                            None => {
                                let mut list = Vec::new();
                                if self.again(*h, &vals, made, th, t, uniform, effects, &mut list, 0).is_none() {
                                    return Err("a buffer store through a handle the threads may not hold alike".into());
                                }
                                handle = Some((*h, list));
                            }
                        }
                        store_fn = Some(*f);
                        for (c, v) in [v0, v1, v2, v3].into_iter().enumerate() {
                            if bits >> c & 1 == 0 {
                                continue;
                            }
                            let Some(sum) = as_sum(&get(&vals, th, *v)) else {
                                return Err(format!(
                                    "a buffer store of a value that is neither a constant nor an integer sum of group memory: {}",
                                    self.describe(*v, 3)
                                ));
                            };
                            buf.insert(at.wrapping_add(4 * c as u64) & mask(32), sum);
                            stores += 1;
                        }
                        Val::Un
                    }
                    // In a block only the one thread runs, a wave operation is of its lane alone.
                    Op::Call(f, args) if r.lone.contains(&b) && self.funcs[*f as usize].name.starts_with("dx.op.wave") => {
                        let name = self.funcs[*f as usize].name.as_str();
                        let x = args.get(1).map_or(Val::Un, |&a| get(&vals, th, a));
                        match name {
                            "dx.op.waveReadLaneFirst.i32" | "dx.op.waveActiveOp.i32" | "dx.op.waveActiveBit.i32" => x,
                            "dx.op.waveAnyTrue" | "dx.op.waveAllTrue" => x,
                            "dx.op.waveAllOp" => match x {
                                Val::K(c) => Val::K(u64::from(c != 0)),
                                _ => Val::Un,
                            },
                            _ => th.value(V::Inst(i), t, 0).map_or(Val::Un, Val::K),
                        }
                    }
                    Op::Call(f, _) => {
                        if self.effect_of(effects, i) {
                            return Err(format!("an effect other than group memory: {}", self.funcs[*f as usize].name));
                        }
                        th.value(V::Inst(i), t, 0).map_or(Val::Un, Val::K)
                    }
                    Op::Extract(..) | Op::Phi(..) => Val::Un,
                };
                vals.insert(i, r);
            }
            if r.stop.is_some_and(|(y, _)| y == b) {
                break;
            }
            prev = b;
            from = 0;
            b = match blk.term {
                Some(Term::Ret) | None if r.ret => break,
                Some(Term::Br(n)) if r.ret && self.empty_return(n) => break,
                Some(Term::Br(n)) if r.join == Some(n) => break,
                Some(Term::Br(n)) => n,
                Some(Term::CondBr(c, tt, ff)) => match get(&vals, th, c) {
                    Val::K(c) => {
                        let n = if c != 0 { tt } else { ff };
                        if r.ret && self.empty_return(n) || r.join == Some(n) {
                            break;
                        }
                        n
                    }
                    _ => return Err("the one thread branches on a value the walk does not know".into()),
                },
                _ => return Err("the one thread leaves in the stretch".into()),
            };
        }
        Ok(Walked { end, buf, handle: handle.map(|h| h.1), store: store_fn, stores, work: stores + reads, joins })
    }

    /// Whether `v` is an undefined constant.
    fn undef_const(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, super::super::Const::Undef))
    }

    /// How the value `v` the one thread `t` has in the walk is made again where every thread
    /// has it alike: pushed to `out` (what it reads first), its place there.
    #[allow(clippy::too_many_arguments)]
    fn again(
        &self,
        v: V,
        vals: &HashMap<u32, Val>,
        made: &HashSet<u32>,
        th: &mut Threads,
        t: u32,
        uniform: &[bool],
        effects: &[Effect],
        out: &mut Vec<Again>,
        depth: u32,
    ) -> Option<usize> {
        if depth > 32 || out.len() > 256 {
            return None;
        }
        let ty = self.type_of(v);
        let made_here = matches!(v, V::Inst(i) if made.contains(&i));
        let known = match v {
            V::Inst(i) if made_here => match vals.get(&i) {
                Some(Val::K(k)) => Some(*k),
                _ => None,
            },
            V::Inst(_) => th.value(v, t, 0),
            _ => None,
        };
        if let Some(k) = known
            && self.int_bits(ty).is_some()
        {
            out.push(Again::K(ty, k));
            return Some(out.len() - 1);
        }
        let V::Inst(i) = v else {
            out.push(Again::Same(v));
            return Some(out.len() - 1);
        };
        if !made_here {
            // made before the stretch: the threads must hold it alike
            if !uniform.get(i as usize).copied().unwrap_or(false) {
                return None;
            }
            out.push(Again::Same(v));
            return Some(out.len() - 1);
        }
        let op = &self.insts[i as usize].op;
        let fits = match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => match effects[*f as usize] {
                Effect::Pure => true,
                // a read of memory the program cannot change
                Effect::Reads => {
                    self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")
                        && args.get(1).is_some_and(|&h| !self.is_uav_handle(h))
                }
                _ => false,
            },
            _ => false,
        };
        if !fits {
            return None;
        }
        let mut operands = Vec::new();
        let mut ok = true;
        for_each_operand(op, |o| {
            if !ok {
                return;
            }
            if matches!(o, V::Func(_)) {
                operands.push(usize::MAX);
                return;
            }
            match self.again(o, vals, made, th, t, uniform, effects, out, depth + 1) {
                Some(p) => operands.push(p),
                None => ok = false,
            }
        });
        if !ok {
            return None;
        }
        out.push(Again::Inst(i, operands));
        Some(out.len() - 1)
    }

    /// The values of `list` made again at the end of `at`: the last one's.
    fn make_again(&mut self, at: usize, list: &[Again]) -> V {
        let mut made: Vec<V> = Vec::with_capacity(list.len());
        for a in list {
            let v = match a {
                Again::Same(v) => *v,
                Again::K(ty, k) => {
                    let bits = self.int_bits(*ty).expect("an integer");
                    self.int_const(*ty, signed(bits, *k))
                }
                Again::Inst(i, operands) => {
                    let mut op = self.insts[*i as usize].op.clone();
                    let ty = self.insts[*i as usize].ty;
                    let mut n = 0;
                    super::super::map_operands(&mut op, |o| {
                        if !matches!(o, V::Func(_)) {
                            *o = made[operands[n]];
                        }
                        n += 1;
                    });
                    let id = self.insts.len() as u32;
                    self.insts.push(super::super::Inst { ty, op });
                    self.blocks[at].body.push(id);
                    V::Inst(id)
                }
            };
            made.push(v);
        }
        *made.last().expect("a value")
    }

    /// Whether `ty` is 32 bits (an `i32` or a `float`).
    fn dword(&self, ty: Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Int(32) | TypeDef::Float)
    }

    /// The stretch rewritten for every thread (`groups` of them) by `plan`.
    /// A call of `dx.op.<name>` (declared on first use) at the end of `block`.
    fn dx_call(&mut self, block: usize, name: &str, attr: Attr, ret: Ty, opcode: u32, args: &[V]) -> V {
        let i32t = self.int(32);
        let mut params = vec![i32t];
        params.extend(args.iter().map(|&a| self.type_of(a)));
        let fty = self.func_ty(ret, params);
        self.ptr(fty);
        let f = self.function(&format!("dx.op.{name}"), fty, Some(attr), false);
        let mut all = vec![self.i32(opcode)];
        all.extend_from_slice(args);
        self.call(block, f, all)
    }

    /// The work of `take` rewritten for its threads (`groups` in the group).
    fn rewrite(&mut self, take: &Take, groups: u32) {
        let made: HashSet<u32> = match &take.at {
            At::Stretch(s) => s.made.iter().copied().collect(),
            At::Region(r) => r.blocks.iter().flat_map(|&b| self.blocks[b].phis.iter().chain(&self.blocks[b].body)).copied().collect(),
        };
        let first = self.new_block();
        let (last, gp) = self.emit_work(take, &made, first, groups);
        match &take.at {
            At::Stretch(s) => self.splice_stretch(s, take, first, last, gp),
            At::Region(r) => self.splice_region(r, first, last),
        }
    }

    /// The new code of `take` from block `first`: its last block, and the one thread's test
    /// as it stands there (true in the one thread).
    fn emit_work(&mut self, take: &Take, made: &HashSet<u32>, first: usize, groups: u32) -> (usize, V) {
        let plan = &take.plan;
        let walked = &take.walked;
        let i32t = self.int(32);
        let i1 = self.int(1);
        let lds = self.lds_array().expect("group memory").0;
        let barrier = V::Func(*self.func_ids.get("dx.op.barrier").expect("a barrier"));
        let mut done = HashMap::new();
        let mut gp = self.make_pure_again(first, take.guard.c, made, &mut done);
        if !take.guard.holds {
            let t = self.bool(true);
            gp = self.bin(first, Bin::Xor, gp, t);
        }
        let (index, size) = if take.wave {
            // the lanes of the one thread's wave that come here, in their order
            let any = self.dx_call(first, "waveAnyTrue", Attr::NoUnwind, i1, 113, &[gp]);
            let t = self.bool(true);
            let rank = self.dx_call(first, "wavePrefixOp", Attr::NoUnwind, i32t, 136, &[t]);
            let count = self.dx_call(first, "waveAllOp", Attr::NoUnwind, i32t, 135, &[t]);
            let none = self.i32(u32::MAX);
            (self.select(first, any, rank, none), Size::Lanes(count))
        } else {
            let tid = self.dx_call(first, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            (tid, Size::Group(groups))
        };
        let buffer = match (&walked.handle, walked.store) {
            (Some(list), Some(f)) => Some((self.make_again(first, list), f)),
            _ => None,
        };
        let g = Gen { size, tid: index, lds, i32t, buffer };
        let mut cur = first;
        let meet = |m: &mut Module, cur: usize| {
            let (op, mode) = (m.i32(80), m.i32((SYNC | GROUP_FENCE) as u32));
            m.call(cur, barrier, vec![op, mode]);
        };
        if plan.reads_first {
            // Every sum to group memory of its own (past the program's, which grows by them),
            // the group meets, then every place is written: the constants and the sums copied.
            let (lds_v, old) = self.lds_array().expect("group memory");
            let total: u32 = plan.families.iter().map(|f| f.1.count).sum();
            self.resize_global_array(lds_v, old + total);
            let mut scratch = old;
            let mut at_of = Vec::new();
            for &(_, f) in &plan.families {
                let base = scratch;
                self.each(&g, &mut cur, f.count, &mut |m, at, c| {
                    let start = m.affine(*at, f.in0, c, f.in_step);
                    let k = m.i32(f.k);
                    let s = m.sum_of(g.lds, at, start, f.n, f.term_step, k);
                    let place = m.affine(*at, base, c, 1);
                    m.put(&g, *at, Dest::Lds, place, s);
                });
                at_of.push(base);
                scratch += f.count;
            }
            meet(self, cur);
            self.constant_runs(&g, &mut cur, &plan.runs);
            for (&(dest, f), base) in plan.families.iter().zip(at_of) {
                self.each(&g, &mut cur, f.count, &mut |m, at, c| {
                    let place = m.affine(*at, base, c, 1);
                    let p = m.element(*at, g.lds, place);
                    let s = m.load(*at, p);
                    let out = m.affine(*at, f.out0, c, f.out_step);
                    m.put(&g, *at, dest, out, s);
                });
            }
        } else {
            self.constant_runs(&g, &mut cur, &plan.runs);
            for &(dest, f) in &plan.families {
                if f.parts() == 1 {
                    self.each(&g, &mut cur, f.count, &mut |m, at, c| {
                        let start = m.affine(*at, f.in0, c, f.in_step);
                        let k = m.i32(f.k);
                        let s = m.sum_of(g.lds, at, start, f.n, f.term_step, k);
                        let out = m.affine(*at, f.out0, c, f.out_step);
                        m.put(&g, *at, dest, out, s);
                    });
                } else {
                    // Each place starts as the constant; the parts are added after the meeting.
                    self.each(&g, &mut cur, f.count, &mut |m, at, c| {
                        let out = m.affine(*at, f.out0, c, f.out_step);
                        let p = m.element(*at, g.lds, out);
                        let k = m.i32(f.k);
                        m.store(*at, p, k);
                    });
                }
            }
            if plan.families.iter().any(|f| f.1.parts() > 1) {
                meet(self, cur);
                for &(_, f) in &plan.families {
                    let parts = f.parts();
                    if parts == 1 {
                        continue;
                    }
                    self.each(&g, &mut cur, f.count * parts, &mut |m, at, w| {
                        let kp = m.i32(parts);
                        let c = m.bin(*at, Bin::UDiv, w, kp);
                        let part = m.bin(*at, Bin::URem, w, kp);
                        let kpart = m.i32(PART);
                        let from = m.bin(*at, Bin::Mul, part, kpart);
                        let to = m.bin(*at, Bin::Add, from, kpart);
                        let n = m.i32(f.n);
                        let short = m.cmp(*at, pred::IULT, to, n);
                        let to = m.select(*at, short, to, n);
                        let base = m.affine(*at, f.in0, c, f.in_step);
                        let skip = m.affine(*at, 0, from, f.term_step);
                        let start = m.bin(*at, Bin::Add, base, skip);
                        let zero = m.i32(0);
                        let s = m.sum_loop(g.lds, at, start, from, to, f.term_step, zero);
                        let out = m.affine(*at, f.out0, c, f.out_step);
                        let p = m.element(*at, g.lds, out);
                        m.atomic(*at, Rmw::Add, p, s);
                    });
                }
            }
        }
        if let At::Region(r) = &take.at
            && r.close
        {
            meet(self, cur);
        }
        (cur, gp)
    }

    /// The stretch `s` replaced by the new code `first..=last`: the first barrier's block goes
    /// on into it, it goes on into the second barrier (or returns); the joins of the second
    /// barrier's block that are used are made again.
    fn splice_stretch(&mut self, s: &Stretch, take: &Take, first: usize, last: usize, gp: V) {
        let mut repl: HashMap<u32, V> = HashMap::new();
        for &(phi, k, other) in &take.joins {
            let ty = self.insts[phi as usize].ty;
            let bits = self.int_bits(ty).expect("an integer join");
            let kv = self.int_const(ty, signed(bits, k));
            let sel = self.select(last, gp, kv, other);
            repl.insert(phi, sel);
        }
        let (x, k, y, j) = (s.x, s.k, s.y, s.j);
        if s.ret {
            self.blocks[x].body.truncate(k + 1);
            self.blocks[x].term = Some(Term::Br(first));
            self.terminate(last, Term::Ret);
            for &b in &s.blocks {
                if b != x {
                    self.blocks[b].phis.clear();
                    self.blocks[b].body.clear();
                }
            }
        } else if y == x {
            let tail = self.new_block();
            let rest: Vec<u32> = self.blocks[x].body[j..].to_vec();
            self.blocks[tail].body = rest;
            self.blocks[tail].term = self.blocks[x].term;
            self.blocks[x].body.truncate(k + 1);
            self.blocks[x].term = Some(Term::Br(first));
            self.terminate(last, Term::Br(tail));
            self.repoint(tail, x, tail);
        } else {
            self.blocks[x].body.truncate(k + 1);
            self.blocks[x].term = Some(Term::Br(first));
            self.blocks[y].phis.clear();
            self.blocks[y].body.drain(..j);
            self.terminate(last, Term::Br(y));
            for &b in &s.blocks {
                if b != x && b != y {
                    self.blocks[b].phis.clear();
                    self.blocks[b].body.clear();
                }
            }
        }
        // What still reads a value that left reads its join made again, or undef (nothing
        // live reads those).
        let mut gone = vec![false; self.insts.len()];
        for &i in &s.made {
            gone[i as usize] = true;
            let ty = self.insts[i as usize].ty;
            if !self.is_void(ty) {
                let u = self.undef(ty);
                repl.entry(i).or_insert(u);
            }
        }
        for b in 0..self.blocks.len() {
            let ids: Vec<u32> = self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied().collect();
            for i in ids {
                if gone.get(i as usize).copied().unwrap_or(false) {
                    continue;
                }
                super::super::map_operands(&mut self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = *v
                        && let Some(&r) = repl.get(&u)
                    {
                        *v = r;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), t, f)) = self.blocks[b].term
                && let Some(&r) = repl.get(&c)
            {
                self.blocks[b].term = Some(Term::CondBr(r, t, f));
            }
        }
    }

    /// The region `r`'s effects taken out, its work done by the new code `first..=last` before
    /// its test: the test's block goes on into the new code, which ends with the test.
    fn splice_region(&mut self, r: &Region, first: usize, last: usize) {
        let gone: HashSet<u32> = r.effects.iter().map(|e| e.1).collect();
        for &b in &r.blocks {
            self.blocks[b].body.retain(|i| !gone.contains(i));
        }
        let h = r.head;
        self.blocks[last].term = self.blocks[h].term;
        self.blocks[h].term = Some(Term::Br(first));
        self.repoint(last, h, last);
    }

    /// The joins of `of`'s successors that name `old` as the block they come from name `new`.
    fn repoint(&mut self, of: usize, old: usize, new: usize) {
        for n in successors(self.blocks[of].term).iter().copied().collect::<Vec<_>>() {
            for p in self.blocks[n].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for e in inc.iter_mut() {
                        if e.1 == old {
                            e.1 = new;
                        }
                    }
                }
            }
        }
    }

    /// `v` stored to the place `at` of `dest`.
    fn put(&mut self, g: &Gen, at: usize, dest: Dest, place: V, v: V) {
        match dest {
            Dest::Lds => {
                let p = self.element(at, g.lds, place);
                self.store(at, p, v);
            }
            Dest::Buf => {
                let (h, f) = g.buffer.expect("a buffer handle");
                let (op, undef, one, four) = (self.i32(140), self.undef(g.i32t), self.i8(1), self.i32(4));
                self.call(at, V::Func(f), vec![op, h, place, undef, v, undef, undef, undef, one, four]);
            }
        }
    }

    /// `base + c * step` (32-bit, wrapping).
    fn affine(&mut self, at: usize, base: u32, c: V, step: i64) -> V {
        let scaled = match step {
            0 => return self.i32(base),
            1 => c,
            _ => {
                let k = self.i32(step as u32);
                self.bin(at, Bin::Mul, c, k)
            }
        };
        if base == 0 {
            scaled
        } else {
            let b = self.i32(base);
            self.bin(at, Bin::Add, scaled, b)
        }
    }

    /// `body` for each index below `count`, the threads in turn: index `thread`, `thread +
    /// group size`, ... (`body` leaves `at` at its last block).
    fn each(&mut self, g: &Gen, cur: &mut usize, count: u32, body: &mut dyn FnMut(&mut Module, &mut usize, V)) {
        if count == 0 {
            return;
        }
        let groups = match g.size {
            Size::Group(n) => n,
            Size::Lanes(_) => 0,
        };
        if count == groups {
            body(self, cur, g.tid);
            return;
        }
        let n = self.i32(count);
        if count < groups {
            let (inner, next) = (self.new_block(), self.new_block());
            let c = self.cmp(*cur, pred::IULT, g.tid, n);
            self.terminate(*cur, Term::CondBr(c, inner, next));
            let mut at = inner;
            body(self, &mut at, g.tid);
            self.terminate(at, Term::Br(next));
            *cur = next;
            return;
        }
        let (head, inner, next) = (self.new_block(), self.new_block(), self.new_block());
        let pre = *cur;
        self.terminate(pre, Term::Br(head));
        let i = self.phi(head, g.i32t);
        let c = self.cmp(head, pred::IULT, i, n);
        self.terminate(head, Term::CondBr(c, inner, next));
        let mut at = inner;
        body(self, &mut at, i);
        let step = match g.size {
            Size::Group(n) => self.i32(n),
            Size::Lanes(v) => v,
        };
        let i2 = self.bin(at, Bin::Add, i, step);
        self.terminate(at, Term::Br(head));
        self.set_phi(i, vec![(g.tid, pre), (i2, at)]);
        *cur = next;
    }

    /// The constants stored, each run by the threads in turn.
    fn constant_runs(&mut self, g: &Gen, cur: &mut usize, runs: &[(Dest, u32, u32, u32)]) {
        for &(dest, start, len, value) in runs {
            self.each(g, cur, len, &mut |m, at, i| {
                let place = m.affine(*at, start, i, i64::from(dest.step()));
                let k = m.i32(value);
                m.put(g, *at, dest, place, k);
            });
        }
    }

    /// `init` plus the `n` dwords from `start`, `step` apart.
    fn sum_of(&mut self, lds: V, at: &mut usize, start: V, n: u32, step: i64, init: V) -> V {
        if n <= UNROLL {
            let mut s = init;
            for j in 0..n {
                let off = (j as i64 * step) as u32;
                let idx = if off == 0 {
                    start
                } else {
                    let k = self.i32(off);
                    self.bin(*at, Bin::Add, start, k)
                };
                let p = self.element(*at, lds, idx);
                let v = self.load(*at, p);
                s = if self.int_k(s).is_some_and(|k| k.1 == 0) { v } else { self.bin(*at, Bin::Add, s, v) };
            }
            return s;
        }
        let (zero, n) = (self.i32(0), self.i32(n));
        self.sum_loop(lds, at, start, zero, n, step, init)
    }

    /// `init` plus the dwords `start`, `start + step`, ... for `j` from `from` below `to`.
    #[allow(clippy::too_many_arguments)]
    fn sum_loop(&mut self, lds: V, at: &mut usize, start: V, from: V, to: V, step: i64, init: V) -> V {
        let i32t = self.int(32);
        let (head, inner, next) = (self.new_block(), self.new_block(), self.new_block());
        let pre = *at;
        self.terminate(pre, Term::Br(head));
        let j = self.phi(head, i32t);
        let s = self.phi(head, i32t);
        let place = self.phi(head, i32t);
        let c = self.cmp(head, pred::IULT, j, to);
        self.terminate(head, Term::CondBr(c, inner, next));
        let p = self.element(inner, lds, place);
        let v = self.load(inner, p);
        let s2 = self.bin(inner, Bin::Add, s, v);
        let kstep = self.i32(step as u32);
        let place2 = self.bin(inner, Bin::Add, place, kstep);
        let one = self.i32(1);
        let j2 = self.bin(inner, Bin::Add, j, one);
        self.terminate(inner, Term::Br(head));
        self.set_phi(j, vec![(from, pre), (j2, inner)]);
        self.set_phi(s, vec![(init, pre), (s2, inner)]);
        self.set_phi(place, vec![(start, pre), (place2, inner)]);
        *at = next;
        s
    }
}

/// Over how many threads the work is shared.
#[derive(Debug, Clone, Copy)]
enum Size {
    /// The whole group, numbered by `flattenedThreadIdInGroup`.
    Group(u32),
    /// The lanes of the one thread's wave that come to the work (a value; numbered by their
    /// order in the wave, the other threads by `u32::MAX`, past any work).
    Lanes(V),
}

/// What the rewrite emits with.
struct Gen {
    size: Size,
    /// The thread's first index.
    tid: V,
    lds: V,
    i32t: Ty,
    /// The buffer's handle made again, and the store function.
    buffer: Option<(V, u32)>,
}

/// The rewrite of what the one thread did, if this pass can write it. `ret`: the stretch ends
/// the program, so what it leaves in group memory is read by no one.
fn plan(w: &Walked, lds_dwords: u32, groups: u32, ret: bool) -> Result<Plan, String> {
    let mut consts: Vec<(Dest, u32, u32)> = Vec::new();
    let mut sums: Vec<(Dest, u32, Sum)> = Vec::new();
    let lds = w.end.iter().filter(|_| !ret).map(|(&p, s)| (Dest::Lds, p, s));
    let mut outs: Vec<(Dest, u32, &Sum)> = lds.collect();
    for (&p, s) in &w.buf {
        let p = u32::try_from(p).map_err(|_| "a buffer place past 4 GiB".to_string())?;
        outs.push((Dest::Buf, p, s));
    }
    for (dest, place, s) in outs {
        if s.terms.is_empty() {
            consts.push((dest, place, s.k));
        } else if dest == Dest::Lds && s.k == 0 && s.terms.len() == 1 && s.terms.get(&place) == Some(&1) {
            // as it was
        } else {
            if s.terms.values().any(|&n| n != 1) {
                return Err("a sum that reads a dword more than once".into());
            }
            if s.terms.keys().any(|&p| p >= lds_dwords) {
                return Err("a sum that reads past the group memory".into());
            }
            sums.push((dest, place, s.clone()));
        }
    }
    let written: HashSet<u32> = consts
        .iter()
        .filter(|c| c.0 == Dest::Lds)
        .map(|c| c.1)
        .chain(sums.iter().filter(|s| s.0 == Dest::Lds).map(|s| s.1))
        .collect();
    let reads_first = sums.iter().any(|(_, _, s)| s.terms.keys().any(|p| written.contains(p)));
    // Constant runs.
    let mut runs: Vec<(Dest, u32, u32, u32)> = Vec::new();
    for (dest, place, k) in consts {
        match runs.last_mut() {
            Some((d, start, len, v)) if *d == dest && *v == k && start.wrapping_add(*len * dest.step()) == place => *len += 1,
            _ => runs.push((dest, place, 1, k)),
        }
    }
    if runs.len() > MAX_RUNS {
        return Err(format!("{} runs of constants", runs.len()));
    }
    // Families: sums of one length and constant, by place, as long as they step evenly.
    let mut by_shape: BTreeMap<(u8, u32, u32), Vec<(u32, Vec<u32>)>> = BTreeMap::new();
    for (dest, place, s) in sums {
        let d = u8::from(dest == Dest::Buf);
        by_shape.entry((d, s.terms.len() as u32, s.k)).or_default().push((place, s.terms.keys().copied().collect()));
    }
    let mut families = Vec::new();
    for ((d, n, k), list) in by_shape {
        let dest = if d == 1 { Dest::Buf } else { Dest::Lds };
        let mut open: Vec<(u32, Vec<u32>)> = Vec::new();
        for item in list {
            open.push(item);
            if family_of(&open, n, k).is_none() {
                let item = open.pop().expect("pushed");
                families.push((dest, family_of(&open, n, k).ok_or("a sum whose dwords do not step evenly")?));
                open = vec![item];
                if family_of(&open, n, k).is_none() {
                    return Err("a sum whose dwords do not step evenly".into());
                }
            }
        }
        if !open.is_empty() {
            families.push((dest, family_of(&open, n, k).ok_or("a sum whose dwords do not step evenly")?));
        }
    }
    if families.len() > MAX_FAMILIES {
        return Err(format!("{} runs of sums", families.len()));
    }
    if families.iter().any(|(d, f)| *d == Dest::Buf && f.parts() > 1) {
        return Err("a sum to a buffer too long for one thread".into());
    }
    if reads_first && families.iter().any(|(_, f)| f.parts() > 1) {
        return Err("sums that read what the stretch writes, too long for one thread".into());
    }
    let held: u32 = families.iter().map(|f| f.1.count).sum();
    if reads_first && lds_dwords + held > MAX_LDS_DWORDS {
        return Err("sums that read what the stretch writes, too many to hold in group memory".into());
    }
    let _ = groups;
    Ok(Plan { runs, families, reads_first })
}

/// The family `list` is (sums of `n` dwords and the constant `k`, by place), if its places and
/// dwords step evenly.
fn family_of(list: &[(u32, Vec<u32>)], n: u32, k: u32) -> Option<Family> {
    let (out0, t0) = list.first()?;
    let d = |a: u32, b: u32| i64::from(b) - i64::from(a);
    let term_step = if n > 1 { d(t0[0], t0[1]) } else { 0 };
    let (out_step, in_step) = match list.get(1) {
        Some((o1, t1)) => (d(*out0, *o1), d(t0[0], t1[0])),
        None => (0, 0),
    };
    for (c, (o, t)) in list.iter().enumerate() {
        let c = c as i64;
        if i64::from(*o) != i64::from(*out0) + c * out_step || t.len() as u32 != n {
            return None;
        }
        for (j, &p) in t.iter().enumerate() {
            if i64::from(p) != i64::from(t0[0]) + c * in_step + j as i64 * term_step {
                return None;
            }
        }
    }
    Some(Family { count: list.len() as u32, n, k, out0: *out0, out_step, in0: t0[0], in_step, term_step })
}

#[cfg(test)]
#[path = "spread/tests.rs"]
pub(crate) mod tests;
