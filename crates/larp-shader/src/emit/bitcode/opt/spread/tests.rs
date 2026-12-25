//! [`super`]'s tests: programs built here as the lowering builds them, run by an interpreter
//! of a whole group (its threads in a random order, one instruction at a time) before and
//! after the pass, over random group memory and group sizes; and the forms the pass leaves.

use super::super::super::{Attr, Bin, Cast, Const, Module, Op, Rmw, Term, Ty, TypeDef, V, pred};
use super::super::{OptContext, mask, signed};
use super::{SEEN, Seen};

// ---- the interpreter ----

/// A small random number source.
pub(crate) struct Rng(pub u64);

impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(crate) fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

#[derive(Clone)]
struct Thread {
    vals: Vec<Option<u64>>,
    block: usize,
    at: usize,
    prev: usize,
    done: bool,
    waiting: bool,
}

/// What a group's run left: its group memory, its buffers (`dx.op.bufferStore.i32` by index,
/// `dx.op.rawBufferStore.i32` by handle and byte), and every other call with an effect as
/// `thread name args` lines, sorted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Ran {
    pub lds: Vec<u32>,
    pub buffers: std::collections::BTreeMap<(u64, u64), u32>,
    pub effects: Vec<String>,
}

/// A value an unknown call without an effect gives: a mix of its name and arguments.
fn mixed(name: &str, args: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in name.bytes().map(u64::from).chain(args.iter().copied()) {
        h = (h ^ b).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Runs `m`'s `main` in a group of `groups` threads, host waves of `wave` lanes, group memory
/// starting as `lds`, `input` the words `dx.op.bufferLoad.i32` reads; the threads run one
/// instruction at a time in an order `seed` picks.
pub(crate) fn run_group(m: &Module, groups: u32, wave: u32, lds: &[u32], input: &[u32], seed: u64) -> Ran {
    // (the pass may grow group memory by dwords of its own: those start as 0)
    let mut lds = lds.to_vec();
    let dwords = m.globals.iter().find(|g| g.space == 3 && g.init.is_none()).map_or(0, |g| match m.types[g.ty.0 as usize] {
        TypeDef::Array(n, _) => n as usize,
        _ => 0,
    });
    if lds.len() < dwords {
        lds.resize(dwords, 0);
    }
    let mut effects = Vec::new();
    let mut buffers = std::collections::BTreeMap::new();
    let fresh = Thread { vals: vec![None; m.insts.len()], block: 0, at: 0, prev: usize::MAX, done: false, waiting: false };
    let mut th: Vec<Thread> = vec![fresh; groups as usize];
    let mut rng = Rng(seed | 1);
    let ival = |vals: &[Option<u64>], v: V| -> u64 {
        match v {
            V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
            V::Const(c) => match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                (Const::Float(bits), _) => u64::from(*bits),
                _ => 0,
            },
            V::Global(_) => 0,
            V::Func(_) => panic!("a function as a value"),
        }
    };
    let lds_global = m.globals.iter().position(|g| g.space == 3 && g.init.is_none());
    let mut steps = 0u64;
    // Wave operations over the lanes that run together: each lane's argument as it comes to
    // the instruction, the results once every lane of its wave still running has come.
    let mut arrived: std::collections::HashMap<(usize, u32), Vec<(usize, u64)>> = std::collections::HashMap::new();
    let mut results: std::collections::HashMap<(usize, u32), u64> = std::collections::HashMap::new();
    loop {
        steps += 1;
        assert!(steps < 50_000_000, "the group does not end");
        let runnable: Vec<usize> = (0..th.len()).filter(|&t| !th[t].done && !th[t].waiting).collect();
        if runnable.is_empty() {
            if th.iter().all(|t| t.done) {
                break;
            }
            // every thread left is at a barrier: they go on together
            for t in th.iter_mut() {
                if t.waiting {
                    t.waiting = false;
                    t.at += 1;
                }
            }
            continue;
        }
        let t = runnable[rng.below(runnable.len() as u64) as usize];
        // A few steps of one thread at a time, so that both fine and coarse orders come up.
        let burst = 1 + rng.below(8);
        for _ in 0..burst {
            let me = &th[t];
            if me.done || me.waiting {
                break;
            }
            let blk = &m.blocks[me.block];
            if me.at == 0 && !blk.phis.is_empty() && me.vals[blk.phis[0] as usize].is_none_or(|_| true) {
                // (phis are taken at the block's start, together)
            }
            if me.at == 0 {
                let joined: Vec<(u32, u64)> = blk
                    .phis
                    .iter()
                    .map(|&p| {
                        let Op::Phi(inc) = &m.insts[p as usize].op else { panic!("a phi") };
                        let e = inc.iter().find(|e| e.1 == me.prev).expect("a value for the edge taken");
                        (p, ival(&me.vals, e.0))
                    })
                    .collect();
                for (p, x) in joined {
                    th[t].vals[p as usize] = Some(x);
                }
            }
            let me = &th[t];
            if me.at >= blk.body.len() {
                // the terminator
                let next = match blk.term.expect("a terminator") {
                    Term::Ret => {
                        th[t].done = true;
                        break;
                    }
                    Term::Br(n) => n,
                    Term::CondBr(c, a, b) => {
                        if ival(&me.vals, c) != 0 {
                            a
                        } else {
                            b
                        }
                    }
                };
                let me = &mut th[t];
                me.prev = me.block;
                me.block = next;
                me.at = 0;
                continue;
            }
            let i = blk.body[me.at];
            let inst = &m.insts[i as usize];
            let bits = m.int_bits(inst.ty);
            let f32_of = |x: u64| f32::from_bits(x as u32);
            let vals = &th[t].vals;
            let r: Option<u64> = match &inst.op {
                Op::Bin(op, a, b) => {
                    let (a, b) = (ival(vals, *a), ival(vals, *b));
                    Some(match bits {
                        Some(bits) => {
                            let r = match op {
                                Bin::Add => a.wrapping_add(b),
                                Bin::Sub => a.wrapping_sub(b),
                                Bin::Mul => a.wrapping_mul(b),
                                Bin::UDiv => a.checked_div(b).unwrap_or(0),
                                Bin::URem => a.checked_rem(b).unwrap_or(0),
                                Bin::SDiv => (signed(bits, a).checked_div(signed(bits, b)).unwrap_or(0)) as u64,
                                Bin::Shl => a << (b % u64::from(bits)),
                                Bin::LShr => a >> (b % u64::from(bits)),
                                Bin::AShr => (signed(bits, a) >> (b % u64::from(bits))) as u64,
                                Bin::And => a & b,
                                Bin::Or => a | b,
                                Bin::Xor => a ^ b,
                            };
                            r & mask(bits)
                        }
                        None => {
                            let (a, b) = (f32_of(a), f32_of(b));
                            u64::from(
                                match op {
                                    Bin::Add => a + b,
                                    Bin::Sub => a - b,
                                    _ => a * b,
                                }
                                .to_bits(),
                            )
                        }
                    })
                }
                Op::Cmp(p, a, b) => {
                    let wide = m.int_bits(m.type_of(*a));
                    let (a, b) = (ival(vals, *a), ival(vals, *b));
                    Some(u64::from(match wide {
                        Some(w) => {
                            let (sa, sb) = (signed(w, a), signed(w, b));
                            match *p {
                                pred::EQ => a == b,
                                pred::NE => a != b,
                                pred::IUGT => a > b,
                                pred::IUGE => a >= b,
                                pred::IULT => a < b,
                                pred::IULE => a <= b,
                                pred::SGT => sa > sb,
                                pred::SGE => sa >= sb,
                                pred::SLT => sa < sb,
                                _ => sa <= sb,
                            }
                        }
                        None => {
                            let (a, b) = (f32_of(a), f32_of(b));
                            if a.is_nan() || b.is_nan() {
                                p & 8 != 0
                            } else {
                                (p & 1 != 0 && a == b) || (p & 2 != 0 && a > b) || (p & 4 != 0 && a < b)
                            }
                        }
                    }))
                }
                Op::Select(c, a, b) => Some(if ival(vals, *c) != 0 { ival(vals, *a) } else { ival(vals, *b) }),
                Op::Cast(op, x) => {
                    let from = m.int_bits(m.type_of(*x));
                    let v = ival(vals, *x);
                    Some(match (op, from, bits) {
                        (Cast::SExt, Some(f), Some(to)) => signed(f, v) as u64 & mask(to),
                        (Cast::Trunc | Cast::ZExt, _, Some(to)) => v & mask(to),
                        (Cast::FpToUi, _, Some(to)) => (f32_of(v) as u64) & mask(to),
                        (Cast::UiToFp, _, None) => u64::from((v as u32 as f32).to_bits()),
                        _ => v,
                    })
                }
                Op::Extract(a, k) => Some(mixed("extract", &[ival(vals, *a), u64::from(*k)])),
                Op::Gep(_, base, idx) => {
                    let b = match base {
                        V::Global(g) if Some(*g as usize) == lds_global => 0,
                        V::Global(g) => 1 << 40 | u64::from(*g) << 32,
                        _ => ival(vals, *base),
                    };
                    Some(b + idx.last().map_or(0, |&x| ival(vals, x)))
                }
                Op::Load(p) => {
                    let p = ival(vals, *p);
                    Some(if p >> 32 == 0 { u64::from(lds[p as usize]) } else { mixed("global", &[p]) })
                }
                Op::Store(p, v) => {
                    let (p, v) = (ival(vals, *p), ival(vals, *v));
                    assert!(p >> 32 == 0, "a store to a global other than group memory");
                    lds[p as usize] = v as u32;
                    None
                }
                Op::AtomicRmw(op, p, v) => {
                    let (p, v) = (ival(vals, *p) as usize, ival(vals, *v) as u32);
                    let old = lds[p];
                    lds[p] = match op {
                        Rmw::Add => old.wrapping_add(v),
                        Rmw::Sub => old.wrapping_sub(v),
                        Rmw::And => old & v,
                        Rmw::Or => old | v,
                        Rmw::Xor => old ^ v,
                        Rmw::Xchg => v,
                        Rmw::Max => (old as i32).max(v as i32) as u32,
                        Rmw::Min => (old as i32).min(v as i32) as u32,
                        Rmw::UMax => old.max(v),
                        Rmw::UMin => old.min(v),
                    };
                    Some(u64::from(old))
                }
                Op::CmpXchg(p, e, n) => {
                    let (p, e, n) = (ival(vals, *p) as usize, ival(vals, *e) as u32, ival(vals, *n) as u32);
                    let old = lds[p];
                    if old == e {
                        lds[p] = n;
                    }
                    Some(mixed("cmpxchg", &[u64::from(old), u64::from(old == e)]))
                }
                Op::Phi(_) => panic!("a phi in a body"),
                Op::Call(f, args) => {
                    let name = m.funcs[*f as usize].name.as_str();
                    let a: Vec<u64> = args.iter().map(|&x| ival(vals, x)).collect();
                    match name {
                        "dx.op.flattenedThreadIdInGroup.i32" => Some(u64::from(t as u32)),
                        "dx.op.threadIdInGroup.i32" => Some(if a[1] == 0 { u64::from(t as u32) } else { 0 }),
                        "dx.op.waveGetLaneIndex" => Some(u64::from(t as u32 % wave)),
                        "dx.op.waveGetLaneCount" => Some(u64::from(wave)),
                        "dx.op.waveReadLaneFirst.i32" => {
                            // the wave's first lane's value (every lane of the wave runs where
                            // the tests read it): wait until it has one
                            let first = t - t % wave as usize;
                            match args[1] {
                                V::Inst(x) => match th[first].vals[x as usize] {
                                    Some(v) => Some(v),
                                    // (the first lane went elsewhere: the lowest lane that has it)
                                    None if th[first].done || th[first].waiting => (first..t + 1)
                                        .find_map(|l| th[l].vals[x as usize])
                                        .or(Some(ival(vals, args[1]))),
                                    None => break,
                                },
                                k => Some(ival(vals, k)),
                            }
                        }
                        "dx.op.barrier" => {
                            th[t].waiting = true;
                            break;
                        }
                        "dx.op.waveAnyTrue" | "dx.op.wavePrefixOp" | "dx.op.waveAllOp" => {
                            if let Some(r) = results.remove(&(t, i)) {
                                Some(r)
                            } else {
                                let w = t / wave as usize;
                                let list = arrived.entry((w, i)).or_default();
                                if !list.iter().any(|e| e.0 == t) {
                                    list.push((t, a[1]));
                                }
                                let lanes = w * wave as usize..((w + 1) * wave as usize).min(th.len());
                                let running = lanes.clone().filter(|&l| !th[l].done).count();
                                if list.len() < running {
                                    break;
                                }
                                let list = arrived.remove(&(w, i)).expect("arrived");
                                for &(l, x) in &list {
                                    let r = match name {
                                        "dx.op.waveAnyTrue" => u64::from(list.iter().any(|e| e.1 != 0)),
                                        "dx.op.waveAllOp" => list.iter().filter(|e| e.1 != 0).count() as u64,
                                        _ => list.iter().filter(|e| e.0 < l && e.1 != 0).count() as u64,
                                    };
                                    let _ = x;
                                    results.insert((l, i), r);
                                }
                                results.remove(&(t, i))
                            }
                        }
                        "dx.op.bufferLoad.i32" => Some(u64::from(input[a[1] as usize % input.len().max(1)])),
                        "dx.op.bufferStore.i32" => {
                            buffers.insert((u64::MAX, a[1]), a[2] as u32);
                            None
                        }
                        "dx.op.rawBufferStore.i32" => {
                            for c in 0..4 {
                                if a[8] >> c & 1 != 0 {
                                    buffers.insert((a[1], a[2].wrapping_add(4 * c) & 0xFFFF_FFFF), a[4 + c as usize] as u32);
                                }
                            }
                            None
                        }
                        _ => {
                            if m.is_void(inst.ty) {
                                effects.push(format!("{t} {name} {:?}", &a[1..]));
                                None
                            } else {
                                Some(mixed(name, &a))
                            }
                        }
                    }
                }
            };
            let me = &mut th[t];
            if let Some(r) = r {
                me.vals[i as usize] = Some(r & m.int_bits(inst.ty).map_or(u64::MAX, mask));
            }
            me.at += 1;
        }
    }
    effects.sort();
    Ran { lds, buffers, effects }
}

// ---- programs as the lowering makes them ----

/// A module with `main`, its group memory of `dwords`, and the calls the programs here make.
pub(crate) struct Kit {
    pub m: Module,
    pub i32t: Ty,
    pub lds: V,
    tid: V,
    lane: V,
    first: V,
    barrier: V,
    store: V,
    load: V,
    raw_store: V,
    binding: V,
}

impl Kit {
    pub(crate) fn new(dwords: u32) -> Self {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let f0 = m.func_ty(i32t, vec![i32t]);
        m.ptr(f0);
        let f1 = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f1);
        let fb = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(fb);
        let fs = m.func_ty(void, vec![i32t, i32t, i32t]);
        m.ptr(fs);
        let tid = m.function("dx.op.flattenedThreadIdInGroup.i32", f0, Some(Attr::ReadNone), false);
        let lane = m.function("dx.op.waveGetLaneIndex", f0, Some(Attr::ReadOnly), false);
        let first = m.function("dx.op.waveReadLaneFirst.i32", f1, Some(Attr::NoUnwind), false);
        let barrier = m.function("dx.op.barrier", fb, Some(Attr::NoDuplicate), false);
        let store = m.function("dx.op.bufferStore.i32", fs, None, false);
        let load = m.function("dx.op.bufferLoad.i32", f1, Some(Attr::ReadOnly), false);
        let i8t = m.int(8);
        let fh = m.func_ty(i32t, vec![i32t, i32t]);
        let binding = m.function("dx.op.createHandleFromBinding", fh, Some(Attr::ReadNone), false);
        let fr = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(fr);
        let raw_store = m.function("dx.op.rawBufferStore.i32", fr, Some(Attr::NoUnwind), false);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let arr = m.array(dwords, i32t);
        let lds = m.global("lds", arr, 3);
        m.new_block();
        Kit { m, i32t, lds, tid, lane, first, barrier, store, load, raw_store, binding }
    }
    pub(crate) fn k(&mut self, x: u32) -> V {
        self.m.i32(x)
    }
    pub(crate) fn tid(&mut self, b: usize) -> V {
        let op = self.k(96);
        self.m.call(b, self.tid, vec![op])
    }
    pub(crate) fn lane(&mut self, b: usize) -> V {
        let op = self.k(111);
        self.m.call(b, self.lane, vec![op])
    }
    pub(crate) fn first(&mut self, b: usize, x: V) -> V {
        let op = self.k(118);
        self.m.call(b, self.first, vec![op, x])
    }
    pub(crate) fn barrier(&mut self, b: usize) {
        let (op, mode) = (self.k(80), self.k(9));
        self.m.call(b, self.barrier, vec![op, mode]);
    }
    pub(crate) fn at(&mut self, b: usize, idx: V) -> V {
        self.m.element(b, self.lds, idx)
    }
    pub(crate) fn read(&mut self, b: usize, idx: V) -> V {
        let p = self.at(b, idx);
        self.m.load(b, p)
    }
    pub(crate) fn write(&mut self, b: usize, idx: V, v: V) {
        let p = self.at(b, idx);
        self.m.store(b, p, v);
    }
    pub(crate) fn out(&mut self, b: usize, idx: V, v: V) {
        let op = self.k(69);
        self.m.call(b, self.store, vec![op, idx, v]);
    }
    /// A buffer's handle (made of constants: every thread has it alike).
    pub(crate) fn handle(&mut self, b: usize, slot: u32) -> V {
        let (op, k) = (self.k(217), self.k(slot));
        self.m.call(b, self.binding, vec![op, k])
    }
    /// `rawBufferStore` of one dword `v` at `byte` through `h`.
    pub(crate) fn raw_out(&mut self, b: usize, h: V, byte: V, v: V) {
        let (op, u, one, four) = (self.k(140), self.m.undef(self.i32t), self.m.i8(1), self.k(4));
        self.m.call(b, self.raw_store, vec![op, h, byte, u, v, u, u, u, one, four]);
    }
    pub(crate) fn input(&mut self, b: usize, idx: V) -> V {
        let op = self.k(68);
        self.m.call(b, self.load, vec![op, idx])
    }
    /// `for (i = from; i < to; ...)` (the step is `end_loop`'s): the body's block, `i` and the loop's head; `b` becomes the loop's exit.
    pub(crate) fn for_loop(&mut self, b: &mut usize, from: u32, to: V) -> (usize, V, usize) {
        let (head, body, after) = (self.m.new_block(), self.m.new_block(), self.m.new_block());
        self.m.terminate(*b, Term::Br(head));
        let i = self.m.phi(head, self.i32t);
        let c = self.m.cmp(head, pred::IULT, i, to);
        self.m.terminate(head, Term::CondBr(c, body, after));
        let k = self.k(from);
        let pre = *b;
        // (the latch is set by `end_loop`)
        self.m.set_phi(i, vec![(k, pre)]);
        *b = after;
        (body, i, head)
    }
    /// Closes a loop of [`Self::for_loop`]: `i += step` in `end`, back to `head`.
    pub(crate) fn end_loop(&mut self, end: usize, head: usize, i: V, step: u32) {
        let k = self.k(step);
        let i2 = self.m.bin(end, Bin::Add, i, k);
        self.m.terminate(end, Term::Br(head));
        let V::Inst(p) = i else { panic!() };
        let Op::Phi(inc) = &mut self.m.insts[p as usize].op else { panic!() };
        inc.push((i2, end));
    }
    /// A phi of `head` (a loop of [`Self::for_loop`]) starting as `init` from `pre`.
    pub(crate) fn carried(&mut self, head: usize, init: V, pre: usize) -> V {
        let v = self.m.phi(head, self.i32t);
        self.m.set_phi(v, vec![(init, pre)]);
        v
    }
    pub(crate) fn close(&mut self, phi: V, next: V, end: usize) {
        let V::Inst(p) = phi else { panic!() };
        let Op::Phi(inc) = &mut self.m.insts[p as usize].op else { panic!() };
        inc.push((next, end));
    }
}

/// How the thread that works alone is picked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pick {
    /// `flattenedThreadIdInGroup == 0`.
    Flat,
    /// The console's thread as the lowering numbers it: the wave's first flat id rounded to
    /// the wave, plus the lane, `== 0`.
    Lanes,
    /// The host waves numbering themselves by an atomic add (`lower::wave_base`), plus the
    /// lane, `== 0`.
    Numbered,
    /// `tid < 2`: two threads (not one thread's work).
    Two,
}

/// The work of the one thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Work {
    /// A loop clearing `[0, 800)`.
    ClearLoop,
    /// 400 pairs of stores of constants, written out (`ds_write2_b32`), some runs of 7.
    ClearWritten,
    /// For each of 25 classes, the sum over 16 waves (`lds[w * 25 + c]`) to `lds[800 + c]`,
    /// as two loops.
    ClassSums,
    /// The sum of all 400 counts to `lds[830]`, written out.
    Total,
    /// The class sums to the counts' own first row (`lds[c]`): read where it writes.
    InPlace,
    /// The total by atomic adds (old values unused).
    AtomicTotal,
    /// The clear and the class sums, the clear first (the sums of a cleared area are 0s).
    ClearThenSums,
    /// Per class, each wave's count replaced by the counts of the waves before it, and the
    /// total to `lds[800 + c]`: sums that read what they write.
    Scan,
    /// The sums of rows as a float: refused.
    FloatSum,
    /// The class sums and a buffer store: refused.
    BufferStore,
    /// The class sums to a raw buffer (`byte 64 + 4 c`), and the counts cleared: the work
    /// ends the program (`ends`).
    RawSums,
    /// The class sums to raw buffers through two handles: refused.
    TwoHandles,
    /// The class sums, multiplied: refused.
    Product,
    /// A clear as long as a buffer word says: refused.
    UnknownLength,
}

/// The program: every thread writes its count to `lds[tid]` (the threads below 400), the group
/// meets, one thread works alone, the group meets, every thread copies a dword of group memory
/// to the buffer. `split`: each store of the one thread behind its own test (as the lowering
/// leaves a console wave run as two host waves: no branch around the whole), else one branch
/// around the work. `others_read`: the other threads read `lds[800]` in the stretch and store
/// it after (a value made in the stretch used after it).
fn program(pick: Pick, work: Work, split: bool, others_read: bool) -> Module {
    program_ending(pick, work, split, others_read, false)
}

/// [`program`]; `ends`: the work ends the program (no barrier after it, nothing after it).
fn program_ending(pick: Pick, work: Work, split: bool, others_read: bool, ends: bool) -> Module {
    let mut k = Kit::new(1024);
    let mut b = 0usize;
    let tid = k.tid(b);
    let one = match pick {
        Pick::Flat => {
            let z = k.k(0);
            k.m.cmp(b, pred::EQ, tid, z)
        }
        Pick::Lanes => {
            let first = k.first(b, tid);
            let m31 = k.k(!31);
            let base = k.m.bin(b, Bin::And, first, m31);
            let lane = k.lane(b);
            let console = k.m.bin(b, Bin::Add, base, lane);
            let z = k.k(0);
            k.m.cmp(b, pred::EQ, console, z)
        }
        Pick::Numbered => {
            let (slot, z) = (k.k(1000), k.k(0));
            k.write(b, slot, z);
            k.barrier(b);
            let lane = k.lane(b);
            let first_lane = k.m.cmp(b, pred::EQ, lane, z);
            let k32 = k.k(32);
            let add = k.m.select(b, first_lane, k32, z);
            let p = k.at(b, slot);
            let old = k.m.atomic(b, Rmw::Add, p, add);
            let base = k.first(b, old);
            let console = k.m.bin(b, Bin::Add, base, lane);
            k.m.cmp(b, pred::EQ, console, z)
        }
        Pick::Two => {
            let two = k.k(2);
            k.m.cmp(b, pred::IULT, tid, two)
        }
    };
    // every thread's count (threads below 400): a mix of the thread number and group memory
    let n400 = k.k(400);
    let mine = k.m.cmp(b, pred::IULT, tid, n400);
    let (w, after) = (k.m.new_block(), k.m.new_block());
    k.m.terminate(b, Term::CondBr(mine, w, after));
    let k7 = k.k(0x9E37_79B1);
    let x = k.m.bin(w, Bin::Mul, tid, k7);
    let old = k.read(w, tid);
    let x = k.m.bin(w, Bin::Xor, x, old);
    k.write(w, tid, x);
    k.m.terminate(w, Term::Br(after));
    b = after;
    k.barrier(b);
    // (the other threads' read of what the one thread writes, in the stretch)
    let seen = if others_read {
        let p = k.k(800);
        Some(k.read(b, p))
    } else {
        None
    };
    let (work_b, join) = if split {
        (b, b)
    } else {
        let (wb, j) = (k.m.new_block(), k.m.new_block());
        k.m.terminate(b, Term::CondBr(one, wb, j));
        (wb, j)
    };
    // In the split form each store is behind its own test.
    let store = |k: &mut Kit, at: &mut usize, idx: V, v: V| {
        if split {
            let (s, n) = (k.m.new_block(), k.m.new_block());
            k.m.terminate(*at, Term::CondBr(one, s, n));
            k.write(s, idx, v);
            k.m.terminate(s, Term::Br(n));
            *at = n;
        } else {
            k.write(*at, idx, v);
        }
    };
    let mut at = work_b;
    let class_sums = |k: &mut Kit, at: &mut usize, to: u32| {
        let n25 = k.k(25);
        let (body, c, head) = k.for_loop(at, 0, n25);
        let mut inner = body;
        let z = k.k(0);
        let n16 = k.k(16);
        let (ibody, wv, ihead) = k.for_loop(&mut inner, 0, n16);
        let s = k.carried(ihead, z, body);
        let row = k.m.bin(ibody, Bin::Mul, wv, n25);
        let idx = k.m.bin(ibody, Bin::Add, row, c);
        let v = k.read(ibody, idx);
        let s2 = k.m.bin(ibody, Bin::Add, s, v);
        k.close(s, s2, ibody);
        k.end_loop(ibody, ihead, wv, 1);
        let base = k.k(to);
        let place = k.m.bin(inner, Bin::Add, base, c);
        let mut end = inner;
        store(k, &mut end, place, s);
        k.end_loop(end, head, c, 1);
    };
    match work {
        Work::ClearLoop => {
            let n = k.k(800);
            let (body, i, head) = k.for_loop(&mut at, 0, n);
            let z = k.k(0);
            let mut end = body;
            store(&mut k, &mut end, i, z);
            k.end_loop(end, head, i, 1);
        }
        Work::ClearWritten => {
            for pair in 0..400u32 {
                for half in 0..2 {
                    let place = 2 * pair + half;
                    let (idx, v) = (k.k(place), k.k(if place / 7 % 3 == 1 { 0xFFFF_FFFF } else { 0 }));
                    store(&mut k, &mut at, idx, v);
                }
            }
        }
        Work::ClassSums => class_sums(&mut k, &mut at, 800),
        Work::Total => {
            let mut s = k.k(5);
            for i in 0..400 {
                let idx = k.k(i);
                let v = k.read(at, idx);
                s = k.m.bin(at, Bin::Add, s, v);
            }
            let idx = k.k(830);
            store(&mut k, &mut at, idx, s);
        }
        Work::InPlace => class_sums(&mut k, &mut at, 0),
        Work::AtomicTotal => {
            let dst = k.k(830);
            let z = k.k(0);
            store(&mut k, &mut at, dst, z);
            for i in 0..400 {
                let idx = k.k(i);
                let v = k.read(at, idx);
                if split {
                    let (s, n) = (k.m.new_block(), k.m.new_block());
                    k.m.terminate(at, Term::CondBr(one, s, n));
                    let p = k.at(s, dst);
                    k.m.atomic(s, Rmw::Add, p, v);
                    k.m.terminate(s, Term::Br(n));
                    at = n;
                } else {
                    let p = k.at(at, dst);
                    k.m.atomic(at, Rmw::Add, p, v);
                }
            }
        }
        Work::ClearThenSums => {
            let n = k.k(400);
            let (body, i, head) = k.for_loop(&mut at, 0, n);
            let z = k.k(0);
            let at2 = k.k(500);
            let idx = k.m.bin(body, Bin::Add, i, at2);
            let mut end = body;
            store(&mut k, &mut end, idx, z);
            k.end_loop(end, head, i, 1);
            class_sums(&mut k, &mut at, 800);
        }
        Work::Scan => {
            let n25 = k.k(25);
            let (body, c, head) = k.for_loop(&mut at, 0, n25);
            let mut inner = body;
            let z = k.k(0);
            let n16 = k.k(16);
            let (ibody, wv, ihead) = k.for_loop(&mut inner, 0, n16);
            let run = k.carried(ihead, z, body);
            let row = k.m.bin(ibody, Bin::Mul, wv, n25);
            let idx = k.m.bin(ibody, Bin::Add, row, c);
            let count = k.read(ibody, idx);
            let mut end = ibody;
            store(&mut k, &mut end, idx, run);
            let run2 = k.m.bin(end, Bin::Add, run, count);
            k.close(run, run2, end);
            k.end_loop(end, ihead, wv, 1);
            let base = k.k(800);
            let place = k.m.bin(inner, Bin::Add, base, c);
            let mut end = inner;
            store(&mut k, &mut end, place, run);
            k.end_loop(end, head, c, 1);
        }
        Work::FloatSum => {
            let f32t = k.m.float();
            let mut s = k.m.f32(0);
            for i in 0..16 {
                let idx = k.k(i * 25);
                let v = k.read(at, idx);
                let f = k.m.cast(at, Cast::Bitcast, v, f32t);
                s = k.m.bin(at, Bin::Add, s, f);
            }
            let i32t = k.i32t;
            let bits = k.m.cast(at, Cast::Bitcast, s, i32t);
            for c in 0..10 {
                let idx = k.k(800 + c);
                store(&mut k, &mut at, idx, bits);
            }
        }
        Work::BufferStore => {
            class_sums(&mut k, &mut at, 800);
            let (z, v) = (k.k(0), k.k(7));
            if split {
                let (s, n) = (k.m.new_block(), k.m.new_block());
                k.m.terminate(at, Term::CondBr(one, s, n));
                k.out(s, z, v);
                k.m.terminate(s, Term::Br(n));
                at = n;
            } else {
                k.out(at, z, v);
            }
        }
        Work::RawSums | Work::TwoHandles => {
            let h = k.handle(at, 3);
            let h2 = k.handle(at, 4);
            let n25 = k.k(25);
            let (body, c, head) = k.for_loop(&mut at, 0, n25);
            let mut inner = body;
            let z = k.k(0);
            let n16 = k.k(16);
            let (ibody, wv, ihead) = k.for_loop(&mut inner, 0, n16);
            let s = k.carried(ihead, z, body);
            let row = k.m.bin(ibody, Bin::Mul, wv, n25);
            let idx = k.m.bin(ibody, Bin::Add, row, c);
            let v = k.read(ibody, idx);
            let s2 = k.m.bin(ibody, Bin::Add, s, v);
            k.close(s, s2, ibody);
            k.end_loop(ibody, ihead, wv, 1);
            let k4 = k.k(4);
            let k64 = k.k(64);
            let off = k.m.bin(inner, Bin::Mul, c, k4);
            let byte = k.m.bin(inner, Bin::Add, off, k64);
            let mut end = inner;
            let outs = |k: &mut Kit, b: usize| {
                k.raw_out(b, h, byte, s);
                if work == Work::TwoHandles {
                    k.raw_out(b, h2, byte, s);
                }
            };
            if split {
                let (sb, n) = (k.m.new_block(), k.m.new_block());
                k.m.terminate(end, Term::CondBr(one, sb, n));
                outs(&mut k, sb);
                k.m.terminate(sb, Term::Br(n));
                end = n;
            } else {
                outs(&mut k, end);
            }
            k.end_loop(end, head, c, 1);
            // and the counts cleared (left in group memory as the program ends)
            for i in 0..16 {
                let idx = k.k(i);
                store(&mut k, &mut at, idx, z);
            }
        }
        Work::Product => {
            let mut s = k.k(1);
            for i in 0..16 {
                let idx = k.k(i * 25);
                let v = k.read(at, idx);
                s = k.m.bin(at, Bin::Mul, s, v);
            }
            for c in 0..10 {
                let idx = k.k(800 + c);
                store(&mut k, &mut at, idx, s);
            }
        }
        Work::UnknownLength => {
            let z = k.k(0);
            let n = k.input(at, z);
            let (body, i, head) = k.for_loop(&mut at, 0, n);
            let mut end = body;
            store(&mut k, &mut end, i, z);
            k.end_loop(end, head, i, 1);
        }
    }
    if !split {
        k.m.terminate(at, Term::Br(join));
        at = join;
    }
    if ends {
        // (the program's end, an empty block shared with an early way out)
        let end = k.m.new_block();
        k.m.terminate(end, Term::Ret);
        k.m.terminate(at, Term::Br(end));
        return k.m;
    }
    k.barrier(at);
    // every thread copies a dword to the buffer
    let k1024 = k.k(1024);
    let place = k.m.bin(at, Bin::URem, tid, k1024);
    let v = k.read(at, place);
    k.out(at, tid, v);
    if let Some(s) = seen {
        let n = k.k(5000);
        let idx = k.m.bin(at, Bin::Add, tid, n);
        k.out(at, idx, s);
    }
    k.m.terminate(at, Term::Ret);
    k.m
}

fn ctx(groups: u32, wave: Option<u32>) -> OptContext {
    OptContext { is_compute: true, threads: Some([groups, 1, 1]), wave_size: wave, host_wave: 32, ..OptContext::default() }
}

/// The pass over `m` in a group of `groups` (waves of `wave` lanes, if the program asks for
/// them): what it said, and the module after it and dead code.
fn spread(m: &Module, groups: u32, wave: Option<u32>) -> (Module, Vec<Seen>) {
    SEEN.with(|s| s.borrow_mut().clear());
    let mut after = m.clone();
    after.spread_serial(&ctx(groups, wave));
    after.drop_dead();
    (after, SEEN.with(|s| s.take()))
}

/// Runs both modules over random group memory, `runs` times each in a new order; they must
/// leave the same group memory and the same buffer stores.
fn same_results(before: &Module, after: &Module, groups: u32, wave: u32, seed: u64, runs: u32) {
    same_results_of(before, after, groups, wave, seed, runs, true);
}

/// [`same_results`]; `lds`: group memory compared too (not for a program whose work ends it:
/// nothing reads group memory after the group).
fn same_results_of(before: &Module, after: &Module, groups: u32, wave: u32, seed: u64, runs: u32, check_lds: bool) {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    for run in 0..runs {
        let lds: Vec<u32> = (0..1024).map(|_| rng.next() as u32).collect();
        let input: Vec<u32> = (0..16).map(|_| rng.below(64) as u32).collect();
        let a = run_group(before, groups, wave, &lds, &input, rng.next());
        let b = run_group(after, groups, wave, &lds, &input, rng.next());
        assert_eq!(a.effects, b.effects, "effects differ (run {run}, group {groups})");
        assert_eq!(a.buffers, b.buffers, "buffers differ (run {run}, group {groups})");
        if let Some(n) = (0..lds.len()).find(|&n| check_lds && a.lds[n] != b.lds[n]) {
            panic!("group memory differs at dword {n}: {:#x} against {:#x} (run {run}, group {groups})", a.lds[n], b.lds[n]);
        }
    }
}

fn taken(seen: &[Seen]) -> usize {
    seen.iter().filter(|s| matches!(s, Seen::Taken(_))).count()
}

fn left(seen: &[Seen]) -> Vec<String> {
    seen.iter().filter_map(|s| if let Seen::Left(w) = s { Some(w.clone()) } else { None }).collect()
}

/// Every form of the one thread's work the pass takes: in both shapes of the test (one branch
/// around the work, each store behind its own), for each way of picking the thread, gives the
/// same group memory and buffer stores as the one thread did, over random group memory, group
/// sizes and thread orders.
#[test]
fn the_spread_work_leaves_what_the_one_thread_left() {
    let works = [
        Work::ClearLoop,
        Work::ClearWritten,
        Work::ClassSums,
        Work::Total,
        Work::InPlace,
        Work::AtomicTotal,
        Work::ClearThenSums,
        Work::Scan,
    ];
    let mut seed = 1u64;
    for work in works {
        for split in [false, true] {
            for pick in [Pick::Flat, Pick::Lanes, Pick::Numbered] {
                let m = program(pick, work, split, false);
                // (every size for one form; the others in two, to keep the test short)
                let sizes: &[u32] = if pick == Pick::Flat && !split { &[64, 96, 256, 1024] } else { &[64, 256] };
                for &groups in sizes {
                    let wave = (pick != Pick::Flat).then_some(32);
                    let (after, seen) = spread(&m, groups, wave);
                    assert_eq!(taken(&seen), 1, "{work:?} split={split} {pick:?} group {groups}: {seen:?}");
                    assert!(left(&seen).is_empty(), "{work:?}: {seen:?}");
                    seed += 1;
                    let runs = if groups == 1024 { 1 } else { 2 };
                    same_results(&m, &after, groups, 32, seed, runs);
                }
            }
        }
    }
}

/// What a taken stretch becomes: no test of the one thread is left in it, the barriers around
/// it stay, and a long sum is added in parts after a barrier of its own.
#[test]
fn a_taken_stretch_keeps_its_barriers_and_adds_long_sums_in_parts() {
    let barriers = |m: &Module| {
        let reached = m.reached();
        (0..m.blocks.len())
            .filter(|&b| reached[b])
            .flat_map(|b| m.blocks[b].body.iter())
            .filter(|&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier"))
            .count()
    };
    let m = program(Pick::Flat, Work::ClassSums, false, false);
    let (after, seen) = spread(&m, 256, None);
    assert_eq!(taken(&seen), 1);
    assert_eq!(barriers(&after), barriers(&m));
    let Seen::Taken(text) = &seen[0] else { panic!() };
    assert!(text.contains("25 sums of 400 dwords in 1 runs (0 added in parts)"), "{text}");
    let m = program(Pick::Flat, Work::Total, false, false);
    let (after, seen) = spread(&m, 256, None);
    let Seen::Taken(text) = &seen[0] else { panic!("{seen:?}") };
    assert!(text.contains("1 sums of 400 dwords in 1 runs (1 added in parts)"), "{text}");
    assert_eq!(barriers(&after), barriers(&m) + 1);
    let m = program(Pick::Flat, Work::InPlace, false, false);
    let (after, seen) = spread(&m, 256, None);
    let Seen::Taken(text) = &seen[0] else { panic!("{seen:?}") };
    assert!(text.contains("read before a barrier"), "{text}");
    assert_eq!(barriers(&after), barriers(&m) + 1);
    let m = program(Pick::Flat, Work::ClearWritten, true, false);
    let (_, seen) = spread(&m, 256, None);
    let Seen::Taken(text) = &seen[0] else { panic!("{seen:?}") };
    assert!(text.starts_with("800 stores of the one thread as 800 constant dwords in"), "{text}");
}

/// The forms the pass leaves, each with its reason: a float sum, a buffer store, a product, a
/// clear as long as a buffer says, the other threads reading what the one thread writes in the
/// stretch; and two threads' work, which is not one thread's (no line at all).
#[test]
fn what_is_not_one_threads_exact_integer_work_is_left_with_its_reason() {
    let cases = [
        (Work::FloatSum, false, "neither a constant nor an integer sum"),
        (Work::BufferStore, false, "an effect other than group memory: dx.op.bufferStore.i32"),
        (Work::Product, false, "neither a constant nor an integer sum"),
        (Work::UnknownLength, false, "branches on a value the walk does not know"),
        (Work::ClassSums, true, "a value made in the stretch is used after it"),
    ];
    for split in [false, true] {
        for (work, others_read, why) in cases {
            let m = program(Pick::Flat, work, split, others_read);
            let (after, seen) = spread(&m, 256, None);
            assert_eq!(taken(&seen), 0, "{work:?}: {seen:?}");
            let left = left(&seen);
            assert!(left.iter().any(|l| l.contains(why)), "{work:?} split={split}: {left:?}");
            let mut dead = m.clone();
            dead.drop_dead();
            assert_eq!(format!("{:?}", after.blocks), format!("{:?}", dead.blocks), "{work:?}: changed");
        }
    }
    let m = program(Pick::Two, Work::ClearLoop, false, false);
    let (_, seen) = spread(&m, 256, None);
    assert!(seen.is_empty(), "{seen:?}");
}

/// The numbering's thread is the first wave's lane 0 whichever wave comes first; a test that
/// also reads the thread's own number holds for one thread in one order of the waves and for
/// none in the other: left as it is.
#[test]
fn a_test_of_both_numberings_is_left() {
    let mut k = Kit::new(1024);
    let b = 0usize;
    let tid = k.tid(b);
    let (slot, z) = (k.k(1000), k.k(0));
    k.write(b, slot, z);
    k.barrier(b);
    let lane = k.lane(b);
    let first_lane = k.m.cmp(b, pred::EQ, lane, z);
    let k32 = k.k(32);
    let add = k.m.select(b, first_lane, k32, z);
    let p = k.at(b, slot);
    let old = k.m.atomic(b, Rmw::Add, p, add);
    let base = k.first(b, old);
    // base + tid == 0: the first wave's thread 0, but only if the first wave is the first
    let mixed = k.m.bin(b, Bin::Add, base, tid);
    let one = k.m.cmp(b, pred::EQ, mixed, z);
    k.barrier(b);
    let (w, j) = (k.m.new_block(), k.m.new_block());
    k.m.terminate(b, Term::CondBr(one, w, j));
    for i in 0..16 {
        let idx = k.k(i);
        k.write(w, idx, z);
    }
    k.m.terminate(w, Term::Br(j));
    k.barrier(j);
    k.m.terminate(j, Term::Ret);
    // (in the waves' other order no thread passes it: not one thread's test at all)
    let (after, seen) = spread(&k.m, 256, Some(32));
    assert_eq!(taken(&seen), 0, "{seen:?}");
    let mut dead = k.m.clone();
    dead.drop_dead();
    assert_eq!(format!("{:?}", after.blocks), format!("{:?}", dead.blocks));
}

/// A test that holds for no thread, and a group of one thread: nothing to spread, no line.
#[test]
fn no_one_thread_no_change() {
    let m = program(Pick::Flat, Work::ClearLoop, false, false);
    let (_, seen) = spread(&m, 1, None);
    assert!(seen.is_empty());
    let mut not_compute = m.clone();
    assert!(!not_compute.spread_serial(&OptContext { is_compute: false, ..ctx(256, None) }));
}

/// [`super::plan`]: sums whose places or dwords do not step evenly are cut into runs that do;
/// a dword read twice is refused.
#[test]
fn sums_are_cut_into_even_runs() {
    let sum = |k: u32, terms: &[u32]| super::Sum { k, terms: terms.iter().map(|&t| (t, 1)).collect() };
    let mut end = std::collections::BTreeMap::new();
    for c in 0..10u32 {
        end.insert(100 + c, sum(3, &[c, c + 10, c + 20]));
    }
    // an odd one out
    end.insert(200, sum(3, &[5, 7, 9]));
    let walked = |end| super::Walked { end, buf: Default::default(), handle: None, store: None, stores: 11, work: 11, joins: Vec::new() };
    let p = super::plan(&walked(end), 1024, 64, false).expect("a plan");
    assert_eq!(p.families.len(), 2, "{p:?}");
    assert_eq!(
        p.families[0],
        (super::Dest::Lds, super::Family { count: 10, n: 3, k: 3, out0: 100, out_step: 1, in0: 0, in_step: 1, term_step: 10 })
    );
    assert!(!p.reads_first);
    // (a stretch that ends the program leaves no group memory to write)
    assert_eq!(super::plan(&walked(p_end()), 1024, 64, true).expect("a plan").families.len(), 0);
    let mut end = std::collections::BTreeMap::new();
    end.insert(1, super::Sum { k: 0, terms: [(4, 2)].into_iter().collect() });
    assert!(super::plan(&walked(end), 1024, 64, false).is_err());
}

/// Threads at or past `live` return at once; thread 0 then clears `lds[0, 800)` (a loop)
/// before the first barrier; every thread left copies a dword to the buffer after it. The clear
/// is a region inside the stretch from the entry, and the group may not all come to it.
fn early_exits(live: u32) -> Module {
    let mut k = Kit::new(1024);
    let b = 0usize;
    let tid = k.tid(b);
    let (go, end) = (k.m.new_block(), k.m.new_block());
    let n = k.k(live);
    let stays = k.m.cmp(b, pred::IULT, tid, n);
    k.m.terminate(b, Term::CondBr(stays, go, end));
    k.m.terminate(end, Term::Ret);
    let z = k.k(0);
    let one = k.m.cmp(go, pred::EQ, tid, z);
    let (work, join) = (k.m.new_block(), k.m.new_block());
    k.m.terminate(go, Term::CondBr(one, work, join));
    let mut at = work;
    let n800 = k.k(800);
    let (body, i, head) = k.for_loop(&mut at, 0, n800);
    let v = k.k(0xABCD);
    k.write(body, i, v);
    k.end_loop(body, head, i, 1);
    k.m.terminate(at, Term::Br(join));
    k.barrier(join);
    let k1024 = k.k(1024);
    let place = k.m.bin(join, Bin::URem, tid, k1024);
    let v = k.read(join, place);
    k.out(join, tid, v);
    k.m.terminate(join, Term::Br(end));
    k.m
}

/// Some threads leave before the first barrier: thread 0's clear before it is taken as a region
/// (its effects taken out, the work done before its test), shared over the lanes of its wave
/// still running where some may have left, over the group where none may; the same memory.
#[test]
fn a_region_before_the_first_barrier_is_shared_over_the_lanes_still_running() {
    let mut seed = 500u64;
    for (live, groups, wave) in [(256u32, 256u32, false), (200, 256, true), (20, 256, true), (1, 64, true), (64, 64, false)] {
        let m = early_exits(live);
        let (after, seen) = spread(&m, groups, Some(32));
        assert_eq!(taken(&seen), 1, "live {live}: {seen:?}");
        let Some(Seen::Taken(text)) = seen.iter().find(|s| matches!(s, Seen::Taken(_))) else { panic!() };
        assert!(text.contains("a region of"), "{text}");
        assert_eq!(text.contains("shared over the lanes of the one thread's wave"), wave, "live {live}: {text}");
        for run in 0..2 {
            seed += 1;
            same_results(&m, &after, groups, 32, seed + run, 1);
        }
    }
}

/// Thread 0 adds up the class counts into `lds[800 + c]` behind a test in a block that begins
/// with a group barrier, then, behind the same test, stores the sums to a raw buffer; every
/// thread stores to the buffer after it (so the stretch is not one thread's). The sums and the
/// stores are regions one after the other, followed by code that touches memory before any
/// barrier: the new code closes with a group barrier.
#[test]
fn a_region_followed_by_memory_work_closes_with_a_barrier() {
    let mut k = Kit::new(1024);
    let mut b = 0usize;
    let tid = k.tid(b);
    let n400 = k.k(400);
    let mine = k.m.cmp(b, pred::IULT, tid, n400);
    let (w, after) = (k.m.new_block(), k.m.new_block());
    k.m.terminate(b, Term::CondBr(mine, w, after));
    let k7 = k.k(0x9E37_79B1);
    let x = k.m.bin(w, Bin::Mul, tid, k7);
    k.write(w, tid, x);
    k.m.terminate(w, Term::Br(after));
    b = after;
    k.barrier(b);
    let z = k.k(0);
    let one = k.m.cmp(b, pred::EQ, tid, z);
    let (r, j) = (k.m.new_block(), k.m.new_block());
    k.m.terminate(b, Term::CondBr(one, r, j));
    let mut at = r;
    let n25 = k.k(25);
    let (body, c, head) = k.for_loop(&mut at, 0, n25);
    let mut inner = body;
    let n16 = k.k(16);
    let (ibody, wv, ihead) = k.for_loop(&mut inner, 0, n16);
    let s = k.carried(ihead, z, body);
    let row = k.m.bin(ibody, Bin::Mul, wv, n25);
    let idx = k.m.bin(ibody, Bin::Add, row, c);
    let v = k.read(ibody, idx);
    let s2 = k.m.bin(ibody, Bin::Add, s, v);
    k.close(s, s2, ibody);
    k.end_loop(ibody, ihead, wv, 1);
    let base = k.k(800);
    let place = k.m.bin(inner, Bin::Add, base, c);
    k.write(inner, place, s);
    k.end_loop(inner, head, c, 1);
    k.m.terminate(at, Term::Br(j));
    // the one thread stores the sums to a buffer; every thread stores to it too
    let (r2, end) = (k.m.new_block(), k.m.new_block());
    k.m.terminate(j, Term::CondBr(one, r2, end));
    let h = k.handle(r2, 3);
    for c in 0..25u32 {
        let p = k.k(800 + c);
        let v = k.read(r2, p);
        let byte = k.k(4 * c);
        k.raw_out(r2, h, byte, v);
    }
    k.m.terminate(r2, Term::Br(end));
    let k5000 = k.k(5000);
    let idx = k.m.bin(end, Bin::Add, tid, k5000);
    k.out(end, idx, tid);
    k.m.terminate(end, Term::Ret);
    let m = k.m;
    for groups in [64u32, 256, 1024] {
        let (after, seen) = spread(&m, groups, None);
        assert_eq!(taken(&seen), 1, "{seen:?}");
        let Seen::Taken(text) = seen.iter().find(|s| matches!(s, Seen::Taken(_))).unwrap() else { panic!() };
        // (the stores to the buffer behind the same test follow the sums: one chain of regions)
        assert!(text.contains("25 of them to a buffer") && text.ends_with("done before its test and a group barrier"), "{text}");
        same_results(&m, &after, groups, 32, 900 + u64::from(groups), if groups == 1024 { 1 } else { 2 });
    }
}

fn p_end() -> std::collections::BTreeMap<u32, super::Sum> {
    [(7, super::Sum { k: 1, terms: [(3, 1)].into_iter().collect() })].into_iter().collect()
}

/// Work that ends the program: its sums to a raw buffer through one handle every thread has
/// alike are spread (its group memory left alone: no one reads it after the group); through
/// two handles, left.
#[test]
fn work_that_ends_the_program_spreads_its_buffer_sums() {
    let mut seed = 77u64;
    for split in [false, true] {
        for pick in [Pick::Flat, Pick::Lanes, Pick::Numbered] {
            let m = program_ending(pick, Work::RawSums, split, false, true);
            for groups in [64u32, 128, 1024] {
                let wave = (pick != Pick::Flat).then_some(32);
                let (after, seen) = spread(&m, groups, wave);
                assert_eq!(taken(&seen), 1, "split={split} {pick:?} group {groups}: {seen:?}");
                let Seen::Taken(text) = &seen[0] else { panic!() };
                assert!(text.contains("25 sums of 400 dwords") && text.contains("25 of them to a buffer"), "{text}");
                assert!(text.ends_with("the stretch ends the program"), "{text}");
                seed += 1;
                same_results_of(&m, &after, groups, 32, seed, if groups == 1024 { 1 } else { 2 }, false);
            }
        }
        let m = program_ending(Pick::Flat, Work::TwoHandles, split, false, true);
        let (_, seen) = spread(&m, 256, None);
        let left = left(&seen);
        assert!(taken(&seen) == 0 && left.iter().any(|l| l.contains("more than one handle")), "{seen:?}");
    }
}

/// A module's blocks as text (for a failing test's message).
#[allow(dead_code)]
pub(crate) fn text(m: &Module) -> String {
    let reached = m.reached();
    let mut out = String::new();
    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        out += &format!("b{b}:\n");
        for &i in blk.phis.iter().chain(&blk.body) {
            let inst = &m.insts[i as usize];
            let op = match &inst.op {
                Op::Call(f, a) => format!("call {} {a:?}", m.funcs[*f as usize].name),
                o => format!("{o:?}"),
            };
            out += &format!("  %{i} = {op} : {:?}\n", m.types[inst.ty.0 as usize]);
        }
        out += &format!("  {:?}\n", blk.term);
    }
    let _ = TypeDef::Void;
    out
}
