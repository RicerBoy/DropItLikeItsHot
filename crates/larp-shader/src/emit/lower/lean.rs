//! `LARP_WAVE64_LEAN` (on unless `=0`, since 1.5 RC11; [`super::super::wave64_lean`]): less work for a console
//! wave64 compute program run as lane pairs (two console lanes to a host thread,
//! [`super::with_lane_pairs`]) with group memory of its own. A child module of `lower`, split out
//! of it to keep that file under the asset policy's size limit.
//!
//! Such a program gets a group-shared memory fence before each of its LDS accesses (`Lower`'s
//! `lds_wave_fence`): the console's lanes of one wave keep their accesses in order without a
//! barrier, and D3D12 keeps the order between threads only at one. That order matters between
//! two lanes of one console wave. Two cases need no fence:
//! - nothing: no LDS access lies between the last group barrier of the program (`s_barrier`,
//!   which waits for the group with a group-shared memory fence) or the program's entry and this
//!   access, on any way there. The barrier orders everything before it.
//! - one lane: this access and every LDS access since the last group barrier or fence kept, on
//!   every way there, run in one and the same lane of each console wave (their EXEC holds only
//!   where a compare of the thread's number with a constant does, `tid == k`: lane `k % 64`).
//!   A thread keeps its own accesses in order; no other lane of the wave accesses LDS there.
//!
//! A first-lane read (`v_readfirstlane_b32`) whose EXEC is such a lane `k % 64` alone (or no lane:
//! the console then reads lane 0) is that lane's value where the wave has the lane in EXEC and
//! lane 0's where not: one lane read (two, and a vote, for a lane other than 0), where the general
//! form takes two ballots, their lowest bits and two lane reads ([`Lower::first_lane`]).
//!
//! Exact: the program computes what it computes without the switch, for every input. The values
//! of lanes outside EXEC that the lowering loads and drops are not results.

#![allow(clippy::wildcard_imports)]

use super::*;

/// Where an access to group memory stands to the ones before it ([`Lean::fences`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Since {
    /// No access since the last group barrier (or the program's entry).
    Nothing,
    /// Every access since then in this one lane of each console wave (0..63).
    One(u32),
    /// Accesses of several lanes, or not known.
    Many,
}

impl Since {
    fn join(self, o: Since) -> Since {
        match (self, o) {
            (Since::Nothing, x) | (x, Since::Nothing) => x,
            (Since::One(a), Since::One(b)) if a == b => Since::One(a),
            _ => Since::Many,
        }
    }

    /// Whether an access of `this` needs no fence after accesses of `self`.
    fn free(self, this: Since) -> bool {
        match (self, this) {
            (Since::Nothing, _) => true,
            (Since::One(a), Since::One(b)) => a == b,
            _ => false,
        }
    }
}

/// The lane-alone analysis of one program ([`lean`]).
#[derive(Default)]
pub(super) struct Lean {
    /// The compares of the thread's number with a constant: their atom, whether the lane holds
    /// where the atom does (an equality) or where it does not (an inequality), and that lane of
    /// the console wave.
    lone: Vec<(Atom, bool, u32)>,
    /// The LDS accesses (IR block, instruction) whose fence is left out.
    pub(super) fences: HashSet<(usize, usize)>,
    /// [`Lean::alone`]'s answers.
    memo: HashMap<(Bool, Atom, bool), bool>,
}

/// Whether `b` holds only where `a` does (`pos`) or only where it does not.
fn only(st: &Structured, b: Bool, a: Atom, pos: bool, memo: &mut HashMap<(Bool, Atom, bool), bool>) -> bool {
    if b == Bool::FALSE {
        return true;
    }
    if let Some(&r) = memo.get(&(b, a, pos)) {
        return r;
    }
    let r = match st.bools.node(b) {
        None => false,
        // (an ordered diagram: `a` is not tested again below its node)
        Some((x, lo, hi)) if x == a => (if pos { lo } else { hi }) == Bool::FALSE,
        Some((_, lo, hi)) => only(st, lo, a, pos, memo) && only(st, hi, a, pos, memo),
    };
    memo.insert((b, a, pos), r);
    r
}

impl Lean {
    /// The one lane of each console wave EXEC can hold at instruction `i` of IR block `b`, if
    /// its guard says so.
    pub(super) fn alone(&mut self, st: &Structured, b: usize, i: usize) -> Option<u32> {
        let g = st.guards.get(b)?.get(i).copied().flatten()?;
        let lone = std::mem::take(&mut self.lone);
        let r = lone.iter().find(|&&(a, pos, _)| only(st, g, a, pos, &mut self.memo)).map(|e| e.2);
        self.lone = lone;
        r
    }
}

/// The values that are the thread's number (`v0` of a group of `N x 1 x 1`) with some of its
/// bits, each with the mask of the bits kept, and the compares of such a value whose mask keeps
/// the six bits of the lane in its console wave with a constant `k`: in each console wave they
/// hold in lane `k % 64` alone (an equality), or everywhere but there (an inequality).
fn lone_atoms(p: &Program, group: u32) -> Vec<(Atom, bool, u32)> {
    let Some(tid) = p.inputs.iter().find(|i| i.0 == Reg::V(0)).map(|i| i.1) else {
        return Vec::new();
    };
    let konst = |o: &Operand| match *o {
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Literal(x) => Some(x),
        _ => None,
    };
    // (`v0` holds the thread's number, below `group`: the bits above are clear)
    let all = if group.is_power_of_two() { group - 1 } else { u32::MAX >> group.leading_zeros() };
    let mut masks: HashMap<Value, u32> = HashMap::from([(tid, all)]);
    let mut out = Vec::new();
    for &b in &crate::ir::reverse_postorder(&p.blocks) {
        for inst in &p.blocks[b].insts {
            let Fields::Valu(v) = &inst.fields else { continue };
            if v.dpp.is_some() || v.sdwa.is_some() || v.abs != 0 || v.neg != 0 || v.opsel != 0 {
                continue;
            }
            let mask = |o: &Operand| match *o {
                Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)).and_then(|x| masks.get(&x).copied()),
                _ => None,
            };
            let name = inst.name();
            let made = match (name, &v.src[..]) {
                ("v_mov_b32", [a]) => mask(a),
                ("v_and_b32", [a, b]) => match (mask(a), mask(b), konst(a), konst(b)) {
                    (Some(m), _, _, Some(k)) | (_, Some(m), Some(k), _) => Some(m & k),
                    _ => None,
                },
                ("v_bfe_u32", [a, o, w]) => match (mask(a), konst(o), konst(w)) {
                    (Some(m), Some(0), Some(w)) if w < 32 => Some(m & ((1 << w) - 1)),
                    _ => None,
                },
                _ => None,
            };
            if let Some(m) = made {
                if let (Some(Operand::Vector { dwords: 1, .. }), Some(w)) =
                    (v.dst, inst.writes.iter().find(|w| matches!(w.0, Reg::V(_))))
                {
                    masks.insert(w.1, m);
                }
                continue;
            }
            let Some(rest) = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_")) else { continue };
            let pos = match rest {
                "eq_u32" | "eq_i32" => true,
                "ne_u32" | "ne_i32" => false,
                _ => continue,
            };
            let (m, k) = match &v.src[..] {
                [a, b] => match (mask(a), mask(b), konst(a), konst(b)) {
                    (Some(m), _, _, Some(k)) | (_, Some(m), Some(k), _) => (m, k),
                    _ => continue,
                },
                _ => continue,
            };
            // (a mask that leaves out a bit of the lane's six: several lanes of a wave pass)
            if all & 63 != m & 63 {
                continue;
            }
            for w in inst.writes.iter().filter(|w| matches!(w.0, Reg::S(_))) {
                out.push((Atom::Lane(w.1), pos, k & 63));
            }
        }
    }
    out
}

/// The lane-alone analysis of a console wave64 compute program of `threads` (one row of whole
/// console waves) lowered as lane pairs with group memory: the LDS accesses whose fence can be
/// left out (see the module). `no_barrier`: the blocks whose `s_barrier` the lowering leaves
/// out. Empty where a block's way on is not known (an indirect jump).
pub(super) fn lean(p: &Program, st: &Structured, threads: [u32; 3], no_barrier: &HashSet<usize>) -> Lean {
    let mut out = Lean::default();
    let [group, y, z] = threads;
    if y != 1 || z != 1 || group == 0 || !group.is_multiple_of(64) || !p.wave64 {
        return out;
    }
    out.lone = lone_atoms(p, group);
    let n = p.blocks.len().min(st.exits.len()).min(st.guards.len());
    if n == 0 || p.blocks.iter().any(|b| matches!(b.exit, crate::ir::Exit::Indirect))
        || st.exits.iter().any(|e| matches!(e, LaneExit::Indirect))
    {
        return out;
    }
    let succ = |b: usize| -> Vec<usize> {
        let mut s: Vec<usize> = p.blocks[b].exit.successors().into_iter().collect();
        match st.exits[b] {
            LaneExit::Jump(t) => s.push(t),
            LaneExit::Branch { taken, not_taken, .. } => s.extend([taken, not_taken]),
            LaneExit::End | LaneExit::Indirect => {}
        }
        s.retain(|&t| t < n);
        s
    };
    // the instructions past the first of a whole-wave section, which are not lowered
    let inside: Vec<HashSet<usize>> = (0..n)
        .map(|b| crate::emit::wave::sections(p, b).iter().flat_map(|(&start, sec)| start + 1..sec.end).collect())
        .collect();
    // per access: its lanes
    let mut label: HashMap<(usize, usize), Since> = HashMap::new();
    for (b, inside) in inside.iter().enumerate() {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if matches!(lds_use(inst), LdsUse::Read | LdsUse::Write) {
                let l = match out.alone(st, b, i) {
                    Some(k) if !inside.contains(&i) && matches!(inst.fields, Fields::Ds { .. }) => Since::One(k),
                    _ => Since::Many,
                };
                label.insert((b, i), l);
            }
        }
    }
    // Through block `b` entered with `since`: the state at its exit; with `fences`, the accesses
    // whose fence is left out are noted.
    let walk = |b: usize, mut since: Since, mut fences: Option<&mut HashSet<(usize, usize)>>| -> Since {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            match lds_use(inst) {
                LdsUse::Read | LdsUse::Write => {
                    let this = label[&(b, i)];
                    if since.free(this)
                        && !inside[b].contains(&i)
                        && let Some(f) = fences.as_deref_mut()
                    {
                        f.insert((b, i));
                    }
                    since = this;
                }
                LdsUse::Barrier if !inside[b].contains(&i) && !no_barrier.contains(&b) => since = Since::Nothing,
                _ => {}
            }
        }
        since
    };
    // to the fixpoint: a block's entry is the join of its predecessors' exits
    let mut entry: Vec<Option<Since>> = vec![None; n];
    entry[0] = Some(Since::Nothing);
    let mut work = vec![0usize];
    while let Some(b) = work.pop() {
        let Some(at) = entry[b] else { continue };
        let exit = walk(b, at, None);
        for t in succ(b) {
            let joined = entry[t].map_or(exit, |e| e.join(exit));
            if entry[t] != Some(joined) {
                entry[t] = Some(joined);
                work.push(t);
            }
        }
    }
    let mut fences = HashSet::new();
    for (b, at) in entry.iter().enumerate() {
        if let Some(at) = *at {
            walk(b, at, Some(&mut fences));
        }
    }
    out.fences = fences;
    out
}

thread_local! {
    /// The fences left out and the first-lane reads made one lane's by the lowerings of this
    /// thread that went through to the end since [`take_lean_counts`].
    static DONE: std::cell::Cell<[u32; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// [`DONE`], and zero.
pub(in crate::emit) fn take_lean_counts() -> [u32; 2] {
    DONE.replace([0; 2])
}

impl Lower<'_> {
    /// Whether the fence before the LDS access at instruction `i` of IR block `b` is left out
    /// ([`Lean::fences`]).
    pub(super) fn lean_left(&mut self, b: usize, i: usize) -> bool {
        let left = self.lean.as_ref().is_some_and(|l| l.fences.contains(&(b, i)));
        self.lean_fences += u32::from(left);
        left
    }

    /// The lowering went through: its counts to [`DONE`].
    pub(super) fn lean_done(&self) {
        if self.lean.is_some() {
            DONE.set({
                let [f, r] = DONE.get();
                [f + self.lean_fences, r + self.lean_reads]
            });
        }
    }

    /// [`Lean`]'s first-lane read: `x` of the one lane of each console wave the instruction's
    /// EXEC can hold, where the wave has it in EXEC (`guard`), else of lane 0, as the console
    /// reads with no lane in EXEC. `None` where that is not known (the general form then).
    pub(super) fn lean_first(&mut self, x: V, guard: Option<V>) -> Option<V> {
        let g = guard?;
        if !LANE_PAIRS.get() || self.exchange.is_some() {
            return None;
        }
        let (b, i) = self.cur_site;
        let lane = self.lean.as_mut()?.alone(self.x.st, b, i)?;
        let c = self.cur;
        self.s.flags |= flags::WAVE_OPS;
        let z = self.s.m.i32(0);
        let first = self.read_lane(x, z);
        self.lean_reads += 1;
        if lane == 0 {
            return Some(first);
        }
        let i1t = self.s.t.i1;
        let any = self.s.op(c, "waveAnyTrue", Attr::NoUnwind, i1t, 113, &[g]);
        let k = self.s.m.i32(lane);
        let there = self.read_lane(x, k);
        Some(self.s.m.select(c, any, there, first))
    }
}
