//! The lowering forms ported from ScarlettPort (ZigZagBoi1/ScarlettPort,
//! `runtime/victory`, GPL-3.0-or-later; their snapshot of fxceless/victory-fork
//! with VIcky, victory-amd and community work, see the commit for authors), a
//! child module of `lower` so that file stays under the asset limit. Each is
//! used only with [`super::super::scarlett_forms`] on (`VICTORY_SCARLETT_FORMS=1`).

use super::*;

/// Whether no lane goes from block `q` to block `b`: `q` ends in a per-lane branch whose
/// condition towards `b` no lane that enters `q` can meet (an `s_cbranch_execz` skip around
/// code that every lane arriving there runs). Not for a branch the wave takes together, whose
/// way is the wave's and not the lane's.
pub(super) fn no_lane_takes(st: &Structured, q: usize, b: usize) -> bool {
    match st.exits[q] {
        LaneExit::Branch { when, taken, not_taken } if !st.wide.contains(&q) && (taken == b) != (not_taken == b) => {
            !st.bools.meet(&[(st.reach[q], true), (when, taken == b)])
        }
        _ => false,
    }
}

/// VGPR values that are the same in every lane holding them (`all` is [`all_lane_blocks`]):
/// written by an instruction every arriving lane runs (no guard), lane by lane, from scalars,
/// constants and such values; or loaded from an address made of them. The compiler keeps
/// wave-uniform data in VGPRs and fetches it with `v_readfirstlane`.
///
/// Three more facts are proved, each only where no lane of a wave can part from the others:
/// - the wave number (`tid >> 6` of the entry `v0`, in a group whose x size is a multiple of
///   64) is the same in all lanes of a console wave;
/// - an LDS read (`ds_read*`, not the `_d16` forms) at such an address is;
/// - a value joined by a phi is, also at a loop header, when its arguments are and every
///   predecessor is entered by all of the arriving lanes or none (the lanes' EXEC there is
///   made of conditions every lane agrees on: SCC values, compares of such values, and the
///   loop-carried masks made of them). That is a greatest fixed point: a loop-carried value
///   is taken to be alike and the assumption is dropped once an argument is not.
///
/// shortcut: an LDS read is taken to see what a read by another wave of the same instruction
/// would; a write by another wave between the two host waves' reads is not looked for (the
/// scan programs read after a barrier).
pub(super) fn lane_uniform_waves(p: &Program, st: &Structured, all: &[bool], threads: Option<[u32; 3]>) -> HashSet<Value> {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let entry_v0 = p.inputs.iter().find(|(r, _)| *r == Reg::V(0)).map(|x| x.1);
    let waves_whole = threads.is_some_and(|t| t[0] != 0 && t[0].is_multiple_of(64));
    // the V-register phis, and the lane-mask phis, assumed alike until shown not to be
    let mut assumed_v: HashSet<Value> = HashSet::new();
    let mut assumed_m: HashSet<Value> = HashSet::new();
    for block in &p.blocks {
        for phi in &block.phis {
            if matches!(phi.reg, Reg::V(_)) {
                assumed_v.insert(phi.value);
            }
            if st.masks.contains_key(&phi.value) {
                assumed_m.insert(phi.value);
            }
        }
    }
    // Whether a condition is the same in every lane of the wave.
    let uniform_bool = |b: Bool, same: &HashSet<Value>, cmp: &HashSet<Value>, masks: &HashSet<Value>| {
        st.bools.support(b).iter().all(|a| match a {
            Atom::Uniform(_) => true,
            Atom::Lane(v) => cmp.contains(v) || same.contains(v),
            Atom::Phi(v) => masks.contains(v),
            _ => false,
        })
    };
    loop {
        let mut same: HashSet<Value> = HashSet::new();
        // values written by compares whose operands are all alike (the lane's bit is the wave's)
        let mut cmp: HashSet<Value> = HashSet::new();
        for b in crate::ir::reverse_postorder(&p.blocks) {
            let block = &p.blocks[b];
            let whole = block.preds.iter().all(|&q| all.get(q).copied().unwrap_or(false));
            // every predecessor is entered by all the arriving lanes or none of them
            let together = block.preds.iter().all(|&q| {
                uniform_bool(st.reach[q], &same, &cmp, &assumed_m)
                    && st.guards[q]
                        .iter()
                        .all(|g| (*g).is_none_or(|g| uniform_bool(g, &same, &cmp, &assumed_m)))
                    && match &st.exits[q] {
                        LaneExit::Branch { when, .. } => uniform_bool(*when, &same, &cmp, &assumed_m),
                        _ => true,
                    }
            });
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                if whole && phi.args.iter().all(|a| same.contains(a)) {
                    same.insert(phi.value);
                } else if together && assumed_v.contains(&phi.value) {
                    // its arguments are checked once the pass is done
                    same.insert(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                let alike_ops = |ops: &[Operand], same: &HashSet<Value>| {
                    ops.iter().all(|op| match *op {
                        Operand::Vector { reg, dwords } => {
                            // every dword of the operand the instruction reads (not the old value
                            // of a higher-numbered destination register that IR keeps for guards;
                            // widen to u16 so operands ending at v255 are not truncated)
                            let start = u16::from(reg);
                            let end = start + u16::from(dwords);
                            let read: Vec<Value> = inst
                                .reads
                                .iter()
                                .filter(|r| matches!(r.0, Reg::V(x) if (start..end).contains(&u16::from(x))))
                                .map(|r| r.1)
                                .collect();
                            !read.is_empty() && read.iter().all(|x| same.contains(x))
                        }
                        // a scalar is one value; a lane mask is not, unless a compare of such values made it
                        Operand::Scalar { code, dwords } if code != NULL => {
                            let start = u16::from(code);
                            let end = start + u16::from(dwords);
                            (start..end).all(|c| {
                                u8::try_from(c)
                                    .ok()
                                    .and_then(|c| inst.read(Reg::S(c)))
                                    .is_none_or(|x| !is_mask(x) || same.contains(&x))
                            })
                        }
                        _ => true,
                    })
                };
                // a read of the group's LDS at an address the lanes agree on (`_d16` forms
                // keep the other half of the destination register and are left out)
                if let Fields::Ds { addr: Some(addr @ Operand::Vector { .. }), gds: false, .. } = &inst.fields
                    && name.starts_with("ds_read")
                    && !name.contains("_d16")
                    && alike_ops(&[*addr], &same)
                    && st.guards[b][i].is_none_or(|g| uniform_bool(g, &same, &cmp, &assumed_m))
                {
                    same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
                    continue;
                }
                let ops: Vec<Operand> = match &inst.fields {
                    Fields::Valu(v) if v.dpp.is_none() && v.sdwa.is_none() => v.src.clone(),
                    _ => continue,
                };
                if name.starts_with("v_cmp") {
                    if alike_ops(&ops, &same) {
                        cmp.extend(inst.writes.iter().map(|w| w.1));
                    }
                    if name.starts_with("v_cmpx") {
                        continue;
                    }
                } else if name.starts_with("v_mbcnt") || name.contains("lane") {
                    continue;
                }
                // `tid >> k` (k at least 6) of the entry thread number: the wave's
                if waves_whole
                    && name == "v_lshrrev_b32"
                    && let [Operand::Const(134..=159), Operand::Vector { reg: 0, .. }] = &ops[..]
                    && let Some(v0) = entry_v0
                    && inst.read(Reg::V(0)) == Some(v0)
                    && st.guards[b][i].is_none_or(|g| uniform_bool(g, &same, &cmp, &assumed_m))
                {
                    same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
                    continue;
                }
                // lanes outside EXEC keep another value, unless the lanes agree on running it
                if st.guards[b][i].is_some_and(|g| !uniform_bool(g, &same, &cmp, &assumed_m)) {
                    continue;
                }
                if alike_ops(&ops, &same) {
                    same.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
                }
            }
        }
        // what was assumed of the loop-carried values: dropped where it did not hold
        let mut changed = false;
        for block in &p.blocks {
            for phi in &block.phis {
                if assumed_v.contains(&phi.value)
                    && same.contains(&phi.value)
                    && !phi.args.iter().all(|a| same.contains(a))
                {
                    assumed_v.remove(&phi.value);
                    changed = true;
                }
                if assumed_m.contains(&phi.value)
                    && !phi.args.iter().all(|a| {
                        st.masks.get(a).is_some_and(|&m| uniform_bool(m, &same, &cmp, &assumed_m))
                    })
                {
                    assumed_m.remove(&phi.value);
                    changed = true;
                }
            }
        }
        if !changed {
            return same;
        }
    }
}


impl<'a> Lower<'a> {
    /// The sum of the low halves of `x` over the lanes that run here, in
    /// single precision, as a half.
    pub(super) fn half_sum_here(&mut self, x: V) -> V {
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        self.s.flags |= flags::WAVE_OPS;
        let low = self.s.m.i32(0xFFFF);
        let h = self.s.m.bin(c, Bin::And, x, low);
        let f = self.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h]);
        let k = self.s.m.i8(0);
        let sum = self.s.op(c, "waveActiveOp.f32", Attr::NoUnwind, f32t, 119, &[f, k, k]);
        self.s.op(c, "legacyF32ToF16", Attr::ReadNone, i32t, 130, &[sum])
    }

    /// Whether the program is a pixel program with primitive-ordered pixel shading: it reads
    /// `src_pops_exiting_wave_id`.
    pub(super) fn pops(&self) -> bool {
        self.x.native.stage == HwStage::Ps
            && self.x.p.blocks.iter().flat_map(|b| &b.insts).any(|i| match &i.fields {
                Fields::Sop { src, .. } => src.contains(&Operand::Const(POPS_EXITING)),
                _ => false,
            })
    }

    /// The register value whose other half a 16-bit result leaves in place. The first half
    /// of an f16 interpolation (`v_interp_p1ll_f16`, an f32 partial sum) is lowered with its
    /// second half only, and the compiler leaves the register holding it as the junk half of
    /// a later 16-bit result (`v_fma_mixlo_f16 v8, ...` over a `v_interp_p1ll_f16 v8`), which
    /// nothing reads as such.
    /// shortcut: that half is 0 here, the low or high bits of the partial sum on the console.
    pub(super) fn kept_half(&mut self, v: Value) -> Result<V, Why> {
        match self.i32_of(v) {
            Err(FIRST_HALF) if super::super::scarlett_form(super::super::scarlett::HALF) => Ok(self.s.m.i32(0)),
            r => r,
        }
    }

    /// A value the structure follows as a lane mask, as the number the scalar instruction
    /// writing it computes (`s_and`, `s_or`, `s_xor` and their forms, `s_not`, `s_mov`,
    /// `s_cselect`), from the numbers of its operands. A ballot gives a mask as a number only
    /// where its lanes run; this is that number wherever it stands (a mask built of data:
    /// bits of a loaded word ANDed with a register that held EXEC on another path).
    pub(super) fn mask_as_number(&mut self, v: Value, seen: &mut Vec<Value>) -> Result<V, Why> {
        const WHY: Why = "a lane mask as a number";
        if seen.contains(&v) || seen.len() > 64 {
            return Err(WHY);
        }
        seen.push(v);
        let p = self.x.p;
        let inst = p
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.writes.iter().any(|w| w.1 == v))
            .ok_or(WHY)?;
        let Fields::Sop { dst: Some(Operand::Scalar { code: d, .. }), src, .. } = &inst.fields else {
            return Err(WHY);
        };
        let Some(&(Reg::S(r), _)) = inst.writes.iter().find(|w| w.1 == v) else {
            return Err(WHY);
        };
        let k = r.checked_sub(*d).ok_or(WHY)?;
        let name = inst.name();
        let wide = name.ends_with("_b64");
        if !(wide || name.ends_with("_b32")) || k > u8::from(wide) {
            return Err(WHY);
        }
        let c = self.cur;
        // Operand `n`, dword `k`.
        let mut operand = |l: &mut Self, n: usize| -> Result<V, Why> {
            match *src.get(n).ok_or(WHY)? {
                Operand::Scalar { code, .. } if code != NULL => {
                    let x = inst.read(Reg::S(code + k)).ok_or(WHY)?;
                    let is_mask = l.x.st.masks.contains_key(&x) || l.x.st.highs.contains_key(&x);
                    if l.phi_at.contains_key(&x) {
                        l.read_phis.insert(x);
                    }
                    match l.vals.get(&x) {
                        Some(&Val::I32(n)) => Ok(n),
                        _ if is_mask => match l.mask_dword(x) {
                            Ok(n) => Ok(n),
                            Err(_) => l.mask_as_number(x, seen),
                        },
                        _ => l.i32_of(x),
                    }
                }
                Operand::Scalar { .. } => Ok(l.s.m.i32(0)),
                Operand::Const(cc @ 128..=208) => {
                    let x = crate::resource::inline(cc).ok_or(WHY)?;
                    // 64-bit operations sign-extend inline integers
                    Ok(l.s.m.i32(if k == 1 { if (x as i32) < 0 { u32::MAX } else { 0 } } else { x }))
                }
                Operand::Literal(x) if k == 0 => Ok(l.s.m.i32(x)),
                _ => Err(WHY),
            }
        };
        let base = name.trim_end_matches("_b32").trim_end_matches("_b64");
        let ones = self.s.m.i32(u32::MAX);
        let r = match base {
            "s_mov" => operand(self, 0)?,
            "s_not" => {
                let a = operand(self, 0)?;
                self.s.m.bin(c, Bin::Xor, a, ones)
            }
            "s_cselect" => {
                let (a, b) = (operand(self, 0)?, operand(self, 1)?);
                let scc = inst.read(Reg::Scc).ok_or(WHY)?;
                let Val::Bit(s) = self.get(scc)? else {
                    return Err(WHY);
                };
                self.s.m.select(c, s, a, b)
            }
            _ => {
                let (a, b) = (operand(self, 0)?, operand(self, 1)?);
                let not = |l: &mut Self, x: V| l.s.m.bin(c, Bin::Xor, x, ones);
                match base {
                    "s_and" => self.s.m.bin(c, Bin::And, a, b),
                    "s_or" => self.s.m.bin(c, Bin::Or, a, b),
                    "s_xor" => self.s.m.bin(c, Bin::Xor, a, b),
                    "s_andn2" => {
                        let nb = not(self, b);
                        self.s.m.bin(c, Bin::And, a, nb)
                    }
                    "s_orn2" => {
                        let nb = not(self, b);
                        self.s.m.bin(c, Bin::Or, a, nb)
                    }
                    "s_nand" | "s_nor" | "s_xnor" => {
                        let op = match base {
                            "s_nand" => Bin::And,
                            "s_nor" => Bin::Or,
                            _ => Bin::Xor,
                        };
                        let x = self.s.m.bin(c, op, a, b);
                        not(self, x)
                    }
                    _ => return Err(WHY),
                }
            }
        };
        Ok(r)
    }

    /// Whether lane bit `m` is the same in every lane that enters IR block `b`: it depends,
    /// beyond what those lanes have in common, only on SCC values and on compares of
    /// scalars and constants (`v_cmp` without a VGPR operand).
    pub(super) fn same_bit_where(&self, m: Bool, b: usize) -> bool {
        let p = self.x.p;
        let uniform_compare = |v: Value| {
            p.blocks.iter().flat_map(|bl| &bl.insts).find(|i| i.writes.iter().any(|w| w.1 == v)).is_some_and(|i| {
                let Fields::Valu(f) = &i.fields else {
                    return false;
                };
                i.name().starts_with("v_cmp_")
                    && f.dpp.is_none()
                    && f.sdwa.is_none()
                    && f.src.iter().all(|o| !matches!(o, Operand::Vector { .. } | Operand::Attr { .. }))
                    && !i.reads.iter().any(|r| matches!(r.0, Reg::V(_)))
            })
        };
        let same = |a: Atom| match a {
            Atom::Uniform(_) => true,
            Atom::Lane(v) => uniform_compare(v),
            _ => false,
        };
        let Some(&r) = self.x.st.reach.get(b) else {
            return false;
        };
        self.x.st.bools.uniform_within(m, r, &same)
    }

    /// A sampler that the join `block` picks per predecessor among static samplers (constant
    /// words) and maybe the sampler heap: the heap index picked (0 where a constant is;
    /// `None` without heap choices), and per distinct constant its words and whether it was
    /// picked.
    #[allow(clippy::type_complexity)]
    pub(super) fn sampler_phi(
        &mut self,
        block: usize,
        args: &[Source],
    ) -> Result<(Option<V>, Vec<(Vec<u32>, V)>), Why> {
        const WHY: Why = "a descriptor chosen by control flow";
        let p = self.x.p;
        // Per predecessor taken: (where it leaves, heap index or constant number).
        let mut picks: Vec<(usize, Result<V, usize>)> = Vec::new();
        let mut constants: Vec<Vec<u32>> = Vec::new();
        for (&q, arg) in p.blocks[block].preds.iter().zip(args) {
            if self.block[q].is_none() {
                continue;
            }
            let tail = self.tail[q].ok_or(WHY)?;
            let at = self.edges.get(&(q, block)).copied().unwrap_or(tail);
            let pick = match arg {
                Source::Loaded { load, first } => {
                    let here = std::mem::replace(&mut self.cur, at);
                    let index = self.heap_index(*load, *first, true);
                    self.cur = here;
                    Ok(index?)
                }
                Source::Constant(w) => Err(match constants.iter().position(|k| k == w) {
                    Some(n) => n,
                    None => {
                        constants.push(w.clone());
                        constants.len() - 1
                    }
                }),
                _ => return Err(WHY),
            };
            picks.push((at, pick));
        }
        let join = self.block[block].ok_or(WHY)?;
        let index = if picks.iter().any(|p| p.1.is_ok()) {
            let zero = self.s.m.i32(0);
            let incoming = picks.iter().map(|&(at, p)| (p.unwrap_or(zero), at)).collect();
            let phi = self.s.m.phi(join, self.s.t.i32);
            self.s.m.set_phi(phi, incoming);
            Some(phi)
        } else {
            None
        };
        let mut out = Vec::new();
        for (n, words) in constants.into_iter().enumerate() {
            let incoming = picks
                .iter()
                .map(|&(at, p)| (self.s.m.bool(p == Err(n)), at))
                .collect();
            let phi = self.s.m.phi(join, self.s.t.i1);
            self.s.m.set_phi(phi, incoming);
            out.push((words, phi));
        }
        if out.is_empty() {
            return Err(WHY);
        }
        Ok((index, out))
    }

    /// Dword `k` of what the scalar load at `load` reads from a view heap
    /// (a table or the resource heap), as the console descriptor holds it:
    /// read from the host's descriptor-words table
    /// ([`super::super::shader::SLOT_WORDS`]) at the dword's heap address, in the
    /// current block.
    pub(super) fn table_word(&mut self, load: Site, k: u32) -> Result<V, Why> {
        use super::super::shader::{SLOT_STRIDES_COUNT, SLOT_WORDS};
        use super::super::words::WORDS;
        let a = *self
            .scalar
            .get(&load)
            .ok_or("an untracked descriptor load")?;
        match self.x.native.layout.get(a.param).map(|p| p.root) {
            Some(RootType::Table | RootType::ResourceHeap) => {}
            _ => return Err("a descriptor outside the view heap read as data"),
        }
        let li: &Inst = &self.x.p.blocks[load.0].insts[load.1];
        let Fields::Smem {
            base,
            offset,
            soffset,
            ..
        } = &li.fields
        else {
            return Err("a descriptor load");
        };
        let Operand::Scalar { code, .. } = *base else {
            return Err("a descriptor load");
        };
        let c = self.cur;
        let base = li.read(Reg::S(code)).ok_or("a descriptor load")?;
        let mut addr = self.i32_of(base)?;
        let kk = self.s.m.i32((*offset as u32).wrapping_add(4 * k));
        addr = self.s.m.bin(c, Bin::Add, addr, kk);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so = self.operand(li, soffset)?;
            addr = self.s.m.bin(c, Bin::Add, addr, so);
        }
        let c = self.cur;
        let five = self.s.m.i32(5);
        let slot = self.s.m.bin(c, Bin::LShr, addr, five);
        // Inside the table whatever the index: a root view has no bounds.
        let last = self.s.m.i32(SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let (k28, row) = (self.s.m.i32(28), self.s.m.i32(4 * WORDS));
        let within = self.s.m.bin(c, Bin::And, addr, k28);
        let at = self.s.m.bin(c, Bin::Mul, slot, row);
        let at = self.s.m.bin(c, Bin::Add, at, within);
        let h = self.s.root_srv_handle(SLOT_WORDS);
        let (iu, mask, four) = (self.s.m.undef(i32t), self.s.m.i8(1), self.s.m.i32(4));
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, at, iu, mask, four],
        );
        let x = self.s.m.extract(c, r, 0);
        Ok(self.as_int(x))
    }

    /// Whether the scalar load at `load` reads a view heap (a table or the
    /// resource heap), so its dwords are in the descriptor-words table.
    pub(super) fn in_view_heap(&self, load: Site) -> bool {
        self.scalar
            .get(&load)
            .and_then(|a| self.x.native.layout.get(a.param))
            .is_some_and(|p| matches!(p.root, RootType::Table | RootType::ResourceHeap))
    }

    /// Whether an instruction or a phi reads `v` (dwords of a descriptor
    /// load nothing reads need no table read).
    pub(super) fn is_read(&mut self, v: Value) -> bool {
        let p = self.x.p;
        self.read_values
            .get_or_insert_with(|| {
                p.blocks
                    .iter()
                    .flat_map(|b| {
                        b.insts
                            .iter()
                            .flat_map(|i| i.reads.iter().map(|r| r.1))
                            .chain(b.phis.iter().flat_map(|ph| ph.args.iter().copied()))
                    })
                    .collect()
            })
            .contains(&v)
    }

    /// Geometry: an LDS read takes input vertex data, an LDS write stores
    /// output vertex data (`io::Geometry`).
    pub(super) fn gs_lds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            offset0,
            offset1,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        let guard = self.guard(b, i)?;
        if name.starts_with("ds_write") {
            if guard.is_some() {
                return Err("a geometry output some lanes write");
            }
            let slots = self
                .x
                .io
                .geometry
                .as_ref()
                .and_then(|g| g.writes.iter().find(|w| w.0 == (b, i)))
                .map(|w| w.1.clone())
                .ok_or("a geometry output write I/O raising did not see")?;
            for (slot, value) in slots {
                let (row, ch) = (slot / 4, (slot % 4) as u8);
                // (a dword no output register has is not sent)
                let Some(id) = self.s.outputs.iter().position(|o| {
                    o.row == Some(row) && ch >= o.col && ch < o.col + o.cols
                }) else {
                    continue;
                };
                let col = ch - self.s.outputs[id].col;
                let x = self.i32_of(value)?;
                self.s.outputs[id].usage |= 1 << col;
                let (suffix, x) = match self.s.outputs[id].comp {
                    9 => (
                        ".f32",
                        match self.floats.get(&value) {
                            Some(&f) => f,
                            None => self.as_float(x),
                        },
                    ),
                    _ => (".i32", x),
                };
                let args = [self.s.m.i32(id as u32), self.s.m.i32(0), self.s.m.i8(col), x];
                let void = self.s.t.void;
                self.s.op(self.cur, &format!("storeOutput{suffix}"), Attr::NoUnwind, void, 5, &args);
            }
            return Ok(());
        }
        let width = match name.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        let elements: Vec<u32> = match name {
            "ds_read_b32" | "ds_read_b64" | "ds_read_b96" | "ds_read_b128" => {
                vec![u32::from(*offset0) | u32::from(*offset1) << 8]
            }
            "ds_read2_b32" | "ds_read2_b64" | "ds_read2st64_b32" | "ds_read2st64_b64" => {
                let scale = 4 * width * if name.contains("st64") { 64 } else { 1 };
                vec![u32::from(*offset0) * scale, u32::from(*offset1) * scale]
            }
            _ => return Err("an LDS access of a geometry program other than a dword read or write"),
        };
        let reg = match dst {
            Some(Operand::Vector { reg, .. }) => *reg,
            _ => return Err("an LDS read result"),
        };
        let a = self.vgprs(inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
        let mut n = 0;
        for off in elements {
            for k in 0..width {
                let c = self.cur;
                let o = self.s.m.i32(off + 4 * k);
                let at = self.s.m.bin(c, Bin::Add, a, o);
                let x = self.es_input(at);
                self.write(inst, Reg::V(reg + n), x, guard);
                n += 1;
            }
        }
        Ok(())
    }

    /// Geometry: the input dword at LDS byte address `at`: vertex `at >> 14`,
    /// dword `4 * register + component` of it ([`crate::io::ES_VERTEX_SPACING`]);
    /// 0 for a dword the input signature has not.
    pub(super) fn es_input(&mut self, at: V) -> V {
        let c = self.cur;
        let spacing = crate::io::ES_VERTEX_SPACING;
        let shift = self.s.m.i32(2 + spacing.trailing_zeros());
        let vertex = self.s.m.bin(c, Bin::LShr, at, shift);
        let two = self.s.m.i32(2);
        let dword = self.s.m.bin(c, Bin::LShr, at, two);
        let mask = self.s.m.i32(spacing - 1);
        let dword = self.s.m.bin(c, Bin::And, dword, mask);
        let mut x = self.s.m.i32(0);
        for v in 0..3u32 {
            let k = self.s.m.i32(v);
            let here = self.s.m.cmp(c, pred::EQ, vertex, k);
            for id in 0..self.s.inputs.len() {
                let e = &self.s.inputs[id];
                let Some(row) = e.row else { continue };
                let (first, cols, float) = (e.col, e.cols, e.comp == 9);
                for col in 0..cols {
                    let slot = self.s.m.i32(4 * row + u32::from(first + col));
                    let is = self.s.m.cmp(c, pred::EQ, dword, slot);
                    let is = self.s.m.bin(c, Bin::And, here, is);
                    let (name, ty) = if float {
                        ("loadInput.f32", self.s.t.f32)
                    } else {
                        ("loadInput.i32", self.s.t.i32)
                    };
                    let args = [self.s.m.i32(id as u32), self.s.m.i32(0), self.s.m.i8(col), k];
                    let loaded = self.s.op(c, name, Attr::ReadNone, ty, 4, &args);
                    let loaded = if float { self.as_int(loaded) } else { loaded };
                    self.s.inputs[id].usage |= 1 << col;
                    x = self.s.m.select(c, is, loaded, x);
                }
            }
        }
        x
    }

    /// Geometry: a GS emit or cut message (`io::Geometry::messages`), for
    /// every lane at once; other messages (GS_DONE) do nothing.
    pub(super) fn gs_message(&mut self, b: usize, i: usize) -> Result<(), Why> {
        let Some(m) = self
            .x
            .io
            .geometry
            .as_ref()
            .and_then(|g| g.messages.iter().find(|m| m.0 == (b, i)))
            .map(|m| m.1)
        else {
            return Ok(());
        };
        // The message counts a vertex for the lanes in EXEC; the host emits
        // per thread, so the block must be one every lane runs.
        if !all_lane_blocks(self.x.st).is_some_and(|all| all.get(b).copied().unwrap_or(false)) {
            return Err("a geometry emit some lanes skip");
        }
        let stream = self.s.m.i8(0);
        let void = self.s.t.void;
        let (name, opcode) = match m {
            crate::io::GsMessage::Emit => ("emitStream", 97),
            crate::io::GsMessage::Cut => ("cutStream", 98),
            crate::io::GsMessage::EmitCut => ("emitThenCutStream", 99),
        };
        self.s.op(self.cur, name, Attr::NoUnwind, void, opcode, &[stream]);
        Ok(())
    }
}
