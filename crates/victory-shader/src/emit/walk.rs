//! RT-HW-2: which ray-tracing node tests are a traversal loop's, so that
//! the loop's search can run on the host's RT cores (docs/rt-hardware-path.md).
//!
//! The console's ray tracing is one instruction, a node test
//! (`image_bvh_intersect_ray`, `intersect.rs`); the walk around it (a
//! stack, the nearest-hit bookkeeping, instance levels) is the title's
//! own code. A **traversal loop** here is a natural loop holding a node
//! test whose node pointer comes, by data flow inside the loop, from that
//! test's own results: through registers, phis, or the loop's LDS stores
//! (a stack in shared memory). That property is what the hardware answer
//! (`Lower::bvh_hardware`) relies on: the loop walks to the nodes the test
//! names, and to no others it could not have found itself.
//!
//! The answer does not rewrite the loop. Each test in a recognised loop is
//! answered from one inline `RayQuery` of the host structure, as if the
//! title's structure held one triangle under its root: the triangle the
//! RT cores found (the box at the root names it, nearest first; the
//! triangle test returns its distance and barycentrics; every other box
//! returns no children). The title's loop then runs two iterations and
//! leaves its own outputs (hit distance, the id it reads from the node,
//! barycentrics, any-hit early outs) as it would have for that hit.
//!
//! A node test that is not in such a loop keeps the ray-tracing-off
//! answer (a miss, #27), never the emulated test.

use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Operand};
use crate::ir::{Program, Reg, Value, idoms, reverse_postorder};

/// What a recognised traversal loop looks like (logged, for the census of
/// the title's trace programs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Walk {
    /// Byte offset of the loop header's first instruction.
    pub header: usize,
    /// Blocks of the loop.
    pub blocks: usize,
    /// Node tests in the loop (this one included).
    pub tests: usize,
    /// LDS accesses in the loop (a stack in shared memory).
    pub lds: usize,
    /// Memory loads in the loop besides the node tests (buffer, flat,
    /// global and scalar loads: node data, instance transforms, parent
    /// links).
    pub loads: usize,
    /// Whether the node pointer reaches back to the test's results through
    /// the loop's LDS stores (else through registers only).
    pub stacked: bool,
    /// Whether the ray's origin and direction are the same in every
    /// iteration (one level; a two-level walk moves the ray into an
    /// instance's space inside the loop).
    pub ray_invariant: bool,
    /// Whether the ray's extent is the same in every iteration (else it
    /// is carried: the walk cuts it to the nearest hit so far).
    pub extent_invariant: bool,
}

impl std::fmt::Display for Walk {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "loop at {:#x}: {} blocks, {} node tests, {} LDS ops ({}), {} loads, ray {}, extent {}",
            self.header,
            self.blocks,
            self.tests,
            self.lds,
            if self.stacked { "stack" } else { "no stack" },
            self.loads,
            if self.ray_invariant { "invariant" } else { "changes" },
            if self.extent_invariant { "invariant" } else { "carried" },
        )
    }
}

/// Whether the node test at `site` (block, instruction) is a traversal
/// loop's ([`Walk`]), or why not.
pub(crate) fn recognise(p: &Program, site: (usize, usize)) -> Result<Walk, &'static str> {
    let (b, i) = site;
    let inst = &p.blocks[b].insts[i];
    let Fields::Image { data, addr, .. } = &inst.fields else {
        return Err("not a node test");
    };
    let wide = inst.name() == "image_bvh64_intersect_ray";
    let mut regs = Vec::new();
    for a in addr {
        if let Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    if regs.len() != if wide { 12 } else { 11 } {
        return Err("a node test's operands");
    }
    let Operand::Vector { reg: dst, .. } = *data else {
        return Err("a node test's result");
    };
    let read = |r: u8| inst.read(Reg::V(r)).ok_or("an unread node test operand");
    let pointer = read(regs[0])?;
    let first_ray = 1 + usize::from(wide);
    let extent = read(regs[first_ray])?;
    let ray: Vec<Value> = regs[first_ray + 1..first_ray + 7]
        .iter()
        .map(|&r| read(r))
        .collect::<Result<_, _>>()?;
    let results: HashSet<Value> = (0..4u8)
        .filter_map(|k| inst.write(Reg::V(dst + k)))
        .collect();
    if results.len() != 4 {
        return Err("a node test's result");
    }

    let (header, body) = innermost_loop(p, b).ok_or("the node test is not in a loop")?;

    // Where each value is made: (block, Some(instruction) or None for a phi).
    let mut def: HashMap<Value, (usize, Option<usize>)> = HashMap::new();
    for (bb, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            def.insert(phi.value, (bb, None));
        }
        for (ii, x) in block.insts.iter().enumerate() {
            for &(_, v) in &x.writes {
                def.insert(v, (bb, Some(ii)));
            }
        }
    }
    let inside = |v: Value| def.get(&v).is_some_and(|d| body.contains(&d.0));

    let (mut tests, mut lds, mut loads) = (0, 0, 0);
    let mut stores = Vec::new();
    for &bb in &body {
        for x in &p.blocks[bb].insts {
            let name = x.name();
            match &x.fields {
                Fields::Image { .. } if name.starts_with("image_bvh") => tests += 1,
                Fields::Ds { .. } => {
                    lds += 1;
                    if !name.starts_with("ds_read") && !name.starts_with("ds_load") {
                        stores.push(x);
                    }
                }
                Fields::Buffer { .. } | Fields::Flat { .. } | Fields::Smem { .. } | Fields::Image { .. }
                    if name.contains("load") =>
                {
                    loads += 1;
                }
                _ => {}
            }
        }
    }

    // Back from the node pointer, inside the loop: does it come from the
    // test's results?
    let mut seen = HashSet::new();
    let mut work = vec![pointer];
    let mut through_lds = false;
    let mut lds_followed = false;
    let mut found = false;
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if results.contains(&v) {
            found = true;
            break;
        }
        let Some(&(bb, at)) = def.get(&v) else { continue };
        if !body.contains(&bb) {
            continue;
        }
        match at {
            None => {
                let phi = p.blocks[bb].phis.iter().find(|f| f.value == v).expect("a phi");
                work.extend(&phi.args);
            }
            Some(ii) => {
                let x = &p.blocks[bb].insts[ii];
                let name = x.name();
                if matches!(x.fields, Fields::Ds { .. })
                    && (name.starts_with("ds_read") || name.starts_with("ds_load"))
                {
                    // From the stack: what the loop stores to LDS.
                    through_lds = true;
                    if !lds_followed {
                        lds_followed = true;
                        for s in &stores {
                            work.extend(s.reads.iter().map(|r| r.1));
                        }
                    }
                    continue;
                }
                if name.starts_with("image_bvh") {
                    // Another node test of the loop (an unrolled walk):
                    // from what it was given.
                    work.extend(x.reads.iter().filter(|r| !is_exec(r.0)).map(|r| r.1));
                    continue;
                }
                if matches!(x.fields, Fields::Image { .. } | Fields::Buffer { .. } | Fields::Flat { .. } | Fields::Smem { .. })
                {
                    // From memory (node data, parent links): not the walk
                    // this answer is for.
                    continue;
                }
                work.extend(x.reads.iter().filter(|r| !is_exec(r.0)).map(|r| r.1));
            }
        }
    }
    if !found {
        return Err("the node pointer does not come from the test's results");
    }
    Ok(Walk {
        header: p.blocks[header].offset,
        blocks: body.len(),
        tests,
        lds,
        loads,
        stacked: through_lds,
        ray_invariant: ray.iter().all(|&v| !inside(v)),
        extent_invariant: !inside(extent),
    })
}

fn is_exec(r: Reg) -> bool {
    matches!(r, Reg::S(c) if c == crate::ir::EXEC || c == crate::ir::EXEC + 1)
}

/// The header and blocks of the innermost natural loop holding block `b`
/// (the control flow is reducible: every edge back in reverse postorder is
/// a back edge), or `None`.
fn innermost_loop(p: &Program, b: usize) -> Option<(usize, HashSet<usize>)> {
    let order = reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (n, &x) in order.iter().enumerate() {
        index[x] = n;
    }
    if index[b] == usize::MAX {
        return None;
    }
    let idom = idoms(&p.blocks, &order, &index);
    let dominates = |h: usize, mut x: usize| loop {
        if x == h {
            return true;
        }
        if idom[x] == x || idom[x] == usize::MAX {
            return false;
        }
        x = idom[x];
    };
    // Loops by header: the blocks of all its back edges' loops.
    let mut loops: HashMap<usize, HashSet<usize>> = HashMap::new();
    for &q in &order {
        for h in p.blocks[q].exit.successors() {
            if index[h] > index[q] || !dominates(h, q) {
                continue;
            }
            let body = loops.entry(h).or_insert_with(|| HashSet::from([h]));
            let mut work = vec![q];
            while let Some(x) = work.pop() {
                if body.insert(x) {
                    work.extend(p.blocks[x].preds.iter().filter(|&&y| index[y] != usize::MAX));
                }
            }
        }
    }
    loops
        .into_iter()
        .filter(|(_, body)| body.contains(&b))
        .min_by_key(|(_, body)| body.len())
}
