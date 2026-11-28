//! Reading a structure in the console's node format back out of memory:
//! the triangles and instances a host structure (a DXR BLAS or TLAS) is
//! built from (docs/rt-hardware-path.md, RT-HW-1).
//!
//! The title's structures lie in its memory in the format of
//! `victory_shader::bvh` (box nodes of four children, triangle nodes of
//! five vertices, instance nodes). [`decode`] walks one from its root and
//! returns every triangle it reaches with the exact vertices the node test
//! reads, in the input triangle's order (`bvh::triangle_vertices`: the vertex neither
//! barycentric weighs, then I's, then J's), so a host triangle built from
//! them reports the barycentrics the title's walk computes. With each
//! triangle comes its node pointer and the node's id dword (byte 60): the
//! side table that maps a host primitive back to the console node, whose
//! own bytes (the title's data in unused vertex slots) a program still
//! reads from title memory after its walk.
//!
//! The walk checks what it reads, so that memory that only looks like a
//! structure is refused rather than built: every node inside the given
//! range, no node reached twice, the boxes of present children finite and
//! not inverted, vertices finite. Children that do not fit their parent's
//! box are counted ([`Decoded::loose`]), not refused: a structure
//! refitted with rounding may poke out by a little.
//!
//! [`find`] looks for a structure at an address the title hands its
//! builder: the root is not given there. It tries the places a root is
//! put (past a 128-byte header, or at the address itself) and, when the
//! first two dwords point a little further on (a header that names the
//! structure's own address), there too.
//!
//! # Instance nodes
//!
//! Kind 6 is not read by the node test; its layout is the title's
//! builder's. Assumed here (the layout of the open-source ray-tracing
//! library of this GPU family, which the builder's stage names follow), as
//! dwords of a 128-byte node: 0-11 world to object (3x4, rows), 12 the
//! instance id (24 bits) and mask (8), 13 the hit-group offset (24) and
//! flags (8), 14-15 the bottom-level structure's address (low dword, then
//! bits 32-39 in the low byte), 16 the instance's index, 17 the bottom
//! level's root pointer, 20-31 object to world. [`InstanceNode::agrees`]
//! says whether the two transforms are each other's inverse, which a
//! wrong guess at the layout would not give; the host side logs it.

use std::collections::HashSet;
use std::ops::Range;

use victory_shader::bvh::{NONE, boxes16, boxes32, children, kind, triangle_vertices};

/// A node's size in bytes (a 32-bit box node and an instance node take
/// two).
pub const NODE: u64 = 64;

/// Where the node `pointer` names lies past its structure's base.
pub fn node_offset(pointer: u64) -> u64 {
    (pointer >> 3) << 6
}

/// The pointer of a node of `kind` at `offset` bytes past the base.
pub fn pointer_at(offset: u64, kind: u32) -> u64 {
    (offset >> 6) << 3 | u64::from(kind & 7)
}

/// One triangle the walk reached.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Leaf {
    /// The input triangle's vertices (see the module).
    pub vertices: [[f32; 3]; 3],
    /// Its pointer (node and triangle 0-3 in the low bits).
    pub pointer: u64,
    /// The node's id dword (byte 60).
    pub id: u32,
}

/// An instance node the walk reached: its 32 dwords (see the module).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstanceNode {
    pub pointer: u64,
    pub words: [u32; 32],
}

impl InstanceNode {
    pub fn instance_id(&self) -> u32 {
        self.words[12] & 0xff_ffff
    }
    pub fn mask(&self) -> u8 {
        (self.words[12] >> 24) as u8
    }
    pub fn hit_group(&self) -> u32 {
        self.words[13] & 0xff_ffff
    }
    pub fn flags(&self) -> u32 {
        self.words[13] >> 24
    }
    /// The bottom-level structure's address (its base).
    pub fn structure(&self) -> u64 {
        u64::from(self.words[15] & 0xff) << 32 | u64::from(self.words[14])
    }
    /// The bottom level's root pointer, as the node gives it.
    pub fn root(&self) -> u64 {
        u64::from(self.words[17])
    }
    pub fn world_to_object(&self) -> [f32; 12] {
        std::array::from_fn(|k| f32::from_bits(self.words[k]))
    }
    pub fn object_to_world(&self) -> [f32; 12] {
        std::array::from_fn(|k| f32::from_bits(self.words[20 + k]))
    }
    /// Whether the two transforms are each other's inverse (to 1e-3 of
    /// their scale): the check on the assumed layout.
    pub fn agrees(&self) -> bool {
        let (a, b) = (self.object_to_world(), self.world_to_object());
        if a.iter().chain(&b).any(|x| !x.is_finite()) {
            return false;
        }
        // (a * b), both affine 3x4: rotation parts multiplied, then the
        // translation a.r * b.t + a.t.
        let scale = a.iter().chain(&b).fold(1f32, |m, x| m.max(x.abs()));
        let tol = 1e-3 * scale * scale;
        for r in 0..3 {
            for c in 0..4 {
                let mut x: f32 = (0..3).map(|k| a[4 * r + k] * b[4 * k + c]).sum();
                if c == 3 {
                    x += a[4 * r + 3];
                }
                let want = if r == c { 1.0 } else { 0.0 };
                if (x - want).abs() > tol {
                    return false;
                }
            }
        }
        true
    }
}

/// What a walk found.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Decoded {
    pub leaves: Vec<Leaf>,
    pub instances: Vec<InstanceNode>,
    /// Procedural primitives (kind 7): counted, not read.
    pub procedural: usize,
    pub boxes16: usize,
    pub boxes32: usize,
    /// The deepest node's depth (the root's is 1).
    pub depth: usize,
    /// The union of the root's children's boxes (a box root).
    pub root_box: Option<[f32; 6]>,
    /// Children (a box, or a triangle's vertices) outside their parent's
    /// box by more than its rounding.
    pub loose: usize,
}

impl Decoded {
    /// The bounds of every leaf's vertices.
    pub fn bounds(&self) -> Option<[f32; 6]> {
        let mut b: Option<[f32; 6]> = None;
        for v in self.leaves.iter().flat_map(|l| l.vertices.iter()) {
            let x = b.get_or_insert([v[0], v[1], v[2], v[0], v[1], v[2]]);
            for a in 0..3 {
                x[a] = x[a].min(v[a]);
                x[3 + a] = x[3 + a].max(v[a]);
            }
        }
        b
    }

    /// A hash of what a host structure is built from (leaves' vertices,
    /// pointers and ids; instance nodes), to see a structure change.
    pub fn content_hash(&self) -> u64 {
        // FNV-1a over the dwords.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut eat = |w: u32| {
            for b in w.to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
            }
        };
        for l in &self.leaves {
            l.vertices.iter().flatten().for_each(|x| eat(x.to_bits()));
            eat(l.pointer as u32);
            eat(l.id);
        }
        for i in &self.instances {
            i.words.iter().for_each(|&w| eat(w));
        }
        eat(self.procedural as u32);
        h
    }

    /// Nodes reached.
    pub fn nodes(&self) -> usize {
        self.boxes16 + self.boxes32 + self.leaves.len() + self.instances.len() + self.procedural
    }
}

/// Why memory is not a structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    /// A node outside the range.
    Outside { pointer: u64 },
    /// A node's memory could not be read.
    Unreadable { pointer: u64 },
    /// A node reached twice (a cycle, or memory that is not a tree).
    Repeated { pointer: u64 },
    /// A present child's box is not finite or is inverted.
    BadBox { pointer: u64 },
    /// A triangle's vertex is not finite.
    BadTriangle { pointer: u64 },
    /// More nodes than [`Limits::nodes`].
    TooMany,
    /// Deeper than [`Limits::depth`].
    TooDeep,
    /// No leaf (triangle, instance or procedural) at all.
    Empty,
}

/// How far a walk goes before it gives up.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub nodes: usize,
    pub depth: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            nodes: 1 << 22,
            depth: 64,
        }
    }
}

/// Whether `inner` (minimum x y z, maximum x y z) lies in `outer`, give or
/// take a 16-bit float's rounding of `outer`.
fn inside(inner: &[f32; 6], outer: &[f32; 6]) -> bool {
    (0..3).all(|a| {
        let (lo, hi) = (outer[a], outer[3 + a]);
        let tol = (lo.abs().max(hi.abs())) * (1.0 / 1024.0) + (hi - lo) * 1e-4 + 1e-6;
        inner[a] >= lo - tol && inner[3 + a] <= hi + tol
    })
}

fn good_box(b: &[f32; 6]) -> bool {
    b.iter().all(|x| x.is_finite()) && (0..3).all(|a| b[a] <= b[3 + a])
}

fn triangle_box(v: &[[f32; 3]; 3]) -> [f32; 6] {
    std::array::from_fn(|k| {
        let a = k % 3;
        let pick = |x: f32, y: f32| if k < 3 { x.min(y) } else { x.max(y) };
        pick(pick(v[0][a], v[1][a]), v[2][a])
    })
}

/// Walks the structure whose node pointers are relative to `base` from the
/// node `root`, reading nodes with `read(address, words)` (false: the
/// memory is not there); every node must lie in `range` (byte addresses).
pub fn decode(
    read: &mut dyn FnMut(u64, &mut [u32]) -> bool,
    base: u64,
    root: u64,
    range: Range<u64>,
    limits: Limits,
) -> Result<Decoded, DecodeError> {
    let mut d = Decoded::default();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut boxes_seen: HashSet<u64> = HashSet::new();
    // (pointer, depth, the parent's box for this child)
    let mut stack: Vec<(u64, usize, Option<[f32; 6]>)> = vec![(root, 1, None)];
    let mut words = [0u32; 32];
    while let Some((pointer, depth, parent)) = stack.pop() {
        if depth > limits.depth {
            return Err(DecodeError::TooDeep);
        }
        if d.nodes() >= limits.nodes {
            return Err(DecodeError::TooMany);
        }
        if !seen.insert(pointer) {
            return Err(DecodeError::Repeated { pointer });
        }
        d.depth = d.depth.max(depth);
        let k = kind(pointer);
        let size = match k {
            0..=4 => 16,
            5 | 6 => 32,
            _ => 0,
        };
        if k == 7 {
            d.procedural += 1;
            continue;
        }
        let address = base.wrapping_add(node_offset(pointer));
        let end = address.saturating_add(4 * size as u64);
        if address < range.start || end > range.end || address < base {
            return Err(DecodeError::Outside { pointer });
        }
        let w = &mut words[..size];
        if !read(address, w) {
            return Err(DecodeError::Unreadable { pointer });
        }
        let mut node = [0u32; 28];
        let n = size.min(28);
        node[..n].copy_from_slice(&w[..n]);
        match k {
            4 | 5 => {
                if !boxes_seen.insert(address) {
                    return Err(DecodeError::Repeated { pointer });
                }
                let boxes = if k == 4 {
                    d.boxes16 += 1;
                    boxes16(&node)
                } else {
                    d.boxes32 += 1;
                    boxes32(&node)
                };
                let mut union: Option<[f32; 6]> = None;
                for (c, b) in children(&node).into_iter().zip(boxes) {
                    if c == NONE {
                        continue;
                    }
                    if !good_box(&b) {
                        return Err(DecodeError::BadBox { pointer });
                    }
                    if parent.is_some_and(|p| !inside(&b, &p)) {
                        d.loose += 1;
                    }
                    let u = union.get_or_insert(b);
                    for a in 0..3 {
                        u[a] = u[a].min(b[a]);
                        u[3 + a] = u[3 + a].max(b[3 + a]);
                    }
                    stack.push((u64::from(c), depth + 1, Some(b)));
                }
                if depth == 1 {
                    d.root_box = union;
                }
            }
            0..=3 => {
                let vertices = triangle_vertices(&node, k);
                if vertices.iter().flatten().any(|x| !x.is_finite()) {
                    return Err(DecodeError::BadTriangle { pointer });
                }
                if parent.is_some_and(|p| !inside(&triangle_box(&vertices), &p)) {
                    d.loose += 1;
                }
                d.leaves.push(Leaf {
                    vertices,
                    pointer,
                    id: node[15],
                });
            }
            _ => {
                let mut i = InstanceNode {
                    pointer,
                    words: [0; 32],
                };
                i.words.copy_from_slice(&words);
                d.instances.push(i);
            }
        }
    }
    if d.leaves.is_empty() && d.instances.is_empty() && d.procedural == 0 {
        return Err(DecodeError::Empty);
    }
    Ok(d)
}

/// A structure found at an address: the base its pointers are relative
/// to, its root's pointer, and what it holds.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    pub base: u64,
    pub root: u64,
    pub decoded: Decoded,
}

/// The header before the root, where a root is put past one.
pub const HEADER: u64 = 128;

/// Looks for a structure at `address` (see the module), all of it inside
/// `range`: bases `address` and, when the first two dwords there are an
/// address a little past it (up to 64 KiB, 64-byte aligned), that one; at
/// each, the root past the [`HEADER`] or at the base itself, as a 32-bit
/// or a 16-bit box node. Also accepted: a box root whose children fit
/// their boxes ([`Decoded::loose`] at most one in a hundred nodes). The
/// first that decodes is the answer, and `tried` how many were tried.
pub fn find(
    read: &mut dyn FnMut(u64, &mut [u32]) -> bool,
    address: u64,
    range: Range<u64>,
    limits: Limits,
) -> Option<Found> {
    let mut bases = vec![address];
    let mut head = [0u32; 2];
    if read(address, &mut head) {
        let named = u64::from(head[1] & 0xff) << 32 | u64::from(head[0]);
        if named > address && named - address <= 1 << 16 && named % NODE == 0 {
            bases.push(named);
        }
    }
    for base in bases {
        for offset in [HEADER, 0] {
            for k in [5, 4] {
                let root = pointer_at(offset, k);
                let Ok(decoded) = decode(read, base, root, range.clone(), limits) else {
                    continue;
                };
                if decoded.loose * 100 > decoded.nodes() {
                    continue;
                }
                return Some(Found {
                    base,
                    root,
                    decoded,
                });
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::bvh::reference::{Random, Structure, random_triangles};

    /// Reads from `words` placed at byte address `at`.
    fn reader(words: &[u32], at: u64) -> impl FnMut(u64, &mut [u32]) -> bool + '_ {
        move |address, out| {
            let Some(first) = address.checked_sub(at) else {
                return false;
            };
            if !first.is_multiple_of(4) {
                return false;
            }
            let first = (first / 4) as usize;
            match words.get(first..first + out.len()) {
                Some(w) => {
                    out.copy_from_slice(w);
                    true
                }
                None => false,
            }
        }
    }

    fn range(words: &[u32], at: u64) -> Range<u64> {
        at..at + 4 * words.len() as u64
    }

    #[test]
    fn a_reference_structure_decodes_to_its_triangles() {
        let mut r = Random::new(11);
        let triangles = random_triangles(&mut r, 300);
        let s = Structure::build(&triangles);
        let at = 0x10_0000;
        let d = decode(
            &mut reader(&s.words, at),
            at,
            s.root,
            range(&s.words, at),
            Limits::default(),
        )
        .expect("decodes");
        assert_eq!(d.leaves.len(), triangles.len());
        assert_eq!(d.loose, 0);
        assert!(d.instances.is_empty());
        // Every input triangle once, vertices in its own order.
        let mut left: Vec<_> = triangles.clone();
        for l in &d.leaves {
            assert_eq!(l.id, 1 | 2 << 2);
            let i = left
                .iter()
                .position(|t| *t == l.vertices)
                .expect("an input triangle");
            left.swap_remove(i);
        }
        assert!(left.is_empty());
        // The bounds of the triangles fit the root's box.
        let (b, root) = (d.bounds().unwrap(), d.root_box.unwrap());
        assert!(inside(&b, &root), "{b:?} {root:?}");
        assert!(d.boxes32 > 0 && d.boxes16 == 0 && d.depth > 2);
    }

    #[test]
    fn find_takes_the_root_past_a_header_that_names_its_structure() {
        let mut r = Random::new(5);
        let triangles = random_triangles(&mut r, 40);
        let s = Structure::build(&triangles);
        // The reference structure's pointers are relative to its first
        // node; put it HEADER bytes past a base, and the base 256 bytes
        // past the address handed over, whose first two dwords name it.
        let address: u64 = 0x2_0000_4000;
        let base = address + 256;
        let mut words = vec![0u32; (256 + HEADER as usize) / 4];
        words[0] = base as u32;
        words[1] = (base >> 32) as u32;
        // Relocate: every node of the reference shifts by HEADER bytes, so
        // shift the pointers in its box nodes by HEADER / 8 units.
        let shift = |p: u32| {
            if p == NONE {
                p
            } else {
                p + ((HEADER / NODE) << 3) as u32
            }
        };
        let mut body = s.words.clone();
        let mut stack = vec![s.root];
        while let Some(p) = stack.pop() {
            if matches!(kind(p), 4 | 5) {
                let at = (node_offset(p) / 4) as usize;
                for c in 0..4 {
                    let child = body[at + c];
                    if child != NONE {
                        stack.push(u64::from(child));
                        body[at + c] = shift(child);
                    }
                }
            }
        }
        words.extend(body);
        let found = find(
            &mut reader(&words, address),
            address,
            range(&words, address),
            Limits::default(),
        )
        .expect("found");
        assert_eq!(found.base, base);
        assert_eq!(found.root, pointer_at(HEADER, 5));
        assert_eq!(found.decoded.leaves.len(), triangles.len());
    }

    #[test]
    fn memory_that_is_no_structure_is_refused() {
        // Zeros: a box whose four children are one and the same pointer.
        let zeros = vec![0u32; 1024];
        assert!(
            find(
                &mut reader(&zeros, 0x1000),
                0x1000,
                range(&zeros, 0x1000),
                Limits::default()
            )
            .is_none()
        );
        let mut r = Random::new(3);
        let s = Structure::build(&random_triangles(&mut r, 20));
        let at = 0x4000;
        let rg = range(&s.words, at);
        let root_at = (node_offset(s.root) / 4) as usize;
        // A child pointing back at the root.
        let mut cycle = s.words.clone();
        cycle[root_at + 1] = s.root as u32;
        let e = decode(
            &mut reader(&cycle, at),
            at,
            s.root,
            rg.clone(),
            Limits::default(),
        );
        assert!(matches!(e, Err(DecodeError::Repeated { .. })), "{e:?}");
        // A child outside the memory.
        let mut out = s.words.clone();
        out[root_at] = 0x7fff_fff5;
        let e = decode(
            &mut reader(&out, at),
            at,
            s.root,
            rg.clone(),
            Limits::default(),
        );
        assert!(matches!(e, Err(DecodeError::Outside { .. })), "{e:?}");
        // A present child with a NaN box.
        let mut nan = s.words.clone();
        nan[root_at + 4] = f32::NAN.to_bits();
        let e = decode(
            &mut reader(&nan, at),
            at,
            s.root,
            rg.clone(),
            Limits::default(),
        );
        assert!(matches!(e, Err(DecodeError::BadBox { .. })), "{e:?}");
        // A root box with no children.
        let mut empty = s.words.clone();
        empty[root_at..root_at + 4].fill(NONE);
        let e = decode(
            &mut reader(&empty, at),
            at,
            s.root,
            rg.clone(),
            Limits::default(),
        );
        assert_eq!(e, Err(DecodeError::Empty));
        // Too shallow a limit.
        let e = decode(
            &mut reader(&s.words, at),
            at,
            s.root,
            rg,
            Limits {
                nodes: 1 << 20,
                depth: 2,
            },
        );
        assert_eq!(e, Err(DecodeError::TooDeep));
    }

    #[test]
    fn a_top_level_node_names_its_bottom_level_and_transforms() {
        // A box root over two instance nodes (our own synthetic data, in
        // the layout the module assumes).
        let mut words = vec![0u32; 16 * 2 + 16 * 4];
        let inst = |words: &mut Vec<u32>, slot: usize, shift: f32, id: u32, wrong: bool| {
            let w = &mut words[16 * slot..16 * slot + 32];
            let otw = [
                1.0, 0.0, 0.0, shift, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0f32,
            ];
            let wto = [
                1.0, 0.0, 0.0, -shift, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0f32,
            ];
            for k in 0..12 {
                w[k] = wto[k].to_bits();
                w[20 + k] = if wrong { wto[k] } else { otw[k] }.to_bits();
            }
            w[12] = id | 0xff << 24;
            w[14] = 0x8000_0000;
            w[15] = 0x12;
            w[17] = 0x15;
        };
        inst(&mut words, 2, 3.0, 7, false);
        inst(&mut words, 4, -1.0, 9, true);
        words[0] = pointer_at(2 * NODE, 6) as u32;
        words[1] = pointer_at(4 * NODE, 6) as u32;
        words[2] = NONE;
        words[3] = NONE;
        for b in 0..2 {
            for (k, x) in [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0f32].iter().enumerate() {
                words[4 + 6 * b + k] = x.to_bits();
            }
        }
        let at = 0x9000;
        let d = decode(
            &mut reader(&words, at),
            at,
            pointer_at(0, 5),
            range(&words, at),
            Limits::default(),
        )
        .expect("decodes");
        assert_eq!(d.instances.len(), 2);
        let mut i = d.instances.clone();
        i.sort_by_key(|i| i.instance_id());
        assert_eq!(i[0].instance_id(), 7);
        assert_eq!(i[0].mask(), 0xff);
        assert_eq!(i[0].structure(), 0x12_8000_0000);
        assert_eq!(i[0].root(), 0x15);
        assert!(i[0].agrees());
        assert!(!i[1].agrees());
    }
}
