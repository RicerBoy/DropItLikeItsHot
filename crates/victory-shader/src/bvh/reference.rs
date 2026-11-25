//! A reference walk: a structure in the console's node format built from
//! triangles, and the nearest-hit search a trace program does over it with
//! the node test ([`super::intersect`]) — a stack of node pointers, boxes
//! nearest first, the search distance cut to the nearest hit so far.
//!
//! This is the CPU side of the check that the host's hardware search (a
//! BLAS/TLAS and an inline `RayQuery`, docs/rt-hardware-path.md) answers
//! what the console's walk answers: the same hit distance, primitive and
//! barycentrics. It is a reference for tests, never run in the game (owner
//! rule, 2026-11-24: ray tracing runs on the RT cores or is off).
//!
//! The structure: one triangle per triangle node (triangle 0, the input
//! triangle's vertices at node vertices 0, 1, 2, id byte 9 so I and J are
//! the weights of its second and third vertices, as the title's builder
//! stores them and as D3D12 reports barycentrics), 32-bit box nodes of up
//! to four children split at the median of the longest axis, boxes rounded
//! outward by 2^-20 of their size so the box test never rejects a ray the
//! triangle test would accept. Node pointers are relative to base 0.

use super::{NONE, Ray, intersect, kind, triangle};

/// A triangle's three vertices.
pub type Triangle = [[f32; 3]; 3];

/// The nearest hit: distance in units of the ray's direction, the
/// triangle's index in the input, the weights of its second and third
/// vertex, and whether its vertices run clockwise seen from the origin (a
/// positive denominator, D3D12's front face without the counter-clockwise
/// instance flag).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub t: f32,
    pub primitive: u32,
    pub barycentrics: [f32; 2],
    pub front: bool,
}

/// What the node test returns for a triangle, as a hit within
/// `[t_min, t_max]`.
fn as_hit(r: [f32; 4], primitive: u32, t_min: f32, t_max: f32) -> Option<Hit> {
    let [t, det, i, j] = r;
    if t == f32::INFINITY {
        return None;
    }
    let t = t / det;
    (t >= t_min && t <= t_max).then_some(Hit {
        t,
        primitive,
        barycentrics: [i / det, j / det],
        front: det > 0.0,
    })
}

/// A structure: its dwords (64-byte slots of 16 dwords; a 32-bit box node
/// takes two), the root's pointer, and the input triangle of each slot
/// that holds a triangle node.
pub struct Structure {
    pub words: Vec<u32>,
    pub root: u64,
    primitives: Vec<u32>,
}

impl Structure {
    /// The structure over `triangles` (at least one).
    pub fn build(triangles: &[Triangle]) -> Self {
        assert!(!triangles.is_empty(), "a structure needs a triangle");
        let mut s = Structure {
            words: Vec::new(),
            root: 0,
            primitives: Vec::new(),
        };
        let mut items: Vec<u32> = (0..triangles.len() as u32).collect();
        s.root = s.node_for(triangles, &mut items);
        // The node test reads 28 dwords whatever the node's size.
        s.words.resize(s.words.len() + 16, 0);
        s
    }

    /// A new node of `slots` 64-byte slots; its first slot.
    fn allocate(&mut self, slots: usize) -> usize {
        let first = self.words.len() / 16;
        self.words.resize(self.words.len() + 16 * slots, 0);
        self.primitives.resize(self.words.len() / 16, u32::MAX);
        first
    }

    fn node_for(&mut self, triangles: &[Triangle], items: &mut [u32]) -> u64 {
        if let [only] = items {
            let slot = self.allocate(1);
            let w = &mut self.words[16 * slot..16 * slot + 16];
            for (v, vertex) in triangles[*only as usize].iter().enumerate() {
                for (c, x) in vertex.iter().enumerate() {
                    w[3 * v + c] = x.to_bits();
                }
            }
            w[15] = 1 | 2 << 2;
            self.primitives[slot] = *only;
            return (slot as u64) << 3;
        }
        let slot = self.allocate(2);
        // Up to four groups: halves, and halves of halves.
        let mut groups: Vec<&mut [u32]> = Vec::new();
        let (a, b) = split(triangles, items);
        for half in [a, b] {
            if half.len() > 1 {
                let (c, d) = split(triangles, half);
                groups.extend([c, d]);
            } else {
                groups.push(half);
            }
        }
        let mut children = [NONE; 4];
        let mut boxes = [[f32::NAN; 6]; 4];
        for (n, group) in groups.into_iter().enumerate() {
            boxes[n] = bounds(triangles, group);
            children[n] = self.node_for(triangles, group) as u32;
        }
        let w = &mut self.words[16 * slot..16 * slot + 32];
        w[..4].copy_from_slice(&children);
        for (b, bx) in boxes.iter().enumerate() {
            for (k, x) in bx.iter().enumerate() {
                w[4 + 6 * b + k] = x.to_bits();
            }
        }
        (slot as u64) << 3 | 5
    }

    /// The pointer of each input triangle's node (by the triangle's index),
    /// as a box node names it.
    pub fn pointers(&self) -> Vec<u64> {
        let mut out = vec![u64::MAX; self.primitives.iter().filter(|&&p| p != u32::MAX).count()];
        for (slot, &p) in self.primitives.iter().enumerate() {
            if p != u32::MAX {
                out[p as usize] = (slot as u64) << 3;
            }
        }
        out
    }

    /// The 28 dwords the node test reads for `pointer`.
    pub fn node(&self, pointer: u64) -> [u32; 28] {
        let at = 16 * (pointer >> 3) as usize;
        std::array::from_fn(|k| self.words[at + k])
    }

    /// The nearest hit of the ray within `[t_min, t_max]`, as a trace
    /// program walks the structure.
    pub fn nearest(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        t_min: f32,
        t_max: f32,
    ) -> Option<Hit> {
        let mut best: Option<Hit> = None;
        let mut stack = vec![self.root];
        while let Some(p) = stack.pop() {
            let far = best.map_or(t_max, |h| h.t);
            let ray = Ray::new(origin, direction, far);
            let k = kind(p);
            let words = self.node(p);
            if k == 4 || k == 5 {
                let r = intersect(&words, k, &ray, true);
                stack.extend(r.iter().rev().filter(|&&c| c != NONE).map(|&c| u64::from(c)));
            } else if k <= 3 {
                let r = intersect(&words, k, &ray, true).map(f32::from_bits);
                let primitive = self.primitives[(p >> 3) as usize];
                if let Some(h) = as_hit(r, primitive, t_min, far)
                    && best.is_none_or(|b| h.t < b.t)
                {
                    best = Some(h);
                }
            }
        }
        best
    }
}

/// The nearest hit by testing every triangle (the same arithmetic as
/// [`Structure::nearest`]; the first of equally near ones).
pub fn brute_force(
    triangles: &[Triangle],
    origin: [f32; 3],
    direction: [f32; 3],
    t_min: f32,
    t_max: f32,
) -> Option<Hit> {
    let ray = Ray::new(origin, direction, t_max);
    let mut best: Option<Hit> = None;
    for (n, tri) in triangles.iter().enumerate() {
        if let Some(h) = as_hit(triangle(tri, &ray), n as u32, t_min, t_max)
            && best.is_none_or(|b| h.t < b.t)
        {
            best = Some(h);
        }
    }
    best
}

fn centroid(t: &Triangle, axis: usize) -> f32 {
    t[0][axis] + t[1][axis] + t[2][axis]
}

/// `items` in two halves at the median of the centroids' longest axis.
fn split<'a>(triangles: &[Triangle], items: &'a mut [u32]) -> (&'a mut [u32], &'a mut [u32]) {
    let (mut low, mut high) = ([f32::MAX; 3], [f32::MIN; 3]);
    for &i in items.iter() {
        for a in 0..3 {
            let c = centroid(&triangles[i as usize], a);
            low[a] = low[a].min(c);
            high[a] = high[a].max(c);
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| (high[a] - low[a]).total_cmp(&(high[b] - low[b])))
        .unwrap_or(0);
    items.sort_by(|&a, &b| {
        centroid(&triangles[a as usize], axis).total_cmp(&centroid(&triangles[b as usize], axis))
    });
    let middle = items.len() / 2;
    items.split_at_mut(middle)
}

/// The box around `items`, rounded outward.
fn bounds(triangles: &[Triangle], items: &[u32]) -> [f32; 6] {
    let mut b = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
    for &i in items {
        for v in &triangles[i as usize] {
            for a in 0..3 {
                b[a] = b[a].min(v[a]);
                b[3 + a] = b[3 + a].max(v[a]);
            }
        }
    }
    for a in 0..3 {
        let pad = (b[3 + a] - b[a]).max(b[a].abs()).max(b[3 + a].abs()).max(1e-6) / 1048576.0;
        b[a] -= pad;
        b[3 + a] += pad;
    }
    b
}

/// A small deterministic generator for test scenes (xorshift64*).
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Random(seed.max(1))
    }

    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as u32
    }

    /// Uniform in `[low, high)`.
    pub fn uniform(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// `count` random triangles: centres in `[-1, 1]^3`, vertices within 0.3
/// of their centre on each axis.
pub fn random_triangles(r: &mut Random, count: usize) -> Vec<Triangle> {
    (0..count)
        .map(|_| {
            let c: [f32; 3] = std::array::from_fn(|_| r.uniform(-1.0, 1.0));
            std::array::from_fn(|_| std::array::from_fn(|a| c[a] + r.uniform(-0.3, 0.3)))
        })
        .collect()
}

/// A test ray: origin, direction (not normalised), t min, t max.
pub type TestRay = ([f32; 3], [f32; 3], f32, f32);

/// `count` rays from outside the scene: most aimed at a random point of a
/// random triangle (direction length about the distance, so hits lie near
/// t = 1), some in random directions; every fourth with a t max that may
/// cut the nearest hit off.
pub fn random_rays(r: &mut Random, count: usize, triangles: &[Triangle]) -> Vec<TestRay> {
    (0..count)
        .map(|n| {
            let origin: [f32; 3] = loop {
                let p: [f32; 3] = std::array::from_fn(|_| r.uniform(-4.0, 4.0));
                if p.iter().map(|x| x * x).sum::<f32>() > 9.0 {
                    break p;
                }
            };
            let direction: [f32; 3] = if n % 8 == 7 {
                std::array::from_fn(|_| r.uniform(-1.0, 1.0))
            } else {
                let t = &triangles[r.next_u32() as usize % triangles.len()];
                let (mut u, mut v) = (r.uniform(0.0, 1.0), r.uniform(0.0, 1.0));
                if u + v > 1.0 {
                    (u, v) = (1.0 - u, 1.0 - v);
                }
                std::array::from_fn(|a| {
                    let target = t[0][a] + u * (t[1][a] - t[0][a]) + v * (t[2][a] - t[0][a]);
                    target - origin[a]
                })
            };
            let t_max = if n % 4 == 3 { r.uniform(0.5, 1.2) } else { 1.0e30 };
            (origin, direction, 0.0, t_max)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The walk finds what testing every triangle finds: the same distance
    /// to the bit, and the same triangle unless two are equally near.
    #[test]
    fn the_walk_finds_the_nearest_of_all_triangles() {
        let mut r = Random::new(0x5eed);
        let triangles = random_triangles(&mut r, 300);
        let s = Structure::build(&triangles);
        let rays = random_rays(&mut r, 3000, &triangles);
        let mut hits = 0;
        for (o, d, t0, t1) in rays {
            let walked = s.nearest(o, d, t0, t1);
            let all = brute_force(&triangles, o, d, t0, t1);
            match (walked, all) {
                (None, None) => {}
                (Some(a), Some(b)) => {
                    hits += 1;
                    assert_eq!(a.t.to_bits(), b.t.to_bits(), "{a:?} {b:?}");
                    if a.primitive != b.primitive {
                        continue; // equally near
                    }
                    assert_eq!(a, b);
                }
                (a, b) => panic!("walk {a:?}, all {b:?} for {o:?} {d:?}"),
            }
        }
        assert!(hits > 2000, "{hits} hits");
    }

    #[test]
    fn one_triangle_is_its_own_root() {
        let t = [[0.0, 2.0, 5.0], [2.0, -2.0, 5.0], [-2.0, -2.0, 5.0]];
        let s = Structure::build(&[t]);
        assert_eq!(s.root & 7, 0);
        let h = s.nearest([0.0; 3], [0.0, 0.0, 1.0], 0.0, 100.0).expect("a hit");
        assert_eq!((h.t, h.primitive, h.barycentrics, h.front), (5.0, 0, [0.25, 0.25], true));
        assert!(s.nearest([0.0; 3], [0.0, 0.0, 1.0], 0.0, 4.0).is_none());
        assert!(s.nearest([0.0; 3], [0.0, 0.0, 1.0], 6.0, 100.0).is_none());
    }
}
