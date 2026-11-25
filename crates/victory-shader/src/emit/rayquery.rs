//! Inline ray queries in emitted DXIL (SM 6.5 `RayQuery`, D3D12 ray tracing
//! tier 1.1): the hardware path for the console's ray tracing
//! (docs/rt-hardware-path.md, issue "Ray tracing on RTX RT cores").
//!
//! The console tests one ray against one node of its own structure
//! (`image_bvh_intersect_ray`, `intersect.rs`) and leaves the walk to the
//! program; the host has no per-node test, only a whole search of a
//! structure its driver built (`TraceRayInline` + `Proceed`). A trace
//! program whose walk is recognised has the whole loop replaced by one
//! query (RT-HW-2); this module is what that replacement emits:
//!
//! * [`Shader::root_rtas_handle`] (`shader.rs`): the acceleration structure
//!   as a root SRV (resource kind 16), bound with its GPU address.
//! * [`Shader::ray_query`]: `AllocateRayQuery` (178), with the query's
//!   constant ray flags.
//! * [`Shader::trace_ray_inline`]: `RayQuery_TraceRayInline` (179).
//! * [`Shader::ray_query_proceed`] (180), [`Shader::ray_query_abort`]
//!   (181), [`Shader::ray_query_commit_triangle`] (182).
//! * [`Shader::ray_query_state`]: the scalar state reads
//!   (`rayQuery_StateScalar`, [`State`]), and
//!   [`Shader::ray_query_vector`] the vector ones
//!   (`rayQuery_StateVector`, [`VectorState`]).
//!
//! Opcodes, overloads and attributes are DXC's (`dxc -T cs_6_6`, 1.9.2602):
//! allocation, trace, proceed, abort and commit change the query
//! (`nounwind`: kept and ordered by the clean-up passes, `bitcode::opt`
//! `Effect::Writes`), state reads are `readonly` (merged only within a
//! block with no query change between). The module then declares
//! `ShaderFlags` bit 25 and `SFI0` 0x10_0000 (ray tracing tier 1.1).
//!
//! [`nearest_hit_cs`] is a whole compute shader built from these, for the
//! GPU check against the reference walk (`crate::bvh::reference`) and as
//! the shape RT-HW-2's replacement takes.

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::shader::{Shader, flags};

/// `RAY_FLAG_*` (D3D12).
pub mod ray_flags {
    pub const NONE: u32 = 0;
    pub const FORCE_OPAQUE: u32 = 0x1;
    pub const FORCE_NON_OPAQUE: u32 = 0x2;
    pub const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
    pub const SKIP_CLOSEST_HIT_SHADER: u32 = 0x8;
    pub const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
    pub const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
    pub const CULL_OPAQUE: u32 = 0x40;
    pub const CULL_NON_OPAQUE: u32 = 0x80;
    pub const SKIP_TRIANGLES: u32 = 0x100;
    pub const SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;
}

/// `COMMITTED_*` values of [`State::CommittedStatus`].
pub mod committed {
    pub const NOTHING: u32 = 0;
    pub const TRIANGLE_HIT: u32 = 1;
    pub const PROCEDURAL_PRIMITIVE_HIT: u32 = 2;
}

/// What [`Shader::ray_query_state`] reads (`rayQuery_StateScalar`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    CommittedStatus,
    CandidateType,
    CandidateProceduralPrimitiveNonOpaque,
    CandidateTriangleFrontFace,
    CommittedTriangleFrontFace,
    RayFlags,
    RayTMin,
    CandidateTriangleRayT,
    CommittedRayT,
    CandidateInstanceIndex,
    CandidateInstanceId,
    CandidateGeometryIndex,
    CandidatePrimitiveIndex,
    CommittedInstanceIndex,
    CommittedInstanceId,
    CommittedGeometryIndex,
    CommittedPrimitiveIndex,
    CandidateInstanceContributionToHitGroupIndex,
    CommittedInstanceContributionToHitGroupIndex,
}

/// A state value's type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    I1,
    I32,
    F32,
}

impl State {
    /// The DXIL opcode and the result type.
    fn op(self) -> (u32, Kind) {
        use Kind::*;
        match self {
            State::CommittedStatus => (184, I32),
            State::CandidateType => (185, I32),
            State::CandidateProceduralPrimitiveNonOpaque => (190, I1),
            State::CandidateTriangleFrontFace => (191, I1),
            State::CommittedTriangleFrontFace => (192, I1),
            State::RayFlags => (195, I32),
            State::RayTMin => (198, F32),
            State::CandidateTriangleRayT => (199, F32),
            State::CommittedRayT => (200, F32),
            State::CandidateInstanceIndex => (201, I32),
            State::CandidateInstanceId => (202, I32),
            State::CandidateGeometryIndex => (203, I32),
            State::CandidatePrimitiveIndex => (204, I32),
            State::CommittedInstanceIndex => (207, I32),
            State::CommittedInstanceId => (208, I32),
            State::CommittedGeometryIndex => (209, I32),
            State::CommittedPrimitiveIndex => (210, I32),
            State::CandidateInstanceContributionToHitGroupIndex => (214, I32),
            State::CommittedInstanceContributionToHitGroupIndex => (215, I32),
        }
    }
}

/// What [`Shader::ray_query_vector`] reads, one float component at a time
/// (`rayQuery_StateVector.f32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorState {
    /// Components 0 and 1: the weights of the triangle's second and third
    /// vertices.
    CandidateTriangleBarycentrics,
    CommittedTriangleBarycentrics,
    WorldRayOrigin,
    WorldRayDirection,
    CandidateObjectRayOrigin,
    CandidateObjectRayDirection,
    CommittedObjectRayOrigin,
    CommittedObjectRayDirection,
}

impl VectorState {
    fn opcode(self) -> u32 {
        match self {
            VectorState::CandidateTriangleBarycentrics => 193,
            VectorState::CommittedTriangleBarycentrics => 194,
            VectorState::WorldRayOrigin => 196,
            VectorState::WorldRayDirection => 197,
            VectorState::CandidateObjectRayOrigin => 205,
            VectorState::CandidateObjectRayDirection => 206,
            VectorState::CommittedObjectRayOrigin => 211,
            VectorState::CommittedObjectRayDirection => 212,
        }
    }
}

/// A ray as `TraceRayInline` takes it (`RayDesc`), as float values.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RayDesc {
    pub origin: [V; 3],
    pub t_min: V,
    pub direction: [V; 3],
    pub t_max: V,
}

impl Shader {
    /// A new ray query (`AllocateRayQuery`) with constant ray flags
    /// `const_flags` ([`ray_flags`]); its handle, an `i32`.
    pub(crate) fn ray_query(&mut self, block: usize, const_flags: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let f = self.m.i32(const_flags);
        let i32t = self.t.i32;
        self.op(block, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[f])
    }

    /// Starts query `q` on the acceleration structure `accel` (a handle
    /// from [`Shader::root_rtas_handle`]) with dynamic ray flags `ray_flags`
    /// (an `i32`, or'ed with the query's constant ones) and instance mask
    /// `mask` (an `i32`, low 8 bits).
    pub(crate) fn trace_ray_inline(
        &mut self,
        block: usize,
        q: V,
        accel: V,
        ray_flags: V,
        mask: V,
        ray: RayDesc,
    ) {
        let [ox, oy, oz] = ray.origin;
        let [dx, dy, dz] = ray.direction;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            179,
            &[q, accel, ray_flags, mask, ox, oy, oz, ray.t_min, dx, dy, dz, ray.t_max],
        );
    }

    /// `RayQuery::Proceed`: an `i1`, true while there is a candidate for
    /// the program to decide on (never for a query of opaque geometry).
    pub(crate) fn ray_query_proceed(&mut self, block: usize, q: V) -> V {
        let i1 = self.t.i1;
        self.op(block, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[q])
    }

    /// `RayQuery::Abort`: the search ends with what is committed.
    #[allow(dead_code)] // RT-HW-2: any-hit style walks
    pub(crate) fn ray_query_abort(&mut self, block: usize, q: V) {
        let void = self.t.void;
        self.op(block, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[q]);
    }

    /// `RayQuery::CommitNonOpaqueTriangleHit`: the current triangle
    /// candidate becomes the committed hit.
    #[allow(dead_code)] // RT-HW-2: non-opaque triangles
    pub(crate) fn ray_query_commit_triangle(&mut self, block: usize, q: V) {
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            void,
            182,
            &[q],
        );
    }

    /// A scalar of query `q`'s state: an `i1`, `i32` or `float` by `what`.
    pub(crate) fn ray_query_state(&mut self, block: usize, q: V, what: State) -> V {
        let (opcode, kind) = what.op();
        let (name, ty) = match kind {
            Kind::I1 => ("rayQuery_StateScalar.i1", self.t.i1),
            Kind::I32 => ("rayQuery_StateScalar.i32", self.t.i32),
            Kind::F32 => ("rayQuery_StateScalar.f32", self.t.f32),
        };
        self.op(block, name, Attr::ReadOnly, ty, opcode, &[q])
    }

    /// Component `component` (0-2; barycentrics 0-1) of a vector of query
    /// `q`'s state, a `float`.
    pub(crate) fn ray_query_vector(
        &mut self,
        block: usize,
        q: V,
        what: VectorState,
        component: u8,
    ) -> V {
        let c = self.m.i8(component);
        let f32t = self.t.f32;
        self.op(
            block,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32t,
            what.opcode(),
            &[q, c],
        )
    }
}

/// Root parameters of [`nearest_hit_cs`], all `t`/`u` registers in
/// [`super::ROOT_CBV_SPACE`] at these numbers.
pub mod nearest_hit {
    /// The acceleration structure (a TLAS), a root SRV.
    pub const SCENE: u8 = 0;
    /// The rays, a raw root SRV: per ray 8 dwords, origin x y z, t min,
    /// direction x y z, t max (floats).
    pub const RAYS: u8 = 1;
    /// The results, a raw root UAV: per ray [`RESULT_DWORDS`] dwords,
    /// see [`super::nearest_hit_cs`].
    pub const RESULTS: u8 = 2;
    /// Dwords per ray in [`RAYS`].
    pub const RAY_DWORDS: u32 = 8;
    /// Dwords per ray in [`RESULTS`].
    pub const RESULT_DWORDS: u32 = 8;
    /// Threads per group (x).
    pub const THREADS: u32 = 64;
}

/// A compute shader (a DXIL container, [`nearest_hit::THREADS`] threads a
/// group in x) that traces ray `n` (thread `n` of the dispatch) through the
/// scene with one opaque inline query, nearest hit, no culling, mask 0xff,
/// and writes 8 dwords: the hit distance (float, +infinity on a miss), the
/// primitive index (0xffff_ffff on a miss), the barycentrics of the second
/// and third vertex (floats), the instance index, the instance id, 1 for a
/// front face, and the committed status. The dispatch must cover the rays
/// exactly (no bounds check).
pub fn nearest_hit_cs() -> Vec<u8> {
    use nearest_hit::*;
    let mut s = Shader::new(false);
    s.threads = Some([THREADS, 1, 1]);
    let scene = s.root_rtas_handle(SCENE);
    let rays = s.root_srv_handle(RAYS);
    let results = s.root_uav_handle(RESULTS);
    let b = s.entry;
    let (i32t, void) = (s.t.i32, s.t.void);
    let zero = s.m.i32(0);
    let id = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[zero]);
    // Ray n's dwords.
    let ray_bytes = s.m.i32(RAY_DWORDS * 4);
    let at = s.m.bin(b, Bin::Mul, id, ray_bytes);
    let iu = s.m.undef(i32t);
    let (all, align) = (s.m.i8(15), s.m.i32(4));
    let res_ret = s.t.res_ret;
    let mut words = Vec::new();
    for half in 0..2u32 {
        let off = s.m.i32(16 * half);
        let place = s.m.bin(b, Bin::Add, at, off);
        let r = s.op(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res_ret,
            139,
            &[rays, place, iu, all, align],
        );
        for c in 0..4 {
            words.push(s.m.extract(b, r, c));
        }
    }
    let q = s.ray_query(b, ray_flags::FORCE_OPAQUE);
    let none = s.m.i32(ray_flags::NONE);
    let mask = s.m.i32(0xff);
    let ray = RayDesc {
        origin: [words[0], words[1], words[2]],
        t_min: words[3],
        direction: [words[4], words[5], words[6]],
        t_max: words[7],
    };
    s.trace_ray_inline(b, q, scene, none, mask, ray);
    // while (q.Proceed()) {}
    let walk = s.m.new_block();
    let after = s.m.new_block();
    s.m.terminate(b, Term::Br(walk));
    let more = s.ray_query_proceed(walk, q);
    s.m.terminate(walk, Term::CondBr(more, walk, after));
    let b = after;
    let status = s.ray_query_state(b, q, State::CommittedStatus);
    let tri = s.m.i32(committed::TRIANGLE_HIT);
    let hit = s.m.cmp(b, pred::EQ, status, tri);
    let t = s.ray_query_state(b, q, State::CommittedRayT);
    let t = s.m.cast(b, Cast::Bitcast, t, i32t);
    let prim = s.ray_query_state(b, q, State::CommittedPrimitiveIndex);
    let u = s.ray_query_vector(b, q, VectorState::CommittedTriangleBarycentrics, 0);
    let u = s.m.cast(b, Cast::Bitcast, u, i32t);
    let v = s.ray_query_vector(b, q, VectorState::CommittedTriangleBarycentrics, 1);
    let v = s.m.cast(b, Cast::Bitcast, v, i32t);
    let index = s.ray_query_state(b, q, State::CommittedInstanceIndex);
    let iid = s.ray_query_state(b, q, State::CommittedInstanceId);
    let front = s.ray_query_state(b, q, State::CommittedTriangleFrontFace);
    let front = s.m.cast(b, Cast::ZExt, front, i32t);
    let inf = s.m.i32(f32::INFINITY.to_bits());
    let all_ones = s.m.i32(u32::MAX);
    let t = s.m.select(b, hit, t, inf);
    let prim = s.m.select(b, hit, prim, all_ones);
    let u = s.m.select(b, hit, u, zero);
    let v = s.m.select(b, hit, v, zero);
    let index = s.m.select(b, hit, index, all_ones);
    let iid = s.m.select(b, hit, iid, all_ones);
    let front = s.m.select(b, hit, front, zero);
    let result_bytes = s.m.i32(RESULT_DWORDS * 4);
    let out = s.m.bin(b, Bin::Mul, id, result_bytes);
    for (half, vals) in [[t, prim, u, v], [index, iid, front, status]].into_iter().enumerate() {
        let off = s.m.i32(16 * half as u32);
        let place = s.m.bin(b, Bin::Add, out, off);
        let mut args = vec![results, place, iu];
        args.extend(vals);
        args.extend([all, align]);
        s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
    }
    s.m.terminate(b, Term::Ret);
    s.finish()
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::dxbc::{Container, FourCC};

    #[test]
    fn the_nearest_hit_shader_declares_tier_1_1_and_its_structure() {
        let dxil = nearest_hit_cs();
        let c = Container::parse(&dxil).expect("a container");
        let sfi0 = c.part(FourCC(*b"SFI0")).expect("SFI0").data;
        let features = u64::from_le_bytes(sfi0[..8].try_into().unwrap());
        assert_ne!(features & 0x10_0000, 0, "{features:#x}");
        // The validator (dxil.dll) accepts the ray-query ops and the
        // acceleration-structure SRV; skipped where it is not installed.
        match crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            Ok(mut v) => {
                let mut copy = dxil.clone();
                v.validate(&mut copy).expect("DXIL validation failed");
            }
            Err(e) => eprintln!("skipped validation: {e}"),
        }
    }
}
