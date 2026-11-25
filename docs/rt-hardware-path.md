# Ray tracing on the RT cores (DXR path)

Owner goal (2026-11-24): the title's ray tracing runs on the RT cores of
RTX cards, **or it is off**. It is never emulated in the game: the emulated
node test (`crates/victory-shader/src/emit/intersect.rs`, reference
`crates/victory-shader/src/bvh.rs`) is only the unit tests' reference.
Everything here is behind `VICTORY_RT_HW=1` (default off). A trace program
whose loop is not recognised gets RT OFF (the RT-OFF behaviour, #27), never
emulation.

Background on what the title does: [fork-ray-tracing.md](fork-ray-tracing.md).

## The mismatch

The console exposes one ray-tracing instruction, `image_bvh_intersect_ray`
(and its 64-bit form): one ray against **one node** of the GPU's own node
format (box node: four children, nearest first; triangle node: distance and
barycentric numerators). The walk (a stack in shared memory, instance
transforms, the nearest-hit bookkeeping) is the title's own shader code, and
the structures are the title's: built by its builder programs
(`XboxBvhBuilder`, 52 compute programs) in title memory, or shipped pre-built
in its data.

D3D12 exposes no per-node test. It has only a **whole search** of an opaque
structure the driver builds: a bottom-level structure (BLAS) over triangles,
a top-level one (TLAS) over instances, searched with `TraceRay` or an inline
`RayQuery` (SM 6.5, `D3D12_RAYTRACING_TIER_1_1`).

So the hardware path is:

1. **Structures** (RT-HW-1): host BLAS/TLAS built from the same geometry the
   title feeds its builder (captured at the builder's dispatches), and from
   the pre-built structures it loads (their triangle nodes decode to exact
   vertices with `bvh::triangle_vertices`; instance nodes to TLAS instances).
2. **Walks** (RT-HW-2): each trace program's traversal loop is recognised in
   the translator and replaced by one inline query (`TraceRayInline`, a
   `Proceed` loop, the committed state).
3. **Results** mapped back to what the loop left in its registers: hit
   distance, the title's triangle id dword / primitive, instance,
   barycentrics, and any custom per-node data the program reads after the
   walk. The query returns (instance index, geometry index, primitive index);
   a host side table built with the BLAS maps those to the console node
   pointer and triangle slot, so the program's own post-walk loads from the
   node (its id dword at byte 60, data in unused vertex slots) still read
   title memory.

## RT-HW-0: the foundation (this item)

| Part | Where | What |
|---|---|---|
| (a) capability | `victory-gpu/src/host.rs`, `rt.rs` | `D3D12_FEATURE_D3D12_OPTIONS5.RaytracingTier` queried at host device creation and logged (`host ray tracing (DXR) tier`, with `inline_queries`, `requested`); `GpuInfo::raytracing_tier`; `rt::requested()` (`VICTORY_RT_HW=1`), `rt::enabled()` (requested and tier 1.1; otherwise a warning and RT stays off). |
| (b) host plumbing | `victory-gpu/src/rt.rs` | `rt::build_bottom(device5, list4, &[Triangles])` and `rt::build_top(device5, list4, &[Instance])`: prebuild info, result buffer (256-byte aligned, `RAYTRACING_ACCELERATION_STRUCTURE` state), scratch buffer (UAV), the build recorded on the caller's list, a UAV barrier on the result. `AccelerationStructure::address()` is what a TLAS instance names and a trace binds; `release_build_buffers()` once the GPU has run the build. Fast-trace builds; no compaction or update yet. |
| (c) translator | `victory-shader/src/emit/rayquery.rs`, `shader.rs` | `Shader::root_rtas_handle` (root SRV of resource kind 16, PSV0 raw SRV kind 16, metadata as DXC), `ray_query` (AllocateRayQuery 178), `trace_ray_inline` (179), `ray_query_proceed` (180), `ray_query_abort` (181), `ray_query_commit_triangle` (182), `ray_query_state` (StateScalar: CommittedStatus 184, CandidateType 185, front faces 191/192, RayFlags 195, RayTMin 198, RayT 199/200, instance index/ID, geometry and primitive index 201-204/207-210, hit-group contribution 214/215), `ray_query_vector` (StateVector: barycentrics 193/194, world and object ray 196/197, 205/206, 211/212). Opcodes and overloads checked against `dxc -T cs_6_6` 1.9.2602. The module declares ShaderFlags bit 25 / SFI0 0x10_0000 (tier 1.1); SM 6.6, validator 1.6. `emit::nearest_hit_cs()` is a whole compute shader built from these (the shape RT-HW-2 emits), accepted by `dxil.dll`. |
| (d) GPU test | `victory-gpu/src/rt/tests.rs`, `victory-shader/src/bvh/reference.rs` | `bvh::reference`: a structure in the console's node format (32-bit box nodes, one triangle per triangle node, id byte 9) built from triangles, and the nearest-hit walk a trace program does with the node test. GPU test: 512 random triangles in one BLAS, instanced twice in a TLAS (identity and shifted, distinct instance IDs), 8,192 rays (some cut short by t max), three seeds, through the walk and through the BLAS/TLAS + `nearest_hit_cs`. |

Pipeline state behind the switch is unchanged by this item: no game shader
uses the new ops yet, and translated shaders without them are byte for byte
what they were (the shader cache key needs no change).

### Agreement (the documented tolerance)

Both triangle tests are watertight, but they do not round alike. Where the
walk and the RT cores hit the same triangle:

- distance within `1e-5 * max(1, |t|) * w`,
- each barycentric within `1e-4 * w`,
- the same front face (D3D12's default: clockwise seen from the origin is
  front, the node test's positive denominator) and the same instance ID,

with `w = max(1, 0.1 / |cos|)`, `cos` the cosine between the ray and the
triangle's normal: rounding moves both answers by about `1/|cos|`. Measured
on an RTX 5080: at `|cos|` 2e-4 both sides were 0.004 off the f64
barycentrics, in opposite directions; at angles over 6 degrees the flat
bounds hold. Any other disagreement (different triangles, or a hit on one
side only) must be explained by a tie (distances within 1e-4 relative), a
hit within 1e-4 of the triangle's edge or 1e-5 of the ray's ends, or a ray
within 0.06 degrees of the plane; such rays may be at most 1% of all.

Result on the RTX 5080 (2026-11-24): three seeds, ~6,690 of 8,192 rays hit
in each, **0 disagreements** of any kind outside the bounds above.

## Next

- **RT-HW-1**: capture the builder's input geometry (vertex/index buffers and
  per-build ranges at the builder dispatches; the builder still runs only to
  observe its inputs, never as the game's ray tracing), decode pre-built
  structures, build host BLAS/TLAS per frame (refit = rebuild or update),
  side table primitive -> console node.
- **RT-HW-2**: recognise the traversal loop of each of the trace programs in
  the translator; replace it with `nearest_hit_cs`'s pattern (any-hit /
  shadow walks with `ACCEPT_FIRST_HIT_AND_END_SEARCH`), write back the
  registers the loop leaves live. Unrecognised loop: RT OFF.
- Bind: the TLAS address as a root SRV in `ROOT_CBV_SPACE`, slot chosen like
  the other host-computed bindings.
