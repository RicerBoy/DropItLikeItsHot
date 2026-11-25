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

## RT-HW-0: the foundation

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

## RT-HW-1: the title's structures on the host

All of it only with `VICTORY_RT_HW=1`; host structures only on a tier 1.1
GPU. Code: `victory-gpu/src/rt/decode.rs` (pure, unit-tested; not in
`victory-shader`, whose sources are the shader cache key),
`victory-gpu/src/rt/capture.rs`, hooks in `draw.rs` (builder dispatch) and
`queue.rs` (present).

What the builder is given is not known from our side: its 52 programs
take their parameters in a spilled table (root constants and root views
the title sets per dispatch), and which one is a vertex buffer, an index
buffer, a count, a transform, an instance list or the output structure is
the builder's own layout. We have no copy of its programs outside the
game's files. So this item does two things, and the first one is how the
inputs get identified:

1. **Capture of every builder dispatch**, whether the builder runs
   (`VICTORY_BVH_BUILDER=1`) or its dispatches are dropped (the default):
   group counts and every root argument (constants in hex, views with the
   title buffer around them). Logged for the first two dispatches of each
   program (`ray-tracing builder dispatch (RT-HW-1 capture)`), counted in a
   summary every 300 frames. With `VICTORY_RT_CAPTURE_DIR=<folder outside
   the repository>` also: per program `builder-<hash>.txt` (its root
   layout: slot, kind, user-data index, register; and its code listing) and
   for the first three frames with builder dispatches, then every 1800th,
   `frame-<n>-builder.txt` (each dispatch in order, and the first 16 dwords
   of title memory at every address it names). From those the input layout
   is read off (which constant pairs are addresses of float3 streams, which
   are counts that match the group counts, ...); then the inputs become
   BLAS builds directly (next step, below).
2. **Host structures from the structures in title memory.** Every address
   a builder dispatch names (root views; root-constant pairs and 256-byte
   unit constants that are title addresses, as `memory.rs` takes them) is
   looked at once (again after 600 frames if nothing was there) with
   `rt::decode::find`: bases the address and the address its first two
   dwords name (a header naming its own structure); roots past a 128-byte
   header or at the base, 32- or 16-bit box. `decode` walks the tree and
   refuses memory that only looks like a structure (a node outside the
   title buffer or 64 MiB, a node reached twice, a present child's box not
   finite or inverted, a vertex not finite, no leaf; more than 1% of
   children outside their parent's box). A structure found becomes:
   - triangles only: a host **BLAS** of its triangles, unindexed float3 in
     the input triangle's vertex order (the node test's I and J are then
     D3D12's barycentrics), opaque; with it the **side table** per host
     primitive: the title's node pointer and the node's id dword (byte 60);
   - instance nodes: a host **TLAS** over the BLASes of the structures they
     name (looked at with the node's root pointer first). The instance
     node's layout is assumed (see `decode.rs`), and checked per node: its
     two transforms must be each other's inverse (`instances_agree` in the
     log).
   Keyed by the title structure's base (and the address handed over), read
   again every 120 frames while the builder still names it, built again
   when its contents changed (a refit is a rebuild; the TLASes over a
   rebuilt BLAS with it). At most 8 builds of each level per present, 2 GiB
   of host structures. Built on a list of our own at the present and
   waited for (a capture mode). `rt::capture::host_structure(address)` is
   the map for RT-HW-2: host GPU address and side table.

Logged per structure found (`title ray-tracing structure found in title
memory`): level, triangles, instances (and how many agree), procedural
primitives, box nodes of each kind, depth, children outside their box,
the leaves' bounds, the root's box and the largest difference between the
two (`bounds_vs_root_box`: about 0 when the leaves reached are all the
structure has), the first 8 dwords at the base (a header: its primitive
count is compared offline with `triangles`). Per host build: `host
ray-tracing structure built` with its size.

What title memory holds: with the builder off, the structures the title
loads pre-built (the static world's) and anything else it made itself.
With the builder on under `VICTORY_RT_HW=1` its stores are **quarantined
by default** (kept in the host's copies, not copied back): with them let
through the title crashed within two minutes (run
20261124-204224-ap10-bvhw). `VICTORY_BVH_QUARANTINE=0` lets them through,
for a short run that compares host structures with what the builder wrote.

## Next

- **RT-HW-1, second step**: from the capture, the builder's input layout;
  then BLAS builds straight from its inputs (vertex/index buffers, counts,
  transforms) at its dispatches, on the title's list before the builder's
  first stage, instead of from title memory a frame later.
- **RT-HW-2**: recognise the traversal loop of each of the trace programs in
  the translator; replace it with `nearest_hit_cs`'s pattern (any-hit /
  shadow walks with `ACCEPT_FIRST_HIT_AND_END_SEARCH`), write back the
  registers the loop leaves live. Unrecognised loop: RT OFF.
- Bind: the TLAS address as a root SRV in `ROOT_CBV_SPACE`, slot chosen like
  the other host-computed bindings.
## RT-HW-2: the walks (translator, `VICTORY_RT_HW=1`)

**Recognising a walk** (`crates/victory-shader/src/emit/walk.rs`). A node
test is a traversal loop's when it sits in a natural loop and its node
pointer comes, by data flow inside that loop, from the test's own results:
through registers and phis, or through the loop's LDS stores (a stack in
shared memory), or through another node test of the loop (unrolled). A
pointer that comes from memory (parent links, node data) or from outside
the loop is not a walk. That is the one property the answer below relies
on: the loop walks to the nodes the test names. What the loop does with
the results otherwise (its stack, lane masks, the nearest-hit bookkeeping,
the id it reads from the node, any-hit early outs) is left as it is.

**The answer** (`Lower::bvh_hardware`, `emit/intersect.rs`). The loop is
not rewritten. Each node test in a recognised loop becomes one inline
`RayQuery` of the host scene (`t<SLOT_SCENE>`, 250; 252 is `SLOT_WORDS`) with the test's own
ray (origin, direction, t from 0 to the extent operand; opaque, nearest
hit), answered as if the title's structure held one triangle under its
root, the one the RT cores found:

| Node the test names | Result |
|---|---|
| a box (kinds 4, 5) | the found triangle's console pointer first, no other child (miss: no child) |
| the found triangle (kinds 0-3, same low pointer dword) | distance and barycentric numerators over a denominator of +1 (front face) or -1 (back face): the title's divisions give the RT cores' values exactly |
| any other triangle, kinds 6 and 7 | the miss |

The found triangle's console pointer comes from the scene's node table
(`t<SLOT_SCENE_NODES>`, 249; 251 is main's SLOT_VIEWS): entry `InstanceID + PrimitiveIndex`, 8 bytes,
dword 0 the pointer as a box node names it. So the title's loop runs two
iterations (root, triangle, empty stack) and leaves its outputs as it would
for that hit, and its own post-walk loads from the node (its id dword,
data in unused vertex slots) read title memory at the real node. The
triangle's test asks the same question again (same ray; the extent is
uncut, nothing was hit before it), so no state is kept between the two
tests: two queries per walk.

A node test that is not in a recognised loop keeps the ray-tracing-off
answer (#27). Never the emulation.

**Switch and cache**: `VICTORY_RT_HW=1` and a host GPU with inline queries
(`emit::set_ray_queries`, set at device creation from the DXR tier);
`VICTORY_RT_HW` is in the shader cache key. Off, translations are byte for
byte what they were.

**Census**: with the switch on, each translation logs one line per node
test, by the container's hash as the pipeline log names it:
`ray-tracing walk on the RT cores` (loop header, blocks, node tests, LDS
ops and whether the pointer goes through them, other loads in the loop,
whether the ray and the extent change in the loop) or `ray-tracing walk not
recognised: RT off` with the reason. Only translations log: precompile
with the switch on (the key changes) to see all 64 trace programs.

**Host, without RT-HW-3**: the scene is an empty TLAS and a node table of
one zero entry (`victory-gpu::rt::scene`, built once on a queue of its own),
bound as root SRVs. Every ray misses, so the picture is RT OFF's; what a
run with the switch measures is that the programs' pipelines are made and
run, and the queries' cost.

**Tests** (`emit/walk_tests.rs`, `victory-gpu` `rt::tests`): a trace loop
written in GFX10 code (LDS stack, boxes nearest first, extent cut to the
nearest hit, the hit's node pointer and barycentrics in registers; a
shadow variant that leaves at the first hit), lowered once with the
emulated node test over a structure in the console's format and once with
ray queries over a BLAS/TLAS of the same triangles plus the node table, run
on the card. RTX 5080, 2026-11-25: nearest hit, 32-bit test, 1,536 rays,
1,209 hits, **0 differences**; 64-bit test 1,536 rays, 1,216 hits, 0;
shadow walk 1,536 rays, 1,214 in shadow on both sides, 0. A loop taking its
next node from memory and a test outside any loop are refused (RT off).
The empty scene builds and misses every ray.

**Known limits** (to check against the census):

- A two-level walk (the ray moved into an instance's space inside the
  loop) is answered with the root test's world ray; the instance the
  title's own bookkeeping records (it never passes an instance node) is its
  initial value. RT-HW-1's node table can carry what it needs.
- The query's t min is 0; a title that rejects hits nearer than its own t
  min may see a miss where a farther hit exists. Likewise a title culling
  back faces itself may reject the nearest hit the RT cores found.
- A stackless walk that follows parent links from node memory after the
  triangle would walk on the real structure; each box it meets answers the
  found triangle again (bounded by the loop limit). The census's loads
  count shows such loops.
- The translator's loop limit (256 iterations for compute) no longer
  matters for recognised walks: they run two.

## RT-HW-3: the scene from the title's structures (#4, `VICTORY_RT_HW=1`)

RT-HW-1 and RT-HW-2 on one branch, joined (`rt/capture.rs`: `scene_plan`,
`build_scene`, `install_scene`; `rt::set_scene`). At each present, after
RT-HW-1's host builds, the scene the walks search is built again when any
host structure was (a TLAS build on a list of our own, waited for):

- **Which structure**: `VICTORY_RT_SCENE` unset or `auto`: the title top
  level with the most host instances; with none, the bottom level with the
  most triangles. A hex base (from a `title ray-tracing structure found`
  line): that one. `off`: no scene from the title (the empty one: RT-HW-2
  alone, every ray misses).
- **Top level**: one host instance per title instance node whose bottom
  level has a host BLAS: the node's object-to-world transform and mask,
  no instance flags (the node test's face is the winding as the ray sees
  it, D3D12's default), instance id = the node table entry of that BLAS's
  primitive 0. Each distinct BLAS's side table is in the node table once.
- **Bottom level**: one identity instance, id 0.
- **Node table** (upload heap, 8 bytes an entry): dword 0 the low dword of
  the triangle's pointer as a box node names it (RT-HW-1's side table),
  dword 1 zero: the format `walk_tests` checks against the emulated walk.
- **Lifetime**: the scene a list was recorded with, and every host
  structure RT-HW-1 replaces, are retired 4 presents after they are let
  go of, not at once: lists recorded with the old scene may not have been
  sent yet.
- Logged: `ray-tracing scene on the RT cores (RT-HW-3)` with base, level,
  instances, `zero_masks` (instances whose mask hides them from the walks'
  0xff), node table entries and bytes.

Stand-ins (#30) are off by default when the walks run on the RT cores
(`VICTORY_RT_HW=1` on a tier 1.1 GPU): they would overwrite what the RT
cores light. `VICTORY_AMBIENT_STUB=1` / `VICTORY_SHADOWMASK_STUB=1` still
force them.

**Shortcut, two-level walks**: the RT cores answer a walk of the title's
top level with a triangle of a bottom level. Its pointer is relative to
the bottom level's base, while the title's loop reads the triangle node
(its id dword, any data after the walk) at its own top level's base: hit
distance and barycentrics are right, what the title reads from the node
afterwards is not. A walk over a bottom level alone is exact. The run's
census and screens say which the title does.

Not the default yet: the owner's rule is RT_HW by default where tier 1.1
exists once screens show shadowed areas lit correctly against RT OFF and
the cost is benched.

## Next

- **RT-HW-1, second step**: BLAS builds from the builder's inputs (its
  layout read off the capture) at its dispatches, instead of from title
  memory a frame later.
- **RT-HW-2 follow-ups**: from the census, the shapes the title's loops
  have that the recogniser refuses; one query per walk instead of two.
