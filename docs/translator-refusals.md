# Translator refusals: what does not translate, or is refused by the host, and why

Status 2026-11-24, main `fa09503` on an RTX 5080 (32-lane waves). Issue #28, part of #4.

No game files were read for this list. The sources:

- **The shader cache's refusal records** (`%LOCALAPPDATA%\victory\cache\shaders`). A
  refusal record holds the translator's reason and code offset, but not the program's
  name or hash. The autopilot's precompile (`victory translate --cache`, every container
  of the shader pack) wrote one full set per translator key. Every full key has the
  same **255 refusal records**. Precompile reports **284 newly refused of 25,985
  containers**: the other 29 are failures that are not cached (not `Unsupported`), so
  their reasons are not on disk.
- **The recorded run logs** (`xcl-harness\runs\*\stderr.txt`, 60 runs): every
  `shader does not translate` and `host pipeline refused` line, by shader hash, plus the
  host's `dropped N/frame without a host pipeline: <reason>` counters.
- **Names** come from upstream reports that quote the pack's names (`victory translate
  --list`): fxceless/victory-fork#62, #279, #394, #512, and PRs #156 and #203. A hash with
  no name was not named anywhere.

"RT" marks a program that is part of the title's ray tracing.

## Ranked by what it costs in the game

Default build, prison/yard, from `dropped N/frame` in run `20261124-202534-ap9-timing2`:

| rank | dropped per frame | what | RT |
|---|---|---|---|
| 1 | 250-1,408 (avg 721) | dispatches of the **structure builder**, which is off (all or none; RT-A #26, now shelved, and RT-OFF #27) | RT |
| 2 | 24-42 | compute `b22a16a178976e1b` `compute_graph_ops:CS_TransposeVecMatMulAlignedOperation`: does not translate (16-bit wave sum) | |
| 3 | ~1-2 each | 19 compute pipelines **refused by the host** (E_INVALIDARG, see below) | 2 RT |
| 4 | per draw | 3 pixel materials that do not translate (`a descriptor read only as data`) | |

## By reason: the translator (current key, 255 records + 29 uncached)

| # | reason | records | seen in runs (hash, stage, offset) | names | RT |
|---|---|---|---|---|---|
| 1 | `a container without a vertex, pixel, compute or mesh program`: **merged geometry / tessellation stages only** (LS/HS/ES/GS, no VS/PS/CS/MS program) | **198** | none in 60 runs | - | no |
| 2 | `a descriptor read only as data`: the code reads a descriptor's dwords as numbers, and nothing uses it as a descriptor | **40** (26 offsets; 0x3a24 x6, 0x51c4 x3, seven offsets x2) | pixel `6b6db9f1a526daeb` 0x49dc, `2fd01fca16993001` 0x51c4, `7d0f14ce44746d7e` 0x5204 | **5 of them: `shadowmask:CS_TraceShadowRays_{Eighth,Quarter,Half,Full,FullAdaptive}`** (#512); 7 pixel materials (#394: also `8660e9822ebe4b62`, `abc6a80d46edc294`, `c8df7216c69cecbd`, `e5b2121a02f4f741`) | **5 RT** |
| 3 | `a hardware SGPR input` | 10 (0x2dbc x6, 0x3014 x4) | none | 10 `PS_PedTexturedCutOutTint_Zero` variants (#512; never drawn in their runs) | no |
| 4 | `a wave sum of 16-bit floats where not every lane runs` (wave64 on 32 lanes) | 2 (0x22c, 0x360) | compute `b22a16a178976e1b` 0x22c (rank 2 above) | `CS_TransposeVecMatMulAlignedOperation` | no |
| 5 | `a lane mask holding lanes elsewhere read as data` (wave64 on 32 lanes) | 2 (0x13c8, 0x1f98) | compute `926c46bab3b86bd6` 0x13c8 | one of the two is probably the adaptive shadow trace (#156); 926c46 is reported with the water programs (#279) | 1 RT? |
| 6 | `a lane mask exchanged where not every lane runs` (wave64 on 32 lanes) | 1 (0x1eb4) | compute `f133e35efed2a48a` | `CS_ShadowRenderTiledCascadesAlphaCBPPPC` (a shadow-map renderer, not a trace) | no |
| 7 | `a descriptor's address or format read as data` | 1 (0x38) | compute `ceb5eb68cd99cb07` | - (#394 has a fix sketch: the record count by `getDimensions`) | no |
| 8 | `an opaque lane mask` | 1 (0x1020) | none | - | ? |
| 9 | not cached (not `Unsupported`: malformed input and the like) | 29 | - | reasons not on disk; run `victory translate --list` to see them | ? |

Gone from the runs since earlier builds (they translate on main now): `v_cvt_f32_f64`
(`5dc3b259...`, `6f225b64...`; now refused by the host instead, below), `v_permlanex16_b32`
(`a929109552ce1e84`), `the first half of an interpolation` (`38bf0814...`, `78f3f2fc...`),
the two irradiance-cache shading programs (`be14e72d86362031`, `a53a7977fe762268`,
`a wave reduction where not every lane runs`; **RT**), and `7f05ddab771799a9`.

## The host refuses the pipeline (translated, then E_INVALIDARG)

19 compute pipelines, in every default run since `20261124-150552-ap2-base`. All are
console wave64 programs still declared `WaveSize(64)`, which a 32-lane GPU refuses (no
exact 32-lane form; the wave-wide form that would take some of them stays opt-in, #13):

| hash | name | RT |
|---|---|---|
| `2cc4c197ee29e291` | `sr_tracing:CS_Tiling_Generate_Opaque` | **RT** |
| `d2b169b82f67ec5b` | `sr_tracing:CS_RayPrePass_Alpha` | **RT** |
| `369cbe906ea72764` | `GpuParticleUpdate:CS_Visibility` | |
| `02384a60fda6f2d0` | `vfx_triangleClip:CS_DefragHeap_ComputeRelocations` (groups of 128) | |
| `2da4beb386509b77` | `alphaResolve:CS_AlphTransmissionPrefilterMip` | |
| `6b82bc7d22016cb5` | `CS_CollectTriangles_Meshlets` | |
| `5dc3b25986622949`, `6f225b641c5b0708` | `water_shading:CS_TransmissionVolumetrics_Tiled*` | |
| `55679a0547649d0b`, `89d08e561897d4e5`, `119ee96f602f1668`, `b96880482a17f632`, `1f1fbd86759b3da2`, `7168dd781ca7efb9`, `71883e40620a567a`, `0a5ecfee6b79e13b`, `11276d0c8bbe180a`, `21f7ad7863620328`, `7c9a6a83826cdfac` | not named | ? |

The structure builder's own pipelines are not in this list: they are kept off as a group
(rank 1). With `VICTORY_BVH_BUILDER=1` all 53 have host pipelines on this build (run
`20261124-203245-ap10-bvh`), but the owner's rule (2026-11-24) is that ray tracing runs on
the RT cores or is off, so the builder is not a gameplay path.

## Ray tracing, in one place

- **Shadow-ray traces** (5, `CS_TraceShadowRays_*`): `a descriptor read only as data`.
  Each picks its structure's buffer view out of the view heap at an index it computes and
  reads the view's address. A host table of each heap slot's address would clear 4 of the 5
  (upstream measured this on an RTX 3090 with fxceless/victory-fork#156); it is prepared,
  opt-in and unmerged, on the helper branch for #28, parked with ray tracing (owner,
  2026-11-24). The adaptive one still stops on a lane mask (reason 5).
- **sr_tracing** tiling and ray pre-pass: refused by the host (wave64).
- **Irradiance-cache shading**: translates on main.
- **Builder**: off, by rule (#27).
- The other 59 trace programs translate. Under RT-OFF (#27) their node tests are a clean miss.

## Getting the names for the rest

Only with the owner's leave (the precompile is the one allowed read of the game folder):

```
victory translate --host-lanes 32-32 --list <pack paths>
```

This prints every failure with its program's name, tallied by reason. The precompile's
`N newly refused` (on a fresh key) gives the same total, without the names.
