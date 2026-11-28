# DILIH — DropItLikeItsHot

**DILIH runs the Xbox Series build of a console title natively on Windows**, from game files you supply
yourself. The title's CPU code runs directly on the PC. DILIH provides the console's system services, turns
the console GPU's work into Direct3D 12, and recompiles the console's shaders for PC graphics cards.

**This repository contains no game files, code or assets.** You need your own copy of the game. DILIH is not
affiliated with or endorsed by the game's developer or publisher.

## Status (2026-11-25)

**Not playable yet: about 5 frames per second in the world.** Tested on Windows 11 with an NVIDIA RTX 5080
(16 GB) and 32 GB of RAM, Series X profile.

| | State |
|---|---|
| Boot, menus, start screen | work, 30 fps |
| Opening cutscene | plays from start to finish |
| Saves | the game autosaves and loads its checkpoint |
| Prologue | playable from the cell: walking, camera, HUD, objective hints, the interaction menu, talking to the cellmate, following the guard through the corridor and hall to the yard gate |
| Frame rate | **193 ms per frame (about 5.2 fps)** on the cutscene benchmark. It was 240 ms this morning, before split memory mode |
| Lighting | the title's ray-traced bounce light and shadows are not running yet. Simple stand-ins keep interiors readable, but areas that should be in shadow are too bright |
| Stability | no driver hangs or device loss in normal runs |
| Memory | about 26 GB for the process during play: keep plenty of free space for the Windows page file |

Where a frame's time goes today (median ms): CPU preparation 64, copies of game memory 34, copy-back 12,
work on the graphics card 120. The goal is 30 fps (33 ms).

## What makes DILIH different

**Split memory mode.** The console has one memory shared by its CPU and GPU. A PC has two: system RAM and
the graphics card's VRAM, with PCIe in between. DILIH treats the console's memory as split, and moves data
only when the other side actually needs it.

- **Stage 1, on by default.** Data the graphics card writes into write-combining memory stays on the card.
  The console's CPU never reads that memory back (measured: 0 reads over a whole play session). When the CPU
  updates such memory, only the bytes it changed are merged into the card's copy. Copy-back fell from about
  37 to 12 ms per frame, and copies from 165 to 82 MB per frame. `DILIH_SPLIT_MEM_WC=0` turns it off.
- **Stage 2, opt-in.** Shaders mark exactly which pages they write, in a bitmap kept in card memory
  (`DILIH_DIRTY_BITMAP=1`). It is correct, but neutral on speed so far.
- Measured and dropped: the card pulling changed pages itself, host copies in GPU upload heaps (Resizable
  BAR), predicted pre-loads, and demand paging (each is in the issue tracker with its numbers).

**Shader recompiler.** It turns the console GPU's machine code into DXIL, ahead of time and cached:
- 64-wide waves run on 32-wide PC hardware;
- clean-up passes cut the instruction count by about 43 %;
- 25,737 of 25,985 shader containers in the game's pack translate.

**Rendering.** Meshlet culling, per-draw descriptor tables, packed light read-back, the fog, shadow-mask,
hair, skinning, fire and material programs, gathers at a mip level, depth and stencil copies for compute,
textures streamed in part, writes seen through every view of a page (the walls and roofs of the prison),
and more.

**Speed.** Large game buffers are copied to the card and kept up to date by change tracking. Submissions are
sent ahead of the wait for the card, with a relay thread. Pipelines are prepared ahead and kept in a library.
An expensive compute pass with no visible effect is left out.

## In progress

- **Ray tracing on RTX RT cores (DXR, inline ray queries).** Hardware support is confirmed (tier 1.2), and
  the foundation is in. Next: the game's geometry into hardware acceleration structures, then the sun
  shadows first.
- **CPU side.** The descriptor and heap pass (~50 ms per frame today), lock contention, and a submission
  thread of DILIH's own.
- **Graphics card side.** The resolution the game is told to render at (it is told 4K today),
  shader-translator improvements, and an upscaler study.
- **Graphics fixes.** Blocky 8×8 edges on hair and faces, a missing torso on one character, stray triangles,
  and the shadow brightness above.

## Requirements

- Windows 10/11 x64, a CPU with AVX2 (on Windows 10, run `cargo xtask agility` once after building: it puts
  Microsoft's newer D3D12 runtime beside `dilih.exe`, since the in-box one stops at shader model 6.5)
- A Direct3D 12 graphics card with shader model 6.6 and mesh shaders (NVIDIA RTX 20 series or newer)
- Rust (the version pinned in `rust-toolchain.toml`)
- Plenty of free Windows commit: about 26 GB for the process during play. If `crashes.log` reports
  Windows error 1455, close other programs or give the page file more room.

## Build and run

```powershell
cargo xtask install-hooks           # asset-policy check on every commit (no game data in the repo)
copy dilih.example.toml dilih.toml  # then set your paths (outside the repository)
cargo build --release               # target\release\dilih.exe
cargo build --profile fast          # target\fast\dilih.exe: fat LTO, slower to build, fastest to run
cargo test --workspace              # needs no game data
```

Translate the shaders ahead of the first run (a few minutes; cached afterwards):

```powershell
target\release\dilih.exe translate --cache --pipelines --used-pipelines <game dir>\shaders.rpf <game dir>\<the title's exe> <game dir>\XboxBvhBuilder.dll <game dir>\amd_fidelityfx_upscaler_xbox.dll
```

Run the title:

```powershell
target\release\dilih.exe run <game dir>\<the title's exe> --execute
```

Or, for normal play:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\play.ps1 -Game "<game dir>\<the title's exe>"
```

- The window caption shows `DILIH <fps> fps <ms> ms/frame`.
- Saves, settings and `crashes.log` live in `%LOCALAPPDATA%\dilih\data`. The shader cache and pipeline
  library live in `%LOCALAPPDATA%\dilih\cache`.

Input: XInput pads (a DualShock or DualSense works through DS4Windows). With no pad connected, the keyboard
acts as one while the game window has focus:

| Keys | Pad |
|------|-----|
| W A S D / I J K L | left / right stick |
| arrows | D-pad |
| Enter, Backspace, X, Y | A, B, X, Y |
| Q / E, Z / C | shoulders, triggers |
| F / H | stick clicks |
| Esc, Tab | Menu, View |

## Commands

```
dilih run <exe> [--execute] [--unimplemented trap|zero] [--strict]
          [--console series-x|series-s] [-- <title arguments>]
dilih translate [paths...] --cache [--pipelines [--used-pipelines]] [--jobs N]
dilih translate [paths...] [--validate] [--pipelines] [--list] [--jobs N]
dilih inspect <exe|dll> [--imports] [--exports]
dilih census [paths...] [--missing] [--strict]
dilih shader-info [paths...] [--verbose] [--disasm]
dilih lib-exports <import.lib> [--list]
dilih config
```

## Switches

Behaviour is tuned with environment variables named `DILIH_*`. Each one is documented in a comment where
the code reads it. Commonly used:

| Variable | Effect |
|----------|--------|
| `DILIH_SPLIT_MEM_WC=0` | turn split memory stage 1 off |
| `DILIH_DIRTY_BITMAP=1` | split memory stage 2 (shaders mark the pages they write) |
| `DILIH_DISPLAY_MODE=WxH` | the display size reported to the game (default 3840x2160) |
| `DILIH_PIPELINE_WAIT_MS=24` | a shorter per-frame wait for pipelines still being built |
| `DILIH_CAS=0.7` | Series S: sharpen the upscaled picture (FidelityFX CAS, 0 to 1, off by default; from scarlet-fps) |
| `DILIH_CLAMP_AFTER_WRITER=1` | single indirect draws whose arguments shaders of their list wrote are sanitized in place by one pass, then drawn directly instead of clamped one by one (off by default; from Neptune_VI) |
| `DILIH_AMBIENT_STUB=0`, `DILIH_SHADOWMASK_STUB=0` | turn the lighting stand-ins off |
| `DILIH_RT_HW=1` | ray tracing on the RT cores (DXR inline ray queries against a host scene built from the title's structures; RT-HW-1..3, #29; off by default, not yet checked in the game; see [docs/rt-hardware-path.md](docs/rt-hardware-path.md)) |
| `DILIH_ACTIVATE_RAYS=1` | run the screen-probe ray activation pass (off: costs ~20 ms with no visible change) |
| `DILIH_LOG=<target>=debug,...` | more logging (a release build logs info and above) |
| `DILIH_PRESS_FILE=<file>` | presses pad buttons appended to the file (automation) |
| `DILIH_D3D12_DRED=1` | on a GPU failure, report the commands in flight |
| `DILIH_GPU_TIMING=1` | time every list on the card (for profiling; not the game's frame rate) |
| `DILIH_REPLAY_RECORD=<dir>` | (diagnostics) records complete compute dispatches as compressed `.vreplay` fixtures (never commit); filter with `DILIH_REPLAY_HASHES`, cap with `DILIH_REPLAY_COUNT` (10), `DILIH_REPLAY_MAX_MB` (16), `DILIH_REPLAY_FRAME` (1) |
| `DILIH_REPLAY_DIR=<dir>` | replays every `*.vreplay` fixture in `<dir>` in `cargo test -p victory-gpu --lib replay_recorded_fixtures` (`DILIH_WARP=1` for WARP, `DILIH_REPLAY_ULP=<n>` for float tolerance) |

A diagnostics build adds capture and debugging aids:
`cargo build --profile diag --features diagnostics` builds `target\diag\dilih.exe`. Every build
appends crashes and GPU failures to `crashes.log` in the data folder.

## Linux

The workspace builds, tests and runs its file-side commands natively on Linux. The game itself runs through
Proton: build with `cargo win`, run with `proton/run.sh` (see [docs/proton.md](docs/proton.md)).

## Development

- Work goes to the **`dev`** branch for testing. `main` is updated from `dev` once a build is verified.
- Changes are measured before they become defaults:
  - a benchmark of the opening cutscene (median and p90 frame time, split by CPU preparation, copies,
    copy-back and the card);
  - screenshots along the prologue route.
- Risky or speed changes ship behind an off-by-default switch.
- No game data is ever committed: the asset-policy hook checks every commit.

## License and credits

DILIH is free software under the GNU General Public License v3.0 or later (see `LICENSE`). It builds on code
from the VIctory project (Marvisak and contributors) and on community forks. Their authors are credited in
the commit history and in the code.
