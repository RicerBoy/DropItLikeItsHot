# DILIH (DropItLikeItsHot)

**A stable 30 fps in the open world** — RTX 5080, Xbox Series X mode (`-Console series-x`).

A build of the VIctory layer for running your own Xbox Series dump of the title on a Windows PC with an NVIDIA
card. Its aim is to be the most stable public build with the highest frame rate. It runs in Xbox Series S mode
by default and in Series X mode too; with a better GPU, use Series X for the better picture.

What DILIH gives you:

- **Speed:** less CPU time in the copy path and on the submitting thread; large buffers stay on the card.
- **NVIDIA-tuned renderer:** settings and memory budgets for 8 GB and larger GeForce cards.
- **Picture fixes:** lighting and reflections stand-ins, the BC7 texture fix, the open-water fix.

**This repository contains no game files, code or assets.** You need your own copy of the title. It is not
affiliated with or endorsed by the title's developer or publisher.

## What we measured

| PC | Mode | Where | Frame rate |
|---|---|---|---|
| RTX 5080 16 GB | Series X | open world | **stable 30 fps** (33 ms a frame) |
| RTX A4500 20 GB, 4 cores / 8 threads | Series S | first spawn | about 13 fps (78 ms a frame) |

On the smaller PC (4 cores / 8 threads, RTX A4500 20 GB), Series S mode, standing at the first spawn, release
builds, compared with the build DILIH started from:

| | earlier build | DILIH |
|---|---|---|
| Frame time | 85 ms | 78 ms |
| Submitting thread, preparing | 64 ms | 58 ms |
| Copied back from the card each frame | 21 MB | 0.6 MB |

Of the public builds we have run, DILIH is the fastest. We have not measured every public build, and numbers
on other hardware will differ: the CPU matters as much as the card (the submitting thread prepares every frame).

## Install and run

You need Windows 10 or 11, an NVIDIA RTX card with a recent driver, 32 GB of RAM, [Rust](https://rustup.rs) and
the Visual Studio C++ Build Tools (with the Windows SDK).

1. Build once, from inside this folder:
   ```powershell
   cargo build --release --bin victory
   ```
2. Start the game (or double-click `Play-DILIH.cmd` and drop the game's exe on it the first time):
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\play-3070.ps1 -Game "C:\path\to\game_scarlett_master.exe"
   ```

The window title shows `COMPILING SHADERS (n left)` while shaders are being prepared and `WARMED UP` when they
are done. The first start is the slowest; the picture can have black or missing parts until it says `WARMED UP`.
Logs are written to `runs\`.

## Options

Add these to the start command.

| Option | What it does |
|---|---|
| `-Console series-x` | Runs the title as an Xbox Series X: better picture, more work for the card. The default is Series S. The optimisations work in both; on a higher-end GPU choose Series X. |
| `-ProbeRays` | Lights the scene with the title's own light probes instead of the estimate. Brighter, more natural shade and nights; costs a few milliseconds a frame on the card. |
| `-MipDrop 0` | Full texture detail. The default (`1`) drops the top level of large textures to fit 8 GB cards; use `0` with 12 GB or more. |
| `-RayTracing` | The title's own ray tracing. Best light, much slower. |
| `-Prewarm` | Translates all shaders before the first start instead of while playing. |
| `-AutoA 200` | Presses A through the start screens for that many seconds. |

## What DILIH changes

Code:
- Copy-back limit (`VICTORY_GPU_BACK_MAX_KB`): large buffers the title's shaders write stay on the card.
- Title writes handled beside the write guards (`VICTORY_COPY_BESIDE`, `VICTORY_STORE_BESIDE`): fewer write faults.
- The lighting stand-in, reflections stand-in (`VICTORY_AMBIENT_SPECULAR`) and BC7 rotation fix.
- Window title with the shader state.
- More switches that are off unless set: `VICTORY_TILED`, `VICTORY_ASK_QUIET`, `VICTORY_VIEW_KNOWN`,
  `VICTORY_ARM_SPAN`, `VICTORY_AMBIENT_ONCE`, `VICTORY_AMBIENT_LEFTOVER`.

Launcher defaults (`scripts\play-3070.ps1`):
- `VICTORY_REFRESH_ONCE=0`: with 1, stretched meshes and corrupted posters.
- The water's two tiled light programs are left out (`5dc3b25986622949`, `6f225b641c5b0708`): on NVIDIA cards
  they leave dark tiles and black foam on open water. The water is a little darker and bluer without them.
- `VICTORY_COPY_BESIDE=1`, `VICTORY_STORE_BESIDE=1`, `VICTORY_GPU_BACK_MAX_KB=1024`, `VICTORY_AMBIENT_SPECULAR=1`.

## Known limits

- About 1,100 pipelines are rebuilt at every start: loading them from disk can give wrong colour grading on
  NVIDIA cards. On a slow CPU this takes several minutes.
- With the default lighting estimate, deep shade and nights are darker than they should be. `-ProbeRays` is the
  fix for now.
- A first start with an empty shader cache has not been timed on this build.

## Credits and licence

DILIH is free software under GPL-3.0-or-later (`LICENSE`). It builds on
[Marvisak/VIctory](https://github.com/Marvisak/VIctory),
[fxceless/victory-fork](https://github.com/fxceless/victory-fork),
[Op-lite/victory-scarlett](https://github.com/Op-lite/victory-scarlett),
[Yaekai/victory-scarlett-3070](https://github.com/Yaekai/victory-scarlett-3070),
[trustno1-coder/VIctory-NVIDIA](https://github.com/trustno1-coder/VIctory-NVIDIA) and
[Korsuma/scarlet-fps](https://github.com/Korsuma/scarlet-fps); their authors are credited there. Background
notes on the renderer: [docs/README-3070-fork.md](docs/README-3070-fork.md).
