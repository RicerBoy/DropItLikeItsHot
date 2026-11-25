# A test merge of VIctory and its forks

**This is not an original project, and the owner of this repository did not write it.**
Everything that makes it work is [VIctory](https://github.com/Marvisak/VIctory) by Marvisak and its
contributors, and the fixes of the community forks listed below. This repository only puts their
branches together in one place to see how they behave together on one PC, and records what was
measured. If something here is useful, the credit belongs to the people in the table and to the
authors named in the commit history (about 110 of them).

No game files are in this repository. You need your own dump of the title.

## Whose work this is

| Source | What comes from it |
|---|---|
| [Marvisak/VIctory](https://github.com/Marvisak/VIctory) | the project itself: loader, runtime services, Direct3D 12 back end, shader recompiler |
| [fxceless/victory-fork](https://github.com/fxceless/victory-fork) | the fork the others build on; `main` (310c6eb), PR #282 (offline warm-up, by t4l03) and PR #613 (`VICTORY_SKIP_BINK`, by C-GDev) |
| [triippywhale/victory-fork](https://github.com/triippywhale/victory-fork) | `main` (371ba00), merged whole: the largest share of the fixes here |
| [uiliannn/VItoriaBr](https://github.com/uiliannn/VItoriaBr) | `main` (3a9e747), merged whole |
| [myokex/victory-amd](https://github.com/myokex/victory-amd) | bddfb4a (textures with only their smaller mips) and 892d259 (compute group numbering) |
| [JoshuuDev/victory-amd](https://github.com/JoshuuDev/victory-amd) | 10ea38e, the `fread` half (by Joshua Odom) |
| asdaasdsaddf/VIctory `test/fx-prs` | the branch this merge started from (by julio, with fork pull requests by others) |

Every one of those commits keeps its original author in the history. The licence is theirs too:
GPL-3.0-or-later, as in `LICENSE`.

## What was added in this repository, and nothing more

- **Merge commits** joining the branches above.
- **Glue where two forks met**, about thirty lines in all, none of it a fix of its own:
  `Shader::new` keeps PR #282's constructor with triippywhale's two new fields; `read_stream` keeps
  PR #282's return value and calls triippywhale's `graphics.settle()`; `host_shader_linked` is
  written against PR #282's cache function; `heap_views` calls `heap_buffers` with this tree's
  arguments; export lists and match arms keep both sides.
- **Choices between two versions of one thing**, always someone else's code: triippywhale's depth
  bounds test (not fxceless #82), its signature element order and its descriptor addresses by
  computed heap index (uiliannn's `SLOT_VIEWS` table is present beside it).
- **Two scripts**: `jogar-all-forks.ps1` (start the title with three existing switches turned on)
  and `warm-fast.ps1` (calls the warm-up PR #282 provides).
- **This file.**

The merges, the glue and the scripts were made with [Claude Code](https://claude.com/claude-code);
the commits say so.

## What is not merged

- myokex/victory-amd 4436f8f (texture spans, lost views, dispatches in parts): 23 conflicts against
  code triippywhale has rewritten since.
- Upstream Marvisak/VIctory `main` past the forks' base.

## Measurements on one PC

These are observations of other people's code, not improvements to it. RTX 4090 24 GB, Ryzen 7
9800X3D, 32 GB RAM, Windows 11. The title's opening and first minutes of play, 5-minute runs,
diagnostics build, `VICTORY_PIPELINE_WAIT_MS=3000 VICTORY_RELAY=2`, caches warm. Frame rates are
medians of the last 90 seconds. Single runs: treat differences under half a frame per second as
noise. The switches in the table already exist in the forks' code, off by default.

| Switches added | fps | Notes |
|---|---|---|
| none | 3.7 | 271 ms a frame: 82 preparing, 165 on the card |
| `VICTORY_INDIRECT_WINDOW=1` | 5.2 | card time 89 ms |
| `VICTORY_CARD_WINDOWS_MB=4096` | 4.7 | hard page-ins fall from about 37,000 to about 1,100 a second |
| `VICTORY_CARD_REHASH_RUNS=1` | 4.3 | |
| the three together | 4.9 to 5.2 | at about 5,600 draws a frame; 7 fps in a scene of 2,750 draws |
| `--console series-s` | 6.0 | 3D picture black: the upscaler's pipelines come through device slot 0x218, not implemented |

Where the card's time goes (`VICTORY_GPU_TIMING=1 VICTORY_D3D12_DRED=1`): 129 ms a frame over 1,077
kinds of commands, of which 88 ms is 4,500 indirect draws and 33 ms is 3,800 dispatches. No single
shader stands out. The card is about 65% busy and draws about 130 W throughout.

A 12-minute session with the three switches ran without a crash: 3 to 6 fps in play, under 1.5 fps
while the next scene streamed in. Picture in those runs: chain-link fence, lighting, clothes and
rooms as they should be. On older builds the same scenes came out wrong on about half the launches,
so one good run is not proof.

## Running it

```powershell
cargo build --release -p victory
powershell -ExecutionPolicy Bypass -File .\warm-fast.ps1 -Full -GameDir "<your game folder>"
powershell -ExecutionPolicy Bypass -File .\jogar-all-forks.ps1 -Game "<your game folder>\<the game's exe>"
```

`warm-fast.ps1` without `-Full` builds only the pipelines earlier runs asked for (about 3.5 minutes
from cold here, against about 6 for everything).
