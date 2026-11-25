# test/all-forks: the community forks' fixes in one branch

A test branch that merges the fixes of the VIctory forks into one build, to see what they do
together on one machine. It is a snapshot (2026-11-24); the forks move several times an hour.

No game files are in this repository. You need your own dump of the title.

## What is merged

| Source | What |
|---|---|
| [Marvisak/VIctory](https://github.com/Marvisak/VIctory) | the project this all comes from |
| asdaasdsaddf/VIctory `test/fx-prs` | the base of this branch |
| fxceless/victory-fork PR #282 | offline shader and pipeline warm-up (`translate --cache --pipelines`) |
| triippywhale/victory-fork `main` (371ba00) | everything |
| fxceless/victory-fork `main` (310c6eb) | in through triippywhale's port, plus 310c6eb picked directly |
| fxceless/victory-fork PR #613 | `VICTORY_SKIP_BINK=1`: skip the startup movies |
| uiliannn/VItoriaBr `main` (3a9e747) | merged |
| myokex/victory-amd | bddfb4a (textures with only their smaller mips) and 892d259 (compute group numbering) |
| JoshuuDev/victory-amd 10ea38e | the `fread` half (the DirectStorage half is covered by triippywhale e9a8294) |

## What is not merged

- myokex/victory-amd 4436f8f (texture spans, lost views, dispatches in parts): 23 conflicts against
  code triippywhale has rewritten since.
- Where two forks solve one thing differently, one version is kept: triippywhale's depth bounds
  test (not fxceless #82), its signature element order, and its descriptor addresses by computed
  heap index (uiliannn's `SLOT_VIEWS` table is present beside it).
- Upstream Marvisak/VIctory `main` past the forks' base.

## Measured on one PC

RTX 4090 24 GB, Ryzen 7 9800X3D, 32 GB RAM, Windows 11. The title's opening and first minutes of
play, 5-minute runs, diagnostics build, `VICTORY_PIPELINE_WAIT_MS=3000 VICTORY_RELAY=2`, caches warm.
Frame rates are medians of the last 90 seconds. Single runs: treat differences under half a frame
per second as noise.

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

Picture with this branch in those runs: chain-link fence, lighting, clothes and rooms as they should
be. On older builds the same scenes came out wrong on about half the launches, so one good run is
not proof.

## Running it

```powershell
cargo build --release -p victory
powershell -ExecutionPolicy Bypass -File .\warm-fast.ps1 -Full -GameDir "<your game folder>"
powershell -ExecutionPolicy Bypass -File .\jogar-all-forks.ps1 -Game "<your game folder>\<the game's exe>"
```

`warm-fast.ps1` without `-Full` builds only the pipelines earlier runs asked for (about 3.5 minutes
from cold here, against about 6 for everything).
