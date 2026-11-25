# Dirty pages: shaders report what they write (split memory mode, stage 2)

Switch: `VICTORY_DIRTY_BITMAP=1` (off by default). Issue #53, umbrella #48.
Code: `crates/victory-gpu/src/dirty.rs` (host side),
`victory_shader::emit::SLOT_DIRTY` and `Lower::mark_store` (translator).

## The problem

Title memory that shaders write lives in host copies. A list declares the
ranges its shaders may write (`Shadow::gpu_writes`). The copy is snapshotted
before the submission, and after it lands the relay's copy-back thread
compares every declared byte with the snapshot to find what the card
changed. In the world (ap27-def1, RTX 5080) that was 108.7 MB compared in 326
ranges per frame (104 MB snapshotted), and the thread spent ~39-41 ms per
frame landing. Most of those bytes do not change: the title declares whole
buffers (its 174 MB GPU heap among them), and a dispatch writes a few pages.

## The design

Shaders say which pages they wrote, and the host compares only those.

| part | where | what |
|---|---|---|
| marks | translator, every store and atomic through an unordered buffer view of the view heap | the 64 KiB title pages of the access's first and last byte: one load if the page is marked already, else an atomic OR of its bit and one of its group's summary bit |
| dirty table | per host view heap, upload buffer of 2^21 x 2 dwords (16 MiB) | per slot: the title page of the view's first byte; that byte's offset in its page (bits 0-15) and the view's bytes per element (16-31). `DIRTY_NONE`: unknown; `DIRTY_DROP`: not an unordered buffer view (stores go nowhere) |
| bitmap | per host list, pooled, 256 KiB in the card's memory (the marks' loads and atomics stay off PCIe); the list's close copies it into a 256 KiB read back and clears it from a buffer of zeroes | dword 0: a store went through an unknown slot; 64 dwords of summary (a bit per 1024 pages); 2^21 page bits (title memory below 128 GiB; the last page is the overflow) |
| declarations | `Step::GpuWrite`'s flag | what a stage's tables and heap picks declare while its shader is a marking one is *marked*; root views, title memory by address and our own work stay *unmarked* |
| landing | `relay_hand_back` | of each declared range: the marked pages, plus whatever some list of the landing declared unmarked (compared whole); everything when the marks cannot be trusted |

Page size: 64 KiB, the unit the copy-back already compares in (`PIECE`) and
that write watching guards (`watch::PAGE`). The spec asks for 4 KiB.
`DIRTY_PAGE_SHIFT` can go down to 12 later, at 16x the bitmap (4 MiB per
list).

## Why it is safe

- **A stale entry can never mark the wrong page.** Every write of a slot's
  descriptor goes through `HostHeap::cpu`, which first makes the slot's
  entry unknown. Only the paths that made the view then set its real entry
  (`make_at`, `mirror`) or `DROP` (null views, SRVs, constants). A store
  through an unknown slot raises the flag, and the landing compares
  everything. The page is written last, so a half-written entry is never
  another view's page.
- **Writes the marks don't see are declared unmarked:** root views, title
  memory by address, our own passes, and lists recorded outside a marking
  stage.
- **A list sent again before its reset** finds its bitmap spent, and that
  landing compares everything.
- **Structured stores** mark the pages for both the program's stride and the
  view's (they should be the same).
- **The snapshot is still taken**, so the merge stays byte-exact (only the
  bytes the card changed, the title's own writes kept).

## What it does not do (yet)

- **It does not drop the snapshot** (104 MB per frame of copies on the
  submitting thread). Upstream Marvisak cd94d353 drops it for marked copies:
  write watching saves a page's bytes on the title's first write while
  shaders may be writing it. That is the follow-up, once the compare saving
  is measured.
- **The sync path (`hand_back`, relay off) still compares everything.** The
  relay is on by default.
- **Copies in the card's memory** keep their own compare on the card.

## Measure

The frame-rate line gets `dirty pages per frame (VICTORY_DIRTY_BITMAP=1):
N landings by marks, M comparing everything (by why); P pages marked; of X MB
declared written Y MB compared; B bitmaps`. Next to it, the existing `shader
writes looked for on the CPU per frame` line shows the compare falling.
`copying back` on the frame line is the thread's time. Watch `on the card`
for the cost of the marks.

## Measured (iteration 30, RTX 5080, `--bench 120 --warmup 150`)

| run | bitmap | median ms | on the card | copying back | MB compared |
|---|---|---|---|---|---|
| ap30-def3 / def4 | off | 224.8 / 200.8 | 141.8 / 121.8 | 14.2 / 12.5 | 110 |
| ap30-dirty1 | system memory | 287.5 | 213.5 | 7.1 | 19.4 |
| ap30-dirtycard3 / 4 | card memory | 214.9 / 211.8 | 130.1 / 129.9 | 7.6 / 7.3 | 17.8 |

Every landing trusted the marks (0 compared everything), ~1,800 pages
marked per frame. In system memory the marks cost ~90 ms on the card;
in the card's memory ~8 ms, about what the compare saves on the relay
thread: neutral, so it stays off. It is the base for dropping the
snapshots (104 MB per frame in preparing).
