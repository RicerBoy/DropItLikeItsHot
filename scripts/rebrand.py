"""Rebrand the tree from VIctory names to DILIH names (DropItLikeItsHot).

    python -I scripts/rebrand.py [--check] [ROOT]

Idempotent: run it again after merging or porting code from upstream VIctory
or its forks, which use the old names. Renames tracked files and folders with
`git mv` and rewrites text in tracked files. --check only reports what would
change (non-zero exit if anything would).

What changes:
- `VICTORY_*` switches -> `DILIH_*`
- crates `victory-<x>` / `victory_<x>` -> `dilih-<x>` / `dilih_<x>`, the app and
  binary `victory` -> `dilih`, `victory.toml` -> `dilih.toml`, `.victory-root`
  -> `.dilih-root`, the data/cache folder `%LOCALAPPDATA%\\victory` -> `dilih`
- the product name `VIctory` in code and scripts -> `DILIH`

What stays (on purpose):
- credits and links to upstream (`Marvisak/VIctory`, `fxceless/victory-fork`,
  `victory-gta6`, `victory-amd`, ...): GPL-3.0 attribution, and the links must
  keep working. Markdown keeps `VIctory` where it names the upstream project.
- `KEEP` below: byte strings the title can see (a 7-byte controller id).
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

CRATES = "core|formats|game|gpu|hle|loader|pe|pipeline|shader|probe"
KEEP = ['copy_from_slice(b"victory")']  # gameinput device id: 7 bytes the title may store

RULES = [
    (re.compile(r"VICTORY_"), "DILIH_"),
    (re.compile(r"\bvictory_"), "dilih_"),
    # crate names cannot collide with the forks' repo names (victory-fork, victory-gta6, ...)
    (re.compile(rf"(?<!\w)victory-({CRATES})\b"), r"dilih-\1"),
    (re.compile(r"(?<![\w-])\.victory-root\b"), ".dilih-root"),
    (re.compile(r"\bvictory-memory-map\b"), "dilih-memory-map"),
    (re.compile(r"\bCARGO_BIN_EXE_victory\b"), "CARGO_BIN_EXE_dilih"),  # Cargo names it after the binary
    # our own names in strings (threads, temp files, DLL images): "victory-..." but not the forks'
    (re.compile(r'"victory-(?!fork|gta6|amd|world|nvidia|all-forks)'), '"dilih-'),
    # the word `victory` (binary, package, commands, paths like ./victory.toml or
    # %LOCALAPPDATA%/victory): not inside other names (victory-fork) nor ScarlettPort's runtime/victory
    (re.compile(r"(?<![\w-])(?<!runtime/)victory(?![\w-])"), "dilih"),
]
# the product name, in code and scripts only (Markdown keeps it where it credits upstream)
PRODUCT = re.compile(r"VIctory")
CODE_EXT = {".rs", ".ps1", ".sh", ".cmd", ".bat", ".toml", ".yml", ".yaml", ".py", ".json", ".hlsl", ".txt"}
CREDIT = re.compile(r"github\.com|Marvisak|upstream|fork of|credits?\b", re.I)
SKIP_EXT = {".bin", ".png", ".jpg", ".jpeg", ".dll", ".exe", ".lib", ".pdb", ".zip", ".gz"}
SELF = "scripts/rebrand.py"


def git(root: Path, *a: str) -> str:
    return subprocess.run(["git", *a], cwd=root, check=True, capture_output=True, text=True).stdout


def new_text(text: str, code: bool) -> str:
    keep = {}
    for i, k in enumerate(KEEP):
        token = f"\0KEEP{i}\0"
        keep[token] = k
        text = text.replace(k, token)
    for rx, rep in RULES:
        text = rx.sub(rep, text)
    if code:
        text = "\n".join(l if CREDIT.search(l) else PRODUCT.sub("DILIH", l) for l in text.split("\n"))
    for token, k in keep.items():
        text = text.replace(token, k)
    return text


def new_path(path: str) -> str:
    parts = path.split("/")
    out = []
    for p in parts:
        p = re.sub(rf"^victory-({CRATES})$", r"dilih-\1", p)
        p = re.sub(r"^victory$", "dilih", p)
        p = re.sub(r"^\.victory-root$", ".dilih-root", p)
        p = re.sub(r"^victory(\.example)?\.toml$", r"dilih\1.toml", p)
        p = re.sub(rf"^victory-({CRATES})(-.*)$", r"dilih-\1\2", p)
        out.append(p)
    return "/".join(out)


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--check" in sys.argv
    root = Path(args[0] if args else ".").resolve()
    files = [f for f in git(root, "ls-files").splitlines() if f]
    changed = 0
    for f in files:
        if f == SELF or Path(f).suffix.lower() in SKIP_EXT:
            continue
        p = root / f
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError):
            continue
        new = new_text(text, Path(f).suffix.lower() in CODE_EXT or Path(f).name in ("Cargo.lock",))
        if new != text:
            changed += 1
            if not check:
                p.write_text(new, encoding="utf-8", newline="")
    moves = sorted({(f, new_path(f)) for f in files if new_path(f) != f})
    if not check:
        for old, new in moves:
            (root / new).parent.mkdir(parents=True, exist_ok=True)
            git(root, "mv", old, new)
        # git mv leaves the old folders behind empty, and Cargo's `crates/*` would take them as members
        for old, _ in moves:
            d = (root / old).parent
            while d != root and d.exists() and not any(d.rglob("*.*")) and not any(f.is_file() for f in d.rglob("*")):
                for sub in sorted(d.rglob("*"), reverse=True):
                    sub.rmdir()
                d.rmdir()
                d = d.parent
    print(f"{'would change' if check else 'changed'} {changed} files, {'would move' if check else 'moved'} {len(moves)} paths")
    return 1 if check and (changed or moves) else 0


if __name__ == "__main__":
    sys.exit(main())
