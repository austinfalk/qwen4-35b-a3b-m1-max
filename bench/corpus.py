#!/usr/bin/env python3
"""Rebuild the frozen texts the harness reads, byte for byte, from mlx-serve at the pinned commit
(MLX_SERVE_COMMIT in scripts/pins.sh), into bench/out/corpus/.

- gate.txt: GATE_FILES, upstream's own docs and scripts, joined and repeated 16 times: about 1.5 MB. The prompts
  for prefill, follow-ups, depth and the needles are cut from it.
- grow.txt: mlx-serve's own source, every tracked file with a GROW_EXT suffix outside a dot folder, sorted by path,
  each under a `=== path ===` header, which `grow` feeds to a conversation 50K tokens a turn. A build tree is no
  substitute: its sorted dot folders put .zig-cache first.
- kld/: KLD_FILES, the eight files upstream's tests/inkling2_kld.py reads by default, copied byte for byte. Its
  compare refuses two runs whose texts tokenize differently, so the texts stay at the pin while the tree moves.

It reads the source tree bench/build.sh clones, so run that first.

   python3 bench/corpus.py
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SRC = Path("~/.mlx-serve/builds/qwen4-src").expanduser()  # MLX_SERVE_SRC in scripts/lib.sh
# Every result, log and corpus of this harness, in one place outside the checkouts, so no worktree keeps its own
# ledger. BENCH_OUT moves it; bench.py and window.sh read the same.
BENCH_OUT = Path(os.environ.get("BENCH_OUT") or "~/.mlx-serve/bench/qwen4").expanduser()
OUT = BENCH_OUT / "corpus"

GATE_FILES = ["README.md", "docs/cli.md", "docs/models.md", "docs/performance.md", "docs/known-issues.md",
              "docs/faq.md", "docs/integrations.md", "docs/building.md", "scripts/build-mlx.sh",
              "scripts/fetch-llama.sh", "scripts/fetch-zig.sh"]
KLD_FILES = ["docs/reference.md", "src/plugins/inkling2/kernels.zig", "CHANGELOG.md", "tests/convert_inkling2.py",
             "app/CLAUDE.md", "README.md", "src/host/chat/AGENTS.md", "docs/recipes/add-a-model.md"]
GROW_EXT = (".zig", ".md", ".py", ".metal", ".c", ".h", ".cpp")


def pinned_commit():
    """MLX_SERVE_COMMIT from scripts/pins.sh."""
    return re.search(r"^MLX_SERVE_COMMIT=([0-9a-f]{40})$", (REPO / "scripts" / "pins.sh").read_text(), re.M)[1]


def git(repo, *args, **kw):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, **kw).stdout


def source_text(root):
    """Every GROW_EXT file under root outside a dot folder, sorted by path, each under a header."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in GROW_EXT
                   and not any(part.startswith(".") for part in p.relative_to(root).parts))
    return "".join(f"\n=== {p.relative_to(root)} ===\n" + p.read_text(errors="replace") for p in files)


def main():
    commit = pinned_commit()
    if subprocess.run(["git", "-C", str(SRC), "cat-file", "-e", f"{commit}^{{commit}}"],
                      capture_output=True).returncode:
        raise SystemExit(f"no mlx-serve commit {commit[:8]} in {SRC}: run sh bench/build.sh first")
    OUT.mkdir(parents=True, exist_ok=True)
    block = "\n\n".join(f"=== {f} ===\n" + git(SRC, "show", f"{commit}:{f}", text=True) for f in GATE_FILES)
    (OUT / "gate.txt").write_text("\n\n".join([block] * 16))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["tar", "-x", "-C", tmp], input=git(SRC, "archive", commit), check=True)
        (OUT / "grow.txt").write_text(source_text(Path(tmp)))
    shutil.rmtree(OUT / "kld", ignore_errors=True)
    for f in KLD_FILES:
        (OUT / "kld" / f).parent.mkdir(parents=True, exist_ok=True)
        (OUT / "kld" / f).write_bytes(git(SRC, "show", f"{commit}:{f}"))
    print(f"corpus in {OUT}, from mlx-serve {commit[:8]}")


if __name__ == "__main__":
    main()
