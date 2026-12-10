#!/usr/bin/env python3
"""Check on the GPU that kldref's streamed collector (deep-mountain/bench/mlxlm_collect.py --stream, settings
reference_stream) writes the bytes the whole model writes, on the release (settings reference) cut to its first
LAYERS layers: small enough for the whole model to load. deep-mountain's bench/test_mlxlm_collect.py checks the same
on a tiny random Qwen4 on the CPU.

    PYTHON -I scripts/stream-check.py [--layers 8]      PYTHON: settings python.mlxlm

The cut keeps the release's config but for the layer count and an n-gram vocabulary base of 100,000 (the PLE
tables 0.4 GB, not 38 GiB). It is built once in ~/.mlx-serve/reference/qwen4-stream-check (about 16 GB at 8
layers; delete that folder to remove it and both JSONs). Both collectors then read two corpus texts cut at 12,000
characters, past the indexer's 2,048-token budget, so its block picks run too; each prints its peak memory. Between
windows only: it refuses while the GPU lock is held, and does not take it.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOCK = Path("~/.mlx-serve/window.lock").expanduser()
DST = Path("~/.mlx-serve/reference/qwen4-stream-check").expanduser()
TEXTS = ["--chars", "12000", "docs/reference.md", "CHANGELOG.md"]
FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja",
         "generation_config.json")
NGRAM_CONSTANTS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")


def cut(src, dst, n):
    """The release at src, cut to its first n layers, as an MLX checkpoint in dst."""
    from mlx_lm.utils import _get_classes, load_config, load_model, save_config, save_model
    text = load_config(src)["text_config"]
    text.update(num_hidden_layers=n, layer_types=text["layer_types"][:n], ngram_vocab_size_base=100_000,
                ple_layer_ids=[i for i in text["ple_layer_ids"] if i <= n])

    def keep(k):  # the n-gram constants are rebuilt from the cut config, so the release's would not match
        layer = re.search(r"\.layers\.(\d+)\.", k)
        return (layer is None or int(layer[1]) < n) and k.rsplit(".", 1)[-1] not in NGRAM_CONSTANTS

    def classes(config):
        base, args = _get_classes(config)
        return type("Cut", (base,), {"sanitize": lambda self, w: base.sanitize(self, {
            k: v for k, v in w.items() if keep(k)})}), args
    model, config = load_model(src, lazy=True, model_config={"text_config": text}, get_model_classes=classes)
    tmp = dst.with_name(dst.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    save_model(tmp, model, donate_model=True)
    save_config(config, config_path=tmp / "config.json", keep_vision_config="vision_tower" in model.model)
    for name in FILES:
        shutil.copyfile(src / name, tmp / name)
    tmp.rename(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--layers", type=int, default=8)
    a = ap.parse_args()
    if a.layers < 4:
        sys.exit("--layers must be 4 or more: the model needs its first attention layer, the 4th")
    if LOCK.exists():
        sys.exit(f"{LOCK} is held: run this between windows")
    src = Path(json.loads((REPO / "bench" / "settings.json").read_text())["reference"]).expanduser()
    where = subprocess.run(["python3", str(REPO / "deep-mountain" / "bench" / "bench.py"), "where"], cwd=REPO,
                           capture_output=True, text=True, check=True)
    root = Path(where.stdout.strip()) / "corpus" / "kld"
    built = DST / "config.json"
    if not built.exists() or json.loads(built.read_text())["text_config"]["num_hidden_layers"] != a.layers:
        shutil.rmtree(DST, ignore_errors=True)
        t = time.time()
        cut(src, DST, a.layers)
        print(f"cut {src.name} to {a.layers} layers in {DST}: {time.time() - t:.0f} s", flush=True)
    out = {}
    for mode in ("whole", "streamed"):
        out[mode] = DST / f"{mode}.json"
        t = time.time()
        subprocess.run([sys.executable, "-I", str(REPO / "deep-mountain" / "bench" / "mlxlm_collect.py"),
                        *(["--stream"] if mode == "streamed" else []), "--root", str(root), str(DST),
                        str(out[mode]), *TEXTS], check=True)
        print(f"{mode}: {time.time() - t:.0f} s", flush=True)
    whole, streamed = (json.loads(out[m].read_text()) for m in ("whole", "streamed"))
    n = sum(len(d["tokens"]) for d in whole["docs"])
    if out["whole"].read_bytes() == out["streamed"].read_bytes():
        print(f"SAME: the streamed JSON is byte for byte the whole model's, {n} positions")
        return
    moved = [abs(x - y) for d, e in zip(whole["docs"], streamed["docs"])
             for x, y in zip(d["logprob"][1:], e["logprob"][1:])]
    tops = sum(x != y for d, e in zip(whole["docs"], streamed["docs"]) for x, y in zip(d["top"], e["top"]))
    sys.exit(f"DIFFERENT: {tops} of {n} positions' top-20 differ; the text token's logprob moves by up to "
             f"{max(moved, default=0):.3g}, {sum(m > 0 for m in moved)} positions in all")


if __name__ == "__main__":
    main()
