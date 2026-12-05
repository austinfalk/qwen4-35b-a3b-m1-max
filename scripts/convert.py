#!/usr/bin/env python3
"""Convert Qwen's Qwen4-35B-A3B release into the 8-bit MLX pack mlx-serve loads, optionally with AtomicChat's
uncensoring adapter merged first or another edit's weights in place of the release's. scripts/convert.sh runs
it, under the GPU lock, in the pinned environment.

    python -I scripts/convert.py SRC DST                                  the original
    python -I scripts/convert.py SRC DST --merge ADAPTER.gguf --scale S [--merge-sha256 HEX]
                                                                          AtomicChat's LoRA merged first
    python -I scripts/convert.py SRC DST --weights DIR                    an edited checkpoint's tensors

The trunk and the vision tower go through mlx-lm's Qwen4 port the way `mlx_lm.convert -q --q-bits 8
--q-group-size 64` does: every weight 8-bit affine in groups of 64 but the routers, the vision tower BF16.
mlx-lm skips the MTP head, so it is converted here into `model-mtp.safetensors`, as upstream's
ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit lays it out: 8-bit, its norms folded to `1 + w` like the trunk's, and the
router, the shared expert's gate and the hyper-connection injects in BF16. The head is quantized on the CPU and
the trunk on the GPU, as upstream's were: MLX rounds a half to even on the CPU and away from zero on the GPU, and
upstream's head bytes match the first, its trunk bytes the second. The tokenizer is the release's
`tokenizer-compat/`. scripts/verify-pack.py compares the result with upstream's pack.

A merge (scripts/merge-uncensoring.py) changes the release's BF16 tensors before anything else, in F32,
rounded once to BF16. `--weights` takes an edited checkpoint of the release instead: each of its tensors
replaces the release's of the same key and layout, and the release keeps the rest, the configs and the
tokenizer. The MTP head is the release's in every pack.

The pack is written to DST.partial and moved to DST when complete, with `.converted` naming its recipe.
"""
import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_map_with_path
from mlx_lm.utils import (_get_classes, get_total_parameters, load_config, load_model, quantize_model, save_config,
                          save_model)

BITS, GROUP = 8, 64
MTP_FILE = "model-mtp.safetensors"
# Norms stored as w for a 1 + w scale: mlx-lm's checkpoint._FOLD_ONE, and the MTP head's two input norms.
FOLD = ("q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight", "hc_norm.weight",
        "norm_key.weight", "norm_query.weight", "norm_conv.weight",
        "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight")
# MTP weights kept in BF16 although 8 bits could hold them.
MTP_DENSE = ("mlp.gate.weight", "mlp.shared_expert_gate.weight", "block_inject_weight.weight")
TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja")
# Preprocessor fields that name the release's remote code, which mlx-serve never runs.
REMOTE = ("processor_class", "auto_map")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# --- edits: release key -> a function of the release's tensor ----------------------------------------------

def load_merge():
    """scripts/merge-uncensoring.py, which a hyphen keeps from a plain import."""
    spec = importlib.util.spec_from_file_location("merge_uncensoring", Path(__file__).with_name("merge-uncensoring.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def apply_edits(weights, edits):
    """Edit the release's tensors in place, refusing any edit that names no tensor or does not fit it."""
    for key, edit in edits.items():
        if key not in weights:
            sys.exit(f"the edit names {key}, which the release does not have")
        w = weights[key]
        new = edit(w)
        if new.shape != w.shape or new.dtype != w.dtype:
            sys.exit(f"{key}: the edit gives {new.shape} {new.dtype}, the release holds {w.shape} {w.dtype}")
        weights[key] = new
    print(f"edited {len(edits)} tensors of the release", file=sys.stderr, flush=True)


def checkpoint_edits(ckpt, src):
    """An edited checkpoint of the release as edits: each of its tensors, loaded lazily, replaces the release's.
    It must hold every tensor of the release but the MTP head, so the pack never mixes the two. An edit hands its
    tensor over (pop), so once applied the model is its only owner: a reference kept here would hold every evaluated
    tensor, all 112 GB of them, until the conversion ends."""
    index = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    release = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    if kept := sorted(k for k in release if k not in index and not k.startswith("mtp.")):
        sys.exit(f"{ckpt} lacks {len(kept)} of the release's tensors outside the MTP head, such as {kept[0]}")
    shards = {f: mx.load(str(ckpt / f)) for f in sorted(set(index.values()))}
    if missing := [k for k, f in index.items() if k not in shards[f]]:
        sys.exit(f"{ckpt}: the index puts {len(missing)} tensors in shards that do not hold them, such as {missing[0]}")
    return {k: (lambda _, s=shards[f], k=k: s.pop(k)) for k, f in index.items()}


# --- the MTP head ------------------------------------------------------------------------------------------

def mtp_head(src):
    """The release's `mtp.*` tensors in the layout and widths of upstream's model-mtp.safetensors, built on the CPU,
    whose rounding upstream's head bytes follow."""
    with mx.stream(mx.cpu):
        head = _mtp_head(src)
        mx.eval(head)
    return head


def _mtp_head(src):
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}
    out = {}
    for k in sorted(index):
        if not k.startswith("mtp."):
            continue
        f = index[k]
        if f not in files:
            files[f] = mx.load(str(src / f))
        v = files[f][k]
        if k.endswith("mlp.experts.gate_up_proj"):
            base, mid = k[: -len("experts.gate_up_proj")], v.shape[-2] // 2
            out[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
            out[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
        elif k.endswith("mlp.experts.down_proj"):
            out[k[: -len("experts.down_proj")] + "switch_mlp.down_proj.weight"] = v
        elif k.endswith(FOLD):
            out[k] = 1.0 + v
        else:
            out[k] = v
    if not out:
        sys.exit(f"no mtp.* tensors in {src}")
    head = {}
    for k, v in out.items():
        if v.ndim >= 2 and v.shape[-1] % GROUP == 0 and not k.endswith(MTP_DENSE):
            q, s, b = mx.quantize(v, group_size=GROUP, bits=BITS)
            stem = k[: -len("weight")]
            head[stem + "weight"], head[stem + "scales"], head[stem + "biases"] = q, s, b
        else:
            head[k] = v
    return head


# --- the pack ----------------------------------------------------------------------------------------------

def model_classes(edits):
    """mlx-lm's classes, with the edits applied to the release's tensors before its own sanitize."""
    def get(config):
        model_class, args_class = _get_classes(config=config)
        if not edits:
            return model_class, args_class

        class Edited(model_class):
            def sanitize(self, weights):
                apply_edits(weights, edits)
                return super().sanitize(weights)
        return Edited, args_class
    return get


def convert(src, dst, edits, recipe):
    tmp = dst.with_name(dst.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    model, config = load_model(src, lazy=True, strict=True, get_model_classes=model_classes(edits))
    # mlx_lm.convert casts to the release's dtype first: a no-op on this BF16 release, kept for parity.
    dtype = getattr(mx, config["text_config"]["dtype"])
    cast = getattr(model, "cast_predicate", lambda _: True)
    model.update(tree_map_with_path(
        lambda k, v: v.astype(dtype) if cast(k) and mx.issubdtype(v.dtype, mx.floating) else v, model.parameters()))
    model, config = quantize_model(model, config, GROUP, BITS, mode="affine")
    params = get_total_parameters(model)
    print(f"writing the trunk to {tmp}", flush=True)
    save_model(tmp, model, donate_model=True)
    save_config(config, config_path=tmp / "config.json", keep_vision_config="vision_tower" in model.model)
    del model

    print("writing the MTP head", flush=True)
    head = mtp_head(src)
    mx.save_safetensors(str(tmp / MTP_FILE), head, metadata={"format": "mlx"})
    index_path = tmp / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    index["metadata"]["total_size"] += sum(v.nbytes for v in head.values())
    index["weight_map"].update({k: MTP_FILE for k in head})
    index["weight_map"] = dict(sorted(index["weight_map"].items()))
    index_path.write_text(json.dumps(index, indent=4))

    for name in TOKENIZER:
        shutil.copyfile(src / "tokenizer-compat" / name, tmp / name)
    for name in ("generation_config.json", "LICENSE"):
        shutil.copyfile(src / name, tmp / name)
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        p = {k: v for k, v in json.loads((src / name).read_text()).items() if k not in REMOTE}
        (tmp / name).write_text(json.dumps(p, indent=4) + "\n")

    (tmp / ".converted").write_text(json.dumps(recipe, indent=1) + "\n")
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)
    print(f"done: {dst}, {params / 1e9:.2f}B parameters in the trunk and vision tower, {len(head)} MTP tensors", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, help="the release, as downloaded")
    ap.add_argument("dst", type=Path, help="the pack to write")
    ap.add_argument("--merge", type=Path, help="AtomicChat's LoRA GGUF, merged before quantizing")
    ap.add_argument("--scale", type=float, help="the adapter's scale, as its card gives it")
    ap.add_argument("--merge-sha256", help="the adapter's SHA-256 as pinned: refuse a file that differs")
    ap.add_argument("--weights", type=Path, help="an edited checkpoint of the release, whose tensors replace its own")
    ap.add_argument("--recipe", default="{}", help="JSON the caller adds to .converted")
    args = ap.parse_args()
    if (args.merge is None) != (args.scale is None):
        ap.error("--merge and --scale go together")
    if args.merge and args.weights:
        ap.error("--merge and --weights are two different edits: give one")
    edits, recipe = {}, json.loads(args.recipe)
    if args.merge:
        digest = sha256(args.merge)
        if args.merge_sha256 and digest != args.merge_sha256:
            sys.exit(f"{args.merge} has SHA-256 {digest}, not the pinned {args.merge_sha256}")
        edits = load_merge().edits(args.merge, args.scale)
        recipe |= {"merge": args.merge.name, "merge_sha256": digest, "scale": args.scale}
    if args.weights:
        edits = checkpoint_edits(args.weights, args.src)
        recipe |= {"weights_index_sha256": sha256(args.weights / "model.safetensors.index.json")}
    convert(args.src, args.dst, edits, recipe)


if __name__ == "__main__":
    main()
