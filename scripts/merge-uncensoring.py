#!/usr/bin/env python3
"""AtomicChat's uncensoring adapter for Qwen4-35B-A3B, as edits to the release's BF16 tensors:
W' = W - s r (r^T W) at the 122 sites it names (each layer's routed experts' and shared expert's down projections,
each Gated DeltaNet and sparse-attention output projection, the PLE value projection, the token embedding).

The adapter is a rank-1 LoRA in GGUF (`Qwen4-35B-A3B-Uncensored-LoRA.gguf`, lora_alpha 1) whose lora_b at each site is
a unit direction r in the residual stream (one an expert in a routed bank) and whose lora_a is -r^T W, so the card's
`--lora-scaled ADAPTER:1.8` adds -1.8 r r^T W. As in the sibling Inkling repo's merge, only the directions are read and
the projection is applied to the release's own weights, in F32, rounded once to BF16; for the token embedding, whose
rows live in the residual stream, W' = W - s (W r) r^T. scripts/convert.py applies these before quantizing.

    python -I merge-uncensoring.py check RELEASE ADAPTER.gguf    every site's lora_a against -r^T W of the release:
                                                                 proves the site map and that the edit is this projection
Needs only mlx (the converter's environment).
"""
import json
import re
import struct
import sys
from pathlib import Path

import mlx.core as mx

N_SITES = 122
# GGUF site -> the release's tensor (llama.cpp's qwen4exp names; blk.L is the release's layer L).
SITES = {
    "token_embd": "model.language_model.embed_tokens.weight",
    "attn_output": "model.language_model.layers.{}.self_attn.o_proj.weight",
    "ssm_out": "model.language_model.layers.{}.linear_attn.out_proj.weight",
    "ffn_down_shexp": "model.language_model.layers.{}.mlp.shared_expert.down_proj.weight",
    "ffn_down_exps": "model.language_model.layers.{}.mlp.experts.down_proj",
    "ple_value": "model.language_model.layers.{}.ple.value_proj.weight",
}


def gguf_f32(path):
    """The metadata and F32 tensors of a GGUF v3 file, each in its torch shape (GGUF lists dims fastest first)."""
    b = Path(path).read_bytes()
    if b[:4] != b"GGUF" or struct.unpack_from("<I", b, 4)[0] != 3:
        sys.exit(f"{path} is not a GGUF v3 file")
    n_tensors, n_kv = struct.unpack_from("<QQ", b, 8)
    pos = 24
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def string():
        nonlocal pos
        (n,) = struct.unpack_from("<Q", b, pos)
        pos += 8 + n
        return b[pos - n:pos].decode()

    def value(t):
        nonlocal pos
        if t == 8:
            return string()
        if t == 9:
            et, n = struct.unpack_from("<IQ", b, pos)
            pos += 12
            return [value(et) for _ in range(n)]
        (v,) = struct.unpack_from("<" + scalar[t], b, pos)
        pos += struct.calcsize(scalar[t])
        return v

    meta = {}
    for _ in range(n_kv):
        k = string()
        (t,) = struct.unpack_from("<I", b, pos)
        pos += 4
        meta[k] = value(t)
    info = []
    for _ in range(n_tensors):
        name = string()
        (nd,) = struct.unpack_from("<I", b, pos)
        dims = struct.unpack_from(f"<{nd}Q", b, pos + 4)
        dtype, off = struct.unpack_from("<IQ", b, pos + 4 + 8 * nd)
        pos += 4 + 8 * nd + 12
        if dtype != 0:
            sys.exit(f"{name} is not F32")
        info.append((name, dims, off))
    align = meta.get("general.alignment", 32)
    base = (pos + align - 1) // align * align
    out = {}
    for name, dims, off in info:
        n = 1
        for d in dims:
            n *= d
        out[name] = mx.array(memoryview(b)[base + off:base + off + 4 * n].cast("f")).reshape(dims[::-1])
    return meta, out


def sites(adapter):
    """release key -> (r, lora_a): r [out] or [E, out] for a bank; lora_a as stored, for `check`."""
    meta, t = gguf_f32(adapter)
    if meta.get("general.architecture") != "qwen4exp" or meta.get("adapter.type") != "lora":
        sys.exit(f"{adapter} is not a qwen4exp LoRA")
    if meta.get("adapter.lora_alpha") != 1.0 or str(meta.get("atomic.abliterate.rank")) != "1":
        sys.exit(f"{adapter} is not a rank-1 ablation with lora_alpha 1")
    out = {}
    for name in t:
        if not name.endswith(".weight.lora_b"):
            continue
        site = name[: -len(".weight.lora_b")]
        m = re.fullmatch(r"(?:blk\.(\d+)\.)?(\w+)", site)
        if m[2] not in SITES or (m[1] is None) != (m[2] == "token_embd"):
            sys.exit(f"{site}: no release tensor for this site")
        key = SITES[m[2]].format(m[1])
        b, a = t[name], t[site + ".weight.lora_a"]
        if m[2] == "ffn_down_exps":
            r = b[..., 0]                      # [E, out, 1] -> [E, out]
        elif m[2] == "token_embd":
            r = b[:, 0]                        # [hidden, 1] -> [hidden]
        else:
            r = b[:, 0]                        # [out, 1] -> [out]
        n = mx.linalg.norm(r, axis=-1)
        if not mx.all(mx.abs(n - 1) < 1e-3).item():
            sys.exit(f"{site}: lora_b is not a unit direction")
        out[key] = (r, a)
    if len(out) != N_SITES or str(meta.get("atomic.abliterate.sites")) != str(N_SITES):
        sys.exit(f"{adapter}: {len(out)} sites, not {N_SITES}")
    return out


def project(w, r, s):
    """W - s r (r^T W) in F32: W [out, in] with r [out], or a bank [E, out, in] with r [E, out]."""
    if w.ndim == 2:
        return w - s * r[:, None] * (r[None, :] @ w)
    return w - s * r[:, :, None] * (r[:, None, :] @ w)


def edits(adapter, scale):
    """release key -> a function of the BF16 tensor, for scripts/convert.py."""
    out = {}
    for key, (r, _) in sites(adapter).items():
        if key.endswith("embed_tokens.weight"):
            def edit(w, r=r):
                wf = w.astype(mx.float32)
                return (wf - scale * (wf @ r)[:, None] * r[None, :]).astype(mx.bfloat16)
        else:
            def edit(w, r=r):
                return project(w.astype(mx.float32), r, scale).astype(mx.bfloat16)
        out[key] = edit
    return out


def gdn_order(width, v_heads=32, k_heads=16):
    """For each GGUF position along a Gated DeltaNet output projection's input, the release's position."""
    d, g = width // v_heads, v_heads // k_heads
    return mx.array([((h % k_heads) * g + h // k_heads) * d + i for h in range(v_heads) for i in range(d)])


def check(release, adapter):
    """lora_a should be -r^T W (-(W r) for the embedding) of the release's own W: the largest relative gap a site."""
    index = json.loads((Path(release) / "model.safetensors.index.json").read_text())["weight_map"]
    worst = 0.0
    for key, (r, a) in sites(adapter).items():
        w = mx.load(str(Path(release) / index[key]))[key].astype(mx.float32)
        if key.endswith("embed_tokens.weight"):
            c = w @ r                                   # [V]
            a = a.reshape(c.shape)
        elif w.ndim == 2:
            c = r @ w                                   # [in]
            a = a.reshape(c.shape)
            if ".linear_attn.out_proj." in key:
                # llama.cpp orders the Gated DeltaNet value heads tiled across the key heads, so GGUF head h is
                # the release's head (h % k) * (v / k) + h // k. Only lora_a's input side moves; r does not.
                c = c[gdn_order(c.shape[0])]
        else:
            c = (r[:, None, :] @ w)[:, 0, :]            # [E, in]
            a = a.reshape(c.shape)
        gap = (mx.max(mx.abs(c + a)) / mx.max(mx.abs(a))).item()
        worst = max(worst, gap)
        print(f"{key}: lora_a vs -r^T W, largest gap {gap:.2e} of its largest value", flush=True)
    print(f"{N_SITES} sites; worst {worst:.2e}")
    return worst


def main():
    if len(sys.argv) != 4 or sys.argv[1] != "check":
        sys.exit(__doc__)
    mx.set_default_device(mx.cpu)  # a check, not a timed job: off the GPU, so it needs no GPU lock
    sys.exit(0 if check(sys.argv[2], sys.argv[3]) < 1e-2 else 1)


if __name__ == "__main__":
    main()
