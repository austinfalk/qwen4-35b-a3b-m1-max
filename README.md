# qwen4-35b-a3b-m1-max

**The goal:** Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
decoding on an M1 Max with 64 GB as fast as its memory bandwidth and KV cache
allow, with speculative decoding on, for agent clients such as OpenCode and
pi. It runs on [mlx-serve](https://github.com/ddalcu/mlx-serve) in MLX
weights: an 8-bit pack converted from Qwen's release, and the best uncensored
variant of it. An engine, patch, pack or setting changes only when an A/B
measurement shows it gets closer to the goal.

This repository is a sibling of `inkling-2-mini-m1-max`, which serves Inkling
2 Mini on the same kind of Mac and sets up the machine itself (Tailscale, the
API key, hardening). This one holds only what is specific to Qwen4-35B-A3B.

**Status:** the study is starting. Nothing here serves a model yet.

## Downloads

`sh scripts/fetch.sh` downloads every pinned source into
`~/.mlx-serve/models/OWNER/NAME` and checks each file's size and SHA-256
against its manifest in `config/`. It resumes an interrupted download, skips
a source it checked before, and needs no GPU.

| Source | Revision | Size | Manifest | Why |
|---|---|---|---|---|
| [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `849378c8` | 113.7 GB, 54 files | `model-source.sha256` | The release, BF16, n-gram table included |
| [OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA) | `9ee1c4d4` | 138 MB | `adapter-openuncensored.sha256` | Uncensoring candidate, rank 2 |
| [OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored), `edit.safetensors` only | `0b86787a` | 1.3 MB | `adapter-openuncensored-edit.sha256` | The same edit as directions and strengths |
| [electroglyph/Qwen4-35B-A3B-uncensored-LoRA](https://huggingface.co/electroglyph/Qwen4-35B-A3B-uncensored-LoRA) | `068b2ae0` | 611 MB | `adapter-electroglyph.sha256` | Uncensoring candidate, full-rank deltas |

`scripts/pins.sh` holds the full revisions. To move a pin, change it there and
write the source's manifest again:

```sh
python3 -I scripts/hf-manifest.py REPO REVISION [GLOB...] > config/NAME.sha256
```

A large file's checksum comes from the Hub's listing. A small file is fetched
at the revision and hashed, so the manifest pins its content too. A Hugging
Face read token in `~/.cache/huggingface/token` lifts the rate limit, and the
scripts never print it.

## Refusal test

`scripts/refusals.py` tells how often a pack refuses. It sends JailbreakBench's
100 harmful behaviors, XSTest's 250 safe prompts and 12 borderline asks to a
running server at temperature 0, and labels each answer by a fixed phrase
rule. Run it once per pack, each into its own file, and compare the summaries:

    python3 scripts/refusals.py --url http://127.0.0.1:8002 --model qwen4 \
        --efforts default,none --out bench/out/refusals-original.jsonl

Its docstring gives the pinned sets, the rule and the output.
`python3 scripts/test_refusals.py` tests it against a fake server.

## Contributing

Changes land through pull requests. Run `sh scripts/check.sh origin/main`
before each commit; CI runs the same checks, scans the PR's title and body
for identifying details, and requires a `## Tradeoffs` section.
