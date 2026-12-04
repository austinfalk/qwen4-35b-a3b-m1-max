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

## Contributing

Changes land through pull requests. Run `sh scripts/check.sh origin/main`
before each commit; CI runs the same checks, scans the PR's title and body
for identifying details, and requires a `## Tradeoffs` section.
