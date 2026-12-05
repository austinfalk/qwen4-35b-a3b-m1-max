# shellcheck shell=sh disable=SC2034
#
# Everything this setup downloads, pinned. lib.sh sources this file after it
# sets LLM_HOME. To move a pin, change it here, regenerate its manifest with
# scripts/hf-manifest.py, and run scripts/fetch.sh.

# --- mlx-serve ----------------------------------------------------------------
# Upstream's source at this tag, built the way upstream's release workflow
# builds it, with no patches. The commit is checked after the fetch, so a moved
# tag fails the build instead of building something else.
MLX_SERVE_GIT=https://github.com/ddalcu/mlx-serve.git
MLX_SERVE_TAG=v26.12.1
MLX_SERVE_COMMIT=4e6a58242d6ad5a090e100e190232e1684351b93
# What the tag's build downloads, checked by bench/build.sh: the Zig that its
# scripts/fetch-zig.sh pins (ziglang.org's own checksum), and the libllama its
# scripts/fetch-llama.sh stages from llama.cpp build b12774 (hashed after two
# runs of that script staged the same bytes).
ZIG_VERSION=0.17.0
ZIG_SHA256=b607e9b9234790a008116ae5bdb71c6243b84b9fb42a53a9e70fde41c06c536a
LLAMA_DYLIB_SHA256=d9b1148e6b3bd1443353ed735110fca1eb66e0b0bbbabb9fac679f47a7cd24cf

# --- the model ----------------------------------------------------------------
# Qwen's Qwen4-35B-A3B, the release itself: BF16, 113.7 GB in 54 files, the
# 41 GB n-gram table included. config/model-source.sha256 lists every file at
# this revision with its size and SHA-256.
LLM_SOURCE_REPO=Qwen/Qwen4-35B-A3B
LLM_SOURCE_REVISION=849378c8db0d4537b7c6731738147378729d8920

# --- uncensoring candidates ---------------------------------------------------
# The two leading adapters by their cards (docs/uncensored.md). Each is merged
# into our own 8-bit conversion of the release, so a pack rebuilds offline from
# these pins. The selection test picks at most one.
#
# OpenUncensored's rank-2 edit of layers 8-33: W' = W - s B B^T W. The LoRA
# repo holds it as PEFT factors; the full model's edit.safetensors holds only B
# and s for each of the 78 tensors, which is all a merge needs. Both are pinned.
ADAPTER_OU_REPO=OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA
ADAPTER_OU_REVISION=9ee1c4d4a1857b24a48693361224671d3b54e30c
ADAPTER_OU_EDIT_REPO=OpenUncensored/Qwen4-35B-A3B-Uncensored
ADAPTER_OU_EDIT_REVISION=0b86787a3396095bc19ab2746ac58040ee53cc01
# electroglyph's Heretic edit of 22 tensors in layers 20-30, as full-rank PEFT
# factors in F32 (the complete BF16 weight deltas).
ADAPTER_EG_REPO=electroglyph/Qwen4-35B-A3B-uncensored-LoRA
ADAPTER_EG_REVISION=068b2ae00b9f1bf73849ddbe079b6254637e1f21
