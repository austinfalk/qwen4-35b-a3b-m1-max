# shellcheck shell=sh disable=SC2034
#
# Everything this setup downloads, pinned (the comparison candidate only on
# request). lib.sh sources this file after it sets LLM_HOME. To move a pin,
# change it here, regenerate its manifest with scripts/hf-manifest.py, and run
# scripts/fetch.sh.

# --- mlx-serve ----------------------------------------------------------------
# Upstream's source at this tag, built the way upstream's release workflow
# builds it, with no patches. The commit is checked after the fetch, so a moved
# tag fails the build instead of building something else.
MLX_SERVE_GIT=https://github.com/ddalcu/mlx-serve.git
MLX_SERVE_TAG=v26.12.2
MLX_SERVE_COMMIT=c05df81c58d671a718e067b63ebba7e2d2f86f6d
# What the tag's build downloads, checked by deep-mountain/bench/build.sh
# through recipe.json's engine.deps, which bench/test_recipe.py ties to these:
# the Zig that its scripts/fetch-zig.sh pins (ziglang.org's own checksum), and
# the libllama its scripts/fetch-llama.sh stages from llama.cpp build b12774
# (hashed after two runs of that script staged the same bytes).
ZIG_VERSION=0.17.0
ZIG_SHA256=b607e9b9234790a008116ae5bdb71c6243b84b9fb42a53a9e70fde41c06c536a
LLAMA_DYLIB_SHA256=d9b1148e6b3bd1443353ed735110fca1eb66e0b0bbbabb9fac679f47a7cd24cf

# --- the model ----------------------------------------------------------------
# Qwen's Qwen4-35B-A3B, the release itself: BF16, 113.7 GB in 54 files, the
# 41 GB n-gram table included. config/model-source.sha256 lists every file at
# this revision with its size and SHA-256.
LLM_SOURCE_REPO=Qwen/Qwen4-35B-A3B
LLM_SOURCE_REVISION=849378c8db0d4537b7c6731738147378729d8920

# --- the converter -----------------------------------------------------------
# scripts/convert.sh makes its environment from these: MLX and mlx-lm's Qwen4
# port, PR #2141 (image input) on top of #2140 (text), the version upstream's
# 8-bit pack was converted with. Neither PR is merged yet.
MLX_VERSION=0.32.5
MLXLM_GIT=https://github.com/jundot/mlx-lm
MLXLM_COMMIT=9e1accb772d078c8702a5173b0ba4dfc3d50d030
# mlx-lm imports transformers when it loads and asks only for >=5.7.0: pinned
# so a new release cannot break the converter.
TRANSFORMERS_VERSION=5.26.0
# Upstream's 8-bit pack, converted the same way: the pack recipe.json serves
# (config/model-pack.sha256 lists its files), and the one scripts/verify-pack.py
# compares a local conversion with, tensor by tensor, by range requests. Our
# conversion differed from it only in model-mtp.safetensors, and there only in
# the header (tensor order, offsets, alignment, metadata): every tensor's bytes
# are the same. The local copy now holds upstream's file. The manifest's own
# SHA-256 is pinned too, so bench/test_recipe.py fails an edited manifest.
UPSTREAM_PACK_REPO=ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit
UPSTREAM_PACK_REVISION=c52b29abfbdc0d25185529f6d19aa3808c6ea69e
UPSTREAM_PACK_MANIFEST_SHA256=a8f4ee268b418a757fda57b3cefede3dd12a98c246210193d09029141125534e

# --- the uncensoring adapter --------------------------------------------------
# AtomicChat's rank-1 ablation of 122 residual writers, as a LoRA in GGUF, merged
# into our own conversion at the scale its card gives (docs/uncensored.md). The
# repo was still being updated when pinned: a new revision is a new candidate.
ADAPTER_AC_REPO=AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
ADAPTER_AC_REVISION=17a6bb311dedc369e2bf6e5b22f95f1fdca00447
ADAPTER_AC_FILE=Qwen4-35B-A3B-Uncensored-LoRA.gguf
ADAPTER_AC_SCALE=1.8

# --- a second uncensored candidate, for comparison --------------------------
# OBLITERATUS's edit of the release as full BF16 weights. Only the weights, their
# index, the configs and the tokenizer files are fetched (config/model-obliterated.sha256):
# not its GGUF files, and none of its Python, which is never run. Its checkpoint
# carries no MTP head (the release's 31 mtp.* tensors are absent).
CANDIDATE_OB_REPO=OBLITERATUS/Qwen4-35B-A3B-OBLITERATED
CANDIDATE_OB_REVISION=f0e908ccd78b6138c1282bf95c45c3750c72a148
