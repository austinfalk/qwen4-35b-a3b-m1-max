# shellcheck shell=sh disable=SC2034
#
# Everything this setup downloads, pinned. lib.sh sources this file after it
# sets LLM_HOME. To move a pin, change it here, regenerate its manifest with
# scripts/hf-manifest.py, and run scripts/fetch.sh.

# --- mlx-serve ----------------------------------------------------------------
# Upstream's source at this commit, built the way upstream's release workflow
# builds it, under recipe.json's five patches: production runs the patched
# build, and the sibling inkling-2-mini-m1-max repo pins the same commit and
# the same patch bytes, so one process serves both models' packs. No tag names
# the commit, so the build fetches it by its own name; the commit is checked
# after the fetch, so a rewritten branch fails the build instead of building
# something else. MLX_SERVE_TAG is what the recipe's schema calls a tag: the
# branch the commit is on, and the first part of the build folder's name.
MLX_SERVE_GIT=https://github.com/ddalcu/mlx-serve.git
MLX_SERVE_TAG=main
MLX_SERVE_COMMIT=b0e52437536096902a49df6864194af9d32dd31f
# What the commit's build downloads, checked by deep-mountain/bench/build.sh
# through recipe.json's engine.deps, which bench/test_recipe.py ties to these:
# the Zig that its scripts/fetch-zig.sh pins (ziglang.org's own checksum), and
# the libllama its scripts/fetch-llama.sh stages from llama.cpp build b12774
# (hashed after two runs of that script staged the same bytes).
ZIG_VERSION=0.17.1
ZIG_SHA256=75f1bc7a1e9852f17ec9a0c1895f767c4ec56d46bc8a834920eece1d0359dd8d
LLAMA_DYLIB_SHA256=d9b1148e6b3bd1443353ed735110fca1eb66e0b0bbbabb9fac679f47a7cd24cf

# --- the model ----------------------------------------------------------------
# Qwen's Qwen4-35B-A3B, the release itself: BF16, 113.7 GB in 54 files, the
# 41 GB n-gram table included. config/model-source.sha256 lists every file at
# this revision with its size and SHA-256. Moved here from 849378c8, which
# predates Qwen's updated MTP weights: shards 31-33 carry the head the pack
# serves, and e45bb952 and this revision hold the same bytes for all three.
LLM_SOURCE_REPO=Qwen/Qwen4-35B-A3B
LLM_SOURCE_REVISION=c93e56b88723044caa5fb44d752795e41f7a0cc8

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
# compares a local conversion with, tensor by tensor, by range requests. Its
# commit 9b3ef1d4, "MTP head: Qwen 12/07 update (e45bb952)", is why
# LLM_SOURCE_REVISION above names a revision carrying that head. The manifest's
# own SHA-256 is pinned too, so bench/test_recipe.py fails an edited manifest.
UPSTREAM_PACK_REPO=ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit
UPSTREAM_PACK_REVISION=dd863408fa326a58cb2ee17611d85a2a25a81aac
UPSTREAM_PACK_MANIFEST_SHA256=eba856341696c56cb531065a1d430b5c4f83b3ea1d68d760a5f82517cacc6920
