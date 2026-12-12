# qwen4-35b-a3b-m1-max

Qwen4-35B-A3B's recipe for a private, fast local LLM server on an M1 Max
with 64 GB: the engine pin, the pack, the launch flags, and the noise and
evidence behind them.

## The setup

The three repos below build toward one
[mlx-serve](https://github.com/ddalcu/mlx-serve) process that serves Qwen's
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and Inkling 2
Mini. Each request's `model` field picks the pack, and one pack is resident
at a time. `--max-resident-models 3` is a ceiling, not a promise: what the
server actually keeps depends on the packs' sizes against its resident
memory budget, and two packs of this one's size do not both fit. pi is the
primary client. It reaches the server's OpenAI-compatible API over
Tailscale with an API key.

| Repo | Role |
|---|---|
| [deep-mountain](https://github.com/austinfalk/deep-mountain) | The shared tooling: the recipe schema, the bench harness, the repo checks, and `serve/`, the machine setup |
| [inkling-2-mini-m1-max](https://github.com/austinfalk/inkling-2-mini-m1-max) | Inkling 2 Mini's recipe |
| qwen4-35b-a3b-m1-max, this repo | Qwen4-35B-A3B's recipe |

Releases live in deep-mountain. A release names one tested combination of
the engine, both models' recipes and the launch, and only deep-mountain
holds all three, so since 2026-12-12 it is the only repo that releases.
This repo has never released and has no tags. A change here reaches
production as a commit deep-mountain's `recipes.json` pins; the process is
in `deep-mountain/docs/releases.md`, the submodule at `deep-mountain/`.

## The goal

The goal is the fastest setup that qualifies. A setup qualifies when it
meets all four bars:

- **Speed.** Measured decode comes as close as it can to the
  memory-bandwidth ceiling, with the model's built-in MTP head drafting for
  speculative decoding. [THEORY.md](THEORY.md) gives the ceilings up to 32K
  tokens of context: 98-99 tok/s without drafting, and 115 tok/s with MTP
  at 68% acceptance (inferred).
- **Accuracy.** KLD, top-1 agreement and perplexity against the BF16
  release stay within a measured numerics band. The release does not fit
  in memory, so the bench reads it a layer at a time. This repo's bench
  settings do not name it as the reference yet.
- **Gates.** The long sessions and the needle tests pass at the launch's
  262,144-token context, with the 8 GB prefix cache in RAM, and vision
  works. The bench has no vision gate yet.
- **Stability.** A soak under client-shaped load ends with no failed request,
  GPU fault or crash. The bench has no soak step yet.

Every decision rests on measurement. The rule is that each arm is judged
against noise measured on its own setup (its pack, build, launch and
environment) from 5 clean runs over 2 windows, never against another
setup's noise. The bench judges nothing on noise from fewer than 2 windows.

## The recipe

[`recipe.json`](recipe.json) pins the engine, the weights and the launch:

- The engine: mlx-serve at `b0e52437` on `main`, under the five patches in
  [`patches/`](patches), applied in the order the recipe lists them. No tag
  names that commit. The sibling Inkling repo pins the same commit and the
  same patch bytes, because one process serves both models' packs.
- The pack: ddalcu's [8-bit MLX pack](https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit)
  at `dd863408`, 60,839,678,010 bytes in the 25 files of
  `config/model-pack.sha256`, 56.7 GiB. The server serves it from
  `~/.mlx-serve/models/Qwen4-35B-A3B-8bit`.
- The accuracy reference: the BF16 release, `Qwen/Qwen4-35B-A3B` at
  `c93e56b8`.
- The launch flags: `--ctx-size 262144 --kv-quant 8 --prefix-cache-mem 8GB
  --prefill-chunk 4096 --warmup-full --max-resident-models 3`. mlx-serve
  drafts with the MTP head by default, and 3 is its own default for
  resident models, written out so the launch names it.

Every bench row records `launch_sha256`, the recipe's hash of its
`engine`, `weights` and `launch`. `bench/noise.json` holds this model's
noise, and [`bench/README.md`](bench/README.md) says how it was measured.

The recipe has not qualified yet, and this engine and launch are new here:
no row in this repo's ledger has run them, so nothing carries this
`launch_sha256` yet. The recipe's `evidence` still names the windows and
the instrument build of the previous engine, so it is not this launch's
evidence; it moves when the install lands. Two things that were measured
are deliberately not carried over:

- `needs` is null. Its memory figure was measured at the previous launch,
  at the server's own prefill chunk of 1024 and with only this pack
  resident, so it is not what this launch takes; no measurement of this
  launch's peak exists yet. The pack's disk need did not change and is in
  the bullet above.
- Every series in `bench/noise.json` names an older build, so a row at
  this launch lies outside all of them and a compare over it reads `NOISE
  OUT OF SERIES` until a series is measured on this build.
  [`bench/README.md`](bench/README.md) lists the series and says what each
  one holds.

## Pending decisions

Two choices wait for a measured decision:

- The pack: ddalcu's 8-bit pack as it is, or with Spellbreaker's
  uncensoring merged in.
- The default model: Qwen4-35B-A3B or Inkling 2 Mini.

## Use it

Clone with `--recurse-submodules`, or run `git submodule update --init` in an
existing clone. Run each command from this repo's top level.

1. Download the pack and check each file against its manifest:
   `sh scripts/fetch.sh ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit dd863408fa326a58cb2ee17611d85a2a25a81aac config/model-pack.sha256`
   It lands the repo at `~/.mlx-serve/models/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit`;
   move that folder to `~/.mlx-serve/models/Qwen4-35B-A3B-8bit`, which is
   where the server serves it from. A pack the server serves is a folder
   directly under `~/.mlx-serve/models`, and the engine lists and logs it
   by that folder's name. Under `serve/` a request names the id in
   `serve.json`, which points at the folder.
2. Build the engine the recipe pins: `sh deep-mountain/bench/build.sh`
3. Check the recipe: `python3 deep-mountain/scripts/check-recipe.py`
4. Check the bench settings, the noise and the configs:
   `python3 deep-mountain/bench/bench.py check`

[deep-mountain's bench README](https://github.com/austinfalk/deep-mountain/blob/main/bench/README.md)
says how to run a window.
[deep-mountain's `serve/`](https://github.com/austinfalk/deep-mountain/blob/main/serve/README.md)
sets up the Mac itself. Installing the shared server from the recipes is
planned there.

## Contributing

Changes land through pull requests. Run `sh scripts/check.sh origin/main`
before each commit. CI runs the same checks, scans the PR's title and body
for identifying details, and requires a `## Tradeoffs` section.
