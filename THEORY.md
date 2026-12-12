# How fast Qwen4-35B-A3B can run on this Mac

The ceilings below are what the M1 Max's memory and compute allow, before any
engine overhead. Every speed result in this repo is read as a share of them.
Each number carries a label: **measured** on this Mac, **inferred** by
arithmetic from measured inputs, or **guess**.

The byte counts come from `python3 -I scripts/ceilings.py`, which reads only
safetensors headers and `config.json`. It reads the pack `recipe.json`
serves, upstream's 8-bit
[ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit](https://huggingface.co/ddalcu/Qwen4-35B-A3B-MLX-Serve-8bit)
at `dd863408`, whose safetensors are the sizes `c52b29ab` had, so the counts
below do not move. That pack was converted the way `scripts/convert.sh` converts: mlx-lm's Qwen4
support, 8-bit affine with groups of 64, the routers and the vision tower in
BF16, and the MTP head at 8 bits.

## Summary

| Metric | Ceiling | Basis | Label |
|---|---|---|---|
| Decode, one stream, up to 32K tokens | 98-99 tok/s | 3.68 GB a step at 365 GB/s | inferred |
| Decode, one stream, at 1M tokens | 83 tok/s | plus 0.71 GB of keys and indexer keys a step | inferred |
| Decode with MTP, depth 1, 68% accepted | 115 tok/s; 126 with a 32K-token draft head | one draft reads 0.62 GB, 0.54 of it the LM head | inferred |
| Decode with n-gram drafts on edits, 7 of 8 kept | 230 tok/s | no draft bytes; the verify reads the union of experts | inferred |
| Decode, 4 streams together | 207 tok/s in all | dense weights read once a step | inferred |
| Prefill at 3K, 128K and 1M tokens | 886, 851 and 716 tok/s | half of the 10.6 TFLOPS spec peak | guess until the peak is measured |
| KV cache a token | 21,120 B (BF16), 11,520 B (8-bit), 6,400 B (4-bit) | 10 attention layers and the indexer | inferred |
| Longest context, one stream | about 600K tokens with BF16 KV; 1M with 8-bit KV | 16.6 GB of the working set left after the weights | inferred |

## Inputs

| Quantity | Value | Label |
|---|---|---|
| Read bandwidth | about 365 GB/s: MLX's `mx.sum` over 2-4 GB of FP16 read 357-369 GB/s | measured 2026-11-29 on this Mac, in the sibling inkling-2-mini-m1-max study (its `docs/production.md`) |
| Metal working set | 55.66 GB (MLX's `max_recommended_working_set_size`) | measured, the same run |
| FP16 peak | 10.6 TFLOPS: 32 GPU cores, 128 lanes each, 2 FLOP a cycle, 1.296 GHz | spec, not yet measured |
| Memory | 64 GiB unified | measured |
| The model | 40 layers, 30 Gated DeltaNet and 10 Qwen Sparse Attention; 256 experts, 8 routed and 1 shared a token; a residual 4 streams wide; a 10M-row n-gram table read at layer 2; one MTP layer; 248,320-token vocabulary | `config.json` of the release at `c93e56b8` |
| The 8-bit pack | 60.82 GB: routed experts 34.23, n-gram table 21.76, Gated DeltaNet 1.08, MTP head 0.91, vision tower 0.89, LM head 0.54, token embedding 0.54, hyper-connections 0.37, attention 0.30, shared expert 0.13, routers 0.04 | counted from upstream's pack headers |

## Decode, one stream

A decode step reads every weight it uses once. Only 8 of 256 experts run, and
mlx-serve keeps the n-gram table out of GPU memory: it reads 16 rows of it a
token on the CPU, a few kilobytes.

| Part | GB a step |
|---|---:|
| Routed experts, 8 of 256 | 1.070 |
| Gated DeltaNet projections | 1.076 |
| LM head | 0.540 |
| Hyper-connections | 0.365 |
| Sparse attention projections | 0.304 |
| Shared expert | 0.134 |
| Routers | 0.042 |
| PLE projections, norms | 0.022 |
| Gated DeltaNet state, F32, read and written | 0.126 |
| **Total** | **3.678**, so 10.1 ms and **99 tok/s** |

The trunk outside the experts costs as much as the experts. That differs
from Inkling 2 Mini, where the experts were the larger part.

Context barely moves the ceiling. Past 2,048 tokens each attention layer reads
only the 2,048 keys its indexer picks, so what grows is the indexer's pooled
keys: 640 bytes a token of context, never quantized.

| Context | Extra GB a step, BF16 KV | Ceiling |
|---|---:|---:|
| 2K | 0.042 | 98 tok/s |
| 32K | 0.063 | 98 tok/s |
| 128K | 0.126 | 96 tok/s |
| 256K | 0.210 | 94 tok/s |
| 1M | 0.713 | 83 tok/s |

8-bit KV saves 0.02 GB a step: under 1%.

**What to expect.** The sibling study's Inkling 2 Mini plain step ran at 59%
of its byte floor on this Mac, held back by small kernels and dependent
dispatches, not bytes. At that ratio Qwen4-35B-A3B would decode about 58 tok/s
without drafting (guess). Upstream measured 118-127 tok/s on an M5 Ultra.

## Speculative decoding

**MTP.** The checkpoint ships one MTP layer, "trained with multi-steps".
mlx-serve drafts with it by default on Metal (`--no-mtp` turns it off;
`src/main.zig` and `mtpAllowedByDefault` in
`src/host/api/request_options.zig`, read in v26.12.2 and still there at the
pinned `b0e52437`). A draft reads 0.62 GB: the layer's own
0.08 GB and the full LM head, 0.54 GB, which the head shares with the model
and reads whole to project one row. A verify of `d` drafts reads the dense
weights once and the union of the experts the `d + 1` rows route to. The
union below assumes independent routing, an upper bound: neighbouring tokens
share experts, so a real verify reads less.

| Drafts a round | Accepted 44% | 68% | 80% |
|---|---:|---:|---:|
| 1 | 98 tok/s | 115 | 123 |
| 2 | 86 | 112 | 128 |
| 3 | 73 | 105 | 126 |
| 1, 32K-token draft head | 108 | 126 | 135 |
| 2, 32K-token draft head | 99 | 130 | 148 |

Acceptance is the chance a draft is kept given the one before it was.
Upstream measured 68% on greedy code and 44% on prose with MTP on (M5 Ultra).

- At 44% one draft only breaks even, so MTP may not help prose at all.
- A second draft pays only above about 75% acceptance.
- A draft head cut to the 32K most-used tokens is worth about 10% at every
  point. It changes which drafts are accepted, because the acceptance rule
  uses the drafter's probabilities; greedy output would stay exact in exact
  arithmetic, but on this engine MTP drafting already changes greedy output
  and makes it vary (below). Like every output-changing lever, it needs an
  accepted trade before it ships.
- On this GPU a quantized matrix-vector product slows from about 230 to
  145 GB/s past 8 rows (measured in the sibling study), so a verify should
  stay at 8 rows or fewer.

**Repeatability.** Measured on stock 26.12.2 with the original pack
(2026-12-05 and 06; pre-fix tools, that is, scored before the harness fixes
in #19 onward). With `--no-mtp`, all 9 temperature-0 answers (6 greedy, 3
whole-file edits) came out byte-identical in three server processes, and
two requests with one seed matched. With MTP drafting on, over 7 server
processes (five scored runs, a warm-up, and a run a GPU fault stopped after
its edits), the 6 greedy prompts gave 3, 5, 7, 7, 6 and 7
different answers, the edits 1, 1 and 3, and two requests with one seed
differed in one process. None of those 42 greedy answers equals the
drafting-off answer: each parts from it within its first 24 to 323
characters. Of the 21 edits, 19 equal it. 26.12.1 with MTP on behaves the
same over 7 and 6 processes. So MTP drafting changes Qwen4's greedy output
and makes it non-repeatable. N-gram drafting (`--pld`) was on in both arms
but drafted nothing, so this says nothing about it; MTP's own copy rounds,
which draft from the context and stop with `--no-mtp`, did run. The
probable mechanism is read from the code, not isolated by a run: the draft
width follows a table of measured round times
(`src/engines/mlx/spec/round_cost.zig`, fed in `spec/mtp/observe.zig` and
read in `spec/mtp/planner.zig` beside it) that each server
process learns afresh, and verifies of different widths round differently,
so wall-clock timing steers the text. The one setting measured to repeat is
`--no-mtp`. Against MTP on, with the same binary in other windows and not as
a race, it decoded greedy at 58.8 tok/s against 59.2 to 60.0 and whole-file
edits at 163 characters a second against 301 to 304. Whether a pinned draft
depth repeats is not tested. The trade is the user's.

**N-gram drafts** (`--pld`) cost no bytes to draft: the drafts are copied from
the context. They pay where text repeats, as in whole-file edits.

| Drafts a round | Kept a round | Ceiling |
|---|---:|---:|
| 4 | 3.5 | 167 tok/s |
| 8 | 7.0 | 230 tok/s |
| 8 | 4.0 | 131 tok/s |

Whether n-gram drafts and MTP run together on Qwen4 in v26.12.1 or v26.12.2 is
not yet checked, and neither is it at the pinned `b0e52437`. A DFlash2 drafter
for Qwen4-35B-A3B exists as a GGUF (dealignai/Qwen4-35B-A3B-UNCENSORED-GGUF,
`dflash2/`); the Qwen4 plugin of v26.12.1 and v26.12.2 names DFlash only in
comments, so it is a later candidate.

**Several streams.** Dense weights are read once a step for all streams, so
the ceiling grows with concurrency: 151 tok/s in all at 2 streams and 207 at
4, without drafting.

## Prefill

Prefill is bound by compute. A token costs twice the active linear parameters
(2.81 billion, the LM head excluded), plus sparse attention over at most 2,048
keys, the indexer's scan of the pooled keys, and the Gated DeltaNet recurrence.

| Prompt | GFLOP a token | Ceiling at half of 10.6 TFLOPS |
|---|---:|---:|
| 3K | 5.98 | 886 tok/s |
| 32K | 6.10 | 869 tok/s |
| 128K | 6.23 | 851 tok/s |
| 1M | 7.40 | 716 tok/s |

The sibling study read Inkling 2 Mini's prompts at about 500 tok/s at 3K,
about 3.4 TFLOPS of work, a third of the spec peak. At that efficiency Qwen4
would read about 570 tok/s (guess). Its MoE matrices are small for each
expert, which lowers GPU efficiency further. Upstream reports that cold long
prompts read about 3 times slower when the n-gram table streams from the SSD
instead of the page cache.

## KV cache and memory

Only the 10 sparse attention layers keep KV: 2 heads of 256 for keys and for
values, 10,240 values a token. The indexer adds 128 values a layer for every
4 tokens in BF16, which mlx-serve never quantizes.

| KV | Bytes a token | At 128K | At 1M |
|---|---:|---:|---:|
| BF16 | 21,120 | 2.8 GB | 22.1 GB |
| 8-bit | 11,520 | 1.5 GB | 12.1 GB |
| 4-bit | 6,400 | 0.8 GB | 6.7 GB |

Upstream's pack card says about 3.6 GB per 64K tokens, about 55 KB a token,
2.6 times this arithmetic. A window measures which holds.

| Memory | GB |
|---|---:|
| Working set | 55.66 |
| Weights resident: the pack less the n-gram table, the vision tower and the MTP head included | 39.05 |
| Left for KV, Gated DeltaNet state (64 MB a stream, 64 MB a checkpoint), prefill transients and the prefix cache | 16.6 |

One stream therefore holds about 600K tokens with BF16 KV and the whole 1M
window with 8-bit KV, with about 4.5 GB to spare for the rest. 8-bit KV
changes the output, so 1M tokens is a quality trade that KLD must price.

The n-gram table, 21.76 GB, is memory-mapped outside the working set and
competes for the RAM that is left: 68.7 GB less about 40 GB of weights, the KV
cache and macOS. Roughly 10-20 GB of the table can stay in the page cache;
the rest is read from the SSD when a token needs it (inferred).

## Time to first token and start

- First token after a short prompt: one forward pass, about 10 ms of bytes,
  plus tokenizing and scheduling: a 30-60 ms floor (inferred).
- Start: about 40 GB of weights from the page cache in a few seconds, or from
  the SSD at a few GB/s in 10-15 s, plus kernel compiles on a new build
  (inferred).

## What a window measures first

1. The FP16 peak, with large square matrix products (4096 and 8192), and the
   read bandwidth again with the same `mx.sum` probe.
2. The plain decode step of stock v26.12.2 on our pack, against 10.1 ms.
3. KV bytes a token, from GPU memory at 0, 64K and 128K tokens of context,
   against 21,120.
4. MTP acceptance and decode at depths 1 and 2, on greedy code and on
   reasoning at the default effort.
5. Prefill with the n-gram table cold and warm in the page cache.
