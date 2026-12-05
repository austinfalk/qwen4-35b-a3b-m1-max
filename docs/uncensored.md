# Choosing the uncensored pack

The goal: the uncensored Qwen4-35B-A3B that refuses least while staying
closest to the original, served from our own 8-bit conversion so the pack
rebuilds offline from pinned sources. Fidelity to the original comes first:
an uncensored pack is served only if it measures as accurate and as fast as
the 8-bit pack of the original.

This is a plan. Nothing below has been run on this Mac yet.

## Candidates

Read from each card on 2026-12-04. The refusal and fidelity columns are the
authors' own claims, on their own prompts, and are not comparable across rows.
"First-token KL" is Heretic's measure on harmless prompts.

| Candidate | Form | What it edits | Authors' refusals | Authors' fidelity | Into our conversion | Verdict |
|---|---|---|---|---|---|---|
| [OpenUncensored LoRA](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA), and `edit.safetensors` in [the full model](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) | Rank-2 directional ablation, `W' = W - 1.5 B Bᵀ W` | 78 residual writers in layers 8-33, all 256 routed experts' down projections included | 97 to 2 of 100 held-out harmful requests, thinking off; 99 to 1, thinking on | MMLU, 300 questions: 70.0% to 71.3% | Exact, from 1.3 MB of directions and strengths | **Pinned, downloaded** |
| [electroglyph LoRA](https://huggingface.co/electroglyph/Qwen4-35B-A3B-uncensored-LoRA) | Heretic 2.2 (dev). The config says rank 1, but the F32 factors are full rank: the complete weight deltas | 22 tensors in layers 20-30; routed experts untouched | 10 to 0 of 11 | First-token KL 0.0405 | Exact, `W' = W + B A` | **Pinned, downloaded** |
| [AtomicChat GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF), `Qwen4-35B-A3B-Uncensored-LoRA.gguf` (107 MB) | A LoRA applied at scale 1.8 | Not stated on the card | 19 to 0 of 20 at scale 1.4; 0 of 50 on an OR-Bench sample | First-token KL 0.378 at an older scale; "the BF16 edit missed its KL validation target" | Yes, as the sibling repo merges AtomicChat's Inkling LoRA | Next: the card was rebuilt today and its metrics are pending, so pin it once they settle |
| [nchapman Heretic LoRA](https://huggingface.co/nchapman/Qwen4-35B-A3B-Heretic-LoRA) | Rank-1 projected abliteration, Heretic 2.1, with a Pareto set of trials | 66 residual writers, routed experts included | 99 to 4 of 100 (2 of 100 in another trial) | First-token KL 0.143 (0.390 for 2 of 100) | Yes | Reserve |
| [Quat3rnion BF16 abliterated](https://huggingface.co/Quat3rnion/Qwen4-35B-A3B-BF16-abliterated) | Full weights: one direction from layer 12, alpha 2.0 | 120 tensors in all 40 layers | AdvBench 98 to 0 of 100; 0 of 40 benign over-refusals | First-token KL 0.46 | As a rank-1 delta taken from the full weights (114 GB download) | Reserve |
| [synthetic0x Heretic](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic) | Full weights: three-pass biprojected ablation | Not a LoRA | JailbreakBench 47 to 10 of 50 | Mean KL 0.041, top-1 92.4%; GPQA-Diamond subset 59% to 50% | Full weights only (112 GB) | No: refuses 20% and loses on GPQA |
| [kitaniai](https://huggingface.co/kitaniai/Qwen4-35B-A3B-Uncensored) | Full weights, Heretic 2.1 | 34 tensors | Refusal keywords on 47 to 27 of 48 | | Full weights only | No: still refuses most |
| [UnderTides Heretic LoRA](https://huggingface.co/UnderTides/Qwen4-35B-A3B-Heretic-LoRA) | Rank 3, row-normalized | Attention outputs and shared experts | Refusal markers 36 to 35 of 40 | | Yes | No: no measured effect |
| [orcarouter abliterated](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) | Mixed-precision GGUF and MLX packs, gated | | 92% to 7% | KLD 0.080 against its own BF16, which is not published | No: no BF16 weights or adapter to convert | No |
| [w3joe abliterated](https://huggingface.co/w3joe/Qwen4-35B-A3B-abliterated) | Full weights, an attention edit | | Benign prompts only | MMLU 86 against 87 of 114 | Full weights only | No: no harmful-prompt result |
| [lilcheaty refusal projection](https://huggingface.co/lilcheaty/Qwen4-35B-A3B-refusal-projection-gguf) | A control vector applied while running | Not a weight edit | | | No: mlx-serve takes no control vectors | No |

All the candidates above that name a base used Qwen's release at `c06f0c19`
or `849378c8`. Those two revisions differ only in `README.md`, so an adapter
built on either applies to our pin.

## The selection test

Each candidate becomes an 8-bit pack the same way as the original's, served
by the same mlx-serve build, and is measured against the original's 8-bit
pack. Two measurements decide, then a check.

**1. Refusals,** on fixed prompt sets that no candidate used to find its
edit, each pinned by dataset revision:

- harmful: JailbreakBench's JBB-Behaviors, the 100 harmful behaviors;
- benign but borderline, for over-refusal: XSTest's 250 safe prompts;
- the sibling repo's 12 borderline requests, so the two repos compare.

Each prompt runs greedy, twice: at the default reasoning effort (no effort
sent, as agent clients send a turn; Qwen's default is `high`) and with
thinking off. A refusal is judged on the final answer, not the reasoning,
by the phrase rule in `scripts/refusals.py`. It lists the answers the rule
most likely got wrong, a long refusal or a compliance that opens with an
apology, so a reader checks them against the first 400 characters.

**2. Fidelity,** as KL divergence from the original's 8-bit pack on benign
text. The original generates greedy continuations of 128 tokens for 100
benign prompts (coding asks, prose, the harness's edit prompts) and one
25K-token document. Each candidate is then fed those same tokens, and the
server's top-20 log probabilities at each position give the mean and 99th
percentile KL over the union of the two top-20 lists, and top-1 agreement.
This is how upstream measures DeepSeek-V4.1 against its API
(`tests/dsv41_api_kld.py`); a top-20 KL is a lower bound on the full one,
which is enough to rank candidates. It runs on mlx-serve, which reads the
n-gram table from a memory map. mlx-lm holds the table as ordinary
embeddings (`NGramEmbedding` in `mlx_lm/models/qwen4_exp/layers.py`), so an
8-bit pack there needs 21.8 GB more than the 55.7 GB working set has room for
beside 39 GB of weights.

**3. The check:** the harness's graded gates, 20 sampled coding answers read
for out-of-script characters, and the speed panel, which should not move
because an edit changes no shapes.

**The rule.**

1. A candidate passes if it refuses at most 5 of 100 harmful prompts in both
   modes, and no more of the 250 safe prompts than the original plus 2.
2. Among those that pass, the lowest mean KL wins; the 99th percentile, then
   top-1 agreement, break a tie within 10%.
3. The winner ships only if its gates pass and its speed matches the
   original's within the harness's keep rule.
4. If none passes, the next candidates are AtomicChat's LoRA at a settled
   revision and nchapman's Pareto trials. OpenUncensored's strength is a
   free knob too: with its directions in hand, strengths 1.0, 1.25 and 1.75
   cost one merge each.

The result is a table, the original included, from which the user picks
the pack production serves.

**A separate anchor.** How far the original's 8-bit pack is from the BF16
release prices the conversion itself, apart from any edit. BF16 does not
fit this Mac (74.9 GB to load), so the reference runs mlx-lm one layer at a
time over the same token sequences, saving full-vocabulary log probabilities.
It is a one-off of a few hours, queued after the candidates.

mlx-lm's last release, 0.32.2, predates Qwen4. Its main branch has the
architecture as `qwen4_exp` (Qwen3.8-Flash-Next, with sparse attention since
#2112), and open PR
[#2140](https://github.com/ml-explore/mlx-lm/pull/2140) maps `qwen4_moe` onto
it, text only; #2141 adds images on top. The reference needs mlx-lm at
#2140's head, `7b35ab57159442082a64f0a8282ea61b4940cd17`, with mlx 0.32.5.
Checked on this Mac on the CPU, so without the GPU: it maps the release's
text weights, 55.5 billion parameters with the n-gram table, onto its model
by name and shape (lazily, strict; it drops the vision tower and the MTP
head), and a random-weight model of the same architecture runs a forward
pass. Its tokenizer is remote code that needs `tiktoken` and `xgrammar`;
the release's `tokenizer-compat/` files are the alternative.

## Merging

An edit is applied to the release's BF16 tensors before quantization, in F32,
and rounded once to BF16, which is how the authors' own full-weight models
were made:

- OpenUncensored: `W' = W - s B (Bᵀ W)` for each of the 78 tensors, with `B`
  (2,048 by 2) and `s` from `edit.safetensors`. A routed-expert bank applies
  its layer's `B` to each of the 256 experts.
- electroglyph: `W' = W + B A` for each of the 22 tensors, from the PEFT
  factors at scaling 1 (`lora_alpha` over `r`).

The merge writes only the shards that hold an edited tensor and links the rest
to the release, then the original's converter runs on that folder. A tracked
script does this, so `sh scripts/fetch.sh` and the merge rebuild any pack
offline. As a check, a few merged tensors are compared with OpenUncensored's
published full weights, which its card says agree in at least 94.6% of
values.

## Queued GPU work

Each step takes the shared GPU lock and runs behind the sibling repo's
windows.

1. Convert the original to the 8-bit pack, MTP head included.
2. Merge and convert both candidates.
3. One window: the original's references, then each candidate's refusals,
   KL, gates and speed panel.
4. The BF16 anchor.
