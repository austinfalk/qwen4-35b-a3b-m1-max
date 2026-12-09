# This model's bench notes

deep-mountain runs the bench (`deep-mountain/bench/README.md`). This file
keeps what is specific to Qwen4-35B-A3B, moved from this repo's
`bench/README.md` and `bench/bench.py` when the harness moved: how its
template reads the effort words, the needle sizes, what its KLD readings
say, and its noise table.

## Effort words

The effort words follow how mlx-serve 26.12.2 renders a request's
`reasoning_effort` into Qwen4's template: `none` turns thinking off, `low`
and `minimal` are `low`, `xhigh` is `xhigh`, and every other word, `medium`
and `off` included, is `high`, as is no effort at all. The harness sends
only `none`, `low`, `high` or nothing.

## Needle sizes

The corpus cuts take 3.1 characters a token, as Inkling 2 Mini's tokenizer
read the sibling repo's corpus. Qwen4's reads this repo's at 3.24, so a
needle's text is 0.957 tokens a target token
(`gates.needle.tokens_per_target` in `settings.json`): counted offline with
the release's tokenizer-compat/tokenizer.json, before the chat template's
few dozen. The prefill cuts were sized for Inkling 2 Mini's tokenizer in the
sibling inkling-2-mini-m1-max repo, so they run about 4% under their names
here.

## Reading a KLD

`kld:` is teacher-forced prefill in chunks of at most
256 tokens, so it sees the forward pass and nothing of drafting or verify:
a change to those alone reads 0 here, and the gates and a greedy check
(not yet built) judge it. Captures of one build at the base config are
byte-identical: on 26.12.2, two in separate server processes and a third
3.4 hours earlier, over all 65,791 positions (2026-12-06; pre-fix tools,
that is, scored before the harness fixes in #19 onward). So a KLD between
two builds or configs is movement the change caused, not run-to-run noise
(measured on 26.12.2's base config; inferred elsewhere). It is judged
against a numerics-only band, measured per model from a change that only
reorders the math. The one reading so far is not a `--prefill-chunk`
capture: within one capture, a text's short and long cuts prefill the same
tokens in 256-token chunks that end at different offsets, and on the 275
positions past the short cut's last boundary the logits move 0.008 to
0.011 pooled, 0.005 to 0.016 a text, in three captures (26.12.1, 26.12.1
with 8-bit KV, 26.12.2). A full-text capture at `--prefill-chunk 128` is
planned; until then the band is provisional and its perplexity shift is not
measured. A change passes on accuracy if its KLD against the current build
is within the band, its perplexity on the same texts rises no more than the
band's own, and the gates pass. Outside the band it goes to the user as an
explicit trade. KLD is reported as movement, not loss. On the band's 275
positions, 8-bit KV on 26.12.1 and the move from 26.12.1 to 26.12.2 each
move about 0.02 (over the full texts 0.019 and 0.020, and 0.020 and 0.022
with perplexity slightly lower): about twice the band, so both are trades.
The user chose 26.12.2 (#26) on 2026-12-06 for currency, not accuracy,
before the band existed; that reading is pending the full-text band.

## The noise

`bench/noise.json`, and the table below, are this repo's: `bench.py noise`
over six panels of config `q8`, ledger rows 34-36 in window nq8a and 37-39
in nq8b (2026-12-08 and 09). `q8` is the 8-bit pack at dd863408 on stock
26.12.2 with `--ctx-size 262144 --kv-quant 8`, vision on and the prefix
cache at its auto size. No row is flagged, and no GPU fault came during
either window. The series holds for that pack's folder
(`Qwen4-35B-A3B-MLX-Serve-8bit`), build `26.12.2-stock`, panel `qwen4-1`
at its efforts, and a harness that descends from deep-mountain's 0015267.
It replaced window w1b's series (26.12.1, the older pack folder, a download
beside its runs), which judged nothing. The runs an arm that resolve 3%
(`bench.py plan 3%`):

| Metric | Noise | Runs an arm for 3% |
|---|---|---|
| `greedy_med`, `t1_med` | 1.0%, 1.6% | 2, 3 |
| `t1_tot` | 1.3% | 2 |
| `edit_chars_med` | 1.3% | 2 |
| `thinkdef_med`, `thinkdef_tot` | 1.0%, 1.4% | 2 |
| `think_med`, `think_tot` | 2.3%, 2.1% | 5, 4 |
| `c2_aggregate`, `c4_aggregate` | 0.4%, 0.2% | 2 |
| `p3k_med`, `p10k_med`, `p30k_med` | 2.9%, 0.7%, 1.3% | 8, 2, 2 |
| `follow_p3k_s`, `follow_p10k_s`, `follow_p30k_s` | 3.3%, 4.7%, 6.7% | 10, 20, 40 |
| `depth_0`, `depth_1` | 6.0%, 9.3% | 32, 77 |
| `drafted_per_round`, `copy_per_round` | 9.3%, 1.2% | 77, 2 |
| `startup_s` | 5.8% | not a keep metric |

Six panels give each figure one standard error of about 32%; its 95% range
is about 0.6 to 2.4 times the figure. Notes:

- The follow-up times are recorded to two decimals on values of 0.15-0.21
  s, so one step is 5-7% of them: their noise is mostly that rounding.
- `p3k_med`'s 2.9% rests on one run, row 38 (676.7 tok/s against
  715.6-732.7).
- `drafted_per_round` (1.23-1.56) and the depth decodes swing with MTP's
  draft width, which mlx-serve picks from round times it measures as it
  runs, so they resolve only large changes. Judge a drafting change on
  `thinkdef_med` and the gates.
- Window nq8a against nq8b (rows 34-36 against 37-39) reads `CONFIRM` on a
  `follow_p30k_s` loss of 11.1%, over its 10.9% bar: two 0.01 s steps.

At the runs an arm the table gives, a real 3% change passes about half
the time; twice the runs make it about 80%.
