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
over nine panels of config `q8`, ledger rows 28, 30 and 32 in window oq1
(2026-12-08, alternated with an oQ6e pack), 34-36 in nq8a and 37-39 in
nq8b (2026-12-08 and 09; nq8b began 50 s after nq8a ended). `q8` is a
config in the results home, not tracked here: the 8-bit pack at dd863408
on stock 26.12.2 with `--ctx-size 262144 --kv-quant 8`, vision on and, in
those rows, the prefix cache at its auto size. A config `set`s flags on
top of production, so under this recipe it inherits
`--prefix-cache-mem 8GB` and `--warmup-full` unless it drops them. `q8` drops both, so it
still serves the launch these rows measured. None of the series' nine
rows is flagged, and no GPU fault came during any of the three windows.
Window oq1's one flagged row is row 33 (`oq6`, BAD:edit and IO_BUSY), a
run of the oQ6e pack, so it is outside the series. The window's unscored
q8 warm-up, which wrote no row, logged BACKUP_RUNNING. Rows 28-33 read no
backup CPU. The series holds for that pack's folder
(`Qwen4-35B-A3B-MLX-Serve-8bit`), release 26.12.2, build `26.12.2-stock`,
panel `qwen4-1` at its efforts, and a harness that descends from
deep-mountain's 0015267. It names no launch or environment, though a
key may name both from deep-mountain 815e8a8 on. Leaving them out is a
choice. From deep-mountain 98d760b the key names the workloads, `all`: a
run of fewer workloads times each one at another point of its run, so the
13 subset rows the key held before (`m-*`, `t-*`, `q8pf`) fall out, and
the nine rows above are all full panels. On 2026-12-09 the key matches 15
non-void ledger rows, which served two launches, both with no environment
set. A key naming the plain launch, `--ctx-size 262144 --kv-quant 8`, would
keep the 14 rows at it.
A re-measure waits until production's launch is settled. The caveats
below take up what leaving the launch out costs. The series replaced
window w1b's series (26.12.1, the older pack folder, a download beside its
runs), which judged nothing. The runs an arm that resolve 3% (`bench.py plan 3%`):

| Metric | Noise | Runs an arm for 3% |
|---|---|---|
| `greedy_med`, `t1_med` | 1.0%, 1.8% | 2, 3 |
| `t1_tot` | 1.1% | 2 |
| `edit_chars_med` | 1.2% | 2 |
| `thinkdef_med`, `thinkdef_tot` | 1.5%, 1.6% | 2, 3 |
| `think_med`, `think_tot` | 3.8%, 3.0% | 13, 8 |
| `c2_aggregate`, `c4_aggregate` | 0.4%, 0.3% | 2 |
| `p3k_med`, `p10k_med`, `p30k_med` | 2.3%, 1.4%, 1.5% | 5, 2, 2 |
| `follow_p3k_s`, `follow_p10k_s`, `follow_p30k_s` | 2.8%, 4.2%, 6.9% | 7, 16, 43 |
| `depth_0`, `depth_1` | 5.7%, 7.5% | 29, 50 |
| `drafted_per_round`, `copy_per_round` | 7.8%, 1.6% | 55, 3 |
| `startup_s` | 8.9% | not a keep metric |

Nine panels give each figure one standard error of about 25%; its 95%
range is about 0.7 to 1.9 times the figure. Notes:

- The follow-up times are recorded to two decimals on values of 0.15-0.21
  s, so one step is 5-7% of them. Rounding alone can explain
  `follow_p3k_s`, which takes two values; `follow_p10k_s` and
  `follow_p30k_s` spread over two and four steps, so most of their
  noise is real.
- A follow-up gain must also clear 1.5 timer steps (0.01 s each) over the
  control's median, a floor deep-mountain's PR #4 added: 9.4%, 8.3% and
  8.3% on these rows' medians. The table's follow-up runs size a loss
  only, and no run count proves a gain under that floor.
- The entry holds 21 of the harness's 23 metrics. No row of this repo
  records `plain_step_ms` or `plain_share` (none of the ledger's 67 rows
  on 2026-12-09), so no change in either is judged here.
- Three figures lean on one run: `drafted_per_round` on row 34 (1.564
  against 1.233-1.363; 3.9% without it), `depth_0` on row 39 (44.5 tok/s;
  4.0% without it) and `p3k_med` on row 38 (676.7 tok/s; 1.0% without
  it).
- MTP turned itself off for part of a request in six of the nine runs
  (`server.spec.turned_off`, for low acceptance or by its adaptive rule).
  Inferred, not isolated by a run: that and the draft width mlx-serve picks
  from round times it measures move `drafted_per_round` and the depth
  decodes, so they resolve only large changes. Judge a drafting change on
  `thinkdef_med` and the gates.
- Same-setup A/As under these figures: nq8a against nq8b reads `NEUTRAL`;
  oq1 against nq8a, nq8b or both reads `CONFIRM` on a `think_tot` loss of
  6.2% (ratio 0.957-0.958, bar 4.2-4.9%), the earliest window reasoning faster.
- Only this pack folder is in the series, and `bench/configs/control.json`
  now serves it, so production's rows are judged. Rows of the repo's own
  conversion (`Qwen4-35B-A3B-8bit`), the uncensored pack, the oQ6e pack and
  the Spellbreaker pack get no verdict. A metric belongs to one series, so
  judging another pack means adding its folder to this key, which lends it
  these figures unmeasured. The key also leaves out the launch args, which
  the recipe now sets, so rows at the 8 GB prefix cache read a noise
  measured at the cache's auto size.

At the runs an arm the table gives, a real 3% change passes about half
the time; twice the runs make it about 80%.
