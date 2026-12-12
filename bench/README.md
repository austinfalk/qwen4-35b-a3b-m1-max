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
(`Qwen4-35B-A3B-MLX-Serve-8bit`, and since 2026-12-12 also
`Qwen4-35B-A3B-8bit`, the same bytes in a flat folder under the models
directory), release 26.12.2, build `26.12.2-stock`,
panel `qwen4-1` at its efforts, a harness that descends from
deep-mountain's 0015267 and, from 2026-12-10, `workloads: all` (the full
panel only). It names no launch or environment, though a key may name
both from deep-mountain 815e8a8 on. Leaving them out is a choice. On
2026-12-09 the key, then without `workloads`, matched 28 non-void ledger
rows over five launches, all with no environment set. With `workloads:
all` it matches 15 (rows 28, 30, 32, 34-39, 47, 52, 61, 63, 65 and 67)
over two launches, 14 of them at the plain launch, `--ctx-size 262144
--kv-quant 8`.
A re-measure waits until production's launch is settled. On 2026-12-12
production moved to the build `main-b0e52437-r7-pmenvladpin`, and every
series here names an older build, so a row at production's launch now lies
outside all of them and a compare over it reads `NOISE OUT OF SERIES`
until a series is measured on this build. The caveats
below take up what leaving the launch out costs. The series replaced
window w1b's series (26.12.1, the older pack folder, a download beside its
runs), which judged nothing. The runs an arm that resolve 3% at this
series' figures (`bench.py plan 3%` read them before the series of
2026-12-10; it now takes the largest count over every series, see the last
section):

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
- Only this pack folder is in the series, under either of its two names,
  and `bench/configs/control.json` now serves it. Rows of the repo's own
  conversion (`Qwen4-35B-A3B-8bit-local`, renamed on 2026-12-12 so it no
  longer shares a folder name with upstream's pack, which would have lent
  it these figures unmeasured), the uncensored pack, the oQ6e pack and
  the Spellbreaker pack get no verdict from it. The Spellbreaker pack at
  shared launch S has a series of its own (see the last section). Judging
  another pack means adding its folder to this key, which lends it these
  figures unmeasured, or measuring a series of its own whose key shares no
  row with this one. The key also leaves out the launch args, which the
  recipe now sets, so full-panel rows at the 8 GB prefix cache read a
  noise measured at the cache's auto size.

At the runs an arm the table gives, a real 3% change passes about half
the time; twice the runs make it about 80%.

## Each arm's own series, 2026-12-09 and 2026-12-10

The decisions of 2026-12-09 judge each arm against the noise of its own
runs. Each of the three series below holds one config's rows and nothing
else. The key names the model, the build, the launch, the environment, the
workloads and the pack the server loaded and left before the panel.
`bench.py noise` printed each entry from the config's own rows, all from
main. Series 0 gains `workloads: all`. Its key names the stock build and no
launch, so without the field it would also match the prefill-only rows of
`q8m8pf` and `q8m8c4pf`. With it, series 0 draws on the same nine rows
as before, but it matches 15 rows, not 39 (38 not void). The 10 e5q rows
move to series 1 and 2. The 13 non-void partial-panel rows of windows
qmem, cq8, cq8b and mp1 (2026-12-08 and 09: configs `m-*`, `t-*` and
`q8pf`) now fall outside every series, so a compare over them reads
`NOISE OUT OF SERIES`.

Shared launch S is one mlx-serve process for every model:
`--ctx-size 262144 --kv-quant 8 --max-resident-models 3 --model-dir
~/.mlx-serve/models --prefill-chunk 4096 --prefix-cache-mem 8GB
--warmup-full`. From 2026-12-12 `recipe.json`'s launch is S, bar
`--model-dir`, which a recipe never writes and `serve/` adds. r6 is the
build `26.12.2-inkling2-m1-f41f9a73`.

| Config | What it serves |
|---|---|
| `q8m8pf` | the 8-bit pack on stock 26.12.2 at `--ctx-size 262144 --kv-quant 8 --prefix-cache-mem 8GB --warmup-full`, the server's own prefill chunk (1024), prefill and follow-ups only |
| `q8m8c4pf` | the same with `--prefill-chunk 4096` |
| `sb8shared` | `Qwen4-35B-A3B-Spellbreaker-8bit` on r6 at S, after the server loaded `Inkling-2-Mini-8bit` and switched back, the full panel |

Each figure is the noise in percent. A `-` marks a metric the arm did not
run.

| Metric | `q8m8pf` | `q8m8c4pf` | `sb8shared` |
|---|---|---|---|
| `p3k_med` | 0.1% | 2.2% | 2.3% |
| `p10k_med` | 0.1% | 0.2% | 2.0% |
| `p30k_med` | 0.1% | 0.1% | 0.8% |
| `follow_p3k_s` | 2.8% | 2.7% | 7.2% |
| `follow_p10k_s` | 2.8% | 5.3% | 61.3% |
| `follow_p30k_s` | 5.1% | 73.1% | 6.3% |
| `startup_s` | 3.3% | 3.6% | 46.7% |
| `drafted_per_round` | 8.8% | 7.1% | 2.3% |
| `copy_per_round` | 173.2% | 145.3% | 2.0% |
| `greedy_med` | - | - | 1.6% |
| `t1_med` | - | - | 2.8% |
| `t1_tot` | - | - | 1.2% |
| `edit_chars_med` | - | - | 1.3% |
| `think_med` | - | - | 0.6% |
| `think_tot` | - | - | 1.4% |
| `thinkdef_med` | - | - | 3.0% |
| `thinkdef_tot` | - | - | 2.5% |
| `c2_aggregate` | - | - | 1.5% |
| `c4_aggregate` | - | - | 1.9% |
| `depth_0` | - | - | 5.2% |
| `depth_1` | - | - | 11.1% |

- `q8m8pf`: 69, 70, 73 in window e5q-1; 75, 76 in window e5q-2
- `q8m8c4pf`: 68, 71, 72 in window e5q-1; 74, 77 in window e5q-2
- `sb8shared`: 79, 81, 84 in window sq-1; 92, 95 in window sq-2

Five runs give each figure a standard error of about 35%. Every metric an
arm ran varied, so no entry leaves one out. Two arms of these decisions
have no series yet:

- `q8shared`, the 8-bit pack on r6 at S (as `sb8shared` with the plain
  pack), has 4 clean runs: rows 78, 82 and 85 in sq-1 and 93 in sq-2.
  Row 96 ran under a Time Machine backup: a local snapshot is stamped
  17:59:03, inside its run step (17:56:56-18:12:15), and its end load read
  7.79. The harness samples backup CPU only at a step's start and end, so
  the row carries no flag, but the next row, 97, does. A fifth run is
  queued in window qp-1.
- `q8m8r6`, Qwen4 alone on r6 at this recipe's launch flags and the
  control for what sharing costs, has 3 clean runs (rows 80 and 83 in
  sq-1, 94 in sq-2), short of 5. Another agent's CPU-only build ran
  during row 91, and the backup voids row 97.

These figures need a note:

- Window sq-2 ran eight times. Five GPU faults and two load refusals
  stopped the first seven, and the series take none of their rows
  (86-90). Other agents' CPU jobs also ran during each of those rows.
  Window sq-1 stopped once too, on a GPU fault in its warm-up (04:34),
  before it wrote a row.
- A clean row has no void flag, no CPU job beside it and no backup during
  it. The CPU-job log began at 2026-12-10 10:15 and the GPU-sharing watch
  at 16:37, so for windows e5q-1, e5q-2 and sq-1 (rows 68-85) clean rests
  on the ledger's flags, a start load of 1.3-2.4 and window logs with no
  load wait.
- Row 92 (`sb8shared`) began after the harness waited out a load of 5.0
  (16:54-16:56) that no logged job explains, and started at load 3.79,
  the highest of these arms' clean runs. It has no void flag and started under
  the harness's 4.0, so it stays.
- The rows left out are recorded outside the repo, so `compare` by config
  name takes them in: row 90 for `sb8shared`, row 96 for `q8shared`, and
  rows 86-89, 91 and 97 for `q8m8r6`. Select these arms by row number.
- Each slow follow-up (0.54-0.60 s against 0.15-0.23 s) is a partial
  prefix-cache hit: the server matched about 96 fewer tokens of the
  earlier prompt (`follow_p10k_cached` 11543 and 11544 against
  11637-11641, `follow_p30k_cached` 33386 and 33388 against
  33481-33485). Misses per arm: `q8m8pf` 0 of 5, `q8m8c4pf` 1 of 5 (row
  71, p30k), `sb8shared` 2 of 5 (rows 79 and 92, p10k), `q8shared` 0 of
  4, `q8m8r6` 1 of 3 (row 83, p30k), on stock and r6, alone and shared.
  So `sb8shared`'s `follow_p10k_s` (61.3%) and `q8m8c4pf`'s
  `follow_p30k_s` (73.1%) say where a miss fell, not how noisy the setup
  is, and a compare of follow-up times cannot show a difference in miss
  rate. Count the misses instead.
- One run moves some figures a lot:
  - `sb8shared`'s `startup_s` (46.7%) is row 79, the pack's first load from
    disk: 28.5 s against 11.3-13.4 s. Without it the figure is 7.0%.
  - Row 92 also gives most of its `thinkdef_med` (3.0%: 54.0 tok/s against
    57.1-58.5), `c4_aggregate` (1.9%) and `follow_p3k_s` (7.2%). Without
    it those read 1.1%, 0.5% and 3.5%.
  - Its `depth_1` (11.1%) spreads over every run, 41.3-55.5 tok/s. Leaving
    out the lowest run, row 84, gives 8.6%.
  - `q8m8c4pf`'s `p3k_med` (2.2%) is row 68, the first run of e5q-1, at
    689.2 tok/s against 722.6-726.2.
- Prefill at S was slower in sq-2 than in sq-1, before the backup began.
  `sb8shared`'s `p3k_med` read 634-654 tok/s in sq-1 and 620-629 in sq-2,
  and `q8shared`'s 652-658 and 633. By window mean, p3k fell 3.3-3.4%,
  p10k 2.5-3.2% and p30k 0.5-1.3%. So most of `sb8shared`'s prefill noise
  lies between windows, and an arm with more of its runs in one window
  than another reads that window's level. `q8m8r6`, alone, read 716-723
  in sq-1 and 723 in its one clean sq-2 run (row 94).
- `q8m8pf`'s prefill figures (0.1%) are real: its runs varied by
  0.06-0.09%. But its two windows ran 47 minutes apart (e5q-1 ended at
  00:25, e5q-2 began at 01:12). The harness counts them as two because
  each row names its window; rows with no window name that close would
  count as one (`WINDOW_GAP_H`, 2 h). So they sample little of the drift
  between windows, which at S moved p3k by 3.3-3.4% from sq-1 to sq-2,
  11-12 hours later. Two arms at 0.1% give an MDE of about 0.13%, so a declared
  prefill target would count a drift of that size as a gain.
- `copy_per_round` on the prefill-only arms (173%, 145%) comes from the
  follow-ups' few drafted tokens. Three runs of each record it, with
  values from 0 to 4, so it resolves nothing there. Their
  `drafted_per_round` (7-9%) is the same kind of figure.
- A row whose pack, build, launch, workloads or switch matches none of
  these keys reads series 0 or no series. For example, window sr7-1's
  `q8sharedsp` rows (98 and 103) run the plain pack on r6 at S after the
  same switch, but only greedy and thinkdef, so they read
  `NOISE OUT OF SERIES`.
