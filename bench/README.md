# The measuring harness

The harness for every speed number this repo will publish about
Qwen4-35B-A3B on mlx-serve. It runs one GPU job at a time on
`127.0.0.1:8002`, against a base setup kept in `configs/base.json`. Items
marked *(not yet)* are planned.

KLD here scores a pack against another pack served the same way, our
original 8-bit pack (`control`) as the reference: `kld:` and `kldcompare`.
KLD against the BF16 release itself is planned, not here: it needs mlx-lm
PR #2140 (commit `7b35ab57159442082a64f0a8282ea61b4940cd17`) and a
layer-streamed BF16 run.

## What it measures

`python3 bench/bench.py run CONFIG` runs the speed panel and writes one row
to `ledger.jsonl` in `BENCH_OUT`, `~/.mlx-serve/bench/qwen4` unless the
variable names another: one folder for every checkout and worktree, so the
ledger never splits between them. Every `out/` path below is in it. The pack's tokenizer counts the tokens, because
mlx-serve's `completion_tokens` varies up to 2x for the same text. Decode is
the tokens after the first over the time after the first. Each workload's
score is the median of its prompts (`KEY_med`), and also every token over
every second of them (`KEY_tot`), which weighs a cut-off answer by its
length.

| Workload | Stands for | Prompts in one run | Score |
|---|---|---|---|
| `greedy` | Decode, thinking off, temperature 0 | 6, 384 tokens | tok/s |
| `t1` | Decode at the pack's own sampling, thinking off | 6, 384 tokens | tok/s |
| `edit` | Whole-file edits of three of this repo's scripts as they stand at a pinned commit (`EDIT_COMMIT`), greedy | 3, up to 12,288 tokens | chars/s |
| `think` | Coding asks at effort `low` | 3, 1,024 tokens | tok/s |
| `thinkdef` | Coding asks at the server's default effort (`high`), as an agent client sends a turn | 6, 2,048 tokens | tok/s |
| `conc` | 2 and 4 requests at once, greedy | 1 batch each | total tok/s |
| `prefill` | Prompt reading at 3.3K, 11.5K and 33.4K tokens, named `p3k`, `p10k` and `p30k`, cold and unique | 2 each | tok/s |
| `follow` | First token of a follow-up at those sizes | 1 each | s |
| `depth` | 300 greedy tokens behind 30.7K and 61.3K tokens | 1 each | tok/s |

The token counts are the prompt text's, counted offline with the release's
tokenizer; the server's `prompt_tokens` adds the chat template. The cuts
were sized for Inkling 2 Mini's tokenizer in the sibling
inkling-2-mini-m1-max repo, so they run about 4% under their names here.

The effort words follow how mlx-serve 26.12.2 renders a request's
`reasoning_effort` into Qwen4's template: `none` turns thinking off, `low`
and `minimal` are `low`, `xhigh` is `xhigh`, and every other word, `medium`
and `off` included, is `high`, as is no effort at all. The harness sends
only `none`, `low`, `high` or nothing.

The run also records:

- the start-to-ready time, to the first reply; `ngram_warm_s`, the
  server's own time to read the n-gram table into the page cache; and
  `warm_wait_s`, how long after ready that read ended;
- `mem_peak`: the peaks of a 1 Hz sampler over the whole run (wired plus
  compressed memory, swap in use, the GPU's in-use memory), then
  `swapped_out_mib`, what the run wrote to swap, and `footprint_end_gib`,
  the server's footprint when the run ends. Swap in use is a level that can
  predate the run; `swapped_out_mib` is what the run caused.
  `wired_after_gib` is wired memory after the last request;
- `server`: from the server's log, the granted hot-cache budget and the
  `[spec-stats] mode=mtp` lines summed over the run. From them come the
  mechanism metrics `drafted_per_round` (tokens accepted per round the MTP
  head drafted) and `copy_per_round` (per round copied from the
  conversation instead), and, for reading only, the accept rate per drafted
  token and how many requests turned MTP off mid-answer, with their reasons;
- `prov`: the SHA-256 of the binary and of its `lib/` folder; for the pack,
  the SHA-256 of its `config.json`, of `model.safetensors.index.json` and
  of the `.converted` recipe `scripts/convert.sh` writes (which names a
  merged adapter and its scale), and one over every file's path, size and
  modification time, so a merged pack reads apart from the original; the
  harness commit and whether tracked files differ from it;
- `server_env`: the `MLX_SERVE_*` variables the server started with, from
  the shell and the config, never the key;
- `env0` and `env1`: power, the full `pmset -g therm`, the load average, and
  video encoder and Time Machine use;
- flags: `LOOP:`, `EMPTY:`, `BAD:` and `ODD:` (an out-of-script character)
  for a workload's output, `VIDEO_ENCODING`, `BACKUP_RUNNING` and
  `ON_BATTERY`.

A step refuses to start on battery, or while the load average stays over 4
for 10 minutes. A step fails when its server's log shows no
`[qwen4] MTP head loaded` line (the pack carries no MTP head), or when the
first request logs no `mtp=enabled` line (it did not draft): its numbers
would not be the base's. A config with `"drafting": false` measures without
MTP on purpose: it starts the server with `--no-mtp`, since on Metal
mlx-serve drafts with a pack's MTP head by default, and fails if the first
request logs `mtp=enabled` anyway. A step also fails when the server
answers a chat request that carries no key with anything but HTTP 401: the
base sets `--api-key-env MLX_SERVE_API_KEY --api-key-strict`, so the key
is required from loopback too and never sits in argv.

Each load starts reading the 21.8 GB n-gram table into the page cache on a
background thread (`[qwen4] ngram table warm: started`), which runs on past
ready and competes for the disk. A step waits for its `done` line before it
measures, and fails if none comes within `WARM_MAX_S` (600 s) of the first
reply. `python3 bench/bench.py show` lists the ledger.

The other steps. Their times are the sibling repo's on Inkling 2 Mini
*(not yet measured here)*:

| Step | What it measures | Output | Time |
|---|---|---|---|
| `warm:CONFIG` | The speed panel, unscored: no ledger row. Run it first in a window | the log | ~17 min |
| `gates:CONFIG` | 16 graded follow-ups, OpenCode-shaped follow-ups, 20 sampled answers read for odd characters, two long cached sessions of about 110K and 96K tokens and needles at about 110K and 206K, each cut to fit the server's context, and, with `--ctx-size` over 250K, a needle about 7K under the window, with a follow-up each; a `mem` row after each gate | `out/gates-NAME.jsonl` | ~95 min |
| `longgates:CONFIG` | Only the long sessions and the needles | `out/gates-NAME.jsonl` | ~70 min |
| `odd:CONFIG[:N]` | Out-of-script characters in N coding answers (40 by default) at the server's default effort and sampling: a direct count of random tokens | `out/odd-NAME.jsonl` | ~40 min |
| `grow:CONFIG:TARGET[:restart]` | One conversation grown by 50K-token turns of `out/corpus/grow.txt` to TARGET tokens (such as `720k`), with a decode probe each ~95K, then the needles planted in its first turn, a server restart and its next follow-up with `restart`, and a turn past `--ctx-size` that must be refused | `out/grow-NAME.jsonl` | hours |
| `refuse:CONFIG` | How many of 12 borderline requests the pack declines | `out/refuse-NAME.jsonl` | ~5 min |
| `seedcheck:CONFIG` | One `thinkdef` ask at the default effort and sampling, twice with a fixed `seed` and twice without. `honoured` when the seeded answers match and the others differ, `ignored`, `inconclusive` (all four match) or `rejected` (HTTP 4xx) | `out/seedcheck-NAME.jsonl` | ~2 min |
| `kld:CONFIG` | Teacher-forced top-20 logprobs from `/v1/completions` with `echo`, by upstream's `tests/inkling2_kld.py`, over `out/corpus/kld/`: its eight files cut to 6,000 characters, then two of them to 100,000 | `out/kld/NAME.short.json`, `out/kld/NAME.long.json` | - |
| `kvmem:CONFIG` | KV bytes a token of context: the GPU's in-use memory idle after boot, after a cold unique prompt of about 64K tokens, less when two would not fit the server's context, and after a follow-up that doubles the same session | `out/kvmem-NAME.jsonl` | - |
| `probe` | This GPU's FP16 matrix-multiply peak and read bandwidth, with no server | `out/probe.jsonl` | - |

`python3 bench/bench.py kldcompare REF NAME` runs upstream's `compare` on
two `kld:` runs, short part then long: mean and p99 KLD per file, top-1
agreement and perplexity, with REF as the reference, such as `control`
against a candidate pack. Its labels say `release` for REF and `pack` for
NAME. A `kld:` step fails at check without upstream's script in the build's
source tree, `~/.mlx-serve/builds/qwen4-src`, or without any file of the
frozen corpus. It removes NAME's old pair first, so a failed run leaves no
part of an older one to compare.

**Reading a KLD.** `kld:` is teacher-forced prefill in chunks of at most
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

`kvmem:` cuts both prompts with the pack's tokenizer before the idle read,
sends each with one token out and thinking off, and reads memory once 5
one-second reads lie within 32 MiB. Each prompt is 64K tokens, or
(`n_ctx` - 2,048) / 2 when that is less, with `n_ctx` the server's context
from `/props` and 2,048 for the template, the asks, the reply and each cut's
1%: 49,152 at the 100,352 the 8-bit pack gets on a 64 GB M1 Max. The row gives both, as `n_ctx` and
`tokens_per_prompt`. `bytes_per_token` is the slope of the GPU's in-use
memory from the first reading to the grown one, so a cost fixed per session
cancels. The row also gives the slope from idle, which holds that fixed
cost; the same slopes of MLX's active memory (`/props` `active_bytes`, without
MLX's pool of freed buffers or other processes) and of the server's own KV
count (`kv_cache_bytes`); each reading's `/props` memory; and THEORY.md's
21,120 B (BF16 KV) and 11,520 B (8-bit KV). The hot prefix cache stays on,
as the config serves, since it is what keeps a finished request's KV to
read, so a slope can count the session twice when the cache keeps the first
entry beside the grown one. `doubts` lists what the run shows of that and
the rest: a reading missing or unsettled, a follow-up that re-read the
first prompt, in-use memory and the KV count growing apart, or a KV count
that grew faster than the KV it holds. `note` names everything a delta can
hold.

`probe` runs `bench/probe.py` in an environment with MLX, the pack
converter's `~/.mlx-serve/builds/venv-qwen4-convert` unless `BENCH_MLX_PY`
names another python; `window.sh --detach` writes `BENCH_MLX_PY` into its
job when it is set. It times square FP16 products at 4096 and 8192 and
`mx.sum` over 2 and 4 GB of FP16, the arms in turn and rotated each round,
and gives each arm's fastest and median of 20 rounds, with every round's
time. Outside a window it refuses while an mlx-serve runs, takes the GPU
lock itself and frees it when it ends.

Every gate row carries `pass` against its bound, and `why` when it fails. A
gate step ends with one `PASS`, `FAIL` or `SKIP` line for each gate and
exits non-zero on a `FAIL`, which stops the window. A gate the config gives
nothing to test, such as the needle under the window without
`--ctx-size`, prints `SKIP` and its reason. The bounds, in `bench.py`, are
the sibling repo's, set on Inkling 2 Mini: until runs here confirm them
(`GATE_BOUNDS_PROVISIONAL`), the lines of the gates timed against them say
`bounds provisional`.

| Gate | Passes when |
|---|---|
| `graded` | all 16 cases pass |
| `followtools`, `longctx` and `needle` follow-ups | `cached` is at least the previous turn's prompt less 64 tokens, and the first token comes within 2 s plus 1 s for each 25K tokens of prompt |
| `longctx` cold sessions | `cached` is at most 64: the nonce leaves nothing to restore |
| `needle` | every code is found, and the follow-up names the right one. A needle that needs more of `gate.txt` than there is fails without sending anything |
| `odd` | at most 1 answer holds an out-of-script character |
| `mem` | the gate before it wrote at most 256 MiB to swap |
| `grow` | the session reaches TARGET, every code is found, the code survives the restart, and the turn past `--ctx-size` is refused within 60 s |

A needle's `ttft_s` and a long session's `cold_s` are times to the first
token. With no `--ctx-size` the server sizes its context by memory, so the
needle under the window and `grow`'s turn past it run only when a config
sets one.

The two long sessions and the 110K and 206K needles fit the context the
server serves, `/props` `default_generation_settings.n_ctx`, read once it is
up and logged: 100,352 tokens for the 8-bit pack on a 64 GB M1 Max without
`--ctx-size`. Each prompt's corpus text stays `LONG_ROOM` (6,000) tokens
under it, so every request, a follow-up and its 1,024 tokens out included,
fits with about 3.8K to spare. The two sessions shrink alike, so they stay
apart, and each needle is cut to fit; two needles cut to one size, or to one
label, run once. At 100,352 that is sessions of about 94K and 82K tokens and
one needle of about 94K. A gate's label gives the size in tokens. Its rows
give `tokens`, the target the corpus was cut at (3.1 characters each, so
about 4% more than the tokens sent), `n_ctx`, and `unfitted`, the target it
was cut from: a number for a session, and a list for a needle, of every
target it stands for. A server whose `/props` gives no `n_ctx` gets the
110K, 96K and 206K sizes.

## The method

**The keep rule.** A metric's noise is its standard deviation over its
mean across runs of one setup. With n1 and n2 runs an arm, the smallest
change the runs resolve (MDE) is 2 × noise × √(1/n1 + 1/n2). A metric
needs two runs an arm for a verdict. The candidate's config declares its
`targets` before the window (`bench.py check` warns when a candidate has
none): the tok/s or mechanism metrics the change is for.

- The **interval** is a bootstrap of the candidate/control ratio over each
  arm's runs, widened to at least the ratio ± MDE, since a bootstrap of a
  few runs is too narrow. Where both arms ran the same prompts it pairs
  them: the median over prompts of the candidate's mean rate over the
  control's (`_med`), or total tokens over total time (`_tot`).
- A **gain** counts only on a target: a tok/s target whose interval lies
  above 1, or a mechanism target that improves by more than its MDE.
- A tok/s metric **shows a loss** when its median loss exceeds its bar,
  max(3%, its MDE, 1.5 recorded steps), or its interval lies wholly below
  0.97. The loss counts on a target, when both hold, beyond 1.5 bars, or
  when two or more other metrics show one.
- The verdict is `KEEP` (a gain, no loss), `TRADE` (both: ships only as an
  accepted trade written before the PR opens), `REJECT` (a loss, no gain),
  `CONFIRM` (the one loss is weak and off target: rerun that workload with
  the runs an arm it names, sized to resolve the loss's excess over 3%) or
  `NEUTRAL` (neither).
- The noise judges only **its own series**: `NOISE_KEY` names the packs,
  builds, panel efforts and harness commits its runs had. A row outside it,
  a table from fewer than 2 windows, or one with `NOISE_CONFOUND` set gets
  `VERDICT NONE` and the reasons, `no verdict: ...`; `plan` warns of the
  same first.
- Arms that generated **different text** get no verdict: `DIFFERENT TEXT`
  and the workloads that differ. For each workload, the arms' medians over
  every request of the reasoning's characters, and of the tokens generated,
  must lie within `TEXT_BAR` of each other (a ratio, 1.3 to 3.85 by
  workload), and an arm that does not reason never meets one that does.
  Each bar is 1.25 times the widest such ratio between arms of 2 or 3 runs
  of one setup in this repo's ledger and Inkling 2 Mini's, void rows left
  out. An arm of one run reads against `TEXT_BAR_ONE` (1.3 to 6.25), from
  pairs of single runs, which spread wider.

**The instrument.** Before a build's numbers decide anything, check the
instrument on it: three KLD captures of one config, `kld:A`, `kld:B` and
`kld:CHUNK` (the same config with only `--prefill-chunk 128` added), and two
or more runs of one config, then `bench.py instrument GREEDY A B CHUNK`.
It writes `BENCH_OUT/instrument/BUILD.json`:

- A against B, the repeatability: 0 is expected, as a repeat capture on
  one build is bit-equal (measured on 26.12.2: six captures, three
  processes, byte-identical).
- CHUNK against A, the numerics band: its KLD and its perplexity shift,
  what a change of float order alone moves. mlx-serve prefills a logprob
  capture in chunks of at most 256 tokens, so CHUNK must be under 256 and
  differ from A's; `instrument` refuses it otherwise, and refuses a band of
  0. Qwen4's tail positions moved 0.005-0.016 when the 256-token chunks
  fell at other offsets; that is the size to expect.
- How many greedy answers repeat over GREEDY's runs: reported, never
  gated, since with MTP on they do not repeat.

Without a complete file for a row's binary, `compare` gives `VERDICT NONE`,
`kldcompare` prints no numbers, and a gate that passes prints
`NO VERDICT` (a fail still fails). `kldcompare REF NAME` prints each
part's movement against REF beside the band and the perplexity of both,
then `PASS-band` when every part's KLD is within the band and its
perplexity is no worse than the band's own shift, else `TRADE: ...; the
user decides`. A change passes on numerics only with `PASS-band` and the
gates passing; the gates stay a separate step. A `kld` capture records its
build and prefill chunk in `NAME.prov.json`; for one from before,
`kldcompare REF NAME --engine REF_BUILD NAME_BUILD` names both. KLD and
perplexity are read at full precision, over the positions upstream's
compare scores.

**The noise.** `NOISE` in `bench.py`, and the table below, are this
repo's: `bench.py noise` over the 6 control runs of window w1b
(2026-12-05, stock 26.12.1, the original pack at release defaults). A 112
GB download ran beside those runs, and they are one window, so compare
gives no verdict on it. Measure it again over control runs of two windows
or more: `bench.py noise --window NAME ROW... --window NAME ROW...`
(rows that record their window need no `--window`). It pools each setup's
spread, leaves out a setup's lone run, and prints `NOISE`, `NOISE_KEY`
and `NOISE_WINDOWS` to paste in. The
follow-up times jump from about 0.16 s to 0.5 s in one run of six, so their
noise is too large to resolve any change: they decide nothing. The runs an
arm that resolve 3% (`bench.py plan 3%`), at that noise:

| Metric | Noise | Runs an arm for 3% |
|---|---|---|
| `greedy_med`, `t1_med` | 0.7%, 1.4% | 2 |
| `t1_tot` | 1.0% | 2 |
| `edit_chars_med` | 1.2% | 2 |
| `thinkdef_med`, `thinkdef_tot` | 0.8%, 0.9% | 2 |
| `think_med`, `think_tot` | 2.0%, 1.4% | 4, 2 |
| `c2_aggregate`, `c4_aggregate` | 0.5%, 0.5% | 2 |
| `p3k_med`, `p10k_med`, `p30k_med` | 1.3%, 0.5%, 0.3% | 2 |
| `follow_p3k_s`, `follow_p10k_s`, `follow_p30k_s` | 2.7%, 67%, 57% | 7, more than any window |
| `depth_0`, `depth_1` | 3.4%, 3.9% | 11, 14 |
| `drafted_per_round`, `copy_per_round` | 1.2%, 2.0% | 2, 4 |

At those runs a real 3% change passes about half the time; twice the runs
make it about 80%.

**Drafting changes.** Judge a change to drafting or verify on `thinkdef` at
the default effort, with `drafted_per_round` as its target, and size the
window with `bench.py plan`.

**A direct check.** Every window includes a check that observes what the
candidate claims to change.

Each rule below is marked **done** (the harness does it), **by hand** (you
do it when you plan the window), or *(not yet)*.

| Rule | State |
|---|---|
| Run one GPU job at a time. `window.sh` holds `~/.mlx-serve/window.lock`, one lock for every checkout of this repo and the sibling's, and writes its pid and checkout into it. Outside a window, `bench.py serve` takes it itself and refuses while any mlx-serve runs, `bench.py stop` frees a lock `serve` took and refuses while a window runs, and `build.sh` takes it for a build | done |
| Kill only a server: `bench.py stop` signals a pidfile's pid only when `ps` names it `mlx-serve` | done |
| Stop the sibling's production server (`com.llmserver.mlx-serve`) when it is loaded, wait until no `mlx-serve` runs, and leave it stopped | done: `window.sh` |
| Check every step's config, its keys, its binary and its pack before anything stops; start each pack's tokenizer and count a string; require the corpus files, and the edit workload's files at `EDIT_COMMIT` | done: `bench.py check` |
| A failed step stops the window | done |
| `serve()` stops at once on an HTTP 4xx or a malformed reply, and retries only a refused, reset or dropped connection, a timeout, or a 5xx. Whatever ends its wait, it leaves no server running | done |
| Measure only once the n-gram table's background read is done | done: `serve()` |
| Require the API key from loopback too, and check the server refuses a request without it | done: `configs/base.json`, `serve()` |
| A request fails on a stream error event, a missing `finish_reason` or a finish of `error` | done |
| Refuse to run on battery, or over a load average of 4 after 10 minutes' wait. Flag a run when a video encoder or Time Machine was busy, when the disks moved over 20 MB/s while its requests ran (`IO_BUSY`, not for a config with `--prefix-cache-disk`; each row records `io_mbs`), or when macOS wrote a `gpuEvent-*.ips` report after it started (`GPU_FAULT`). compare leaves every such run out | done |
| Fail a step whose server log shows no MTP head, or a first request that did not draft with it | done, against 26.12.1's and 26.12.2's source; passing on 11 real 26.12.2 boots, the failure *(not yet)* seen |
| Count tokens with the pack's tokenizer, not the server's count | done |
| A unique nonce opens each prefill, follow-up, depth, long-session, needle and growth prompt, so no cache hits | done |
| Score each workload as the median of its prompts, and as total tokens over total time | done |
| Warm up with one unscored full panel | done: `window.sh` puts `warm:` of the first speed run's config first, unless a step already warms |
| Alternate the base and the candidate (A B A B), with the runs an arm from `bench.py plan EFFECT WORKLOAD...` | by hand |
| Apply the keep rule above, leaving out a run flagged `BACKUP_RUNNING`, `VIDEO_ENCODING`, `ON_BATTERY`, `IO_BUSY` or `GPU_FAULT`, or started over the load bound | done: `bench.py compare` |
| Judge only with noise of the rows' own series, from 2 windows or more, with nothing beside its runs | done: `NOISE_KEY`, `NOISE_WINDOWS`, `NOISE_CONFOUND`; the table needs measuring again |
| A verdict on every gate row, and a `PASS` or `FAIL` line for each gate | done |
| The edit check takes exactly one code block equal to the expected file | done |
| A direct count of random tokens: `odd:` and the `ODD:` flag | done |
| Grow long sessions from the pinned corpus `out/corpus/grow.txt`, not from a build tree | done: `grow:` |
| Sample memory at 1 Hz: wired and compressed, swap, GPU in-use memory; the server's footprint once at the end | done |
| Record the server's `[spec-stats]`, the granted cache budget, provenance (binary, libraries, pack identity, harness commit, dirty flag), its `MLX_SERVE_*` environment and the full `pmset -g therm` in each row | done |
| A fresh `--prefix-cache-disk` folder for each run, deleted after | *(not yet)* |
| Pair sampled prompts across runs and give a bootstrap interval | done: `bench.py compare`. Pairing is by prompt only: the panel sends no `seed`, and `seedcheck:` tells whether mlx-serve would honour one. On 26.12.2 (2026-12-06, one ask) two requests with one seed matched with `--no-mtp` and differed with MTP drafting on, so `seedcheck:` read honoured and ignored |
| A workload for each client's request profile (OpenCode, pi), each taken from mlx-serve's own request log line during a real session. Today only the `followtools` gate declares a tool, and no workload returns a tool result | *(not yet)* |
| A greedy check with drafting on and off, for a change to drafting or verify | *(not yet)*; by hand on 26.12.2, greedy repeats with MTP drafting off and not with it on, and no drafting-on greedy answer equals the drafting-off one, so this cannot be an equality check (see THEORY.md, "Repeatability") |
| KLD and top-1 agreement against our original 8-bit pack | done: `kld:` and `kldcompare` |
| KLD and top-1 agreement against the BF16 release | *(not yet)*: see the top |

`bench.py compare CTRL... vs CAND...` takes ledger line numbers (`-1` is
the last row, and `bench.py show` numbers them) or names (every row of that
name, so only in a ledger of one window). `--ledger FILE` reads the rows
after it from FILE, and `--effect 2%` sizes the runs for another change. For
each metric it prints both arms' ranges, the median change, the ratio and
its interval, the loss bar, the MDE at the runs given and the runs an arm
that would resolve the effect, then `GAIN`, `LOSS` (shown; whether it
counts is the rule's), `-`, or `info` for start-to-ready (a new build
compiles its kernels at its first start) and for a mechanism metric the
config does not target. A line ends `(target)`, or `(not a target)` when
an untargeted interval lies above 1. A mechanism metric is
compared only when both arms ran the same workloads. When a `seedcheck`
file sits beside the ledger, it prints the newest one's verdict. The last
line is the verdict.

`bench.py plan EFFECT [WORKLOAD...]` prints the runs an arm that resolve
EFFECT for each workload or metric, and the window's length in full panels.
`bench.py noise ROW...` prints each metric's noise across rows of one
setup: run it over control runs to measure `NOISE` again.

Until the client workloads exist, test a change to client behaviour by hand.
Work on a real task in one OpenCode or pi session past 64K tokens of context.
Note anything refused, dropped or sent again, and each turn's time to start.

### Outside a window

A study outside `window.sh` runs without these checks, but still takes the
lock: any script that times the GPU holds `~/.mlx-serve/window.lock` for its
whole run and refuses if it is held. A shell script calls `gpu_lock` from
`scripts/lib.sh`; a Python study makes the folder and removes it at exit.
A study that holds the lock and then boots through `bench.py` exports
`BENCH_LOCK_HELD=1`, as `window.sh` does, or `bench.py` refuses its own lock.
Without it, `bench.py serve` also refuses while any mlx-serve runs: one
~40 GB server fits.
Three lessons from the sibling repo's work on Inkling 2 Mini:

- **A microbenchmark measures the GPU's power state too.** Time three to
  five arms a process, rotated each round, with two copies of the base
  kernel as an A/A pair, and read a gap only above their spread.
- **A sampled trace counts dispatch gaps as busy.** Count the dispatches
  and price an empty one before you blame a kernel.
- **A cache prime can cause the swapping it was meant to avoid.** Reading a
  whole pack that is already cached evicts everything else. Prime only when
  the base arm reads slow, run boot-level A/Bs in neighbouring pairs, and
  record free memory at each boot.

## A config

A JSON file names only what a candidate changes from the base setup in
`configs/base.json`: the stock build of the pinned tag (`sh bench/build.sh`),
the 8-bit pack at `~/.mlx-serve/models/local/Qwen4-35B-A3B-8bit`
*(not yet made)*, and upstream's defaults, under which the MTP head drafts on
Metal, with the key required (`--api-key-env MLX_SERVE_API_KEY
--api-key-strict`). `configs/control.json` (`{}`) is the base. The harness
adds `--host 127.0.0.1 --port 8002 --log-file off` to every server.

```json
{"drafting": false, "targets": ["thinkdef_med"]}
```

| Key | Meaning |
|---|---|
| `bin` | Another mlx-serve binary, such as a candidate from `bench/build.sh NAME`. Its file must be named `mlx-serve`: `bench.py stop` and `window.sh` find a server by that name |
| `model` | Another pack |
| `set` | Flags to add or replace, `{"--flag": "value"}`, or `null` for a bare flag |
| `drop` | Flags to remove |
| `env` | Environment variables to add; `null` removes one the base sets |
| `workloads` | A subset of the speed workloads. All of them by default |
| `conc` | The concurrency levels of `conc`, `[2, 4]` by default |
| `depths` | The prompt sizes of `depth` in tokens, `[32000, 64000]` by default |
| `drafting` | `false` to measure without MTP: `--no-mtp`, and no check that it drafts |
| `targets` | The metrics the change is for, such as `["thinkdef_med"]`. Only a target's gain counts. Declare them before the window |
| `name` | The name of the row and its files, the file's name by default |

A key outside this table fails the window before anything stops, and so
does a binary or pack, the config's or the base's, that does not exist.
Paths may start with `~`. `bench/configs/` tracks only `base.json` and
`control.json`, and a change to either is a measured change. Put new
configs in `configs/` in `BENCH_OUT`: a step path resolves there too.

mlx-serve keeps no round-cost table between boots unless
`MLX_SERVE_ROUND_COST_PERSIST=1` is set, so each run starts cold. A config
that sets it carries what one run learned into the next run of the same
binary.

## A window

`window.sh` checks every step, takes the lock, stops the sibling's
production server if it is loaded, and runs each step in turn. A step that
fails stops the window: it logs `FAIL` and names the steps it did not run.
A step path resolves against the folder you call from, then `bench/`, then
`BENCH_OUT`. A window refuses to start from a checkout under `/tmp`, or at a
harness commit that `origin/main` does not hold, so every row names a
harness anyone can check out again. With
`--detach` the window runs as a launchd job,
`com.llmserver.bench-window-qwen4`, and survives the terminal:

```sh
sh bench/window.sh --detach nomtp configs/control.json nomtp.json configs/control.json nomtp.json
tail -f ~/.mlx-serve/bench/qwen4/logs/window-nomtp.log
python3 bench/bench.py compare -4 -2 vs -3 -1
```

A step is a config (a speed run) or `CMD:CONFIG` for the steps above. When a
speed run would be the first scored step, `window.sh` puts `warm:` of its
config first. The sibling's production server stays stopped after the
window: the log names it, and `sh scripts/3-services.sh` in that repo starts
it again.

`--detach` refuses while the lock is held or the window's job still runs,
so it never boots out a running window; a finished one stays loaded, and
`--detach` replaces it. To stop a window, send it TERM
(`launchctl bootout gui/$(id -u)/com.llmserver.bench-window-qwen4`) or
Ctrl-C: it kills its step at once, stops the step's server and frees the
lock. The job gives it 240 s for that before launchd kills it. A window
killed hard (KILL) keeps the lock, whose `window` file names its pid and
checkout, and may leave its step server running: once that pid is gone,
run `python3 bench/bench.py stop` in that checkout, then
`rm -r ~/.mlx-serve/window.lock`.

`sh bench/watch.sh` prints each pinned source's newest revision against its
pin, marking a new one `NEW`, then mlx-serve's commits since the pinned one
that name Qwen4, MTP, M1, sampling or a fix. It reads public APIs only, so
it runs during a window.

`sh bench/build.sh` builds the pinned tag with no patches, as upstream's
release workflow does, into `~/.mlx-serve/builds/26.12.2-stock/mlx-serve`,
in its own source tree `~/.mlx-serve/builds/qwen4-src`; a second run
changes nothing. It checks the tag's commit, the Zig tarball and the staged
libllama against `scripts/pins.sh`. `sh bench/build.sh NAME [DIFF...]`
builds the tag plus each diff into
`~/.mlx-serve/builds/qwen4-dev-NAME/mlx-serve`, with `--mlx` for a diff to
MLX. Every build takes the lock, so none runs during a window.

## Once per machine

```sh
sh bench/build.sh
python3 bench/corpus.py
"$(brew --prefix python@3.12)/bin/python3.12" -m venv ~/.mlx-serve/builds/venv-qwen4-bench
~/.mlx-serve/builds/venv-qwen4-bench/bin/pip install --no-deps --require-hashes -r bench/requirements.txt
```

`corpus.py` rebuilds the frozen texts in `corpus/` in `BENCH_OUT` from mlx-serve
at the pinned commit: `gate.txt`, upstream's docs and scripts, for the
prompts, `grow.txt`, upstream's source, for `grow:`, and `kld/`, the eight
files `tests/inkling2_kld.py` reads, for `kld:`. The environment
holds only `tokenizers`, which counts tokens with the pack's
`tokenizer.json`, or `tokenizer-compat/tokenizer.json` where the release
keeps it, as mlx-serve reads it.

`python3 bench/test_bench.py` tests the harness's pure parts without a
server, and `scripts/check.sh` and CI run it, with `BENCH_OUT` in a scratch
folder. Results, logs, outputs and the corpus stay in `BENCH_OUT`, outside
the repo. Never commit them.

**Moving to one results folder.** Until this change, each checkout kept its
own `bench/out/`, and the ledger split between the main checkout and the
`-ctx` worktree. Once no window runs (queue15 writes to the main checkout's
`bench/out/` until it ends), move them once, by hand:

1. `mkdir -p ~/.mlx-serve/bench/qwen4`, and copy the main checkout's
   `bench/out/` into it (`cp -Rp bench/out/. ~/.mlx-serve/bench/qwen4/`).
2. Append the `-ctx` worktree's `bench/out/ledger.jsonl` to the new
   `ledger.jsonl`, rows in time order, and copy its `gates-*`, `kvmem-*`,
   `probe.jsonl`, `kld/`, `outputs/` and `logs/` across, keeping the
   newer of any file both have (check names with `ls` first: `outputs/`
   files append by config name, so two of one name are concatenated).
3. Leave the old `bench/out/` folders in place, read-only, until a
   `bench.py compare` of a known pair reads the same rows from the new
   ledger; then delete them.
