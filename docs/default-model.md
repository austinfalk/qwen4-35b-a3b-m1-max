# The default model: Inkling 2 Mini or Qwen4-35B-A3B

This file is the same, byte for byte, in the inkling-2-mini-m1-max and
qwen4-35b-a3b-m1-max repos, and so is `scripts/check-default-model.py`,
which checks both repos' ledgers against it. Change both together.

The question: which model the clients (OpenCode, pi) get by default on
this M1 Max. Speed is decided here, in a head-to-head window. Accuracy,
refusals and memory are decided in each repo's own docs and are not
repeated here.

## Every comparison row

A number enters the comparison only as a row of the table below, with
all of these:

| Column | What it holds |
|---|---|
| `model` | `inkling` or `qwen4`: whose repo, ledger and harness |
| `metric` | one of the metrics below |
| `unit` | the metric's unit below. The two models' tokenizers differ, so a token rate compares nothing across them: every rate here is characters a second |
| `value` | the median over the rows, as the check recomputes it, to one decimal |
| `build` | the folder of the server binary, such as `26.12.2-stock` |
| `pack` | the folder of the model pack |
| `effort` | the effort the workload sends: `default` (none sent) for every metric below |
| `harness` | the harness commit the rows record, 12 characters |
| `n` | how many ledger rows the median is over, 3 or more |
| `window` | the head-to-head window's name |
| `config` | the config name the rows carry in the ledger |

## The metrics

Only workloads that send the same requests to both models count: the
same prompts, the same `max_tokens`, and no effort, so each server uses
its own default, as OpenCode's requests do.

| Metric | Unit | From a ledger row |
|---|---|---|
| `thinkdef_chars_med` | chars/s | `thinkdef_chars_med`: the median over the six coding asks of characters (reasoning and answer) a second after the first token |
| `p3k_chars_s`, `p10k_chars_s`, `p30k_chars_s` | chars/s | `pNk_med` × `PREFILL_CHARS[pNk]` / `pNk_tokens`: the prompt's characters over the time to its first token |

## The head-to-head window

One window, so both models see the same machine state:

1. Both repos' harnesses at commits whose `THINKDEF` prompts and
   `PREFILL_CHARS` are identical (the check reads them at each row's
   harness commit), each with its repo's production server config at
   release defaults.
2. One queue runs the two repos' speed runs alternately, `A B B A A B`
   and on, each as its own repo's window of one run (its harness adds
   the unscored warm-up), back to back with nothing queued between. Each
   run's `workloads` is `thinkdef` and `prefill`, and all of them share
   the window's name: the check reads it from the rows that record one.
3. 3 runs a model or more, the same count for both.
4. Nothing else runs: a row flagged void by its harness, or one from a
   window measured beside a download or a backup, is left out and the
   window rerun.

## The check

    python3 scripts/check-default-model.py --repo inkling=PATH --repo qwen4=PATH

`PATH` is each repo's checkout. Its ledger is `bench/out/ledger.jsonl`
there unless `--ledger MODEL=FILE` names another. For every row of the
table below, it fails unless: the unit is the metric's; `n` ledger rows of
that config, build, pack and harness exist and none is void; their median
is `value`; a row that records its panel's efforts sends the effort
given; the window holds both models for that metric with the same `n`,
alternating with no run of more than two of one model; and both models'
`THINKDEF` and `PREFILL_CHARS` match at their harness commits.

## The comparison

<!-- comparison rows: one a line, between the header and the end marker -->

| model | metric | unit | value | build | pack | effort | harness | n | window | config |
|---|---|---|---|---|---|---|---|---|---|---|

<!-- end of comparison -->
