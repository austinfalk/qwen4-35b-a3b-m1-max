#!/usr/bin/env python3
"""Check the default-model comparison in docs/default-model.md against both repos' ledgers. The same file, byte for
byte, in inkling-2-mini-m1-max and qwen4-35b-a3b-m1-max; docs/default-model.md says what it checks.

  python3 scripts/check-default-model.py --repo inkling=PATH --repo qwen4=PATH [--ledger MODEL=FILE] [--doc FILE]

Exits 1 and prints a FAIL line for each problem, 0 with one ok line when every row holds. Standard library only.
"""
import argparse, ast, json, statistics, subprocess, sys
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "docs" / "default-model.md"
MODELS = ("inkling", "qwen4")
COLUMNS = ["model", "metric", "unit", "value", "build", "pack", "effort", "harness", "n", "window", "config"]
PREFILL = ("p3k", "p10k", "p30k")
# metric: (unit, the workload it comes from, its value in a ledger row, given the harness's PREFILL_CHARS)
METRICS = {"thinkdef_chars_med": ("chars/s", "thinkdef", lambda r, chars: r["thinkdef_chars_med"])}
METRICS.update({f"{k}_chars_s": ("chars/s", "prefill", lambda r, chars, k=k: r[f"{k}_med"] * chars[k] / r[f"{k}_tokens"])
                for k in PREFILL})
VOID = {"ON_BATTERY", "VIDEO_ENCODING", "BACKUP_RUNNING", "IO_BUSY", "GPU_FAULT"}
MAX_RUN = 2  # the longest run of one model the alternation allows: A B B A


def table(text):
    """The comparison rows: dicts by COLUMNS, from the table after the header the doc gives, up to the end marker."""
    head = "| " + " | ".join(COLUMNS) + " |"
    if head not in text:
        raise ValueError("docs/default-model.md has no comparison header: " + head)
    body = text.split(head, 1)[1].split("<!-- end of comparison -->", 1)[0].strip().splitlines()[1:]
    rows = []
    for line in body:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != len(COLUMNS):
            raise ValueError(f"a comparison row has {len(cells)} cells, not {len(COLUMNS)}: {line}")
        rows.append(dict(zip(COLUMNS, cells)))
    return rows


def constants(source):
    """THINKDEF and PREFILL_CHARS from a bench.py's source: lists and sums of named lists, and a dict."""
    names = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                names[node.targets[0].id] = value(node.value, names)
            except ValueError:
                pass
    return {k: names.get(k) for k in ("THINKDEF", "PREFILL_CHARS")}


def value(node, names):
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return value(node.left, names) + value(node.right, names)
    return ast.literal_eval(node)


def effort_of(row, workload):
    """The effort a ledger row's panel sent for a workload, `default` for none, or None when the row records none
    per workload."""
    e = row.get("panel_effort")
    return (e.get(workload) or "default") if isinstance(e, dict) else None


def series(row):
    argv = (row.get("cfg") or {}).get("argv") or []
    pack = Path(argv[argv.index("--model") + 1]).name if "--model" in argv[:-1] else None
    return Path(argv[0]).parent.name if argv else None, pack, (row.get("prov") or {}).get("harness")


def check(rows, ledgers, sources):
    """FAIL lines for the comparison rows, against ledgers {model: [row]} and sources {(model, commit): text}."""
    fails, chosen = [], {}
    for c in rows:
        where = f"{c['model']} {c['metric']}"
        if c["model"] not in MODELS:
            fails.append(f"{where}: model is one of {', '.join(MODELS)}")
            continue
        if c["metric"] not in METRICS:
            fails.append(f"{where}: not a metric of the comparison: {', '.join(METRICS)}")
            continue
        unit, workload, read = METRICS[c["metric"]]
        if c["unit"] != unit:
            fails.append(f"{where}: unit {c['unit']}, not {unit}")
        if c["effort"] != "default":
            fails.append(f"{where}: effort {c['effort']}; the comparison's workloads send none (default)")
        if not c["n"].isdigit() or int(c["n"]) < 3:
            fails.append(f"{where}: n {c['n']}; 3 or more")
            continue
        got = [r for r in ledgers.get(c["model"], []) if r.get("name") == c["config"]
               and series(r) == (c["build"], c["pack"], c["harness"]) and r.get("window", c["window"]) == c["window"]]
        void = [r for r in got if VOID & set(r.get("flags", []))]
        if void:
            fails.append(f"{where}: {len(void)} void row(s) among them, flagged {sorted(VOID & set(void[0]['flags']))}")
        if len(got) != int(c["n"]):
            fails.append(f"{where}: {len(got)} ledger rows of {c['config']} on {c['build']}, {c['pack']}, harness "
                         f"{c['harness']}, window {c['window']}; the row says {c['n']}")
            continue
        src = sources.get((c["model"], c["harness"]))
        consts = constants(src) if src else {}
        if not consts.get("THINKDEF") or not consts.get("PREFILL_CHARS"):
            fails.append(f"{where}: no THINKDEF and PREFILL_CHARS in bench/bench.py at {c['harness']}")
            continue
        try:
            v = round(statistics.median(read(r, consts["PREFILL_CHARS"]) for r in got), 1)
        except (KeyError, TypeError, ZeroDivisionError) as e:
            fails.append(f"{where}: a row lacks {e}")
            continue
        if abs(v - float(c["value"])) > 0.05:
            fails.append(f"{where}: value {c['value']}; the rows' median is {v}")
        sent = {effort_of(r, workload) for r in got} - {None}
        if sent - {"default"}:
            fails.append(f"{where}: the rows sent effort {', '.join(sorted(sent))}")
        chosen.setdefault((c["window"], c["metric"]), {})[c["model"]] = (got, consts)
    for (window, metric), by in chosen.items():
        if set(by) != set(MODELS):
            fails.append(f"window {window} {metric}: only {', '.join(sorted(by))}; the comparison needs both models")
            continue
        (a, ca), (b, cb) = by[MODELS[0]], by[MODELS[1]]
        if len(a) != len(b):
            fails.append(f"window {window} {metric}: {len(a)} runs of {MODELS[0]}, {len(b)} of {MODELS[1]}")
        for k in ("THINKDEF", "PREFILL_CHARS"):
            if ca[k] != cb[k]:
                fails.append(f"window {window} {metric}: the harnesses' {k} differ")
        order = [m for _, m in sorted([(r["t"], MODELS[0]) for r in a] + [(r["t"], MODELS[1]) for r in b])]
        run = longest = 1
        for x, y in zip(order, order[1:]):
            run = run + 1 if x == y else 1
            longest = max(longest, run)
        if longest > MAX_RUN:
            fails.append(f"window {window} {metric}: {longest} runs of one model in a row; alternate, A B B A")
    return fails


def git_show(repo, commit):
    r = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:bench/bench.py"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def pairs(items, what):
    out = {}
    for s in items:
        k, sep, v = s.partition("=")
        if not sep or k not in MODELS:
            raise SystemExit(f"{what} takes MODEL=PATH, MODEL one of {', '.join(MODELS)}: {s}")
        out[k] = Path(v).expanduser()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", action="append", default=[], help="MODEL=PATH: the repo's checkout")
    p.add_argument("--ledger", action="append", default=[], help="MODEL=FILE: its ledger, if not bench/out's")
    p.add_argument("--doc", default=str(DOC))
    a = p.parse_args(argv)
    repos, ledger_files = pairs(a.repo, "--repo"), pairs(a.ledger, "--ledger")
    try:
        rows = table(Path(a.doc).read_text(encoding="utf-8"))
    except ValueError as e:
        print(f"FAIL {e}")
        return 1
    ledgers, sources = {}, {}
    for m in {c["model"] for c in rows} & set(MODELS):
        if m not in repos:
            print(f"FAIL the comparison has {m} rows: give --repo {m}=PATH")
            return 1
        f = ledger_files.get(m, repos[m] / "bench" / "out" / "ledger.jsonl")
        ledgers[m] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        for c in rows:
            if c["model"] == m:
                sources[(m, c["harness"])] = git_show(repos[m], c["harness"])
    fails = check(rows, ledgers, sources)
    for f in fails:
        print("FAIL " + f)
    if not fails:
        print(f"ok   default-model comparison: {len(rows)} row(s) hold against the ledgers")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
