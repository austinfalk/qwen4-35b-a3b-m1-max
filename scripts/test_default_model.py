#!/usr/bin/env python3
"""Tests for scripts/check-default-model.py on made-up ledgers: no GPU, no server. The same file in both repos.

  python3 scripts/test_default_model.py
"""
import contextlib, importlib.util, io, json, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("check_default_model", HERE / "check-default-model.py")
cdm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cdm)

SOURCE = 'THINK = ["a", "b"]\nTHINKDEF = THINK + ["c"]\nPREFILL_CHARS = {"p3k": 10600, "p10k": 36500, "p30k": 108000}\n'
HEAD = "| " + " | ".join(cdm.COLUMNS) + " |\n|" + "---|" * len(cdm.COLUMNS) + "\n"


def ledger_row(model, t, rate, **kw):
    build, pack = {"inkling": ("26.12.2-r6", "Inkling-2-Mini"), "qwen4": ("26.12.1-stock", "Qwen4-35B-A3B-8bit")}[model]
    return {"name": "prod", "t": t, "window": "h2h", "flags": [], "thinkdef_chars_med": rate, "p3k_med": 700.0,
            "p3k_tokens": 3500, "cfg": {"argv": [f"/b/{build}/mlx-serve", "--model", f"/m/{pack}"]},
            "prov": {"harness": "abc123def456"}, **kw}


def comparison(model, value, n=3, **kw):
    build, pack = {"inkling": ("26.12.2-r6", "Inkling-2-Mini"), "qwen4": ("26.12.1-stock", "Qwen4-35B-A3B-8bit")}[model]
    c = {"model": model, "metric": "thinkdef_chars_med", "unit": "chars/s", "value": str(value), "build": build,
         "pack": pack, "effort": "default", "harness": "abc123def456", "n": str(n), "window": "h2h", "config": "prod"}
    return {**c, **kw}


# Alternating A B B A A B: inkling at 1, 4, 5; qwen4 at 2, 3, 6.
LEDGERS = {"inkling": [ledger_row("inkling", t, v) for t, v in (("1", 200.0), ("4", 210.0), ("5", 205.0))],
           "qwen4": [ledger_row("qwen4", t, v) for t, v in (("2", 180.0), ("3", 182.0), ("6", 181.0))]}
SOURCES = {(m, "abc123def456"): SOURCE for m in cdm.MODELS}


class Check(unittest.TestCase):
    def fails(self, rows, ledgers=LEDGERS, sources=SOURCES):
        return cdm.check(rows, ledgers, sources)

    def test_the_doc_parses(self):
        """The doc in this checkout has the header the check reads, and its rows parse."""
        cdm.table(cdm.DOC.read_text(encoding="utf-8"))

    def test_rows_that_hold(self):
        self.assertEqual(self.fails([comparison("inkling", 205.0), comparison("qwen4", 181.0)]), [])
        prefill = 700.0 * 10600 / 3500
        rows = [comparison(m, round(prefill, 1), metric="p3k_chars_s") for m in cdm.MODELS]
        self.assertEqual(self.fails(rows), [])

    def test_each_rule(self):
        ok = [comparison("inkling", 205.0), comparison("qwen4", 181.0)]
        for change, why in (({"unit": "tok/s"}, "unit tok/s, not chars/s"), ({"value": "206.0"}, "the rows' median is 205.0"),
                            ({"n": "2"}, "n 2; 3 or more"), ({"n": "4"}, "3 ledger rows of prod"),
                            ({"harness": "fff"}, "0 ledger rows"), ({"effort": "low"}, "effort low"),
                            ({"metric": "thinkdef_med"}, "not a metric of the comparison")):
            got = self.fails([{**ok[0], **change}, ok[1]])
            self.assertTrue(any(why in f for f in got), (change, got))
        self.assertIn("window h2h thinkdef_chars_med: only qwen4; the comparison needs both models",
                      self.fails([ok[1]]))

    def test_void_and_effort_rows(self):
        led = dict(LEDGERS, inkling=[{**LEDGERS["inkling"][0], "flags": ["IO_BUSY"]}] + LEDGERS["inkling"][1:])
        self.assertTrue(any("void row" in f for f in self.fails([comparison("inkling", 205.0)], led)))
        led = dict(LEDGERS, qwen4=[{**r, "panel_effort": {"thinkdef": "low"}} for r in LEDGERS["qwen4"]])
        self.assertTrue(any("sent effort low" in f for f in self.fails([comparison("qwen4", 181.0)], led)))
        led = dict(LEDGERS, qwen4=[{**r, "panel_effort": {"thinkdef": None}} for r in LEDGERS["qwen4"]])
        self.assertEqual(self.fails([comparison("inkling", 205.0), comparison("qwen4", 181.0)], led), [])

    def test_alternation_counts_and_prompts(self):
        led = dict(LEDGERS, qwen4=[{**r, "t": t} for r, t in zip(LEDGERS["qwen4"], ("7", "8", "9"))])
        self.assertTrue(any("3 runs of one model in a row" in f
                            for f in self.fails([comparison("inkling", 205.0), comparison("qwen4", 181.0)], led)))
        src = {**SOURCES, ("qwen4", "abc123def456"): SOURCE.replace('["c"]', '["d"]')}
        self.assertIn("window h2h thinkdef_chars_med: the harnesses' THINKDEF differ",
                      self.fails([comparison("inkling", 205.0), comparison("qwen4", 181.0)], sources=src))

    def test_command(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            doc = d / "doc.md"
            doc.write_text("## The comparison\n\n" + HEAD + "| " + " | ".join(comparison("inkling", 205.0).values())
                           + " |\n\n<!-- end of comparison -->\n")
            (d / "led.jsonl").write_text("".join(json.dumps(r) + "\n" for r in LEDGERS["inkling"]))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = cdm.main(["--doc", str(doc), "--repo", f"inkling={d}", "--ledger", f"inkling={d / 'led.jsonl'}"])
            self.assertEqual(code, 1)
            self.assertIn("no THINKDEF and PREFILL_CHARS in bench/bench.py at abc123def456", out.getvalue())
            doc.write_text("## The comparison\n\n" + HEAD + "\n<!-- end of comparison -->\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cdm.main(["--doc", str(doc)]), 0)
            self.assertIn("0 row(s) hold", out.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=1)
