#!/usr/bin/env python3
"""Tests for the harness's pure parts: configs against the base, step checks, MTP log parsing, effort words, gate
verdicts, the keep rule, the edit check, the corpus, the GPU lock and window.sh's order of work. No server, no GPU,
standard library only.

  python3 bench/test_bench.py
"""
import contextlib, io, json, os, re, statistics, subprocess, sys, tempfile, time, unittest, warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import bench as b  # noqa: E402
import corpus  # noqa: E402

# A boot of the base, in mlx-serve 26.12.1's log formats: the pack's MTP head loads, then three requests draft with
# it. The last one turns MTP off for poor acceptance.
SPEC = ("  [spec-stats] mode=mtp attempts={} accepts={} avg_per_round=0.00 per_draft_pct=0.0% depth=3 drafted={} "
        "ext_rounds=0 partial_rounds=0 runtime_disabled={} reason={} adaptive=mtp serial_cell=24.10 sync_ms=0.41 "
        "round_ms=31.20 two_ms_tok=15.60 one_ms_tok=24.10 verdict_round=0 trials=0 width_trials=0 "
        "table=<2k:w1:24.10/12,w3:31.20/40 table_drops=t0/c0/b0/i0 serial_drops=t0/c0/b0 depth_policy=accept "
        "lookup={}\n  [spec-stats] lazy=0/0\n")
BOOT_OK = ("mlx-serve 26.12.1-stock (MLX 0.33.1)\n"
           "[qwen4] MTP head loaded (1 hyper-connected QSA+MoE layer; drafts armed by --mtp)\n"
           "[qwen4] MTP draft rerank: coarse lm_head 4-bit (243 MB, 512 ms) + exact top-32 rescoring\n"
           "Warmup complete (2210 ms).\n"
           "Model ready (loaded on inference thread).\n"
           "Hot prefix cache: ENABLED (capacity=32, mem-cap=9200.1 MB) [hybrid: SSM checkpoints]\n"
           "  mtp=enabled (streaming, depth=3)\n" + SPEC.format(1, 0, 3, "false", "none", "0/0/0") +
           "  mtp=enabled (streaming, depth=3)\n" + SPEC.format(80, 150, 242, "false", "none", "6/48/40") +
           "  [spec-stats] lookup_table=<2k:k8:20.10/6\n"
           "  mtp=enabled (streaming, depth=3)\n" + SPEC.format(20, 10, 60, "true", "acceptance", "0/0/0"))
# A pack with no MTP head: nothing drafts.
BOOT_NOHEAD = ("mlx-serve 26.12.1-stock (MLX 0.33.1)\n"
               "Warmup complete (2210 ms).\n"
               "Model ready (loaded on inference thread).\n"
               "Hot prefix cache: ENABLED (capacity=32, mem-cap=9200.1 MB)\n")
# The head loads, but the requests do not draft with it, as under --no-mtp.
BOOT_NOMTP = BOOT_NOHEAD.replace("\nWarmup", "\n[qwen4] MTP head loaded (1 hyper-connected QSA+MoE layer; drafts armed "
                                 "by --mtp)\nWarmup")


class Logs(unittest.TestCase):
    def test_drafting_on(self):
        self.assertEqual(b.drafting_problems(BOOT_OK), [])

    def test_no_head_fails(self):
        p = b.drafting_problems(BOOT_NOHEAD)
        self.assertEqual(len(p), 1)
        self.assertIn("loaded no MTP head", p[0])

    def test_head_without_drafting_fails(self):
        p = b.drafting_problems(BOOT_NOMTP)
        self.assertEqual(len(p), 1)
        self.assertIn("did not draft", p[0])

    def test_server_stats(self):
        """The requests' MTP lines summed: rounds, drafted and accepted tokens, the copy rounds from `lookup`, and
        the requests that turned MTP off. Neither the `lazy` nor the `lookup_table` line counts as a request."""
        s = b.server_stats(BOOT_OK)
        self.assertEqual(s["hot_cache_mb"], 9200.1)
        sp = s["spec"]
        self.assertEqual((sp["requests"], sp["rounds"], sp["drafted"], sp["accepted"]), (3, 101, 305, 160))
        self.assertEqual((sp["drafted_per_round"], sp["accept_rate"]), (1.584, 0.525))
        self.assertEqual((sp["copy_rounds"], sp["copy_accepted"], sp["copy_per_round"]), (6, 40, 6.667))
        self.assertEqual((sp["turned_off"], sp["off_reasons"]), (1, ["acceptance"]))
        self.assertEqual(b.scores({"server": s}), {"drafted_per_round": 1.584, "copy_per_round": 6.667})

    def test_no_drafting_no_mechanism(self):
        s = b.server_stats(BOOT_NOMTP)
        self.assertEqual((s["spec"]["requests"], s["spec"]["drafted_per_round"]), (0, None))
        self.assertEqual(b.scores({"server": s}), {})
        unlimited = BOOT_NOMTP.replace("mem-cap=9200.1 MB", "mem-cap=unlimited")
        self.assertIsNone(b.server_stats(unlimited)["hot_cache_mb"])

    def test_a_run_without_the_sampler_prints(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            b.show_one({"name": "x", "flags": [], "mem_peak": {"sampler": "off"}})
        self.assertIn("peak=off", out.getvalue())

    def test_memory_parsers(self):
        vm = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 342180.\n"
              "Pages wired down:                            1693418.\nPages occupied by compressor:   86499.\n")
        self.assertAlmostEqual(b.parse_vm_stat(vm), (1693418 + 86499) * 16384 / 2**30, places=2)
        self.assertEqual(b.parse_swapouts(vm + "Swapouts:                                    1171383.\n"), 1171383 / 64)
        self.assertEqual(b.parse_swap("vm.swapusage: total = 3072.00M  used = 2279.81M  free = 792.19M  (encrypted)"), 2.23)
        self.assertEqual(b.parse_footprint("zsh [56581]: 64-bit    Footprint: 1936 KB (16384 bytes per page)"), 0.0)
        self.assertEqual(b.parse_footprint("mlx-serve [1]: 64-bit    Footprint: 17 GB (16384 bytes per page)"), 17.0)
        self.assertEqual(b.parse_ioreg('"Alloc system memory"=28035940352,"In use system memory"=24794710016'), 23.09)
        self.assertIsNone(b.parse_ioreg(""))


def sh_vars(script, *names):
    """NAME=value lines from sourcing a script of this repo in sh."""
    out = subprocess.run(["sh", "-c", f'. "$1"; printf "%s\\n" {" ".join(f"${n}" for n in names)}', "sh",
                          str(REPO / script)], capture_output=True, text=True, check=True,
                         env=dict(os.environ, LLM_REPO=str(REPO))).stdout
    return dict(zip(names, out.splitlines()))


class Steps(unittest.TestCase):
    """Configs resolve against a base. Here the base is a temporary one whose binary and pack exist."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.saved = b.BASE_CONFIG
        b.BASE_CONFIG = self.base({"bin": sys.executable, "model": str(self.d), "set": {"--mtp": None},
                                   "env": {"MLX_X": "100", "KEEP": "1"}})
        self.real = {"bin": sys.executable, "model": str(self.d)}  # a candidate that names its own, for subprocesses
        (self.d / "good.json").write_text(json.dumps({**self.real, "set": {"--kv-quant": "4"}, "workloads": ["greedy"]}))
        (self.d / "typo.json").write_text('{"sett": {"--kv-quant": "4"}}')
        (self.d / "badbin.json").write_text('{"bin": "/nonexistent/mlx-serve"}')
        (self.d / "badwl.json").write_text('{"workloads": ["greedy", "decode"], "set": {"kv-quant": "4"}}')
        (self.d / "notjson.json").write_text('{"set": ')

    def tearDown(self):
        b.BASE_CONFIG = self.saved
        self.tmp.cleanup()

    def base(self, cfg, name="base.json"):
        (self.d / name).write_text(json.dumps(cfg))
        return self.d / name

    def test_configs(self):
        self.assertEqual(b.check_config(self.d / "good.json"), [])
        self.assertIn("unknown key 'sett'", b.check_config(self.d / "typo.json")[0])
        errs = b.check_config(self.d / "badwl.json")
        self.assertTrue(any("unknown workload 'decode'" in e for e in errs))
        self.assertTrue(any("name flags" in e for e in errs))
        self.assertEqual(len(b.check_config(self.d / "notjson.json")), 1)
        (self.d / "target.json").write_text('{"targets": ["drafted_per_round", "speed"]}')
        self.assertEqual(b.check_config(self.d / "target.json"),
                         [f"{self.d / 'target.json'}: unknown target 'speed' (known: {', '.join(b.TARGETS)})"])

    def test_missing_binary_or_pack(self):
        """A step fails when the binary or pack it would run is not there: the config's own, or the base's."""
        errs = b.check_step("badbin.json", [self.d])[1]
        self.assertEqual(len(errs), 1)
        self.assertIn("bin /nonexistent/mlx-serve does not exist", errs[0])
        (self.d / "plain.json").write_text("{}")
        b.BASE_CONFIG = self.base({"bin": "/nonexistent/base/mlx-serve", "model": "/nonexistent/pack"})
        errs = b.check_step("plain.json", [self.d])[1]
        self.assertEqual(len(errs), 2)
        self.assertIn("bin /nonexistent/base/mlx-serve, the base's, does not exist", errs[0])
        self.assertIn("model /nonexistent/pack, the base's, does not exist", errs[1])
        self.assertEqual(b.check_step("good.json", [self.d])[1], [])
        (self.d / "noexec.json").write_text(json.dumps({**self.real, "bin": str(self.d / "typo.json")}))
        self.assertIn("is not executable", b.check_step("noexec.json", [self.d])[1][0])

    def test_control_is_the_base(self):
        """The tracked control runs the tracked base: its binary and pack at upstream's defaults, which
        draft with the MTP head on Metal, on 127.0.0.1:8002."""
        b.BASE_CONFIG = HERE / "configs" / "base.json"
        base = json.loads(b.BASE_CONFIG.read_text())
        c = b.load(HERE / "configs" / "control.json")
        self.assertEqual(c["argv"], [os.path.expanduser(base["bin"]), "--model", os.path.expanduser(base["model"]),
                                     "--host", "127.0.0.1", "--port", "8002", "--log-file", "off"])
        self.assertEqual((c["name"], c["env_all"]), ("control", {}))

    def test_drafting_off(self):
        """`"drafting": false` serves with --no-mtp, since on Metal MTP is on unless told otherwise."""
        (self.d / "nomtp.json").write_text('{"drafting": false}')
        argv = b.load(self.d / "nomtp.json")["argv"]
        self.assertIn("--no-mtp", argv)
        self.assertNotIn("--mtp", argv)

    def test_candidate_changes(self):
        """A candidate replaces the binary and pack, sets and drops flags, and never moves the server's address."""
        (self.d / "cand.json").write_text(json.dumps(
            {"bin": "/x/mlx-serve", "model": "~/pack", "drop": ["--mtp"],
             "set": {"--kv-quant": "4", "--port": "9000", "--host": "0.0.0.0"}}))
        c = b.load(self.d / "cand.json")
        self.assertEqual(c["argv"][0], "/x/mlx-serve")
        self.assertEqual(b.flag(c, "--model"), os.path.expanduser("~/pack"))
        self.assertEqual((b.flag(c, "--kv-quant"), b.flag(c, "--port"), b.flag(c, "--host")), ("4", "8002", "127.0.0.1"))
        self.assertNotIn("--mtp", c["argv"])

    def test_env_null_removes(self):
        """A null in env removes the base's variable; a number fails the check."""
        (self.d / "unset.json").write_text('{"name": "u", "env": {"MLX_X": null}}')
        (self.d / "envnum.json").write_text('{"name": "n", "env": {"X": 1}}')
        self.assertEqual(b.check_config(self.d / "unset.json"), [])
        self.assertIn("null to remove it", b.check_config(self.d / "envnum.json")[0])
        self.assertEqual(b.load(self.d / "unset.json")["env_all"], {"KEEP": "1"})

    def test_parse_step(self):
        self.assertEqual(b.parse_step("configs/control.json"), ("run", "configs/control.json", []))
        self.assertEqual(b.parse_step("gates:c.json"), ("gates", "c.json", []))
        self.assertEqual(b.parse_step("grow:c.json:720k:restart"), ("grow", "c.json", ["720k", "restart"]))
        self.assertEqual(b.parse_target("720k"), 720000)
        self.assertIsNone(b.parse_target("big"))

    def test_resolution(self):
        """A path resolves against the caller's folder first, then bench/."""
        s, errs = b.check_step("good.json", [self.d, HERE])
        self.assertEqual((s, errs), (f"run:{(self.d / 'good.json').resolve()}", []))
        s, errs = b.check_step("warm:configs/control.json", [self.d, HERE])
        self.assertEqual((s, errs), (f"warm:{HERE / 'configs' / 'control.json'}", []))
        self.assertIn("no config", b.check_step("gates:missing.json", [self.d, HERE])[1][0])

    def test_step_arguments(self):
        ok = lambda s: b.check_step(s, [self.d])[1] == []
        self.assertTrue(ok("grow:good.json:720000"))
        self.assertTrue(ok("grow:good.json:720k:restart"))
        self.assertFalse(ok("grow:good.json"))
        self.assertFalse(ok("grow:good.json:720k:reboot"))
        self.assertTrue(ok("odd:good.json:12"))
        self.assertTrue(ok("seedcheck:good.json"))
        self.assertFalse(ok("seedcheck:good.json:3"))
        self.assertFalse(ok("odd:good.json:x"))
        self.assertFalse(ok("gates:good.json:extra"))
        self.assertFalse(ok("gates:typo.json"))

    def test_check_command(self):
        """`bench.py check` prints the resolved steps, or fails with every problem and prints none. KLD steps are
        gone: `kld:` and `kldref` are no steps."""
        run = lambda *a: subprocess.run([sys.executable, str(HERE / "bench.py"), "check", "--from", str(self.d), *a],
                                        capture_output=True, text=True)
        good = (self.d / "good.json").resolve()
        r = run("good.json", "gates:good.json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"warning: {good} changes the base and declares no `targets`", r.stderr)
        self.assertEqual(r.stdout.splitlines(), [f"warm:{good}", f"run:{good}", f"gates:{good}"])
        (self.d / "aimed.json").write_text(json.dumps({**self.real, "targets": ["thinkdef_med"]}))
        r = run("aimed.json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("warning", r.stderr)
        r = run("warm:good.json", "good.json")
        self.assertEqual(r.stdout.splitlines(), [f"warm:{good}", f"run:{good}"])
        r = run("good.json", "typo.json", "missing.json", "kld:good.json", "kldref")
        self.assertEqual(r.returncode, 1)
        self.assertEqual(r.stdout, "")
        self.assertIn("unknown key 'sett'", r.stderr)
        self.assertIn("no config missing.json", r.stderr)
        self.assertIn("no config kld:good.json", r.stderr)
        self.assertIn("no config kldref", r.stderr)

    def test_drafting_off_is_a_change(self):
        """Measuring without MTP changes the base, so it should name its targets too."""
        (self.d / "nomtp.json").write_text('{"drafting": false}')
        self.assertEqual(b.untargeted([f"run:{self.d / 'nomtp.json'}"]), [str(self.d / "nomtp.json")])

    def test_tracked_configs_pass(self):
        for f in sorted((HERE / "configs").glob("*.json")):
            with self.subTest(config=f.name):
                self.assertEqual(b.check_config(f), [])
        base = json.loads((HERE / "configs" / "base.json").read_text())
        self.assertTrue(isinstance(base.get("bin"), str) and isinstance(base.get("model"), str))

    def test_base_runs_the_pinned_stock_build(self):
        """The base's binary is where bench/build.sh puts the stock build of the tag scripts/pins.sh pins."""
        tag = sh_vars("scripts/pins.sh", "MLX_SERVE_TAG")["MLX_SERVE_TAG"]
        base = json.loads((HERE / "configs" / "base.json").read_text())
        self.assertEqual(base["bin"], f"~/.mlx-serve/builds/{tag[1:]}-stock/mlx-serve")

    @unittest.skipUnless(sys.platform == "darwin", "lib.sh reads the home folder with dscl")
    def test_paths_agree_with_lib(self):
        """The base binary, the corpus's source tree and the lock are the paths lib.sh's scripts use."""
        v = sh_vars("scripts/lib.sh", "MLX_SERVE_BIN", "MLX_SERVE_SRC", "GPU_LOCK")
        base = json.loads((HERE / "configs" / "base.json").read_text())
        self.assertEqual(v["MLX_SERVE_BIN"], os.path.expanduser(base["bin"]))
        self.assertEqual(v["MLX_SERVE_SRC"], str(corpus.SRC))
        self.assertEqual(v["GPU_LOCK"], str(b.LOCK))


class FakeTok:
    def count(self, s):
        return len(s.split())


class Requests(unittest.TestCase):
    """What chat() sends, through a stand-in for the HTTP request: no server."""
    REPLY = [b'data: {"choices": [{"delta": {"content": "Hi there"}}]}',
             b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, '
             b'"prompt_tokens_details": {"cached_tokens": 9}}}',
             b"data: [DONE]"]

    def setUp(self):
        self.sent = []
        self.saved = {k: getattr(b, k) for k in ("request", "TOK", "corpus")}

        @contextlib.contextmanager
        def request(body, timeout):
            self.sent.append(body)
            yield iter(self.REPLY)
        b.request, b.TOK, b.corpus = request, FakeTok(), lambda name="gate.txt": "word " * 40000

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(b, k, v)

    def test_effort_words(self):
        """Only Qwen4's levels go out. `medium` would render as high and `off` would turn thinking on, so both
        fail before anything is sent. No effort sends none, which the server takes as high."""
        for word in ("medium", "off", "max"):
            with self.subTest(word=word), self.assertRaises(ValueError):
                b.chat([{"role": "user", "content": "x"}], 1, effort=word)
        self.assertEqual(self.sent, [])
        for word in ("none", "low", "high", "xhigh"):
            b.chat([{"role": "user", "content": "x"}], 1, effort=word)
        b.chat([{"role": "user", "content": "x"}], 1)
        self.assertEqual([s.get("reasoning_effort") for s in self.sent], ["none", "low", "high", "xhigh", None])

    def test_gates_send_qwen4_levels(self):
        """The graded gate asks at none and low, and the OpenCode-shaped follow-ups at high, with a tool."""
        with tempfile.TemporaryDirectory() as t:
            b.graded(Path(t) / "g.jsonl")
            self.assertEqual(sorted({s["reasoning_effort"] for s in self.sent}), ["low", "none"])
            self.sent.clear()
            b.followtools(Path(t) / "g.jsonl")
        self.assertEqual({s["reasoning_effort"] for s in self.sent}, {"high"})
        self.assertTrue(all(s["tools"] for s in self.sent))
        self.assertEqual(len(self.sent), 9)


class Prompts(unittest.TestCase):
    def test_nonce_opens_each_prompt(self):
        a, c = b.fresh("same text"), b.fresh("same text")
        self.assertNotEqual(a[:24], c[:24])
        self.assertTrue(a.startswith("Session ") and a.endswith(". same text"))

    def test_plant(self):
        body = "\n".join(f"line {i}" for i in range(1000))
        codes = ["AAAA1111", "BBBB2222", "CCCC3333"]
        out = b.plant(body, codes)
        at = [out.index(f"The secret code number {i + 1} is {c}.") / len(out) for i, c in enumerate(codes)]
        self.assertEqual(at, sorted(at))
        self.assertTrue(0.05 < at[0] < 0.15 and 0.45 < at[1] < 0.55 and 0.85 < at[2] < 0.95)

    def test_edit_check(self):
        want = "#!/bin/sh\nhalt_job() { :; }\n"
        one = f"```sh\n{want}```"
        self.assertTrue(b.edit_ok(one, want))
        self.assertTrue(b.edit_ok(f"Here is it:\n\n{one}\n", want))
        self.assertFalse(b.edit_ok(one + "\n\n" + one, want))  # a doubled reply
        self.assertFalse(b.edit_ok(f"```sh\n{want}extra\n```", want))
        self.assertFalse(b.edit_ok(want, want))

    def test_edit_targets(self):
        """Each edit names a file of this repo that holds the old name, only ever as a whole name, and not the new
        one: the rename is unambiguous and changes the file."""
        for path, old, new in b.EDITS:
            with self.subTest(path=path):
                src = (REPO / path).read_text()
                whole = re.findall(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_])", src)
                self.assertGreater(len(whole), 1)
                self.assertEqual(len(whole), src.count(old))
                self.assertNotIn(new, src)

    def test_odd_characters(self):
        self.assertEqual(b.ODD.findall("def f(x):\n    return x  # O(1), naïve, café, — “quoted” → ok"), [])
        self.assertEqual(len(b.ODD.findall("return 结果 or значение or λ")), 2 + 8 + 1)

    def test_growth_corpus(self):
        """grow.txt holds tracked source only: no dot folder such as .zig-cache, sorted, each file once."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            for p, s in {".zig-cache/o/x.zig": "cached", "src/b.zig": "const b = 1;", "a.md": "# A",
                         "src/c.txt": "skip", "src/.hidden/d.py": "hidden", "lib/e.h": "int e;"}.items():
                (t / p).parent.mkdir(parents=True, exist_ok=True)
                (t / p).write_text(s)
            text = corpus.source_text(t)
            self.assertEqual(re.findall(r"=== (.*) ===", text), ["a.md", "lib/e.h", "src/b.zig"])
            self.assertNotIn("cached", text)

    def test_corpus_reads_the_pin(self):
        self.assertEqual(corpus.pinned_commit(), sh_vars("scripts/pins.sh", "MLX_SERVE_COMMIT")["MLX_SERVE_COMMIT"])

    def test_tokenizer_where_mlx_serve_reads_it(self):
        """The pack's own tokenizer.json, else tokenizer-compat/'s, as in Qwen's release."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "tokenizer-compat").mkdir()
            (t / "tokenizer-compat" / "tokenizer.json").write_text("{}")
            self.assertEqual(b.tokenizer_json(t), t / "tokenizer-compat" / "tokenizer.json")
            (t / "tokenizer.json").write_text("{}")
            self.assertEqual(b.tokenizer_json(t), t / "tokenizer.json")


# A stand-in for mlx-serve: it prints a boot log, answers /health, and streams one canned reply whose shape the
# MODE argument picks. It listens on the port it is given, never 8000, 8001 or 8002.
FAKE = r"""
import json, random, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port, mode, boot = int(sys.argv[1]), sys.argv[2], sys.argv[3]
print(open(boot).read(), flush=True)
if mode == "crash":
    sys.exit(3)
EVENTS = {"ok": [{"choices": [{"delta": {"content": "Hi"}}]}, {"choices": [{"delta": {}, "finish_reason": "length"}]}],
          "error-event": [{"choices": [{"delta": {"content": "Hi"}}]}, {"error": {"message": "GenerationOutOfMemory"}}],
          "no-finish": [{"choices": [{"delta": {"content": "Hi"}}]}],
          "finish-error": [{"choices": [{"delta": {"content": "Hi"}}]}, {"choices": [{"delta": {}, "finish_reason": "error"}]}]}
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if mode == "404":
            self.send_response(404); self.end_headers(); return
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        sampled = random.Random(body["seed"]) if mode == "seed" and "seed" in body else random
        events = EVENTS.get(mode, EVENTS["ok"])
        if mode.startswith("seed"):  # a sampled answer: the same under one seed only where the mode honours it
            events = [{"choices": [{"delta": {"content": str(sampled.random())}}]}, EVENTS["ok"][1]]
        for e in events:
            self.wfile.write(b"data: " + json.dumps(e).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


class Clock:
    """time, with every wait cut to 50 ms."""
    monotonic, strftime = time.monotonic, time.strftime
    sleep = staticmethod(lambda s: time.sleep(min(s, 0.05)))


class Lock(unittest.TestCase):
    """The GPU lock's protocol, which needs no macOS tool: serve() refuses before it starts anything."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.saved = {k: getattr(b, k) for k in ("LOCK", "PIDFILE", "OUT")}
        b.LOCK, b.PIDFILE, b.OUT = self.d / "window.lock", self.d / "server.pid", self.d
        self.held = os.environ.pop("BENCH_LOCK_HELD", None)

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(b, k, v)
        if self.held is not None:
            os.environ["BENCH_LOCK_HELD"] = self.held
        self.tmp.cleanup()

    def serve(self):
        return b.serve({"name": "fake", "argv": [], "env_all": {}})

    def test_lock_held_elsewhere(self):
        b.LOCK.mkdir()
        with self.assertRaises(SystemExit) as e:
            self.serve()
        self.assertIn("holds", str(e.exception))
        self.assertFalse(b.PIDFILE.exists())
        self.assertTrue(b.LOCK.is_dir())

    def test_stop_frees_own_stale_lock(self):
        """A lock left by this checkout's serve() with no server running is freed by stop(); another's is kept."""
        b.LOCK.mkdir(); (b.LOCK / "bench.py").write_text(str(b.PIDFILE))
        b.stop()
        self.assertFalse(b.LOCK.exists())
        b.LOCK.mkdir(); (b.LOCK / "bench.py").write_text("/elsewhere/server.pid")
        b.stop()
        self.assertTrue(b.LOCK.is_dir())

    def test_held_lock_kills_nothing(self):
        """Another job's lock refuses before stop(), so the server this checkout started keeps running."""
        b.PIDFILE.write_text("999999999")
        b.LOCK.mkdir(); (b.LOCK / "bench.py").write_text("/elsewhere/server.pid")
        with self.assertRaises(SystemExit) as e:
            self.serve()
        self.assertIn("holds", str(e.exception))
        self.assertIn("/elsewhere/server.pid", str(e.exception))
        self.assertTrue(b.PIDFILE.exists())
        b.PIDFILE.unlink()

    def test_live_holder_in_this_checkout_is_not_ours(self):
        """A lock a serve still booting holds in this checkout survives stop() and refuses serve(); once its
        holder has exited, stop() frees it."""
        b.LOCK.mkdir(); (b.LOCK / "bench.py").write_text(f"{b.PIDFILE}\n{os.getppid()}\n")
        b.stop()
        self.assertTrue(b.LOCK.is_dir())
        with self.assertRaises(SystemExit) as e:
            self.serve()
        self.assertIn(f"pid {os.getppid()}", str(e.exception))
        done = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
        (b.LOCK / "bench.py").write_text(f"{b.PIDFILE}\n{done.stdout.strip()}\n")
        b.stop()
        self.assertFalse(b.LOCK.exists())


# Stand-ins for the commands window.sh runs, which log each call with whether the lock is held. launchctl reports
# the production job loaded until it is booted out; pgrep finds an mlx-serve the number of times in STATE/pgrep.
SHIMS = {
    "launchctl": """echo "launchctl $*" >>"$LOG"
case $1 in print) [ -f "$STATE/loaded" ] ;; bootout) rm -f "$STATE/loaded" ;; esac""",
    "pgrep": """echo "pgrep $*" >>"$LOG"
n=$(cat "$STATE/pgrep" 2>/dev/null || echo 0)
[ "$n" -gt 0 ] || exit 1
echo $((n - 1)) >"$STATE/pgrep"
echo 4242""",
    "python3": """echo "python3 $2 $([ -d "$HOME/.mlx-serve/window.lock" ] && echo held || echo free)" >>"$LOG"
if [ "$2" = check ]; then shift 4; printf '%s\\n' "$@"; fi""",
    "sleep": ":",
}


class Window(unittest.TestCase):
    """window.sh's order of work, with launchctl, pgrep, python3 and sleep stood in for."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / "bin").mkdir()
        (self.d / "state").mkdir()
        for name, body in SHIMS.items():
            (self.d / "bin" / name).write_text("#!/bin/sh\n" + body + "\n")
            (self.d / "bin" / name).chmod(0o755)
        self.lock = self.d / ".mlx-serve" / "window.lock"

    def tearDown(self):
        self.tmp.cleanup()

    def window(self, loaded=True, pgrep=2):
        if loaded:
            (self.d / "state" / "loaded").write_text("")
        (self.d / "state" / "pgrep").write_text(str(pgrep))
        env = dict(os.environ, PATH=f"{self.d / 'bin'}:{os.environ['PATH']}", HOME=str(self.d),
                   LOG=str(self.d / "log"), STATE=str(self.d / "state"))
        r = subprocess.run(["sh", str(HERE / "window.sh"), "t", "configs/control.json"], env=env,
                           capture_output=True, text=True, timeout=60)
        calls = (self.d / "log").read_text().splitlines() if (self.d / "log").exists() else []
        return r, calls

    def test_stops_production_and_leaves_it_stopped(self):
        """It checks the steps before the lock, boots production out once under the lock, waits while an mlx-serve
        runs (pgrep -x), names what it stopped and how to start it, never starts it, and frees the lock last."""
        r, calls = self.window()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("WINDOW_DONE t", r.stdout)
        uid = os.getuid()
        self.assertEqual([c for c in calls if c.startswith("launchctl bootout")],
                         [f"launchctl bootout gui/{uid}/com.llmserver.mlx-serve"])
        self.assertFalse([c for c in calls if "bootstrap" in c or "kickstart" in c])
        self.assertEqual([c for c in calls if c.startswith("pgrep")], ["pgrep -x mlx-serve"] * 3)
        said = [l for l in r.stdout.splitlines() if "stopped com.llmserver.mlx-serve" in l]
        self.assertEqual(len(said), 1)
        self.assertIn("sh scripts/3-services.sh", said[0])
        py = [c for c in calls if c.startswith("python3")]
        self.assertEqual(py, ["python3 check free", "python3 step held", "python3 stop held"])
        self.assertLess(calls.index("python3 check free"), calls.index(f"launchctl bootout gui/{uid}/com.llmserver.mlx-serve"))
        self.assertFalse(self.lock.exists())

    def test_nothing_to_stop(self):
        r, calls = self.window(loaded=False, pgrep=0)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse([c for c in calls if c.startswith("launchctl bootout")])
        self.assertNotIn("stopped", r.stdout)
        self.assertFalse(self.lock.exists())

    def test_held_lock_stops_nothing(self):
        self.lock.mkdir(parents=True)
        r, calls = self.window()
        self.assertEqual(r.returncode, 1)
        self.assertIn("another GPU job holds", r.stdout)
        self.assertEqual(calls, ["python3 check held"])
        self.assertTrue(self.lock.is_dir())

    def test_a_server_that_stays_fails_the_window(self):
        """An mlx-serve still running after the wait fails the window before any step, and the lock is freed."""
        r, calls = self.window(pgrep=1000)
        self.assertEqual(r.returncode, 1)
        self.assertIn("mlx-serve still runs as pid 4242", r.stdout)
        self.assertNotIn("python3 step held", calls)
        self.assertEqual(calls[-1], "python3 stop held")
        self.assertFalse(self.lock.exists())


@unittest.skipUnless(sys.platform == "darwin", "serve() and the sampler read macOS tools")
class Server(unittest.TestCase):
    """serve() and chat() against the stand-in: what a boot or a stream must show before a number counts."""
    def setUp(self):
        import socket
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / "fake.py").write_text(FAKE)
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0)); self.port = sk.getsockname()[1]
        self.saved = {k: getattr(b, k) for k in ("PORT", "BASE", "OUT", "PIDFILE", "REPO", "key", "Tok", "MAX_LOAD1", "time")}
        b.PORT, b.BASE = self.port, f"http://127.0.0.1:{self.port}"
        b.OUT = b.REPO = self.d
        b.PIDFILE = self.d / "server.pid"
        self.saved["LOCK"], b.LOCK = b.LOCK, self.d / "window.lock"
        self.held = os.environ.pop("BENCH_LOCK_HELD", None)
        b.key, b.Tok, b.MAX_LOAD1 = (lambda: "test"), (lambda model: FakeTok()), 1e9
        b.TOK = FakeTok()
        b.time = Clock

    def tearDown(self):
        b.stop()
        for k, v in self.saved.items():
            setattr(b, k, v)
        os.environ.pop("BENCH_LOCK_HELD", None)
        if self.held is not None:
            os.environ["BENCH_LOCK_HELD"] = self.held
        self.tmp.cleanup()

    def cfg(self, mode, name=None):
        return {"name": name or f"fake-{mode}", "argv": [sys.executable, "-I", str(self.d / "fake.py"), str(self.port),
                                                        mode, str(self.d / "boot.txt"), "--model", str(self.d)],
                "env_all": {}}

    def serve(self, mode, boot):
        (self.d / "boot.txt").write_text(boot)
        return b.serve(self.cfg(mode))

    def test_ready(self):
        self.assertLess(self.serve("ok", BOOT_OK), 30)
        r = b.chat([{"role": "user", "content": "x"}], 4)
        self.assertEqual((r["text"], r["finish"]), ("Hi", "length"))

    def test_lock_held_for_the_server(self):
        """A server takes the GPU lock and stop() gives it back; a 4xx boot gives it back too."""
        self.serve("ok", BOOT_OK)
        self.assertTrue(b.LOCK.is_dir())
        b.stop()
        self.assertFalse(b.LOCK.exists())
        with self.assertRaises(SystemExit):
            self.serve("404", BOOT_OK)
        self.assertFalse(b.LOCK.exists())

    def test_lock_given_back_before_boot(self):
        """An exit before the server starts (port taken, load too high) gives the lock back."""
        import socket
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", self.port)); sk.listen()
            with self.assertRaises(SystemExit) as e:
                self.serve("ok", BOOT_OK)
        self.assertIn("is taken", str(e.exception))
        self.assertFalse(b.LOCK.exists())

    def test_crash_at_boot_gives_lock_back(self):
        with self.assertRaises(SystemExit) as e:
            self.serve("crash", BOOT_OK)
        self.assertIn("server exited 3", str(e.exception))
        self.assertFalse(b.PIDFILE.exists())
        self.assertFalse(b.LOCK.exists())

    def test_window_holds_lock(self):
        os.environ["BENCH_LOCK_HELD"] = "1"
        self.serve("ok", BOOT_OK)
        self.assertFalse(b.LOCK.exists())

    def test_4xx_stops_at_once(self):
        with self.assertRaises(SystemExit) as e:
            self.serve("404", BOOT_OK)
        self.assertIn("HTTP 404", str(e.exception))
        self.assertFalse(b.PIDFILE.exists())

    def test_failed_generation_stops_at_once(self):
        with self.assertRaises(SystemExit) as e:
            self.serve("finish-error", BOOT_OK)
        self.assertIn("the first request failed", str(e.exception))

    def test_no_mtp_head_stops(self):
        with self.assertRaises(SystemExit) as e:
            self.serve("ok", BOOT_NOHEAD)
        self.assertIn("loaded no MTP head", str(e.exception))

    def test_drafting_off_skips_the_check(self):
        (self.d / "boot.txt").write_text(BOOT_NOHEAD)
        self.assertLess(b.serve({**self.cfg("ok"), "drafting": False}), 30)

    def test_stream_errors_raise(self):
        """An error event, a stream with no finish, and a finish of "error" each raise, so no run scores them."""
        self.serve("ok", BOOT_OK)
        for mode in ("error-event", "no-finish", "finish-error"):
            with self.subTest(mode=mode):
                b.stop()
                p = subprocess.Popen([sys.executable, "-I", str(self.d / "fake.py"), str(self.port), mode,
                                      str(self.d / "boot.txt")], stdout=subprocess.DEVNULL, start_new_session=True)
                b.PIDFILE.write_text(str(p.pid))
                while b.health() != 200:
                    b.time.sleep(0.05)
                with self.assertRaises(b.StreamError):
                    b.chat([{"role": "user", "content": "x"}], 4)

    def test_seedcheck(self):
        """seedcheck reports honoured from a server whose sampling follows `seed`, and ignored from one whose
        sampling does not."""
        (self.d / "boot.txt").write_text(BOOT_OK)
        for mode, want in (("seed", "honoured"), ("seed-ignored", "ignored")):
            with self.subTest(mode=mode):
                b.seedcheck(self.cfg(mode))
                out = rows((self.d / f"seedcheck-fake-{mode}.jsonl").read_text())
                self.assertEqual([r.get("seed") for r in out[:4]], [b.SEED, b.SEED, None, None])
                self.assertEqual(out[-1]["verdict"], want)
        self.assertEqual(b.seed_verdict(["a", "a"], ["b", "b"]), "inconclusive")

    def test_gate_step_fails_loudly(self):
        """A gate step prints a verdict line per gate, records the run's provenance, server stats and memory peak,
        and exits non-zero when a gate fails."""
        (self.d / "boot.txt").write_text(BOOT_OK)
        (self.d / "config.json").write_text("{}")
        cfg = self.cfg("ok", "fake")
        path = self.d / "gates-fake.jsonl"
        bad = {"gate": "needle", "prompt_tokens": 1000, "found": [True, False, True], "followup_ttft_s": 1.0,
               "followup": "X", "followup_ok": True, "followup_cached": 990}
        with self.assertRaises(SystemExit) as e:
            b.gate_step(cfg, path, [("needle", lambda: b.emit(path, b.judged(dict(bad))))])
        self.assertIn("a gate failed", str(e.exception))
        last = rows(path.read_text())[-1]
        self.assertEqual(last["gate"], "run")
        self.assertEqual(last["prov"]["bin_sha256"], b.sha256(sys.executable))
        self.assertEqual(last["prov"]["pack_config_sha256"], b.sha256(self.d / "config.json"))
        self.assertEqual(last["server"]["spec"]["drafted_per_round"], 1.584)
        self.assertGreater(last["mem_peak"]["samples"], 0)
        self.assertGreater(last["mem_peak"]["wired_compressed_gib"], 0)


def rows(text):
    return [json.loads(l) for l in text.strip().splitlines()]


# Gate rows in the shapes the harness writes: one set that passes every gate, follow-ups that reused little of
# their sessions, and needles and odd answers that fail.
PASSING = rows("""
{"gate": "graded", "passed": 16, "of": 16}
{"gate": "followtools", "size": "p30k", "cold_s": 80.9, "prompt_tokens": 38557, "follow1_s": 0.55, "follow1_cached": 38526, "follow1_prompt": 38567, "follow2_s": 1.18, "follow2_cached": 38536, "follow2_prompt": 38797}
{"gate": "longctx", "session": 0, "prompt_tokens": 128679, "cached": 0, "cold_s": 370.1}
{"gate": "longctx", "session": 0, "followup_ttft_s": 1.02, "cached": 128648, "prompt_tokens": 128701, "cold_prompt": 128679}
{"gate": "needle", "tokens": 215000, "prompt_tokens": 241670, "found": [true, true, true], "followup_ttft_s": 6.52, "followup": "TR7BZYZL", "followup_ok": true, "followup_cached": 241639}
""")
UNCACHED = rows("""
{"gate": "longctx", "session": 0, "prompt_tokens": 128679, "cached": 35686, "cold_s": 300.8}
{"gate": "longctx", "session": 0, "followup_ttft_s": 298.64, "cached": 35686, "prompt_tokens": 128717, "cold_prompt": 128679}
{"gate": "longctx", "session": 1, "followup_ttft_s": 311.21, "cached": 0, "prompt_tokens": 111455, "cold_prompt": 111438}
""")
FAILING = rows("""
{"gate": "needle", "tokens": 115000, "prompt_tokens": 128743, "found": [false, false, false], "followup_ttft_s": 1.1, "followup": "", "followup_ok": false, "followup_cached": 128712}
{"gate": "odd", "total": true, "answers": 20, "tokens": 30000, "odd_chars": 9, "answers_with_odd": 4}
""")


class Gates(unittest.TestCase):
    def summary(self, rs):
        return {label: ok for label, ok, _ in b.gate_summary([b.judged(dict(r)) for r in rs])}

    def test_passing_rows_pass(self):
        self.assertEqual(self.summary(PASSING), {"graded": True, "followtools": True, "longctx": True, "needle": True})

    def test_uncached_follow_up_fails(self):
        """Follow-ups that read their 129K and 111K tokens again fail, and say how little they reused and how
        long they waited."""
        self.assertEqual(self.summary(UNCACHED), {"longctx": False})
        why = b.judged(dict(UNCACHED[1]))["why"]
        self.assertIn("reused 35686 of the previous 128679", why)
        self.assertIn("298.64 s", why)
        self.assertIn("cold session reused 35686", b.judged(dict(UNCACHED[0]))["why"])

    def test_failed_needles_and_odd_fail(self):
        self.assertEqual(self.summary(FAILING), {"needle": False, "odd": False})

    def test_summary_lines(self):
        lines = [line for _, _, line in b.gate_summary([b.judged(dict(r)) for r in PASSING + UNCACHED])]
        self.assertIn("PASS graded: 1 of 1 rows", lines)
        self.assertTrue(any(l.startswith("FAIL longctx: 2 of 5 rows") for l in lines))

    def test_swap_during_a_gate_fails(self):
        """Swap in use can predate a gate; what the gate wrote to swap is what fails it."""
        quiet = {"gate": "mem", "of": "needle 206K", "swap_gib": 2.18, "swapped_out_mib": 0}
        busy = {**quiet, "of": "needle 255K", "swapped_out_mib": 900}
        self.assertEqual(self.summary([quiet]), {"mem": True})
        self.assertEqual(self.summary([quiet, busy]), {"mem": False})
        self.assertIn("900 MiB went to swap during needle 255K", b.judged(dict(busy))["why"])

    def test_full_window_needle_fits_the_window(self):
        """The needle under the window stays under --ctx-size with room for the template, its answer and its
        follow-up, and fills most of it."""
        ctx = 262144
        target = int((ctx - 6000) / b.NEEDLE_TOKENS_PER_TARGET)
        prompt = target * b.NEEDLE_TOKENS_PER_TARGET + 100
        self.assertLess(prompt + 2 * 1024, ctx)
        self.assertGreater(prompt, 0.95 * ctx)

    def test_graded_cases_carry_no_second_verdict(self):
        case = {"gate": "graded", "effort": "none", "chat": "x", "pass": False}
        self.assertEqual(b.gate_summary([case]), [])


def row(name, flags=(), load=1.5, **scores):
    return {"name": name, "t": "-", "flags": list(flags), "env0": {"load1": load}, **scores}


# Six thinkdef rates in the shape of a sampled workload: one prompt runs far from the rest.
THINKDEF_RATES = [53.3, 53.2, 55.1, 76.1, 57.5, 55.6]
# Ten runs whose speeds spread as thinkdef's do: the normal quantiles of 5%, 15% ... 95%, times its noise.
Z10 = [-1.645, -1.036, -0.674, -0.385, -0.126, 0.126, 0.385, 0.674, 1.036, 1.645]


def thinkdef_row(name, scale):
    rates = [round(v * scale, 2) for v in THINKDEF_RATES]
    return row(name, thinkdef_med=statistics.median(rates), thinkdef=[{"decode": v} for v in rates])


def mech_row(name, drafted, **kw):
    return {**row(name, **kw), "server": {"spec": {"drafted_per_round": drafted, "copy_per_round": 6.6}}}


def run_compare(ledger, *args):
    return subprocess.run([sys.executable, str(HERE / "bench.py"), "compare", "--ledger", str(ledger), *args],
                          capture_output=True, text=True)


class KeepRule(unittest.TestCase):
    """The rule on synthetic arms, at the provisional noise: a control three times, a candidate that gains on
    both greedy and sampled decode, and one that loses on sampled decode."""
    CTRL = [row("ctl", greedy_med=53.8, t1_med=52.3), row("ctl", greedy_med=52.8, t1_med=51.9),
            row("ctl", greedy_med=53.0, t1_med=51.0)]
    UP = [row("up", greedy_med=54.4, t1_med=53.3), row("up", greedy_med=54.5, t1_med=53.5)]
    DOWN = [row("down", greedy_med=53.0, t1_med=50.2), row("down", greedy_med=53.5, t1_med=49.6)]

    def verdicts(self, ctrl, cand, targets=()):
        lines, verdict = b.keep_rule(ctrl, cand, targets)
        return {l.split()[0]: l.split()[1] for l in lines if not l.startswith("no targets")}, verdict

    def line(self, ctrl, cand, metric):
        return next(l for l in b.keep_rule(ctrl, cand)[0] if l.startswith(metric + " "))

    def test_gain_on_both(self):
        """UP beats every control on both: each interval lies above 1, at 2.0% and 1.6% MDE. Only a declared
        target's gain counts."""
        both = ["greedy_med", "t1_med"]
        self.assertEqual(self.verdicts(self.CTRL, self.UP, both), ({"greedy_med": "GAIN", "t1_med": "GAIN"}, "KEEP"))
        lines, verdict = b.keep_rule(self.CTRL, self.UP)
        self.assertEqual(verdict, "NEUTRAL")
        self.assertIn("no targets declared: no gain can count", lines)
        self.assertTrue(lines[0].endswith("(not a target)"))

    def test_loss_over_the_bar(self):
        """DOWN's sampled decode loses 3.9% of the median, over max(3%, its 1.6% MDE), and its interval reaches
        0.984. On its target that counts; as the one loss on another metric, inside 1.5 bars, it asks for a
        rerun sized to resolve its 0.9% past the bar."""
        self.assertEqual(self.verdicts(self.CTRL, self.DOWN, ["t1_med"]),
                         ({"greedy_med": "-", "t1_med": "LOSS"}, "REJECT"))
        self.assertEqual(self.verdicts(self.CTRL, self.DOWN, ["greedy_med"])[1],
                         "CONFIRM: rerun t1_med with 7 runs an arm, for its 3.9% loss")

    def test_trade(self):
        """A 5.1% loss passes 1.5 bars, so it counts on a metric that is not a target."""
        cand = [row("x", greedy_med=54.4, t1_med=49.0), row("x", greedy_med=54.6, t1_med=49.5)]
        self.assertEqual(self.verdicts(self.CTRL, cand, ["greedy_med"])[1], "TRADE")

    def test_two_weak_losses_count(self):
        ctrl = [row("c", t1_med=52.3, thinkdef_med=56.0), row("c", t1_med=51.9, thinkdef_med=55.2),
                row("c", t1_med=51.0, thinkdef_med=56.0)]
        cand = [row("x", t1_med=50.2, thinkdef_med=52.5), row("x", t1_med=49.6, thinkdef_med=52.8)]
        self.assertEqual(self.verdicts(ctrl, cand, ["greedy_med"]), ({"t1_med": "LOSS", "thinkdef_med": "LOSS"}, "REJECT"))

    def test_gain_with_a_lone_loss_asks_for_a_rerun(self):
        ctrl = [row("c", greedy_med=v, t1_med=w) for v, w in ((53.8, 52.3), (52.8, 51.9), (53.0, 51.0))]
        cand = [row("x", greedy_med=v, t1_med=w) for v, w in ((54.4, 50.2), (54.5, 49.6))]
        self.assertTrue(self.verdicts(ctrl, cand, ["greedy_med"])[1].startswith("CONFIRM: rerun t1_med"))

    def test_reasoning_loss(self):
        """A candidate whose reasoning runs 6% under its controls: at thinkdef's 2.9% noise and 2 v 3 runs the bar
        is max(3%, 5.3% MDE). On its target it counts; alone elsewhere it asks for 8 runs an arm."""
        ctrl = [row("c", thinkdef_med=v) for v in (55.2, 56.0, 56.0)]
        cand = [row("x", thinkdef_med=v) for v in (52.5, 52.8)]
        self.assertEqual(self.verdicts(ctrl, cand, ["thinkdef_med"]), ({"thinkdef_med": "LOSS"}, "REJECT"))
        self.assertEqual(self.verdicts(ctrl, cand)[1], "CONFIRM: rerun thinkdef_med with 8 runs an arm, for its 6.0% loss")
        self.assertIn("loss bar 5.3%", self.line(ctrl, cand, "thinkdef_med"))

    def test_lower_is_better(self):
        """A follow-up 0.18 s slower is a loss on any metric: past its bar and its interval below 0.97."""
        ctrl = [row("c", follow_p3k_s=0.46), row("c", follow_p3k_s=0.47)]
        cand = [row("x", follow_p3k_s=0.28), row("x", follow_p3k_s=0.29)]
        self.assertEqual(self.verdicts(ctrl, cand, ["follow_p3k_s"]), ({"follow_p3k_s": "GAIN"}, "KEEP"))
        self.assertEqual(self.verdicts(cand, ctrl), ({"follow_p3k_s": "LOSS"}, "REJECT"))

    def test_one_rounding_step_is_no_loss(self):
        """Follow-ups are recorded to 10 ms: 0.28 s to 0.29 s is one step, 3.6%, and not a loss."""
        ctrl = [row("c", follow_p3k_s=0.28) for _ in range(3)]
        cand = [row("x", follow_p3k_s=0.29) for _ in range(3)]
        self.assertEqual(self.verdicts(ctrl, cand), ({"follow_p3k_s": "-"}, "NEUTRAL"))

    def test_one_run_an_arm_decides_nothing(self):
        lines, verdict = b.keep_rule(self.CTRL, self.UP[:1], ["greedy_med"])
        self.assertTrue(all("too few runs" in l for l in lines))
        self.assertIn("MDE 2.5% at 1 v 3; 3% needs 2 an arm", lines[0])
        self.assertEqual(verdict, "NEUTRAL")

    def test_thinkdef_gain_at_two_runs_is_neutral(self):
        """A real 3% thinkdef gain at 2 runs an arm cannot show: the MDE is 5.8%, and compare says 8 would do."""
        ctrl = [thinkdef_row("c", s) for s in (0.98, 1.02)]
        cand = [thinkdef_row("x", 1.03 * s) for s in (0.98, 1.02)]
        v, verdict = self.verdicts(ctrl, cand, ["thinkdef_med"])
        self.assertEqual((v["thinkdef_med"], verdict), ("-", "NEUTRAL"))
        line = self.line(ctrl, cand, "thinkdef_med")
        self.assertIn("ratio 1.030", line)
        self.assertIn("paired by prompt", line)
        self.assertIn("MDE 5.8% at 2 v 2; 3% needs 8 an arm", line)

    def test_thinkdef_gain_at_ten_runs(self):
        """The same 3% gain at 10 runs an arm, each arm spread by thinkdef's noise: its interval clears 1."""
        ctrl = [thinkdef_row("c", 1 + b.NOISE["thinkdef_med"] * z) for z in Z10]
        cand = [thinkdef_row("x", 1.03 * (1 + b.NOISE["thinkdef_med"] * z)) for z in Z10]
        v, verdict = self.verdicts(ctrl, cand, ["thinkdef_med"])
        self.assertEqual((v["thinkdef_med"], verdict), ("GAIN", "KEEP"))
        self.assertIn("MDE 2.6% at 10 v 10", self.line(ctrl, cand, "thinkdef_med"))

    def test_mechanism_without_noise_cannot_gain(self):
        """Until this repo measures a mechanism metric's noise, even a large change in it decides nothing."""
        ctrl = [mech_row("c", 1.80), mech_row("c", 1.81)]
        cand = [mech_row("x", 1.95), mech_row("x", 1.96)]
        self.assertEqual(self.verdicts(ctrl, cand, ["drafted_per_round"]),
                         ({"drafted_per_round": "-", "copy_per_round": "info"}, "NEUTRAL"))
        self.assertIn("no noise row", self.line(ctrl, cand, "drafted_per_round"))

    def test_targeted_mechanism(self):
        """With a noise row, an 8% rise in tokens a drafted round clears its 2% MDE at 2 v 2: a gain only when the
        change targets it. A mechanism gain with a tok/s loss is a trade."""
        saved = dict(b.NOISE)
        b.NOISE["drafted_per_round"] = 0.01
        try:
            ctrl = [mech_row("c", 1.80), mech_row("c", 1.81)]
            cand = [mech_row("x", 1.95), mech_row("x", 1.96)]
            self.assertEqual(self.verdicts(ctrl, cand, ["drafted_per_round"]),
                             ({"drafted_per_round": "GAIN", "copy_per_round": "info"}, "KEEP"))
            self.assertEqual(self.verdicts(ctrl, cand)[1], "NEUTRAL")
            ctrl = [mech_row("c", 1.80, t1_med=51.9), mech_row("c", 1.81, t1_med=52.3)]
            cand = [mech_row("x", 1.95, t1_med=49.0), mech_row("x", 1.96, t1_med=49.5)]
            self.assertEqual(self.verdicts(ctrl, cand, ["drafted_per_round"])[1], "TRADE")
        finally:
            b.NOISE.clear()
            b.NOISE.update(saved)

    def test_zero_mechanism_has_no_ratio(self):
        """A sampled-only panel can run no copy round: copy_per_round reads 0 and gets no ratio, not a crash."""
        mk = lambda name, cp: {**row(name), "server": {"spec": {"drafted_per_round": 1.8, "copy_per_round": cp}}}
        ctrl = [mk("c", 0), mk("c", 7.0)]
        cand = [mk("x", 0), mk("x", 0)]
        lines, _ = b.keep_rule(ctrl, cand, ["copy_per_round"])
        self.assertIn("a run reads 0", next(l for l in lines if l.startswith("copy_per_round ")))

    def test_mechanism_needs_the_same_workloads(self):
        ctrl = [{**mech_row("c", 1.80), "cfg": {}} for _ in range(2)]
        cand = [{**mech_row("x", 1.95), "cfg": {"workloads": ["greedy"]}} for _ in range(2)]
        lines, verdict = b.keep_rule(ctrl, cand, ["drafted_per_round"])
        self.assertTrue(all("not comparable" in l for l in lines))
        self.assertEqual(verdict, "NEUTRAL")

    def test_depth_and_totals(self):
        ctrl = [{**row("c", thinkdef_tot=50.0), "depth": [{"decode": 41.0}, {"decode": 36.0}]} for _ in range(2)]
        cand = [{**row("x", thinkdef_tot=56.0), "depth": [{"decode": d}, {"decode": 30.0}]} for d in (41.2, 40.8)]
        v, verdict = self.verdicts(ctrl, cand, ["thinkdef_tot"])
        self.assertEqual((v["thinkdef_tot"], v["depth_0"], v["depth_1"], verdict), ("GAIN", "-", "LOSS", "TRADE"))

    def test_tot_from_requests(self):
        """A row without KEY_tot scores it from its requests: every token after the first over every second."""
        r = row("old", t1=[{"n": 385, "decode": 48.0}, {"n": 193, "decode": 64.0, "gen_s": 3.0}])
        self.assertEqual(b.scores(r)["t1_tot"], round((384 + 192) / (8.0 + 3.0), 1))

    def test_startup_decides_nothing(self):
        ctrl = [row("c", greedy_med=53.0, startup_s=2.2), row("c", greedy_med=53.1, startup_s=3.3)]
        cand = [row("x", greedy_med=53.0, startup_s=12.3), row("x", greedy_med=53.2, startup_s=12.3)]
        self.assertEqual(self.verdicts(ctrl, cand), ({"greedy_med": "-", "startup_s": "info"}, "NEUTRAL"))

    def test_void_rows(self):
        self.assertIsNone(b.void(row("c")))
        self.assertIn("BACKUP_RUNNING", b.void(row("c", flags=["BACKUP_RUNNING", "LOOP:edit"])))
        self.assertIn("load 11.8", b.void(row("busy", load=11.8)))

    def test_compare_command(self):
        with tempfile.TemporaryDirectory() as t:
            ledger = Path(t) / "ledger.jsonl"
            ledger.write_text("".join(json.dumps(r) + "\n" for r in
                                      [self.CTRL[0], self.DOWN[0], self.CTRL[1], self.DOWN[1], self.CTRL[2],
                                       row("ctl", ["BACKUP_RUNNING"], greedy_med=40.0, t1_med=40.0)]))
            r = run_compare(ledger, "1", "3", "-2", "-1", "vs", "down")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("row 6 ctl -: VOID, BACKUP_RUNNING", r.stdout)
            self.assertNotIn("seed:", r.stdout)
            self.assertIn("VERDICT CONFIRM: rerun t1_med", r.stdout)
            aimed = [{**x, "cfg": {"targets": ["t1_med"]}} for x in self.DOWN]
            ledger.write_text(ledger.read_text() + "".join(json.dumps(x) + "\n" for x in aimed))
            r = run_compare(ledger, "1", "3", "5", "vs", "7", "8")
            self.assertIn("targets: t1_med", r.stdout)
            self.assertTrue(r.stdout.rstrip().endswith("VERDICT REJECT"), r.stdout)
            r = run_compare(ledger, "--effect", "1%", "1", "3", "vs", "down")
            self.assertIn("1% needs 10 an arm", r.stdout)
            (Path(t) / "seedcheck-control.jsonl").write_text(
                json.dumps({"gate": "seedcheck", "seed": 1234, "sha256": "x"}) + "\n" +
                json.dumps({"gate": "seedcheck", "name": "control", "t": "2026-11-30 10:00:00", "verdict": "honoured"}) + "\n")
            self.assertIn("can use the paired interval", run_compare(ledger, "1", "3", "vs", "down").stdout)

    def test_plan(self):
        r = subprocess.run([sys.executable, str(HERE / "bench.py"), "plan", "3%", "thinkdef", "edit_chars_med"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        need = {l.split()[0]: int(l.split()[2]) for l in r.stdout.splitlines()[1:-1]}
        self.assertEqual(need, {"thinkdef_med": 8, "thinkdef_tot": 7, "edit_chars_med": 6})
        self.assertIn("8 runs an arm", r.stdout)
        self.assertEqual(b.runs_for("greedy_med", 0.03), b.MIN_RUNS)

    def test_noise_of(self):
        rows_ = [row("c", greedy_med=v) for v in (52.0, 53.0, 54.0)]
        self.assertEqual(b.noise_of(rows_), {"greedy_med": (round(1 / 53, 3), 3)})

    def test_noise_rows_are_known(self):
        """Every noise row names a metric, and every metric but the mechanism ones has a row."""
        names = {m for m, _ in b.METRICS}
        self.assertLessEqual(set(b.NOISE), names)
        self.assertEqual(names - set(b.NOISE), set(b.MECHANISM))


if __name__ == "__main__":
    # serve() leaves its server's Popen and log file to the process's end, as a window does.
    warnings.simplefilter("ignore", ResourceWarning)
    unittest.main(verbosity=1)
