#!/usr/bin/env python3
"""Tests for the harness's pure parts: configs against the base, step checks, MTP log parsing, effort words, gate
verdicts, the keep rule, the edit check, the corpus, the GPU lock and window.sh's order of work. No server, no GPU,
standard library only.

  python3 bench/test_bench.py
"""
import contextlib, functools, io, json, math, os, re, shutil, signal, statistics, subprocess, sys, tempfile, time, unittest
import urllib.request, warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
# Results go to a scratch folder, here and in every bench.py these tests start, never to the real BENCH_OUT.
SCRATCH_OUT = tempfile.TemporaryDirectory()
os.environ["BENCH_OUT"] = SCRATCH_OUT.name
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


def bench_check(*args):
    """`bench.py check ARGS` in this process: its exit code, what it printed, and what it said on stderr or exit."""
    out, err, code = io.StringIO(), io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            b.check(list(args))
        except SystemExit as e:
            code, msg = 1, str(e.code)
            err.write(msg + "\n")
    return code, out.getvalue(), err.getvalue()


class Steps(unittest.TestCase):
    """Configs resolve against a base. Here the base is a temporary one whose binary and pack exist, the tokenizer
    is a stand-in, and the corpus is two small files."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.stubs = {k: getattr(b, k) for k in ("Tok", "OUT", "TOK_PY")}
        b.Tok, b.OUT = (lambda model: FakeTok()), self.d
        (self.d / "corpus").mkdir()
        for n in b.CORPUS:
            (self.d / "corpus" / n).write_text("text")
        self.saved = b.BASE_CONFIG
        self.bin = self.d / "mlx-serve"  # an executable under the server's name
        self.bin.symlink_to(sys.executable)
        b.BASE_CONFIG = self.base({"bin": str(self.bin), "model": str(self.d), "set": {"--mtp": None},
                                   "env": {"MLX_X": "100", "KEEP": "1"}})
        self.real = {"bin": str(self.bin), "model": str(self.d)}  # a candidate that names its own
        (self.d / "good.json").write_text(json.dumps({**self.real, "set": {"--kv-quant": "4"}, "workloads": ["greedy"]}))
        (self.d / "typo.json").write_text('{"sett": {"--kv-quant": "4"}}')
        (self.d / "badbin.json").write_text('{"bin": "/nonexistent/mlx-serve"}')
        (self.d / "badwl.json").write_text('{"workloads": ["greedy", "decode"], "set": {"kv-quant": "4"}}')
        (self.d / "notjson.json").write_text('{"set": ')

    def tearDown(self):
        b.BASE_CONFIG = self.saved
        for k, v in self.stubs.items():
            setattr(b, k, v)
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

    def test_binary_is_named_mlx_serve(self):
        """stop() and window.sh find a server by its name, so a binary under another name fails the check."""
        (self.d / "python.json").write_text(json.dumps({**self.real, "bin": sys.executable}))
        errs = b.check_step("python.json", [self.d])[1]
        self.assertEqual(len(errs), 1)
        self.assertIn(f"bin {sys.executable} is not named mlx-serve", errs[0])

    def test_control_is_the_base(self):
        """The tracked control runs the tracked base: its binary and pack at upstream's defaults, which
        draft with the MTP head on Metal, on 127.0.0.1:8002, with the key required from loopback too and read
        from the environment, not argv."""
        b.BASE_CONFIG = HERE / "configs" / "base.json"
        base = json.loads(b.BASE_CONFIG.read_text())
        c = b.load(HERE / "configs" / "control.json")
        self.assertEqual(c["argv"], [os.path.expanduser(base["bin"]), "--model", os.path.expanduser(base["model"]),
                                     "--api-key-env", "MLX_SERVE_API_KEY", "--api-key-strict",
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
        self.assertEqual(b.parse_step("probe"), ("probe", None, []))
        self.assertEqual(b.parse_step("kvmem:c.json"), ("kvmem", "c.json", []))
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
        """`bench.py check` prints the resolved steps, or fails with every problem and prints none. `probe` takes no
        config; `kldref`, the sibling repo's in-process reference, is no step here."""
        run = lambda *a: bench_check("--from", str(self.d), *a)
        good = (self.d / "good.json").resolve()
        code, out, err = run("good.json", "gates:good.json")
        self.assertEqual(code, 0, err)
        self.assertIn(f"warning: {good} changes the base and declares no `targets`", err)
        self.assertEqual(out.splitlines(), [f"warm:{good}", f"run:{good}", f"gates:{good}"])
        (self.d / "aimed.json").write_text(json.dumps({**self.real, "targets": ["thinkdef_med"]}))
        code, out, err = run("aimed.json")
        self.assertEqual(code, 0, err)
        self.assertNotIn("warning", err)
        code, out, err = run("warm:good.json", "good.json")
        self.assertEqual(out.splitlines(), [f"warm:{good}", f"run:{good}"])
        saved, b.MLX_PY = b.MLX_PY, Path(sys.executable)
        try:
            code, out, err = run("probe", "kvmem:good.json")
        finally:
            b.MLX_PY = saved
        self.assertEqual(code, 0, err)
        self.assertEqual(out.splitlines(), ["probe", f"kvmem:{good}"])
        code, out, err = run("good.json", "typo.json", "missing.json", "kldref", "probe:good.json")
        self.assertEqual(code, 1)
        self.assertEqual(out, "")
        self.assertIn("unknown key 'sett'", err)
        self.assertIn("no config missing.json", err)
        self.assertIn("no config kldref", err)
        self.assertIn("no config probe:good.json", err)

    def test_check_starts_the_tokenizer(self):
        """check fails before anything stops when the pack's tokenizer cannot count: the environment is missing,
        or it starts and dies without a number."""
        b.Tok = self.stubs["Tok"]
        b.TOK_PY = Path("/nonexistent/python")
        code, out, err = bench_check("--from", str(self.d), "gates:good.json")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("cannot start /nonexistent/python", err)
        b.TOK_PY = Path(shutil.which("false"))
        self.assertIn("could not count", b.tok_problem(self.d))

    def test_check_needs_the_corpus(self):
        """A step that serves needs the corpus; probe, which serves no config, needs neither it nor a tokenizer."""
        (self.d / "corpus" / "grow.txt").unlink()
        code, _, err = bench_check("--from", str(self.d), "gates:good.json")
        self.assertEqual(code, 1)
        self.assertIn(f"no corpus {self.d / 'corpus' / 'grow.txt'}", err)
        saved, b.MLX_PY, b.Tok = b.MLX_PY, Path(sys.executable), None
        try:
            self.assertEqual(bench_check("--from", str(self.d), "probe"), (0, "probe\n", ""))
        finally:
            b.MLX_PY = saved

    def test_step_runs_the_new_steps(self):
        """step() sends kld, kvmem and probe to their functions, a config's loaded; `bench.py probe` goes through
        step(), and kldcompare wants two names."""
        ran, names = [], ("kld", "kvmem", "probe", "KLD_PY", "OUT", "MLX_PY")
        saved = {k: getattr(b, k) for k in names}
        b.kld, b.kvmem = (lambda c: ran.append(("kld", c["name"]))), (lambda c: ran.append(("kvmem", c["name"])))
        b.probe, b.MLX_PY, b.KLD_PY = (lambda: ran.append(("probe",))), Path(sys.executable), Path(__file__)
        for f in corpus.KLD_FILES:
            (self.d / "corpus" / "kld" / f).parent.mkdir(parents=True, exist_ok=True)
            (self.d / "corpus" / "kld" / f).write_text("x")
        good = self.d / "good.json"
        try:
            for st in (f"kld:{good}", f"kvmem:{good}", "probe"):
                b.step(st)
        finally:
            for k, v in saved.items():
                setattr(b, k, v)
        self.assertEqual(ran, [("kld", "good"), ("kvmem", "good"), ("probe",)])
        r = subprocess.run([sys.executable, str(HERE / "bench.py"), "probe"], capture_output=True, text=True,
                           env=dict(os.environ, BENCH_MLX_PY="/nonexistent/python"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("no MLX python /nonexistent/python", r.stderr)
        r = subprocess.run([sys.executable, str(HERE / "bench.py"), "kldcompare", "control"], capture_output=True,
                           text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("usage: bench.py kldcompare REF NAME", r.stderr)

    def test_check_needs_the_edit_commit(self):
        """A run with the edit workload needs its files at EDIT_COMMIT; a run without it does not."""
        (self.d / "edit.json").write_text(json.dumps({**self.real, "workloads": ["edit"], "targets": ["t1_med"]}))
        self.assertEqual(bench_check("--from", str(self.d), "edit.json")[0], 0)
        saved, b.EDIT_COMMIT = b.EDIT_COMMIT, "0" * 40
        try:
            code, _, err = bench_check("--from", str(self.d), "edit.json")
            self.assertEqual(code, 1)
            self.assertIn("the edit workload's scripts/lib.sh is not at 000000000000", err)
            self.assertEqual(bench_check("--from", str(self.d), "good.json")[0], 0)
        finally:
            b.EDIT_COMMIT = saved

    def test_new_steps_check(self):
        """kld fails by name without upstream's collector or the frozen corpus, probe without an MLX python, and
        neither kld nor kvmem takes an argument."""
        saved = {k: getattr(b, k) for k in ("KLD_PY", "OUT", "MLX_PY")}
        b.KLD_PY, b.OUT, b.MLX_PY = self.d / "src" / "tests" / "inkling2_kld.py", self.d / "out", self.d / "nopython"
        try:
            errs = b.check_step("kld:good.json", [self.d])[1]
            self.assertEqual(len(errs), 1 + len(corpus.KLD_FILES))
            self.assertIn(f"no {b.KLD_PY}: sh bench/build.sh", errs[0])
            self.assertIn(f"no corpus {b.OUT / 'corpus' / 'kld' / corpus.KLD_FILES[0]}: run python3 bench/corpus.py",
                          errs[1])
            b.KLD_PY.parent.mkdir(parents=True); b.KLD_PY.write_text("")
            for f in corpus.KLD_FILES[1:]:
                (b.OUT / "corpus" / "kld" / f).parent.mkdir(parents=True, exist_ok=True)
                (b.OUT / "corpus" / "kld" / f).write_text("x")
            self.assertEqual(b.check_step("kld:good.json", [self.d])[1],
                             [f"no corpus {b.OUT / 'corpus' / 'kld' / corpus.KLD_FILES[0]}: run python3 bench/corpus.py"])
            (b.OUT / "corpus" / "kld" / corpus.KLD_FILES[0]).write_text("x")
            self.assertEqual(b.check_step("kld:good.json", [self.d]), (f"kld:{(self.d / 'good.json').resolve()}", []))
            self.assertIn("takes no arguments", b.check_step("kld:good.json:x", [self.d])[1][0])
            self.assertEqual(b.check_step("kvmem:good.json", [self.d])[1], [])
            self.assertIn("takes no arguments", b.check_step("kvmem:good.json:1", [self.d])[1][0])
            self.assertIn("set BENCH_MLX_PY", b.check_step("probe", [self.d])[1][0])
            b.MLX_PY = Path(sys.executable)
            self.assertEqual(b.check_step("probe", [self.d]), ("probe", []))
        finally:
            for k, v in saved.items():
                setattr(b, k, v)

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
        """The base binary, the corpus's source tree, the lock and probe's default python (scripts/convert.sh's venv)
        are the paths lib.sh's scripts use."""
        v = sh_vars("scripts/lib.sh", "MLX_SERVE_BIN", "MLX_SERVE_SRC", "MLX_SERVE_HOME", "GPU_LOCK")
        base = json.loads((HERE / "configs" / "base.json").read_text())
        self.assertEqual(v["MLX_SERVE_BIN"], os.path.expanduser(base["bin"]))
        self.assertEqual(v["MLX_SERVE_SRC"], str(corpus.SRC))
        self.assertEqual(v["MLX_SERVE_SRC"], str(b.KLD_PY.parents[1]))
        self.assertEqual(v["GPU_LOCK"], str(b.LOCK))
        self.assertIn("V=$MLX_SERVE_HOME/venv-qwen4-convert\n", (REPO / "scripts" / "convert.sh").read_text())
        if "BENCH_MLX_PY" not in os.environ:
            self.assertEqual(f"{v['MLX_SERVE_HOME']}/venv-qwen4-convert/bin/python", str(b.MLX_PY))


class FakeTok:
    def count(self, s):
        return len(s.split())

    def close(self):
        pass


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
        self.assertTrue(self.sent)
        self.assertEqual({s["reasoning_effort"] for s in self.sent}, {"high"})
        self.assertTrue(all(s["tools"] for s in self.sent))

    def test_needle_records_its_cut(self):
        """A needle records the characters it sent; one that needs more corpus than there is fails and sends
        nothing, rather than run short under its name."""
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "g.jsonl"
            b.needle(path, 1000)
            self.assertGreater(rows(path.read_text())[-1]["chars"], 3100)
            self.sent.clear()
            b.needle(path, 100000)  # 310K characters from a 200K corpus
            last = rows(path.read_text())[-1]
        self.assertEqual(self.sent, [])
        self.assertFalse(last["pass"])
        self.assertIn("the corpus holds 200000 characters, under the 310000", last["why"])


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
        """Each edit names a file of this repo that holds the old name at EDIT_COMMIT, only ever as a whole name,
        and not the new one: the rename is unambiguous and changes the file."""
        for path, old, new in b.EDITS:
            with self.subTest(path=path):
                src = b.edit_source(path)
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

    def test_kld_corpus(self):
        """kld/ holds each KLD file as committed at the pin, byte for byte, and nothing older; the long part reads
        two of them."""
        self.assertLessEqual(set(b.KLD_LONG[2:]), set(corpus.KLD_FILES))
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            src = t / "src"
            # A KLD file's bytes need not be text; gate.txt's must, and README.md is in both.
            content = lambda f: f"{f}\n".encode() + (b"" if f in corpus.GATE_FILES else b"\xff\r\n")
            for f in corpus.GATE_FILES + corpus.KLD_FILES:
                (src / f).parent.mkdir(parents=True, exist_ok=True)
                (src / f).write_bytes(content(f))
            git = lambda *a: subprocess.run(["git", "-C", str(src), *a], check=True, capture_output=True, text=True).stdout
            git("init", "-q")
            git("add", "-A")
            git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "pin")
            pin = git("rev-parse", "HEAD").strip()
            (src / corpus.KLD_FILES[0]).write_text("edited after the pin")
            (t / "out" / "corpus" / "kld").mkdir(parents=True)
            (t / "out" / "corpus" / "kld" / "stale.md").write_text("old")
            saved = {k: getattr(corpus, k) for k in ("SRC", "OUT", "REPO", "pinned_commit")}
            corpus.SRC, corpus.OUT, corpus.REPO, corpus.pinned_commit = src, t / "out" / "corpus", t, lambda: pin
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    corpus.main()
            finally:
                for k, v in saved.items():
                    setattr(corpus, k, v)
            kld = t / "out" / "corpus" / "kld"
            got = sorted(str(p.relative_to(kld)) for p in kld.rglob("*") if p.is_file())
            self.assertEqual(got, sorted(corpus.KLD_FILES))
            for f in corpus.KLD_FILES:
                self.assertEqual((kld / f).read_bytes(), content(f))

    def test_tokenizer_where_mlx_serve_reads_it(self):
        """The pack's own tokenizer.json, else tokenizer-compat/'s, as in Qwen's release."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "tokenizer-compat").mkdir()
            (t / "tokenizer-compat" / "tokenizer.json").write_text("{}")
            self.assertEqual(b.tokenizer_json(t), t / "tokenizer-compat" / "tokenizer.json")
            (t / "tokenizer.json").write_text("{}")
            self.assertEqual(b.tokenizer_json(t), t / "tokenizer.json")


# A stand-in for upstream's tests/inkling2_kld.py. collect builds its request as upstream's does and writes what it
# was given; compare logs its files beside them and fails on a pack named `bad`; kl reads a position's KLD from the
# candidate's top dict, as cap() writes it.
FAKE_KLD = r"""
import json, math, statistics, sys, urllib.request
from pathlib import Path


def kl(ref, cand):
    return cand.get("k") if ref and cand else None


def main():
    if sys.argv[1] == "compare":
        with open(Path(sys.argv[3]).parent / "compared.log", "a") as f:
            f.write(" ".join(Path(a).name for a in sys.argv[2:]) + "\n")
        a, b = (json.loads(Path(x).read_text()) for x in sys.argv[2:4])
        k = statistics.fmean(d["top"][1]["k"] for d in b["docs"])
        nll = lambda c: statistics.fmean(-d["logprob"][1] for d in c["docs"])
        print(f"mean KLD {k:.4f} +/- 0.0001   median 0.0000   top-1 agreement 99.6%   "
              f"ppl release {math.exp(nll(a)):.3f} pack {math.exp(nll(b)):.3f}   (1 positions)")
        sys.exit(Path(sys.argv[3]).name.startswith("bad."))
    req = urllib.request.Request("http://x/v1/completions", b"{}", {"content-type": "application/json"})
    out = sys.argv[sys.argv.index("--out") + 1]
    if "--chars" in sys.argv and Path(out).name.startswith("bad."):
        raise SystemExit("collect failed")
    Path(out).write_text(json.dumps({"argv": sys.argv[1:], "headers": dict(req.header_items())}))


if __name__ == "__main__":
    main()
"""


def cap(k=0.0012, ppl=8.2):
    """A capture of one scored position whose KLD against any reference is k, at perplexity ppl."""
    return json.dumps({"docs": [{"tokens": [0, 1], "top": [{}, {"k": k, "t": -9.0}], "logprob": [0, -math.log(ppl)]}]})


# A complete instrument file: A/A 0, a band of 0.015 with a perplexity shift of 8.2 to 8.22 (0.24%).
INSTRUMENT_FILE = {"engine": "26.12.1-stock", "bin_sha256": "abc", "t": "-", "harness": "h",
                   "kld": {"aa": {"short": 0.0, "long": 0.0}, "band": {"short": 0.015, "long": 0.015}, "chunk": 128,
                           "captures": {arm: {p: f"kld/{n}.{p}.json" for p in ("short", "long")}
                                        for arm, n in (("a", "aa1"), ("b", "aa2"), ("chunk", "c128"))}, "builds_recorded": True},
                   "ppl": {"a": {"short": 8.2, "long": 8.2}, "chunk": {"short": 8.22, "long": 8.22}},
                   "greedy_repeat": {"config": "nomtp", "runs": 3, "prompts": 6, "identical": 6, "differ": []}}


def write_instrument(out, **change):
    """A complete instrument file under out, with the A capture it names."""
    (Path(out) / "instrument").mkdir(exist_ok=True)
    (Path(out) / "kld").mkdir(exist_ok=True)
    for part in ("short", "long"):
        (Path(out) / "kld" / f"aa1.{part}.json").write_text(cap())
    (Path(out) / "instrument" / "26.12.1-stock.json").write_text(json.dumps(INSTRUMENT_FILE | change))


class Kld(unittest.TestCase):
    """The kld step's collector and kldcompare, against a stand-in for upstream's script: no server."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        (self.d / "inkling2_kld.py").write_text(FAKE_KLD)
        (self.d / "kld").mkdir()
        self.saved = {k: getattr(b, k) for k in ("KLD_PY", "OUT", "key", "kld_compare")}
        self.saved_compare = b.kld_compare
        b.KLD_PY, b.OUT, b.key = self.d / "inkling2_kld.py", self.d, lambda: "sekret-key"

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(b, k, v)
        self.tmp.cleanup()

    def test_collect_adds_the_key(self):
        """The one request carries the key as a bearer header, which nothing prints, and the collector reads the
        frozen corpus from the server under test."""
        orig = urllib.request.Request
        out = self.d / "kld" / "x.long.json"
        with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
            b.kld_collect(out, b.KLD_LONG)
        got = json.loads(out.read_text())
        self.assertEqual(got["headers"], {"Content-type": "application/json", "Authorization": "Bearer sekret-key"})
        self.assertEqual(got["argv"], ["collect", "--url", b.BASE, "--root", str(self.d / "corpus" / "kld"),
                                       "--out", str(out), *b.KLD_LONG])
        self.assertNotIn("sekret", printed.getvalue() + err.getvalue())
        self.assertIs(urllib.request.Request, orig)

    def test_kld_step(self):
        """kld serves the config, collects the short part then the long one into NAME's pair, and stops the server
        even when a part fails. A run first removes NAME's old pair, so no part of an older run is left to compare;
        the key's wrapper is undone after a failure too."""
        calls = []
        saved = {k: getattr(b, k) for k in ("serve", "stop", "provenance")}
        b.serve, b.stop = (lambda cfg: calls.append("serve")), (lambda: calls.append("stop"))
        orig = urllib.request.Request
        try:
            (self.d / "kld" / "x.long.json").write_text("old")
            b.provenance = lambda cfg: {"bin_sha256": "abc"}
            with contextlib.redirect_stdout(io.StringIO()):
                b.kld({"name": "x", "argv": ["/b/26.12.1-stock/mlx-serve"]})
            self.assertEqual(calls, ["serve", "stop"])
            self.assertEqual(json.loads((self.d / "kld" / "x.prov.json").read_text()),
                             {"engine": "26.12.1-stock", "prefill_chunk": None, "argv": ["/b/26.12.1-stock/mlx-serve"],
                              "env": None, "bin_sha256": "abc"})
            self.assertEqual(json.loads((self.d / "kld" / "x.short.json").read_text())["argv"][-2:],
                             ["--out", str(self.d / "kld" / "x.short.json")])
            self.assertEqual(json.loads((self.d / "kld" / "x.long.json").read_text())["argv"][-4:], b.KLD_LONG)
            calls.clear()
            (self.d / "kld" / "bad.long.json").write_text("old")
            with self.assertRaises(SystemExit) as e:
                b.kld({"name": "bad", "argv": ["/b/26.12.1-stock/mlx-serve"]})
            self.assertEqual((str(e.exception), calls), ("collect failed", ["serve", "stop"]))
            self.assertTrue((self.d / "kld" / "bad.short.json").exists())
            self.assertFalse((self.d / "kld" / "bad.long.json").exists())
            self.assertIs(urllib.request.Request, orig)
        finally:
            for k, v in saved.items():
                setattr(b, k, v)

    @unittest.skipUnless(b.KLD_PY.is_file(), "no upstream source tree: sh bench/build.sh clones it")
    def test_corpus_is_upstreams(self):
        """The frozen corpus is the collector's own default list, so a short run reads what upstream's does."""
        import ast
        tree = ast.parse(self.saved["KLD_PY"].read_text())
        lists = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", None) == "CORPUS" for t in n.targets)]
        self.assertEqual(lists, [corpus.KLD_FILES])

    def instrumented(self, sha="abc"):
        write_instrument(self.d, bin_sha256=sha)

    def test_compare_needs_the_instrument(self):
        """kldcompare gives no numbers for a build without an instrument check, nor for captures that record no
        build unless --engine names it; with one, it prints the build's A/A line after the numbers."""
        for n in ("control", "cand"):
            for part in ("short", "long"):
                (self.d / "kld" / f"{n}.{part}.json").write_text(cap())
        with self.assertRaises(SystemExit) as e:
            b.kld_compare("control", "cand")
        self.assertIn("record no build", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            b.kld_compare("control", "cand", ["26.12.1-stock"] * 2)
        self.assertIn("NO VERDICT: no instrument check for 26.12.1-stock", str(e.exception))
        self.assertFalse((self.d / "kld" / "compared.log").exists())
        self.instrumented()
        (self.d / "kld" / "cand.prov.json").write_text(json.dumps({"engine": "26.12.1-stock", "bin_sha256": "abc"}))
        with self.assertRaises(SystemExit) as e:  # one capture records its build, the other none: name it
            b.kld_compare("control", "cand")
        self.assertIn("control record no build", str(e.exception))
        (self.d / "kld" / "control.prov.json").write_text(json.dumps({"engine": "26.12.1-stock", "bin_sha256": "old"}))
        with self.assertRaises(SystemExit) as e:  # a rebuilt binary in the same folder needs its own check
            b.kld_compare("control", "cand")
        self.assertIn("of another binary than old", str(e.exception))
        (self.d / "kld" / "control.prov.json").write_text(json.dumps({"engine": "26.12.1-stock", "bin_sha256": "abc"}))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            b.kld_compare("control", "cand")
        self.assertIn("instrument 26.12.1-stock (-): A/A KLD 0.00e+00 short", out.getvalue())
        self.assertTrue(out.getvalue().rstrip().endswith("PASS-band"), out.getvalue())
        (self.d / "instrument" / "26.12.1-stock.json").write_text("{}")
        with self.assertRaises(SystemExit) as e:
            b.kld_compare("control", "cand")
        self.assertIn("is incomplete", str(e.exception))

    def test_full_precision(self):
        """The KLD is read at full precision, not from upstream's 4-decimal print: 4e-05 is not 0."""
        for n, k in (("a", 0.0012), ("x", 0.00004)):
            (self.d / "kld" / f"{n}.short.json").write_text(cap(k))
        got = b.kld_stats(self.d / "kld" / "a.short.json", self.d / "kld" / "x.short.json", "x")
        self.assertEqual((got["mean"], got["positions"]), (0.00004, 1))

    def test_incomplete_instrument_files(self):
        """A file without perplexities, with a band of 0, of another engine, or naming an A capture that is gone is
        incomplete: no verdict reads it."""
        for change in ({"ppl": {}}, {"kld": INSTRUMENT_FILE["kld"] | {"band": {"short": 0.0, "long": 0.0}}},
                       {"engine": "other"}, {"greedy_repeat": {}}):
            write_instrument(self.d, **change)
            self.assertIn("is incomplete", b.instrument_missing(self.d, "26.12.1-stock", ["abc"]), change)
        write_instrument(self.d)
        self.assertIsNone(b.instrument_missing(self.d, "26.12.1-stock", ["abc"]))
        (self.d / "kld" / "aa1.long.json").unlink()
        self.assertIn("is incomplete", b.instrument_missing(self.d, "26.12.1-stock", ["abc"]))

    def test_band_verdict(self):
        """Within the band on KLD and perplexity is PASS-band; KLD over the band, or perplexity worse by more than
        the band's own shift, is TRADE for the user; a perplexity gain passes; nothing says loss."""
        inst = INSTRUMENT_FILE

        def got(kld, ppl):
            return {p: {"mean": kld, "ppl_ref": 10.0, "ppl_pack": ppl} for p in ("short", "long")}
        self.assertTrue(b.numerics_verdict(got(0.010, 10.01), inst).endswith("\nPASS-band"))
        self.assertTrue(b.numerics_verdict(got(0.010, 9.5), inst).endswith("\nPASS-band"))
        out = b.numerics_verdict(got(0.020, 10.0), inst)
        self.assertIn("TRADE: movement 2.00e-02 over band 1.50e-02 (short); the user decides", out)
        out = b.numerics_verdict(got(0.010, 10.05), inst)
        self.assertIn("TRADE: perplexity +0.5000% over band 0.2439% (short); the user decides", out)
        self.assertIn("short: movement KLD 1.00e-02, band 1.50e-02; perplexity 10.0000 to 10.0500 (+0.5000%), band 0.2439%", out)
        self.assertNotIn("loss", out.lower())

    def test_instrument(self):
        """instrument reads a config's greedy runs (records of a run time, and older blocks without one; void rows
        left out), the A/A captures' KLD and the CHUNK capture's band, and writes BENCH_OUT/instrument/BUILD.json; runs
        on two binaries, one run, captures on another build or of another binary, or a capture named twice
        refuse."""
        argv = ["/b/26.12.1-stock/mlx-serve"]
        led = [{"name": "nomtp", "t": t, "cfg": {"argv": argv}, "prov": {"bin_sha256": "abc", "harness": "h"}}
               for t in ("t1", "t2")]
        void = {**led[0], "t": "t0", "flags": ["BACKUP_RUNNING"], "prov": {"bin_sha256": "zzz"}}
        (self.d / "outputs").mkdir()
        recs = [{"w": "greedy", "text": f"a{i}", "reasoning": ""} for i in range(6)]  # a warm-up before `t`
        recs += [{"w": "greedy", "t": t, "text": f"a{i}" if i or t == "t1" else "b", "reasoning": ""}
                 for t in ("t1", "t2") for i in range(6)] + [{"w": "t1", "t": "t1", "text": "x", "reasoning": ""}]
        (self.d / "outputs" / "nomtp.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        for n, body in (("aa1", cap()), ("aa2", cap(0.0)), ("c128", cap(0.015, 8.22))):
            for part in ("short", "long"):
                (self.d / "kld" / f"{n}.{part}.json").write_text(body)
        (self.d / "kld" / "c128.prov.json").write_text(json.dumps({"prefill_chunk": "128"}))
        saved = b.LEDGER
        b.LEDGER = self.d / "ledger.jsonl"
        try:
            b.LEDGER.write_text("".join(json.dumps(r) + "\n" for r in [void] + led))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                b.instrument(["nomtp", "aa1", "aa2", "c128"])
            got = json.loads((self.d / "instrument" / "26.12.1-stock.json").read_text())
            self.assertEqual(got["greedy_repeat"], {"config": "nomtp", "runs": 2, "prompts": 6, "identical": 5,
                                                    "differ": [0]})  # the warm-up's block before the runs left out
            self.assertEqual(got["kld"]["aa"], {"short": 0.0, "long": 0.0})
            self.assertEqual(got["kld"]["band"], {"short": 0.015, "long": 0.015})
            self.assertEqual(got["kld"]["chunk"], 128)
            self.assertAlmostEqual(got["ppl"]["a"]["long"], 8.2)
            self.assertAlmostEqual(got["ppl"]["chunk"]["short"], 8.22)
            self.assertFalse(got["kld"]["builds_recorded"])
            self.assertIsNone(b.instrument_missing(self.d, "26.12.1-stock", ["abc"]))
            self.assertIn("greedy 5/6 prompts repeat over 2 runs (reported, not gated)", out.getvalue())
            for width, why in (("256", "needs one under 256"), (None, "needs one under 256")):
                (self.d / "kld" / "c128.prov.json").write_text(json.dumps({"prefill_chunk": width}))
                with self.assertRaises(SystemExit) as e:
                    b.instrument(["nomtp", "aa1", "aa2", "c128"])
                self.assertIn(why, str(e.exception))
            (self.d / "kld" / "aa1.prov.json").write_text(json.dumps({"prefill_chunk": "128"}))
            (self.d / "kld" / "c128.prov.json").write_text(json.dumps({"prefill_chunk": "128"}))
            with self.assertRaises(SystemExit) as e:
                b.instrument(["nomtp", "aa1", "aa2", "c128"])
            self.assertIn("other than aa1's (128)", str(e.exception))
            (self.d / "kld" / "aa1.prov.json").write_text(json.dumps({"argv": ["x", "--port", "1"]}))
            (self.d / "kld" / "c128.prov.json").write_text(json.dumps(
                {"prefill_chunk": "128", "argv": ["x", "--port", "1", "--kv-bits", "8", "--prefill-chunk", "128"]}))
            with self.assertRaises(SystemExit) as e:
                b.instrument(["nomtp", "aa1", "aa2", "c128"])
            self.assertIn("differs from aa1 in more than --prefill-chunk", str(e.exception))
            (self.d / "kld" / "c128.prov.json").write_text(json.dumps({"prefill_chunk": "128"}))
            (self.d / "kld" / "aa1.prov.json").unlink()
            for part in ("short", "long"):
                (self.d / "kld" / f"c128.{part}.json").write_text(cap(0.0))
            with self.assertRaises(SystemExit) as e:
                b.instrument(["nomtp", "aa1", "aa2", "c128"])
            self.assertIn("reads KLD 0: no band", str(e.exception))
            with self.assertRaises(SystemExit) as e:
                b.instrument(["nomtp", "aa1", "aa1", "c128"])
            self.assertIn("must be three captures", str(e.exception))
            (self.d / "kld" / "aa1.prov.json").write_text(json.dumps({"bin_sha256": "abc"}))
            (self.d / "kld" / "aa2.prov.json").write_text(json.dumps({"bin_sha256": "def"}))
            with self.assertRaises(SystemExit) as e:
                b.instrument(["nomtp", "aa1", "aa2", "c128"])
            self.assertIn("aa2 ran on another binary than nomtp's runs (abc)", str(e.exception))
            (self.d / "kld" / "aa2.prov.json").write_text(json.dumps({"engine": "26.12.2-stock"}))
            with self.assertRaises(SystemExit) as e:
                b.instrument(["nomtp", "aa1", "aa2", "c128"])
            self.assertIn("the captures ran on 26.12.2-stock", str(e.exception))
            b.LEDGER.write_text(json.dumps(led[0]) + "\n" + json.dumps({**led[1], "prov": {"bin_sha256": "x"}}) + "\n")
            with self.assertRaises(SystemExit) as e:
                b.instrument(["nomtp", "aa1", "aa2", "c128"])
            self.assertIn("2 ledger rows on 2 binaries", str(e.exception))
            with self.assertRaises(SystemExit) as e:
                b.instrument(["gone", "aa1", "aa2", "c128"])
            self.assertIn("0 ledger rows", str(e.exception))
        finally:
            b.LEDGER = saved

    def test_compare_both_parts(self):
        """kldcompare scores NAME against REF, short then long; a missing run or a failed compare exits by name."""
        for n in ("control", "cand", "bad"):
            for part in ("short", "long"):
                (self.d / "kld" / f"{n}.{part}.json").write_text(cap())
        self.instrumented()
        b.kld_compare = functools.partial(self.saved_compare, engines=["26.12.1-stock"] * 2)
        with contextlib.redirect_stdout(io.StringIO()):
            b.kld_compare("control", "cand")
        self.assertEqual((self.d / "kld" / "compared.log").read_text().splitlines(),
                         ["control.short.json cand.short.json", "control.long.json cand.long.json"])
        with self.assertRaises(SystemExit) as e:
            b.kld_compare("control", "missing")
        self.assertIn("missing.short.json", str(e.exception))
        self.assertIn("run kld:CONFIG for control and for missing", str(e.exception))
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as e:
            b.kld_compare("control", "bad")
        self.assertIn("compare failed: bad against control, short", str(e.exception))
        b.KLD_PY = self.d / "gone.py"
        with self.assertRaises(SystemExit) as e:
            b.kld_compare("control", "cand")
        self.assertIn("bench/build.sh", str(e.exception))


class KvMem(unittest.TestCase):
    """kvmem's readings, cut and arithmetic, and the step against stand-ins for the server and ioreg."""
    def setUp(self):
        self.saved = {k: getattr(b, k) for k in ("time", "TOK", "SETTLE_SPAN", "SETTLE_MAX_S")}
        b.time, b.TOK = Clock, FakeTok()

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(b, k, v)

    def test_settled(self):
        """The median of the first five reads in a row within the span; a missing read is skipped; reads that never
        hold give the last five's median, marked unsettled."""
        b.SETTLE_SPAN = 32
        reads = iter([100, 600, 1000, None, 1010, 1005, 1000, 1020, 2000])
        self.assertEqual(b.settled(lambda: next(reads))[:2], (1005, True))
        b.SETTLE_MAX_S = 0.2
        flip = iter([0, 1000] * 100)
        v, ok, _ = b.settled(lambda: next(flip))
        self.assertFalse(ok)
        self.assertIn(v, (0, 1000))

    def test_cut_to_tokens(self):
        for text in ("ab " * 200000, "abcdefgh " * 100000):
            with self.subTest(chars_a_token=len(text.split(" ")[0]) + 1):
                n = b.TOK.count(b.cut_to_tokens(text, 64000))
                self.assertLessEqual(abs(n - 64000), 640)
        with self.assertRaises(SystemExit):
            b.cut_to_tokens("ab " * 1000, 64000)

    @staticmethod
    def point(n, gpu, kv=None, active=None, cached=None, ok=True):
        props = {k: v for k, v in (("kv_cache_bytes", kv), ("active_bytes", active)) if v is not None}
        return {"prompt_tokens": n, "cached": cached, "gpu_in_use": gpu, "settled": ok, "props": props}

    def test_rates(self):
        """Bytes a token from 64K to 128K, from idle to 64K, and from 64K to 128K in MLX's active memory and the
        server's KV count; None without a reading."""
        p = self.point
        rates = b.kv_rates([p(0, 40_000_000_000), p(64_000, 41_400_000_000, 1_350_000_000, 30_000_000_000),
                            p(128_000, 42_750_000_000, 2_700_000_000, 31_280_000_000)])
        self.assertEqual(rates, {"bytes_per_token": 21094, "bytes_per_token_from_idle": 21875,
                                 "active_bytes_per_token": 20000, "server_kv_bytes_per_token": 21094})
        self.assertEqual(b.kv_rates([p(0, 1), p(10, 2), p(None, 3)])["bytes_per_token"], None)
        self.assertEqual(b.kv_rates([p(0, 1), p(None, 2), p(20, 3)])["bytes_per_token"], None)
        self.assertIsNone(b.kv_rates([p(0, 1), p(10, 2), p(20, 3)])["server_kv_bytes_per_token"])

    def test_doubts(self):
        """A clean run has none. A missing or unsettled reading, a follow-up that re-read the first prompt, in-use
        memory that grew apart from the server's KV count, and a KV count holding two copies each say so."""
        p = self.point
        doubts = lambda pts: b.kv_doubts(pts, b.kv_rates(pts))
        idle = p(0, 40_000_000_000)
        first = p(64_000, 41_280_000_000, 1_280_000_000)
        self.assertEqual(doubts([idle, first, p(128_000, 42_560_000_000, 2_560_000_000, cached=64_000)]), [])
        got = doubts([p(0, None), first, p(128_000, 42_560_000_000, 2_560_000_000, cached=64_000, ok=False)])
        self.assertEqual(got, ["no in-use memory from ioreg at 0 tokens",
                               f"in-use memory at 128000 tokens did not settle in {b.SETTLE_MAX_S} s"])
        got = doubts([idle, first, p(128_000, 43_840_000_000, 2_560_000_000, cached=0)])
        self.assertEqual(got, ["the follow-up reused 0 of the first 64000 tokens, so the first prompt's KV may be "
                               "held twice", "in-use memory grew 40000 B a token, the server's KV count 20000"])
        two = doubts([idle, first, p(128_000, 43_840_000_000, 3_840_000_000, cached=64_000)])
        self.assertEqual(len(two), 1)
        self.assertTrue(two[0].startswith("the server's KV count grew 40000 B a token but holds 30000 a token at "
                                          "128000: it counts more than one copy"), two)
        self.assertIn("no prompt token count from the server for request 1",
                      doubts([idle, p(None, 41_280_000_000, 1_280_000_000), p(128_000, 1, 2, cached=64_000)]))
        self.assertEqual(doubts([idle, p(64_000, 1), p(128_000, 2, cached=64_000)]),
                         ["no KV count from the server's /props"])

    def test_props(self):
        """/props with the key: its memory and its KV quant, or nothing when the server does not answer."""
        seen = []

        def urlopen(req, timeout):
            seen.append(dict(req.header_items()))
            return io.BytesIO(json.dumps({"memory": {"active_bytes": 5, "kv_cache_bytes": 3},
                                          "settings": {"kv_quant": "8"}}).encode())
        saved = {k: getattr(b, k) for k in ("key",)}
        orig, b.key, urllib.request.urlopen = urllib.request.urlopen, (lambda: "sekret-key"), urlopen
        try:
            self.assertEqual(b.props(), {"active_bytes": 5, "kv_cache_bytes": 3, "kv_quant": "8"})
            self.assertEqual(seen, [{"Authorization": "Bearer sekret-key"}])
            urllib.request.urlopen = lambda req, timeout: (_ for _ in ()).throw(ConnectionRefusedError())
            self.assertEqual(b.props(), {})
        finally:
            urllib.request.urlopen, b.key = orig, saved["key"]

    def test_served_ctx(self):
        """The context the server serves, from /props; None when it does not say, says 0, or does not answer."""
        answers = [{"default_generation_settings": {"model": "qwen4", "n_ctx": 100352}},
                   {"default_generation_settings": {"model": "qwen4"}}, {"default_generation_settings": {"n_ctx": 0}},
                   ConnectionRefusedError()]

        def urlopen(req, timeout):
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return io.BytesIO(json.dumps(a).encode())
        saved = {k: getattr(b, k) for k in ("key",)}
        orig, b.key, urllib.request.urlopen = urllib.request.urlopen, (lambda: "k"), urlopen
        try:
            self.assertEqual([b.served_ctx() for _ in range(4)], [100352, None, None, None])
        finally:
            urllib.request.urlopen, b.key = orig, saved["key"]

    def kvmem(self, fail_second=False, n_ctx=None):
        """kvmem() against a server stand-in of context n_ctx whose memory grows 20,000 bytes a token of context, the
        follow-up reusing the first prompt: what it sent, the order of its cuts and reads, its stops, and its row.
        self.written says whether it wrote one."""
        sent, held, events = [], {"tokens": 0, "prev": 0}, []
        self.events = events

        @contextlib.contextmanager
        def request(body, timeout):
            sent.append(body)
            if fail_second and len(sent) == 2:
                raise ConnectionResetError("server gone")
            n = sum(FakeTok().count(m["content"]) + 8 for m in body["messages"]) + 16  # and the chat template's
            held.update(tokens=n, prev=n, cached=held["prev"])
            usage = {"prompt_tokens": n, "prompt_tokens_details": {"cached_tokens": held["cached"]}}
            yield iter([b'data: {"choices": [{"delta": {"content": "OK"}}]}',
                        b'data: {"choices": [{"delta": {}, "finish_reason": "length"}], "usage": ' +
                        json.dumps(usage).encode() + b"}", b"data: [DONE]"])
        cut = b.cut_to_tokens
        stand_ins = {"serve": lambda cfg: events.append("serve"), "stop": lambda: events.append("stop"),
                     "request": request, "props": lambda: {"kv_cache_bytes": 20_000 * held["tokens"]},
                     "corpus": lambda name="gate.txt": "word " * 400000,
                     "cut_to_tokens": lambda text, n: events.append("cut") or cut(text, n * 101 // 100),  # 1% over
                     "gpu_in_use": lambda: events.append("read") or 40_000_000_000 + 20_000 * held["tokens"],
                     "provenance": lambda cfg: {"pack": "p"}, "served_ctx": lambda: n_ctx}
        saved = {k: getattr(b, k) for k in (*stand_ins, "OUT")}
        with tempfile.TemporaryDirectory() as t:
            for k, v in {**stand_ins, "OUT": Path(t)}.items():
                setattr(b, k, v)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    b.kvmem({"name": "fake", "argv": [sys.executable, "--model", t], "env_all": {}})
                row = rows((Path(t) / "kvmem-fake.jsonl").read_text())[-1]
            finally:
                for k, v in saved.items():
                    setattr(b, k, v)
                self.written = (Path(t) / "kvmem-fake.jsonl").exists()
        return sent, events, row

    def test_kvmem_step(self):
        """One session: a cold unique prompt of ~64K tokens, then a follow-up that grows it to ~128K, each with one
        token out and thinking off, both cut before the first read; memory that grows 20,000 bytes a token of
        context reads as 20,000, with nothing to doubt."""
        sent, events, row = self.kvmem()
        self.assertEqual(len(sent), 2)
        self.assertTrue(sent[1]["messages"][0] == sent[0]["messages"][0])  # ~200K characters: no diff on failure
        self.assertTrue(sent[0]["messages"][0]["content"].startswith("Session "))
        self.assertEqual({(s["max_tokens"], s["reasoning_effort"], s["temperature"]) for s in sent}, {(1, "none", 0)})
        self.assertEqual(events[:3], ["serve", "cut", "cut"])
        self.assertNotIn("cut", events[3:])
        self.assertEqual(events[-1], "stop")
        tokens = [pt["prompt_tokens"] for pt in row["points"]]
        self.assertTrue(63_000 < tokens[1] < 65_500 and 127_000 < tokens[2] < 130_000, tokens)
        self.assertEqual((row["bytes_per_token"], row["bytes_per_token_from_idle"], row["server_kv_bytes_per_token"]),
                         (20_000, 20_000, 20_000))
        self.assertTrue(all(pt["settled"] for pt in row["points"]))
        self.assertEqual((row["doubts"], row["theory"], row["note"], row["prov"]),
                         ([], {"bf16": 21120, "kv8": 11520}, b.KVMEM_NOTE, {"pack": "p"}))

    def test_kvmem_stops_on_failure(self):
        """A request that fails stops the server and writes no row."""
        with self.assertRaises(ConnectionResetError):
            self.kvmem(fail_second=True)
        self.assertEqual(self.events[-1], "stop")
        self.assertFalse(self.written)

    def test_kvmem_fits_the_context(self):
        """Under a context that cannot hold two ~64K prompts, both shrink alike so the grown session and its reply
        fit it, filling most of it; the row records the context and each prompt's size. A context that holds them,
        or one the server does not say, gets ~64K."""
        _, _, row = self.kvmem(n_ctx=100352)
        tokens = [pt["prompt_tokens"] for pt in row["points"]]
        self.assertTrue(0.95 * 100352 < tokens[2] + 1 <= 100352, tokens)
        self.assertLess(abs(tokens[2] - 2 * tokens[1]), 100, tokens)
        self.assertEqual((row["n_ctx"], row["bytes_per_token"]), (100352, 20_000))
        self.assertLess(abs(row["tokens_per_prompt"] - tokens[1]), 0.02 * tokens[1], tokens)
        for n_ctx in (None, 1_048_576):
            with self.subTest(n_ctx=n_ctx):
                _, _, row = self.kvmem(n_ctx=n_ctx)
                self.assertEqual((row["n_ctx"], row["tokens_per_prompt"]), (n_ctx, 64_000))


class Probe(unittest.TestCase):
    def test_timed_rotates_and_skips_the_warm_rounds(self):
        """Each round runs every arm once, starting one later each round; warm rounds are not timed."""
        import probe
        clock, order = [0.0], []
        steps = {"a": iter([0.001, 5, 3, 4]), "b": iter([0.001, 2, 6, 1]), "c": iter([0.001, 7, 7, 7])}

        def arm(name):
            def run():
                order.append(name)
                clock[0] += next(steps[name])
            return run
        saved = probe.time
        probe.time = type("T", (), {"perf_counter": staticmethod(lambda: clock[0])})
        try:
            times = probe.timed({n: arm(n) for n in "abc"}, rounds=3, warm=1)
        finally:
            probe.time = saved
        self.assertEqual("".join(order), "abc" "bca" "cab" "abc")
        self.assertEqual(times, {"a": [5, 3, 4], "b": [2, 6, 1], "c": [7, 7, 7]})


# A stand-in for mlx-serve: it prints a boot log, answers /health, and streams one canned reply whose shape the
# MODE argument picks. It listens on the port it is given, never 8000, 8001 or 8002.
FAKE = r"""
import json, os, random, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
port, mode, boot = int(sys.argv[1]), sys.argv[2], sys.argv[3]
args = sys.argv[4:]
key = os.environ.get(args[args.index("--api-key-env") + 1]) if "--api-key-env" in args else None
strict = "--api-key-strict" in args and mode != "keyless"  # keyless: a build that ignores the key
print(open(boot).read(), flush=True)
if mode == "crash":
    sys.exit(3)
if mode == "warm":  # the n-gram table's read ends a moment after ready
    threading.Thread(target=lambda: (time.sleep(0.5), print("[qwen4] ngram table warm: done, 20.3 GB in 7.4 s "
                                                            "(page cache)", flush=True))).start()
EVENTS = {"ok": [{"choices": [{"delta": {"content": "Hi"}}]}, {"choices": [{"delta": {}, "finish_reason": "length"}]}],
          "error-event": [{"choices": [{"delta": {"content": "Hi"}}]}, {"error": {"message": "GenerationOutOfMemory"}}],
          "no-finish": [{"choices": [{"delta": {"content": "Hi"}}]}],
          "finish-error": [{"choices": [{"delta": {"content": "Hi"}}]}, {"choices": [{"delta": {}, "finish_reason": "error"}]}]}
# ctxN: a context of N tokens, in /props, that each request's prompt and max_tokens must fit (mlx-serve refuses only
# a prompt past it, and cuts max_tokens to fit); ctx: a server whose /props does not say. A word is a token, and a
# message's template 8 more. The answer is max_tokens words, the longest a follow-up then carries.
n_ctx = int(mode[3:]) if mode.startswith("ctx") and mode[3:] else None
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        self.send_response(200); self.end_headers()
        if self.path == "/props" and mode.startswith("ctx"):
            self.wfile.write(json.dumps({"default_generation_settings": {"model": "qwen4",
                                                                         **({"n_ctx": n_ctx} if n_ctx else {})}}).encode())
        else:
            self.wfile.write(b"ok")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if mode == "drop-keyless" and "Authorization" not in self.headers:  # hang up without an answer
            self.close_connection = True; return
        if mode == "404" or (key and strict and self.headers.get("Authorization") != "Bearer " + key):
            self.send_response(401 if mode != "404" else 404); self.end_headers(); return
        prompt = sum(len(m["content"].split()) + 8 for m in body["messages"]) + 16 if mode.startswith("ctx") else 0
        if n_ctx and prompt + body["max_tokens"] > n_ctx:
            self.send_response(400); self.end_headers(); return
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        if mode == "garbage":
            self.wfile.write(b"data: {not json\n\n"); return
        sampled = random.Random(body["seed"]) if mode == "seed" and "seed" in body else random
        events = EVENTS.get(mode, EVENTS["ok"])
        if mode.startswith("seed"):  # a sampled answer: the same under one seed only where the mode honours it
            events = [{"choices": [{"delta": {"content": str(sampled.random())}}]}, EVENTS["ok"][1]]
        if mode.startswith("ctx"):
            events = [{"choices": [{"delta": {"content": "w " * body["max_tokens"]}}]},
                      {"choices": [{"delta": {}, "finish_reason": "length"}], "usage": {"prompt_tokens": prompt}}]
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

    def sleeper(self, name="sleep"):
        """A process that sleeps under `name`: sleep itself, or a program built here under the server's name (a
        copy of sleep will not do: macOS kills a copied system binary, and a script runs as its shell)."""
        exe = shutil.which("sleep")
        if name != "sleep":
            if not shutil.which("cc"):
                self.skipTest("no C compiler to build a stand-in named mlx-serve")
            (self.d / "s.c").write_text("#include <unistd.h>\nint main(void) { sleep(30); return 0; }\n")
            exe = str(self.d / name)
            subprocess.run(["cc", "-o", exe, str(self.d / "s.c")], check=True, capture_output=True)
        p = subprocess.Popen([exe, "30"], start_new_session=True)
        self.addCleanup(lambda: (p.kill(), p.wait()))
        return p

    def test_stop_refuses_under_a_live_window(self):
        """Run outside it, stop() leaves a live window's step server alone; the window's own stop kills it."""
        server = self.sleeper("mlx-serve")
        b.PIDFILE.write_text(str(server.pid))
        b.LOCK.mkdir(); (b.LOCK / "window").write_text(f"{os.getppid()}\n/elsewhere/bench\n")
        with self.assertRaises(SystemExit) as e:
            b.stop()
        self.assertIn(f"window.sh pid {os.getppid()} in /elsewhere/bench", str(e.exception))
        self.assertTrue(b.PIDFILE.exists())
        self.assertIsNone(server.poll())
        self.assertIn(f"window.sh pid {os.getppid()}", b.held())
        os.environ["BENCH_LOCK_HELD"] = "1"
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                b.stop()
        finally:
            del os.environ["BENCH_LOCK_HELD"]
        self.assertFalse(b.PIDFILE.exists())
        self.assertIsNotNone(server.wait(timeout=10))

    def test_stop_kills_only_mlx_serve(self):
        """A pidfile whose pid now runs another program is stale: stop() drops it and kills nothing."""
        other = self.sleeper()
        b.PIDFILE.write_text(str(other.pid))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            b.stop()
        self.assertIn("killed nothing", out.getvalue())
        time.sleep(0.2)
        self.assertIsNone(other.poll())
        self.assertFalse(b.PIDFILE.exists())


    def run_probe(self, others=(), ac=True):
        """probe() with stand-ins for its two commands, the probe and git, and for the running servers and the power:
        each run's argv and whether the lock was held (also in self.seen), and the row it wrote."""
        self.seen = seen = []

        class Sub:
            PIPE = subprocess.PIPE

            @staticmethod
            def run(cmd, **kw):
                seen.append((cmd, b.LOCK.is_dir()))
                row = {"device": "gpu", "matmul_tflops": {"4096": 9.1}, "read_gbps": {"2": 361.0},
                       "read_gbps_median": {"2": 358.0}}
                return type("R", (), {"stdout": json.dumps(row) + "\n" if "probe.py" in cmd[-1] else "0123456789abcdef\n"})
        saved = {k: getattr(b, k) for k in ("subprocess", "env_state", "quiet", "other_servers")}
        b.subprocess, b.env_state, b.quiet = Sub, (lambda: {"ac": ac}), (lambda: None)
        b.other_servers = lambda: list(others)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                b.probe()
        finally:
            for k, v in saved.items():
                setattr(b, k, v)
        return seen, rows((self.d / "probe.jsonl").read_text())[-1]

    def test_probe_takes_lock(self):
        """Outside a window the probe holds the lock while MLX runs, frees it after, and refuses another job's."""
        seen, row = self.run_probe()
        self.assertEqual(seen[0], ([str(b.MLX_PY), "-I", str(HERE / "probe.py")], True))
        self.assertFalse(b.LOCK.exists())
        self.assertEqual((row["matmul_tflops"], row["read_gbps"], row["harness"]), ({"4096": 9.1}, {"2": 361.0},
                                                                                     "0123456789ab"))
        b.LOCK.mkdir()
        with self.assertRaises(SystemExit) as e:
            self.run_probe()
        self.assertIn("holds", str(e.exception))
        self.assertTrue(b.LOCK.is_dir())

    def test_probe_refuses(self):
        """On battery, or outside a window beside a running mlx-serve, the probe runs nothing and takes no lock."""
        for kw, why in (({"ac": False}, "on battery"), ({"others": ["4242"]}, "mlx-serve runs as pid 4242")):
            with self.subTest(**kw), self.assertRaises(SystemExit) as e:
                self.run_probe(**kw)
            self.assertIn(why, str(e.exception))
            self.assertFalse(b.LOCK.exists())
            self.assertEqual(self.seen, [])

    def test_probe_frees_its_own_stale_lock(self):
        """A lock this checkout left behind, its holder gone, is freed and taken anew, as serve() does; another
        checkout's stays and refuses the probe."""
        b.LOCK.mkdir()
        (b.LOCK / "bench.py").write_text(f"{b.PIDFILE}\n999999\n")
        seen, _ = self.run_probe()
        self.assertEqual(seen[0][1], True)
        self.assertFalse(b.LOCK.exists())
        b.LOCK.mkdir()
        (b.LOCK / "bench.py").write_text(f"/elsewhere/server.pid\n{os.getpid()}\n")
        with self.assertRaises(SystemExit):
            self.run_probe()
        self.assertTrue((b.LOCK / "bench.py").exists())

    def test_probe_in_a_window(self):
        """Inside a window the lock is the window's: the probe runs under it, leaves it alone, and asks for no other
        server's end, which the window's own steps see to."""
        b.LOCK.mkdir()
        os.environ["BENCH_LOCK_HELD"] = "1"
        try:
            seen, _ = self.run_probe(others=["4242"])
        finally:
            del os.environ["BENCH_LOCK_HELD"]
        self.assertEqual(seen[0][1], True)
        self.assertEqual(list(b.LOCK.iterdir()), [])

    def test_probe_term_stops_its_child(self):
        """A TERM to the probe's bench.py alone stops the MLX process before the lock is freed, not after."""
        import signal
        (self.d / "probe.py").write_text(
            "import os, sys, time\nopen(sys.argv[0] + '.pid', 'w').write(str(os.getpid()))\ntime.sleep(60)\n")
        driver = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import bench as b; from pathlib import Path\n"
                  f"d = Path({str(self.d)!r}); b.LOCK, b.PIDFILE, b.OUT, b.HERE = d / 'window.lock', d / 'server.pid', d, d\n"
                  f"b.MLX_PY, b.MAX_LOAD1, b.env_state = Path(sys.executable), 1e9, lambda: {{'ac': True}}\n"
                  "b.other_servers = lambda: []\nb.probe()\n")
        p = subprocess.Popen([sys.executable, "-c", driver], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pidfile = self.d / "probe.py.pid"
        for _ in range(200):
            if pidfile.exists() and pidfile.read_text():
                break
            time.sleep(0.05)
        child = int(pidfile.read_text())
        self.assertTrue(b.LOCK.is_dir())
        p.send_signal(signal.SIGTERM)
        p.wait(10)
        time.sleep(0.2)
        self.assertFalse(b.LOCK.exists())
        with self.assertRaises(ProcessLookupError):
            os.kill(child, 0)

# Stand-ins for the commands window.sh runs, which log each call with whether the lock is held. launchctl reports
# the production job loaded until it is booted out, and the window's own job in the state STATE/window holds;
# pgrep finds an mlx-serve the number of times in STATE/pgrep. With STATE/slowstep, a step records its pid and
# runs until killed.
SHIMS = {
    "launchctl": """echo "launchctl $*" >>"$LOG"
case $1 in
print)
	case $2 in
	*bench-window-qwen4) [ -f "$STATE/window" ] || exit 113; echo "	state = $(cat "$STATE/window")" ;;
	*) [ -f "$STATE/loaded" ] ;;
	esac ;;
bootout) case $2 in *bench-window-qwen4) rm -f "$STATE/window" ;; *) rm -f "$STATE/loaded" ;; esac ;;
bootstrap) cp "$3" "$STATE/plist" ;;
esac""",
    "pgrep": """echo "pgrep $*" >>"$LOG"
n=$(cat "$STATE/pgrep" 2>/dev/null || echo 0)
[ "$n" -gt 0 ] || exit 1
echo $((n - 1)) >"$STATE/pgrep"
echo 4242""",
    "python3": """echo "python3 $2 $([ -d "$HOME/.mlx-serve/window.lock" ] && echo held || echo free)" >>"$LOG"
if [ "$2" = check ]; then shift 4; printf '%s\\n' "$@"; fi
if [ "$2" = step ] && [ -f "$STATE/slowstep" ]; then echo $$ >"$STATE/step.pid"; exec /bin/sleep 30; fi""",
    "sleep": ":",
    # The checkout's commit is on origin/main unless the test says not.
    "git": """echo "git $*" >>"$LOG"
case $1 in
merge-base) [ ! -f "$STATE/offmain" ] ;;
diff) [ ! -f "$STATE/dirty" ] ;;
rev-parse) echo abc1234 ;;
esac""",
}


def in_temp(path):
    """Whether path is in a folder window.sh refuses as temporary."""
    p = str(Path(path).resolve())
    return any(p.startswith(str(Path(t).resolve()) + "/") for t in ("/tmp", "/var/folders", tempfile.gettempdir()))


# window.sh refuses a checkout in a temporary folder, so its tests copy it beside this file, or, when this checkout is
# itself in one, under ~/.cache.
WINDOW_TEST_DIR = HERE if not in_temp(HERE) else Path.home() / ".cache" / "bench-window-tests"
WINDOW_TEST_DIR.mkdir(parents=True, exist_ok=True)


class Window(unittest.TestCase):
    """window.sh's order of work, run from a copy in a temporary checkout, with launchctl, pgrep, python3 and sleep
    stood in for."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=WINDOW_TEST_DIR, prefix=".window-test-")
        self.d = Path(self.tmp.name)
        (self.d / "bin").mkdir()
        (self.d / "state").mkdir()
        (self.d / "bench").mkdir()
        shutil.copy(HERE / "window.sh", self.d / "bench" / "window.sh")
        for name, body in SHIMS.items():
            (self.d / "bin" / name).write_text("#!/bin/sh\n" + body + "\n")
            (self.d / "bin" / name).chmod(0o755)
        self.lock = self.d / ".mlx-serve" / "window.lock"
        self.env = dict(os.environ, PATH=f"{self.d / 'bin'}:{os.environ['PATH']}", HOME=str(self.d),
                        LOG=str(self.d / "log"), STATE=str(self.d / "state"))
        self.env.pop("BENCH_MLX_PY", None)
        self.env.pop("BENCH_OUT", None)

    def tearDown(self):
        self.tmp.cleanup()

    def calls(self):
        return (self.d / "log").read_text().splitlines() if (self.d / "log").exists() else []

    def window(self, loaded=True, pgrep=2, *flags):
        if loaded:
            (self.d / "state" / "loaded").write_text("")
        (self.d / "state" / "pgrep").write_text(str(pgrep))
        r = subprocess.run(["sh", str(self.d / "bench" / "window.sh"), *flags, "t", "configs/control.json"],
                           env=self.env, capture_output=True, text=True, timeout=60)
        return r, self.calls()

    def test_stops_production_and_leaves_it_stopped(self):
        """It checks the steps before the lock, boots production out once under the lock, runs a step only once no
        mlx-serve runs (pgrep -x), names what it stopped and how to start it, never starts it, and frees the lock
        last."""
        r, calls = self.window()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("WINDOW_DONE t", r.stdout)
        uid = os.getuid()
        self.assertEqual([c for c in calls if c.startswith("launchctl bootout")],
                         [f"launchctl bootout gui/{uid}/com.llmserver.mlx-serve"])
        self.assertFalse([c for c in calls if "bootstrap" in c or "kickstart" in c])
        waits = [i for i, c in enumerate(calls) if c.startswith("pgrep")]
        self.assertTrue(waits)
        self.assertTrue(all(calls[i] == "pgrep -x mlx-serve" for i in waits))
        self.assertLess(waits[-1], calls.index("python3 step held"))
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
        self.assertEqual(calls, ["git merge-base --is-ancestor HEAD origin/main", "git diff --quiet HEAD",
                                 "python3 check held"])
        self.assertTrue(self.lock.is_dir())

    def test_held_lock_names_what_to_do(self):
        """A window's marker in the lock names its pid and checkout: wait while it runs; once it is gone, stop its
        server there and free the lock."""
        self.lock.mkdir(parents=True)
        (self.lock / "window").write_text(f"{os.getpid()}\n/elsewhere/bench\n")
        r, _ = self.window()
        self.assertIn(f"window.sh pid {os.getpid()} in /elsewhere/bench; wait for it to end", r.stdout)
        gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
        (self.lock / "window").write_text(f"{gone.stdout.strip()}\n/elsewhere/bench\n")
        r, _ = self.window()
        self.assertIn("which no longer runs. Run python3 bench/bench.py stop in that checkout, then rm -r", r.stdout)
        self.assertTrue(self.lock.is_dir())

    def test_a_server_that_stays_fails_the_window(self):
        """An mlx-serve still running after the wait fails the window before any step, and the lock is freed."""
        r, calls = self.window(pgrep=1000)
        self.assertEqual(r.returncode, 1)
        self.assertIn("mlx-serve still runs as pid 4242", r.stdout)
        self.assertNotIn("python3 step held", calls)
        self.assertEqual(calls[-1], "python3 stop held")
        self.assertFalse(self.lock.exists())

    def test_term_mid_step_stops_the_step_and_frees_the_lock(self):
        """TERM, as launchctl bootout sends, ends a window mid-step at once: it kills the step, stops its server,
        and frees the lock, whose marker named the window's pid and checkout while it ran."""
        (self.d / "state" / "slowstep").write_text("")
        (self.d / "state" / "pgrep").write_text("0")
        w = subprocess.Popen(["sh", str(self.d / "bench" / "window.sh"), "t", "configs/control.json"], env=self.env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        pidfile = self.d / "state" / "step.pid"
        t0 = time.monotonic()
        while not pidfile.exists() and time.monotonic() - t0 < 20:
            time.sleep(0.05)
        self.assertTrue(pidfile.exists(), "the step never started")
        time.sleep(0.2)
        mark = (self.lock / "window").read_text().splitlines()
        self.assertEqual(mark, [str(w.pid), str(self.d / "bench")])
        step = int(pidfile.read_text())
        t0 = time.monotonic()
        w.send_signal(signal.SIGTERM)
        out, _ = w.communicate(timeout=20)
        self.assertLess(time.monotonic() - t0, 10, "the window waited for its step")
        self.assertEqual(w.returncode, 1, out)
        with self.assertRaises(ProcessLookupError):
            os.kill(step, 0)
        self.assertEqual(self.calls()[-1], "python3 stop held")
        self.assertFalse(self.lock.exists())

    def detach(self):
        r = subprocess.run(["sh", str(self.d / "bench" / "window.sh"), "--detach", "t", "configs/control.json"],
                           env=self.env, capture_output=True, text=True, timeout=60)
        return r, self.calls()

    def test_detach_never_boots_out_a_running_window(self):
        (self.d / "state" / "window").write_text("running")
        r, calls = self.detach()
        self.assertEqual(r.returncode, 1)
        self.assertIn("still runs a window", r.stdout)
        self.assertFalse([c for c in calls if "bootout" in c or "bootstrap" in c])

    def test_detach_refuses_a_held_lock(self):
        self.lock.mkdir(parents=True)
        r, calls = self.detach()
        self.assertEqual(r.returncode, 1)
        self.assertIn("another GPU job holds", r.stdout)
        self.assertFalse([c for c in calls if "bootout" in c or "bootstrap" in c])

    def test_detach_reloads_a_finished_window(self):
        """A finished window's job stays loaded: --detach boots it out and loads the new one, which gives a bootout's
        TERM 240 s to stop the step and its server before launchd kills it."""
        (self.d / "state" / "window").write_text("not running")
        r, calls = self.detach()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue([c for c in calls if c.startswith("launchctl bootout") and "bench-window-qwen4" in c])
        plist = (self.d / "state" / "plist").read_text()
        self.assertIn("<key>ExitTimeOut</key><integer>240</integer>", plist)
        self.assertIn(f"<string>{self.d / 'bench'}/window.sh</string>", plist)
        self.assertNotIn("BENCH_MLX_PY", plist)

    def test_shown_paths_outside_the_repo(self):
        """A log path under BENCH_OUT, outside the repo, shows relative to it; one under neither shows whole."""
        saved = b.OUT
        try:
            b.OUT = Path("/elsewhere/out")
            self.assertEqual(b.shown(Path("/elsewhere/out/logs/c.log")), Path("logs/c.log"))
            self.assertEqual(b.shown(b.REPO / "bench" / "x"), Path("bench/x"))
            self.assertEqual(b.shown(Path("/other/x")), Path("/other/x"))
        finally:
            b.OUT = saved

    def test_refuses_a_tmp_checkout_or_a_commit_off_main(self):
        """A window runs only at a harness commit origin/main holds, and not from a checkout under /tmp; either
        refusal stops nothing and takes no lock."""
        (self.d / "state" / "offmain").write_text("")
        r, calls = self.window()
        self.assertEqual(r.returncode, 1)
        self.assertIn("the harness commit abc1234 is not on origin/main", r.stdout)
        self.assertFalse([c for c in calls if c.startswith(("launchctl", "python3"))])
        self.assertFalse(self.lock.exists())
        (self.d / "state" / "offmain").unlink()
        (self.d / "state" / "dirty").write_text("")
        r, calls = self.window()
        self.assertEqual(r.returncode, 1)
        self.assertIn("the checkout has uncommitted changes", r.stdout)
        self.assertFalse(self.lock.exists())
        (self.d / "state" / "dirty").unlink()
        for base in ("/tmp", tempfile.gettempdir()):
            with tempfile.TemporaryDirectory(dir=base) as t:
                shutil.copytree(self.d / "bench", Path(t) / "bench")
                r = subprocess.run(["sh", str(Path(t) / "bench" / "window.sh"), "t", "configs/control.json"],
                                   env=self.env, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 1)
            self.assertIn("is in a temporary folder", r.stdout)

    def test_logs_and_results_go_to_bench_out(self):
        """The window's log and the detached job's environment use BENCH_OUT, by default under ~/.mlx-serve."""
        (self.d / "state" / "window").write_text("not running")
        r, _ = self.detach()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = self.d / ".mlx-serve" / "bench" / "qwen4"
        plist = (self.d / "state" / "plist").read_text()
        self.assertIn(f"<key>BENCH_OUT</key><string>{out}</string>", plist)
        self.assertIn(f"<string>{out}/logs/window-t.log</string>", plist)
        self.assertIn(f"log {out}/logs/window-t.log", r.stdout)

    def test_detach_passes_the_mlx_python_on(self):
        """launchd passes no environment on, so a detached window gets BENCH_MLX_PY in its job when this shell set it:
        probe then runs in the python check found."""
        (self.d / "state" / "window").write_text("not running")
        self.env["BENCH_MLX_PY"] = "/opt/mlx/bin/python"
        r, _ = self.detach()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("<key>BENCH_MLX_PY</key><string>/opt/mlx/bin/python</string>",
                      (self.d / "state" / "plist").read_text())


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
        self.saved = {k: getattr(b, k) for k in ("PORT", "BASE", "OUT", "PIDFILE", "REPO", "key", "Tok", "MAX_LOAD1", "time",
                                                 "other_servers", "SERVER_COMM", "WARM_MAX_S")}
        b.PORT, b.BASE = self.port, f"http://127.0.0.1:{self.port}"
        b.OUT = b.REPO = self.d
        b.PIDFILE = self.d / "server.pid"
        self.saved["LOCK"], b.LOCK = b.LOCK, self.d / "window.lock"
        self.held = os.environ.pop("BENCH_LOCK_HELD", None)
        b.key, b.Tok, b.MAX_LOAD1 = (lambda: "test"), (lambda model: FakeTok()), 1e9
        b.TOK = FakeTok()
        b.time = Clock
        self.servers = []  # what pgrep would find running besides
        b.other_servers = lambda: self.servers
        b.SERVER_COMM = Path(b.comm(os.getpid())).name  # the stand-in runs this Python

    def tearDown(self):
        b.stop()
        for k, v in self.saved.items():
            setattr(b, k, v)
        os.environ.pop("BENCH_LOCK_HELD", None)
        if self.held is not None:
            os.environ["BENCH_LOCK_HELD"] = self.held
        self.tmp.cleanup()

    def cfg(self, mode, name=None, keyed=False):
        return {"name": name or f"fake-{mode}", "argv": [sys.executable, "-I", str(self.d / "fake.py"), str(self.port),
                                                        mode, str(self.d / "boot.txt"), "--model", str(self.d)] +
                (["--api-key-env", "MLX_SERVE_API_KEY", "--api-key-strict"] if keyed else []),
                "env_all": {}}

    def serve(self, mode, boot, **kw):
        (self.d / "boot.txt").write_text(boot)
        return b.serve(self.cfg(mode, **kw))

    def test_ready(self):
        boot = self.serve("ok", BOOT_OK)
        self.assertLess(boot["ready_s"], 30)
        self.assertEqual((boot["ngram_warm_s"], boot["warm_wait_s"]), (None, None))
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
        self.assertLess(b.serve({**self.cfg("ok"), "drafting": False})["ready_s"], 30)

    def test_drafting_off_must_not_draft(self):
        """A config that measures without MTP fails when its first request drafted anyway."""
        (self.d / "boot.txt").write_text(BOOT_OK)
        with self.assertRaises(SystemExit) as e:
            b.serve({**self.cfg("ok"), "drafting": False})
        self.assertIn("yet the first request drafted", str(e.exception))
        self.assertFalse(b.PIDFILE.exists())

    def test_key_is_required(self):
        """With --api-key-strict the server must refuse a request without the key: a build that serves it anyway
        fails the step. The key reaches the server through MLX_SERVE_API_KEY, and requests carry it."""
        self.assertLess(self.serve("ok", BOOT_OK, keyed=True)["ready_s"], 30)
        b.stop()
        with self.assertRaises(SystemExit) as e:
            self.serve("keyless", BOOT_OK, keyed=True)
        self.assertIn("a request without the key got HTTP 200, not HTTP 401", str(e.exception))
        self.assertFalse(b.PIDFILE.exists())

    def test_a_dropped_keyless_probe_stops_the_server(self):
        """A keyless request that the server drops, rather than refuses, fails the step, and stops the server
        and gives back the lock: no error leaves either behind."""
        with self.assertRaises(SystemExit) as e:
            self.serve("drop-keyless", BOOT_OK, keyed=True)
        self.assertIn("a request without the key got RemoteDisconnected", str(e.exception))
        self.assertFalse(b.PIDFILE.exists())
        self.assertFalse(b.LOCK.exists())

    def test_waits_for_the_ngram_table(self):
        """A boot that starts reading the n-gram table is ready only once the read is done, and records it; one
        whose read never ends fails after WARM_MAX_S."""
        started = BOOT_OK + "[qwen4] ngram table warm: started, 20.3 GB in the background (page cache)\n"
        boot = self.serve("warm", started)
        self.assertEqual(boot["ngram_warm_s"], 7.4)
        self.assertIsNotNone(boot["warm_wait_s"])
        b.stop()
        b.WARM_MAX_S = 0.5
        with self.assertRaises(SystemExit) as e:
            self.serve("ok", started)
        self.assertIn("logged no `done` line", str(e.exception))
        self.assertFalse(b.PIDFILE.exists())

    def test_a_bad_reply_is_not_retried(self):
        """Only a connection that fails while the server comes up is asked again; a malformed reply fails the
        step at once."""
        t0 = time.monotonic()
        with self.assertRaises(SystemExit) as e:
            self.serve("garbage", BOOT_OK)
        self.assertIn("the first request raised JSONDecodeError", str(e.exception))
        self.assertLess(time.monotonic() - t0, 20)
        self.assertFalse(b.PIDFILE.exists())

    def test_another_server_refuses_outside_a_window(self):
        """Outside a window, serve() starts nothing while any mlx-serve runs; in one, window.sh has waited for
        them all to end already."""
        self.servers = ["4242"]
        with self.assertRaises(SystemExit) as e:
            self.serve("ok", BOOT_OK)
        self.assertIn("mlx-serve already runs as pid 4242", str(e.exception))
        self.assertFalse(b.PIDFILE.exists())
        self.assertFalse(b.LOCK.exists())
        os.environ["BENCH_LOCK_HELD"] = "1"
        self.assertLess(self.serve("ok", BOOT_OK)["ready_s"], 30)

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
            b.gate_step(cfg, path, lambda: [("needle", lambda: b.emit(path, b.judged(dict(bad))))])
        self.assertIn("a gate failed", str(e.exception))
        last = rows(path.read_text())[-1]
        self.assertEqual(last["gate"], "run")
        self.assertLess(last["ready_s"], 30)
        self.assertEqual(last["prov"]["bin_sha256"], b.sha256(sys.executable))
        self.assertEqual(last["prov"]["pack_config_sha256"], b.sha256(self.d / "config.json"))
        self.assertEqual(last["server"]["spec"]["drafted_per_round"], 1.584)
        self.assertGreater(last["mem_peak"]["samples"], 0)
        self.assertGreater(last["mem_peak"]["wired_compressed_gib"], 0)

    def test_a_pass_needs_the_instrument(self):
        """Without an instrument check for the build, a gate that passes prints NO VERDICT and why; with one, PASS."""
        (self.d / "boot.txt").write_text(BOOT_OK)
        (self.d / "config.json").write_text("{}")
        cfg = self.cfg("ok", "fake")
        path = self.d / "gates-fake.jsonl"
        fns = lambda: [("odd", lambda: b.emit(path, b.judged({"gate": "odd", "answers": 2, "odd_answers": 0})))]
        with contextlib.redirect_stdout(io.StringIO()) as out:
            b.gate_step(cfg, path, fns)
        eng = Path(sys.executable).parent.name
        self.assertIn(f"NO VERDICT mem: 1 of 1 rows (no instrument check for {eng}:", out.getvalue())
        (self.d / "instrument").mkdir()
        (self.d / "instrument" / f"{eng}.json").write_text("{}")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            b.gate_step(cfg, path, fns)
        self.assertIn("is incomplete", out.getvalue())
        write_instrument(self.d, engine=eng, bin_sha256="other")
        (self.d / "instrument" / "26.12.1-stock.json").rename(self.d / "instrument" / f"{eng}.json")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            b.gate_step(cfg, path, fns)
        self.assertIn("of another binary", out.getvalue())
        write_instrument(self.d, engine=eng, bin_sha256=b.sha256(cfg["argv"][0]))
        (self.d / "instrument" / "26.12.1-stock.json").rename(self.d / "instrument" / f"{eng}.json")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            b.gate_step(cfg, path, fns)
        self.assertIn("PASS mem: 1 of 1 rows", out.getvalue())

    def longgates(self, mode, *flags):
        """longgates against the stand-in in mode, over a corpus of 3.2 characters a word, a little denser than the
        3.24 NEEDLE_TOKENS_PER_TARGET assumes, and argv flags added: each gate's label, the size, size asked for and context of each longctx
        row and each needle row, and the needle rows. The stand-in finds no needle, so a gate fails."""
        (self.d / "boot.txt").write_text(BOOT_OK)
        (self.d / "corpus").mkdir(exist_ok=True)
        (self.d / "corpus" / "gate.txt").write_text("ab ab ab ab abc " * 45000)
        (self.d / "gates-fake.jsonl").unlink(missing_ok=True)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as e:
            b.gates({**self.cfg(mode, "fake"), "argv": self.cfg(mode)["argv"] + list(flags)}, long_only=True)
        self.assertIn("a gate failed", str(e.exception))
        got = rows((self.d / "gates-fake.jsonl").read_text())
        needles = [r for r in got if r["gate"] == "needle" and "skip" not in r]
        return ([r["of"] for r in got if r["gate"] == "mem"],
                [(r["tokens"], r["unfitted"], r["n_ctx"]) for r in got if r["gate"] == "longctx"],
                [(r["tokens"], r["unfitted"], r["n_ctx"]) for r in needles], needles)

    def test_long_gates_fit_the_context(self):
        """At the 100,352 tokens the 8-bit pack gets by default on a 64 GB M1 Max, every long request fits with room
        for its max_tokens, where the stand-in refuses one that does not. The two sessions shrink alike and stay
        apart; both needles cut to the one size that fits, so it runs once. Labels and rows give the size sent, and
        rows the context and the size asked for."""
        self.serve("ctx100352", BOOT_OK)
        with self.assertRaises(urllib.error.HTTPError) as e:
            b.chat([{"role": "user", "content": "w " * 100_000}], 1024)
        self.assertEqual(e.exception.code, 400)
        b.stop()
        labels, sessions, needles, rs = self.longgates("ctx100352")
        self.assertEqual(labels, ["longctx 94K and 82K", "needle 94K", "needle at the window"])
        self.assertEqual(sessions, [(98591, 115000, 100352), (85731, 100000, 100352)] * 2)  # cold, then follow-ups
        self.assertEqual(needles, [(98591, [115000, 215000], 100352)])
        self.assertGreater(rs[0]["prompt_tokens"], 0.9 * 100352)

    def test_long_gates_keep_their_sizes(self):
        """A server whose /props does not say its context, or whose context holds the long gates, gets their own
        sizes; the rows record its context, if it says."""
        for mode, n_ctx in (("ctx", None), ("ctx262144", 262144)):
            with self.subTest(mode=mode):
                labels, sessions, needles, _ = self.longgates(mode)
                self.assertEqual(labels, ["longctx 110K and 96K", "needle 110K", "needle 206K", "needle at the window"])
                self.assertEqual(sessions, [(115000, 115000, n_ctx), (100000, 100000, n_ctx)] * 2)
                self.assertEqual(needles, [(115000, [115000], n_ctx), (215000, [215000], n_ctx)])

    def test_long_gates_between(self):
        """A context that holds the smaller needle but not the larger cuts only the larger, and the needle at a
        --ctx-size over 250K records the context the server serves."""
        labels, sessions, needles, _ = self.longgates("ctx131072", "--ctx-size", "300000")
        self.assertEqual(labels, ["longctx 110K and 96K", "needle 110K", "needle 125K", "needle 293K"])
        self.assertEqual(sessions, [(115000, 115000, 131072), (100000, 100000, 131072)] * 2)
        self.assertEqual(needles[:2], [(115000, [115000], 131072), (130691, [215000], 131072)])
        self.assertEqual(needles[2][2], 131072)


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

    def test_a_skipped_gate_says_so(self):
        """A gate the config gives nothing to test prints SKIP with its reason and fails nothing."""
        skip = b.judged({"gate": "needle", "kind": "at the window", "skip": "the config sets no --ctx-size"})
        summary = b.gate_summary([skip] + [b.judged(dict(r)) for r in PASSING])
        self.assertIn(("needle at the window", True, "SKIP needle at the window: the config sets no --ctx-size"), summary)
        self.assertTrue(all(ok for _, ok, _ in summary))

    def test_timed_bounds_say_they_are_provisional(self):
        """The gates timed against ttft_bound and CACHE_SLACK say their bounds are Inkling 2 Mini's, until they
        are confirmed here; the others do not."""
        lines = {label: line for label, _, line in b.gate_summary([b.judged(dict(r)) for r in PASSING])}
        for label in ("followtools", "longctx", "needle"):
            self.assertIn("bounds provisional", lines[label])
        self.assertNotIn("provisional", lines["graded"])
        saved, b.GATE_BOUNDS_PROVISIONAL = b.GATE_BOUNDS_PROVISIONAL, False
        try:
            lines = [line for _, _, line in b.gate_summary([b.judged(dict(r)) for r in PASSING])]
        finally:
            b.GATE_BOUNDS_PROVISIONAL = saved
        self.assertFalse([l for l in lines if "provisional" in l])


class Provenance(unittest.TestCase):
    def test_a_merged_pack_reads_apart(self):
        """Two packs with the same config, index, names and sizes, one merged later from an adapter, record
        different identities; the same pack records the same one twice."""
        with tempfile.TemporaryDirectory() as t:
            packs = []
            for n, recipe in enumerate(({"release": "r"}, {"release": "r", "adapter": "a", "scale": 1.8})):
                d = Path(t) / f"pack{n}"
                d.mkdir()
                for f, text in (("config.json", "{}"), ("model.safetensors.index.json", "{}"),
                                ("model-00001-of-00001.safetensors", "w" * 64), (".converted", json.dumps(recipe))):
                    (d / f).write_text(text)
                os.utime(d / "model-00001-of-00001.safetensors", ns=(n * 10**9, n * 10**9))
                packs.append(d)
            ids = [b.pack_identity(d) for d in packs]
            self.assertEqual(b.pack_identity(packs[0]), ids[0])
        self.assertEqual(ids[0]["pack_config_sha256"], ids[1]["pack_config_sha256"])
        self.assertEqual(ids[0]["pack_index_sha256"], ids[1]["pack_index_sha256"])
        self.assertNotEqual(ids[0]["pack_recipe_sha256"], ids[1]["pack_recipe_sha256"])
        self.assertNotEqual(ids[0]["pack_files_sha256"], ids[1]["pack_files_sha256"])

    def test_server_env_never_holds_the_key(self):
        """A row records the MLX_SERVE_* variables the server starts with, from the shell and the config, and never
        the key."""
        saved = dict(os.environ)
        os.environ.update(MLX_SERVE_API_KEY="secret", MLX_SERVE_ROUND_COST_PERSIST="1", OTHER="x")
        try:
            got = b.server_env({"env_all": {"MLX_SERVE_PREFIX_CACHE_PRESSURE": "0"}})
        finally:
            os.environ.clear(); os.environ.update(saved)
        self.assertEqual(got, {"MLX_SERVE_PREFIX_CACHE_PRESSURE": "0", "MLX_SERVE_ROUND_COST_PERSIST": "1"})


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


def printed(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        fn(list(args))
    return out.getvalue()


def run_compare(ledger, *args):
    return printed(b.compare, "--ledger", str(ledger), *args)


BUILT = "/b/26.12.1-stock/mlx-serve"


def built(r, **cfg):
    """Row r as run() writes it: its cfg names the binary, on the build write_instrument checks."""
    return {**r, "cfg": {"argv": [BUILT], **cfg}, "prov": {"bin_sha256": "abc", **(r.get("prov") or {})}}


# The keep rule's tests run at this noise, whatever NOISE holds once this repo measures its own.
FIXTURE_NOISE = {"greedy_med": 0.011, "t1_med": 0.009, "t1_tot": 0.020, "edit_chars_med": 0.025, "think_med": 0.050,
                 "think_tot": 0.026, "thinkdef_med": 0.029, "thinkdef_tot": 0.026, "c2_aggregate": 0.040,
                 "c4_aggregate": 0.037, "p3k_med": 0.045, "p10k_med": 0.037, "p30k_med": 0.021,
                 "follow_p3k_s": 0.018, "follow_p10k_s": 0.0, "follow_p30k_s": 0.010, "depth_0": 0.025,
                 "depth_1": 0.015, "startup_s": 0.072}


class KeepRule(unittest.TestCase):
    """The rule on synthetic arms, at a fixture noise: a control three times, a candidate that gains on both greedy
    and sampled decode, and one that loses on sampled decode."""
    CTRL = [row("ctl", greedy_med=53.8, t1_med=52.3), row("ctl", greedy_med=52.8, t1_med=51.9),
            row("ctl", greedy_med=53.0, t1_med=51.0)]
    UP = [row("up", greedy_med=54.4, t1_med=53.3), row("up", greedy_med=54.5, t1_med=53.5)]
    DOWN = [row("down", greedy_med=53.0, t1_med=50.2), row("down", greedy_med=53.5, t1_med=49.6)]

    def setUp(self):
        self.saved = (b.NOISE, b.NOISE_KEY, b.NOISE_WINDOWS, b.NOISE_CONFOUND)
        b.NOISE, b.NOISE_WINDOWS, b.NOISE_CONFOUND = dict(FIXTURE_NOISE), ["wa", "wb"], None
        b.NOISE_KEY = {k: [v] for k, v in b.series(row("ctl")).items()}

    def tearDown(self):
        b.NOISE, b.NOISE_KEY, b.NOISE_WINDOWS, b.NOISE_CONFOUND = self.saved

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
        b.NOISE["drafted_per_round"] = 0.01
        ctrl = [mech_row("c", 1.80), mech_row("c", 1.81)]
        cand = [mech_row("x", 1.95), mech_row("x", 1.96)]
        self.assertEqual(self.verdicts(ctrl, cand, ["drafted_per_round"]),
                         ({"drafted_per_round": "GAIN", "copy_per_round": "info"}, "KEEP"))
        self.assertEqual(self.verdicts(ctrl, cand)[1], "NEUTRAL")
        ctrl = [mech_row("c", 1.80, t1_med=51.9), mech_row("c", 1.81, t1_med=52.3)]
        cand = [mech_row("x", 1.95, t1_med=49.0), mech_row("x", 1.96, t1_med=49.5)]
        self.assertEqual(self.verdicts(ctrl, cand, ["drafted_per_round"])[1], "TRADE")

    def test_noise_judges_only_its_series(self):
        """NOISE gives a verdict only on rows of the series it was measured on, from two windows or more, with
        nothing beside its runs. Otherwise compare prints why and VERDICT NONE, and plan warns first."""
        both = ["greedy_med", "t1_med"]
        with tempfile.TemporaryDirectory() as t:
            ledger = Path(t) / "ledger.jsonl"
            b.NOISE_KEY = {**b.NOISE_KEY, "engine": ["26.12.1-stock"]}
            write_instrument(t)
            ledger.write_text("".join(json.dumps(built(r, targets=both)) + "\n" for r in self.CTRL + self.UP))
            self.assertTrue(run_compare(ledger, "1", "2", "3", "vs", "up").rstrip().endswith("VERDICT KEEP"))
            self.assertEqual(printed(b.plan, "3%", "greedy").splitlines()[0][:6], "metric")
            for change, why in (({"NOISE_WINDOWS": ["w1b"]}, "NOISE comes from 1 window (w1b); it needs 2 or more"),
                                ({"NOISE_CONFOUND": "a download ran"}, "NOISE is confounded: a download ran"),
                                ({"NOISE_KEY": {**b.NOISE_KEY, "harness": ["abc"]}},
                                 "ctl - is outside NOISE's series: harness unrecorded or uncommitted")):
                saved = {k: getattr(b, k) for k in change}
                for k, v in change.items():
                    setattr(b, k, v)
                try:
                    out = run_compare(ledger, "1", "2", "3", "vs", "up")
                    self.assertIn("no verdict: " + why, out)
                    self.assertIn("VERDICT NONE: NOISE does not describe these runs", out)
                    self.assertNotIn("KEEP", out.splitlines()[-1])
                    if "NOISE_KEY" not in change:
                        self.assertIn("compare will give no verdict: " + why, printed(b.plan, "3%", "greedy"))
                finally:
                    for k, v in saved.items():
                        setattr(b, k, v)

    def test_series(self):
        """A row's series: the pack's and the binary's folders, the panel's efforts (from before rows recorded
        them, the panel's first ones) and the harness commit."""
        r = {"cfg": {"argv": ["/b/26.12.1-stock/mlx-serve", "--model", "/m/Qwen4-35B-A3B-8bit", "--port", "8002"]},
             "prov": {"harness": "b3b56a8f60f3"}}
        self.assertEqual(b.series(r), {k: v[0] for k, v in self.saved[1].items()})
        self.assertEqual(b.series({**r, "panel_effort": b.PANEL_EFFORTS}), b.series(r))
        self.assertIn("think=none", b.series({**r, "panel_effort": {**b.PANEL_EFFORTS, "think": "none"}})["effort"])
        self.assertEqual(b.series({**r, "panel_effort": "minimal"})["effort"], "panel=minimal")  # Inkling's rows
        self.assertIsNone(b.series({**r, "prov": {"harness": "b3b56a8f60f3", "harness_dirty": True}})["harness"])

    def test_harness_in_series(self):
        """A harness commit is in the series when the key names it or it descends from one the key names: main's
        later commits stay in; a branch's commit, an unrecorded one, or a dirty tree do not."""
        key = {**b.NOISE_KEY, "harness": ["b3b56a8f60f3", "56c32cc13ae6"]}
        saved = b.NOISE_KEY
        b.NOISE_KEY = key
        try:
            self.assertTrue(b.in_series("harness", "b3b56a8f60f3"))
            self.assertFalse(b.in_series("harness", None))
            if subprocess.run(["git", "-C", str(b.REPO), "cat-file", "-e", "1ec5a2e"], capture_output=True).returncode:
                self.skipTest("a shallow clone without main's history")
            self.assertTrue(b.in_series("harness", "1ec5a2e"))  # #18, after #12 on main
            self.assertFalse(b.in_series("harness", "8505f20"))  # #10, before #12
        finally:
            b.NOISE_KEY = saved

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

    def test_disk_and_gpu_faults(self):
        """IO_BUSY reads every disk's bytes read and written; GPU_FAULT, gpuEvent reports newer than the run's start.
        Both void a row."""
        s = ('  | |   "Statistics" = {"Bytes (Read)"=1000,"Operations (Write)"=5,"Bytes (Write)"=200}\n'
             '  | |   "Statistics" = {"Bytes (Read)"=30,"Bytes (Write)"=0}\n')
        self.assertEqual(b.disk_bytes(s), 1230)
        self.assertIsNone(b.disk_bytes(""))
        self.assertEqual(b.io_rate(0, 30_000_000, 1.0), 30.0)
        self.assertIsNone(b.io_rate(None, 30_000_000, 1.0))  # a failed first read is no huge rate
        self.assertIsNone(b.io_rate(30_000_000, None, 1.0))
        self.assertIsNone(b.io_rate(30_000_000, 1_000, 1.0))  # an ejected disk image is no negative rate
        cfg = {"argv": ["/b/x/mlx-serve"]}
        self.assertTrue(b.io_busy(30.0, cfg))
        self.assertFalse(b.io_busy(10.0, cfg))
        self.assertFalse(b.io_busy(None, cfg))
        self.assertFalse(b.io_busy(30.0, {"argv": ["/b/x/mlx-serve", "--prefix-cache-disk", "/c"]}))
        saved = b.DIAG
        with tempfile.TemporaryDirectory() as t:
            b.DIAG = Path(t)
            try:
                for name, age in (("gpuEvent-a.ips", 100), ("gpuEvent-b.ips", 0), ("other-c.ips", 0)):
                    (Path(t) / name).write_text("")
                    os.utime(Path(t) / name, (time.time() - age, time.time() - age))
                self.assertEqual(b.gpu_faults(time.time() - 50), ["gpuEvent-b.ips"])
                b.DIAG = Path(t) / "gone"
                self.assertEqual(b.gpu_faults(0), [])
            finally:
                b.DIAG = saved
        for f in ("IO_BUSY", "GPU_FAULT"):
            self.assertEqual(b.void(row("c", flags=[f])), f)

    def test_compare_needs_the_instrument(self):
        """A row's build without BENCH_OUT/instrument/BUILD.json beside the ledger gets VERDICT NONE; with it, the verdict
        and the build's A/A line."""
        both = ["greedy_med", "t1_med"]
        cfg = {"targets": both, "argv": ["/b/26.12.1-stock/mlx-serve"]}
        b.NOISE_KEY = {**b.NOISE_KEY, "engine": ["26.12.1-stock"]}  # the rows' build, inside the noise's series
        with tempfile.TemporaryDirectory() as t:
            ledger = Path(t) / "ledger.jsonl"
            ledger.write_text("".join(json.dumps(built(r, **cfg)) + "\n" for r in self.CTRL + self.UP))
            out = run_compare(ledger, "ctl", "vs", "up")
            self.assertIn("no verdict: no instrument check for 26.12.1-stock", out)
            self.assertTrue(out.rstrip().endswith("VERDICT NONE: a build has no instrument check"), out)
            write_instrument(t)
            out = run_compare(ledger, "ctl", "vs", "up")
            self.assertIn("instrument 26.12.1-stock (-): A/A KLD 0.00e+00 short", out)
            self.assertTrue(out.rstrip().endswith("VERDICT KEEP"), out)

    def test_different_text_gets_no_verdict(self):
        """Arms whose reasoning or generated length differs past the workload's bar time different work: compare
        says DIFFERENT TEXT, names the workload, and gives no KEEP. At the bar, or with neither arm reasoning, the
        rule runs as before."""
        req = lambda rc, n=384: [{"decode": 50.0, "n": n, "reasoning_chars": rc} for _ in range(6)]
        both = ["greedy_med", "t1_med"]
        same = [{**r, "greedy": req(1000)} for r in self.UP]
        ctrl = [{**r, "greedy": req(1000)} for r in self.CTRL]
        self.assertEqual(b.keep_rule(ctrl, same, both)[1], "KEEP")
        at_bar = [{**r, "greedy": req(1700)} for r in self.UP]
        self.assertEqual(b.keep_rule(ctrl, at_bar, both)[1], "KEEP")
        for cand, why in (([{**r, "greedy": req(0)} for r in self.UP], "greedy reasoning_chars: candidate median 0, "
                                                                          "control 1000, one is 0, over its 1.7x bar"),
                          ([{**r, "greedy": req(1701)} for r in self.UP], "1.701x, over its 1.7x bar"),
                          ([{**r, "greedy": req(1000, n=290)} for r in self.UP], "greedy n: candidate median 290, "
                                                                                 "control 384, 1.324x, over its 1.3x bar")):
            lines, verdict = b.keep_rule(ctrl, cand, both)
            self.assertTrue(verdict.startswith("DIFFERENT TEXT"), verdict)
            self.assertNotIn("KEEP", verdict)
            self.assertTrue(any(l.startswith("different text: ") and why in l for l in lines), lines)
        none = [{**r, "greedy": req(0)} for r in self.CTRL]
        self.assertEqual(b.keep_rule(none, [{**r, "greedy": req(0)} for r in self.UP], both)[1], "KEEP")
        self.assertEqual(b.text_differs(self.CTRL, self.UP), [])  # rows with no requests: nothing to compare
        one = [{**self.UP[0], "greedy": req(1740)}]  # an arm of one run reads against the wider one-run bars
        self.assertEqual(b.text_differs(ctrl, one), [])
        self.assertIn("over its 1.75x bar", b.text_differs(ctrl, [{**self.UP[0], "greedy": req(1760)}])[0])

    def test_void_rows(self):
        self.assertIsNone(b.void(row("c")))
        self.assertIn("BACKUP_RUNNING", b.void(row("c", flags=["BACKUP_RUNNING", "LOOP:edit"])))
        self.assertIn("load 11.8", b.void(row("busy", load=11.8)))

    def test_a_row_with_no_binary_gets_no_verdict(self):
        """A row that records no binary has no build to check the instrument of: compare gives VERDICT NONE."""
        with tempfile.TemporaryDirectory() as t:
            ledger = Path(t) / "ledger.jsonl"
            b.NOISE_KEY = {**b.NOISE_KEY, "engine": ["26.12.1-stock", None]}
            write_instrument(t)
            ledger.write_text("".join(json.dumps(built(r)) + "\n" for r in self.CTRL + self.UP[:1])
                              + json.dumps(self.UP[1]) + "\n")
            out = run_compare(ledger, "ctl", "vs", "up")
            self.assertIn("no verdict: no instrument check for up -: the row records no binary", out)
            self.assertTrue(out.rstrip().endswith("VERDICT NONE: a build has no instrument check"), out)
            for r, why in ((built(self.UP[1]) | {"cfg": {"argv": ["mlx-serve"]}}, "its binary is in no build folder"),
                           (built(self.UP[1]) | {"cfg": {"argv": [None]}}, "the row records no binary"),
                           (built(self.UP[1]) | {"prov": {}}, "the row records no sha256 of its binary")):
                ledger.write_text("".join(json.dumps(built(x)) + "\n" for x in self.CTRL + self.UP[:1])
                                  + json.dumps(r) + "\n")
                out = run_compare(ledger, "ctl", "vs", "up")
                self.assertIn(f"no verdict: no instrument check for up -: {why}", out)
                self.assertTrue(out.rstrip().endswith("VERDICT NONE: a build has no instrument check"), out)

    def test_compare_command(self):
        with tempfile.TemporaryDirectory() as t:
            ledger = Path(t) / "ledger.jsonl"
            b.NOISE_KEY = {**b.NOISE_KEY, "engine": ["26.12.1-stock"]}
            write_instrument(t)
            ledger.write_text("".join(json.dumps(built(r)) + "\n" for r in
                                      [self.CTRL[0], self.DOWN[0], self.CTRL[1], self.DOWN[1], self.CTRL[2],
                                       row("ctl", ["BACKUP_RUNNING"], greedy_med=40.0, t1_med=40.0)]))
            out = run_compare(ledger, "1", "3", "-2", "-1", "vs", "down")
            self.assertIn("row 6 ctl -: VOID, BACKUP_RUNNING", out)
            self.assertNotIn("seed:", out)
            self.assertIn("VERDICT CONFIRM: rerun t1_med", out)
            aimed = [built(x, targets=["t1_med"]) for x in self.DOWN]
            ledger.write_text(ledger.read_text() + "".join(json.dumps(x) + "\n" for x in aimed))
            out = run_compare(ledger, "1", "3", "5", "vs", "7", "8")
            self.assertIn("targets: t1_med", out)
            self.assertTrue(out.rstrip().endswith("VERDICT REJECT"), out)
            out = run_compare(ledger, "--effect", "1%", "1", "3", "vs", "down")
            self.assertIn("1% needs 10 an arm", out)
            (Path(t) / "seedcheck-control.jsonl").write_text(
                json.dumps({"gate": "seedcheck", "seed": 1234, "sha256": "x"}) + "\n" +
                json.dumps({"gate": "seedcheck", "name": "control", "t": "2026-11-30 10:00:00", "verdict": "honoured"}) + "\n")
            self.assertIn("can use the paired interval", run_compare(ledger, "1", "3", "vs", "down"))

    def test_plan(self):
        out = printed(b.plan, "3%", "thinkdef", "edit_chars_med")
        need = {l.split()[0]: int(l.split()[2]) for l in out.splitlines()[1:-1]}
        self.assertEqual(need, {"thinkdef_med": 8, "thinkdef_tot": 7, "edit_chars_med": 6})
        self.assertIn("8 runs an arm", out)
        self.assertEqual(b.runs_for("greedy_med", 0.03), b.MIN_RUNS)

    def test_noise_of(self):
        rows_ = [row("c", greedy_med=v) for v in (52.0, 53.0, 54.0)]
        self.assertEqual(b.noise_of(rows_), {"greedy_med": (round(1 / 53, 3), 3)})
        other = [{**row("d", greedy_med=v), "cfg": {"argv": ["/b/26.12.2-stock/mlx-serve"]}} for v in (63.0, 63.0, 63.0)]
        self.assertEqual(b.noise_of(rows_ + other), {"greedy_med": (round(math.sqrt(2 * (1 / 53) ** 2 / 4), 3), 6)})

    def test_noise_prints_the_replacement(self):
        """`bench.py noise` over control rows of two windows prints NOISE, its key and its windows to paste in. Rows
        of one window, or of none known, print no replacement."""
        with tempfile.TemporaryDirectory() as t:
            ledger = Path(t) / "ledger.jsonl"
            ledger.write_text("".join(json.dumps({**r, "window": w}) + "\n" for r, w in zip(self.CTRL, ("wa", None, None))))
            out = printed(b.noise, "--ledger", str(ledger), "1", "--window", "wb", "2", "3")
            self.assertIn("windows: wa, wb", out)
            lines = {l.split(" = ")[0]: json.loads(l.split(" = ", 1)[1]) for l in out.splitlines() if " = " in l}
            self.assertEqual(lines["NOISE"], {m: cv for m, (cv, _) in b.noise_of(self.CTRL).items()})
            self.assertEqual(lines["NOISE_KEY"], {k: [v] for k, v in b.series(self.CTRL[0]).items()})
            self.assertEqual(lines["NOISE_WINDOWS"], ["wa", "wb"])
            lone = {**row("new", greedy_med=60.0), "cfg": {"argv": ["/b/26.12.2-stock/mlx-serve"]}, "window": "wc"}
            with open(ledger, "a") as f:
                f.write(json.dumps(lone) + "\n")
            out = printed(b.noise, "--ledger", str(ledger), "1", "--window", "wb", "2", "3", "4")
            self.assertIn("left out, the only run of its setup: new -", out)
            self.assertIn("windows: wa, wb", out)
            self.assertEqual(json.loads(out.split("NOISE_KEY = ")[1].splitlines()[0])["engine"], [None])
            for argv, why in ((["1", "2", "3"], "2 row(s) record no window"), (["--window", "wa", "1", "2", "3"],
                                                                               "the rows come from 1 window")):
                out = printed(b.noise, "--ledger", str(ledger), *argv)
                self.assertIn("no replacement: " + why, out)
                self.assertNotIn("NOISE = ", out)

    def test_noise_rows_are_known(self):
        """Every metric has a row in the real table, measured here, the mechanism ones included, and no row names
        anything else."""
        self.assertEqual(set(self.saved[0]), {m for m, _ in b.METRICS})
        self.assertEqual(set(self.saved[1]), set(b.series({})))


if __name__ == "__main__":
    # serve() leaves its server's Popen and log file to the process's end, as a window does.
    warnings.simplefilter("ignore", ResourceWarning)
    unittest.main(verbosity=1)
