#!/usr/bin/env python3
"""check-rules.sh's scope rule: a branch that moves the deep-mountain pointer (the harness) does not also change what
the harness measures. Each case commits a branch in a scratch repo that holds the rule's script, a recipe.json, its
settings and noise files and a config, and runs the script against its base. Standard library and git only:

  python3 scripts/test_check_rules.py
"""
import json, os, shutil, subprocess, tempfile, unittest
from pathlib import Path

RULES = Path(__file__).resolve().parent / "check-rules.sh"
OLD, NEW = "1" * 40, "2" * 40  # two deep-mountain commits, as the gitlink records them
RECIPE = {"engine": {"name": "mlx-serve", "tag": "v1", "patches": []},
          "weights": {"pack": {"id": "P", "manifest_sha256": "c" * 64}},
          "launch": {"args": {}, "env": {}}, "launch_sha256": "a" * 64,
          "bench": {"series": "s", "noise": "bench/noise.json", "settings": "bench/settings.json"}, "evidence": None}
SETTINGS = {"model": "m", "port": 8002, "bin": "~/b/mlx-serve", "pack": "~/p", "src": "~/src", "reference": None,
            "python": {"mlx": "~/v/bin/python"},
            "panel": {"name": "p1", "efforts": {"think": "low"}, "edits": {"files": [["a.py", "old", "new"]]}},
            "watch": {"match": "fix", "hf": {"o/n": "d" * 40}}}
NOISE = {"source": "rows", "series": [{"key": {"model": ["P"], "harness": ["aaaaaaaaaaaa"]},
                                       "noise": {"greedy_med": 0.007}, "windows": ["w1"]},
                                      {"key": {"model": ["P"]}, "noise": {"t1_med": 0.014}, "windows": ["w2"]}]}


class Scope(unittest.TestCase):
    def setUp(self):
        self.fresh()

    def fresh(self, gitmodules=""):
        """A new scratch repo, uncommitted: the rule's script, the control, a recipe with its settings and noise, and
        .gitmodules with the given lines added to its entry."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.git("init", "-q", "-b", "main")
        self.write("scripts/check-rules.sh", RULES.read_text())
        self.write(".gitmodules", '[submodule "deep-mountain"]\n\tpath = deep-mountain\n'
                                  f"\turl = https://example.invalid/dm.git\n{gitmodules}")
        self.write("bench/configs/control.json", "{}\n")
        for path, obj in (("recipe.json", RECIPE), ("bench/settings.json", SETTINGS), ("bench/noise.json", NOISE)):
            self.json(path, obj)

    def git(self, *args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=self.repo,
                              check=True, capture_output=True, text=True)

    def write(self, path, text):
        p = self.repo / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def json(self, path, obj, minified=False):
        self.write(path, json.dumps(obj, sort_keys=True, separators=(",", ":")) if minified
                   else json.dumps(obj, indent=2) + "\n")

    def edit(self, path, change):
        """Rewrites a JSON file of the scratch repo with change(obj) applied to it in place."""
        obj = json.loads((self.repo / path).read_text())
        change(obj)
        self.json(path, obj)

    def commit(self, pointer=None):
        """Commits the files, and the deep-mountain gitlink at pointer when given."""
        self.git("add", "-A", "--", ".", ":!deep-mountain")
        if pointer:
            self.git("update-index", "--add", "--cacheinfo", f"160000,{pointer},deep-mountain")
        self.git("commit", "-q", "--allow-empty", "-m", "c")

    def branch(self, base_pointer):
        """The base commit on main, with the pointer when given, and a branch from it."""
        self.commit(base_pointer)
        self.git("checkout", "-q", "-b", "pr")

    def rules(self, base="main", env=None):
        r = subprocess.run([shutil.which("sh"), "scripts/check-rules.sh", base], cwd=self.repo, capture_output=True,
                           text=True, env=env)
        return r.returncode, r.stdout + r.stderr

    def moved_with(self, change):
        """rules() on a branch that moves the pointer and makes change() to the scratch repo's files."""
        self.branch(OLD)
        change()
        self.commit(NEW)
        return self.rules()

    def assertPasses(self, result):
        rc, out = result
        self.assertEqual(rc, 0, out)
        self.assertIn("harness PR scope", out)

    def assertMeasured(self, result, what):
        rc, out = result
        self.assertEqual(rc, 1, out)
        self.assertIn(f"deep-mountain pointer) moves with what it measures ({what}):", out)

    def test_the_pr_that_adds_the_submodule_is_exempt(self):
        self.branch(None)
        self.write("bench/configs/control.json", '{"set": {"--kv-quant": "8"}}\n')
        self.edit("recipe.json", lambda r: r["launch"]["args"].update({"--kv-quant": "8"}))
        self.commit(NEW)
        rc, out = self.rules()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("harness PR scope", out)

    def test_a_pointer_move_with_a_config_or_patch_fails(self):
        for path in ("bench/configs/control.json", "bench/configs/kv8.json", "patches/fix.patch"):
            with self.subTest(path=path):
                self.fresh()
                self.assertMeasured(self.moved_with(lambda: self.write(path, '{"set": {"--kv-quant": "8"}}\n')),
                                    path.rsplit("/", 1)[0] + "/")

    def test_a_pointer_move_with_a_new_engine_weights_or_launch_fails(self):
        """By value, with launch_sha256 left as it was."""
        for part, change in (("engine", lambda e: e.update(tag="v2")), ("weights", lambda w: w["pack"].update(id="Q")),
                             ("launch", lambda l: l["env"].update(MLX_SERVE_X="1"))):
            with self.subTest(part=part):
                self.fresh()
                self.assertMeasured(self.moved_with(lambda: self.edit("recipe.json", lambda r: change(r[part]))),
                                    "recipe.json's engine, weights or launch")

    def test_a_pointer_move_alone_passes(self):
        """The noise holds a series with no harness key, which a move must not read as changed."""
        self.assertPasses(self.moved_with(lambda: None))

    def test_the_recipe_outside_its_launch_may_change_beside_a_move(self):
        self.assertPasses(self.moved_with(lambda: self.edit("recipe.json", lambda r: r.update(evidence={"r": 1}))))

    def test_reformatted_files_with_the_same_values_pass_beside_a_move(self):
        """Minified, keys sorted: no value changes."""
        def minify():
            for path, obj in (("recipe.json", RECIPE), ("bench/settings.json", SETTINGS), ("bench/noise.json", NOISE)):
                self.json(path, obj, minified=True)
        self.assertPasses(self.moved_with(minify))

    def test_settings_beside_a_move(self):
        """A key new at HEAD (a harness's opt-in setting) and where the files are pass; a changed or removed value
        fails, even one that measures nothing (the port, the model), and so does a list that grows or shrinks."""
        passes = [("a new key", lambda s: s.update(new_gate={"bound": 1})),
                  ("a new nested key", lambda s: s["panel"]["efforts"].update(depth="none"))]
        passes += [(key, lambda s, key=key, value=value: s.update({key: value})) for key, value in (
            ("bin", "~/b2/mlx-serve"), ("pack", "~/p2"), ("src", "~/src2"), ("reference", "~/r"),
            ("python", {"mlx": "~/v2/bin/python"}), ("watch", {"match": "fix", "hf": {}}))]
        fails = [("a changed value", lambda s: s["panel"]["efforts"].update(think="high")),
                 ("a removed nested key", lambda s: s["panel"]["efforts"].pop("think")),
                 ("a removed key", lambda s: s.pop("panel")),
                 ("a list grown", lambda s: s["panel"]["edits"]["files"].append(["b.py", "old", "new"])),
                 ("a list shrunk", lambda s: s["panel"]["edits"]["files"].clear()),
                 ("the port", lambda s: s.update(port=8003)),
                 ("the model", lambda s: s.update(model="m2"))]
        for what, change in passes:
            with self.subTest(change=what):
                self.fresh()
                self.assertPasses(self.moved_with(lambda: self.edit("bench/settings.json", change)))
        for what, change in fails:
            with self.subTest(change=what):
                self.fresh()
                self.assertMeasured(self.moved_with(lambda: self.edit("bench/settings.json", change)),
                                    "bench/settings.json")

    def test_a_settings_list_that_gains_an_item_fails_beside_a_move(self):
        """Settings may gain keys, but a list is a value: gates.graded with a third effort is a change."""
        self.edit("bench/settings.json", lambda s: s.update(gates={"graded": ["none", "medium"]}))
        self.assertMeasured(self.moved_with(lambda: self.edit("bench/settings.json",
                                                              lambda s: s["gates"]["graded"].append("high"))),
                            "bench/settings.json")

    def test_a_noise_change_fails_beside_a_move_but_the_new_pointer_appended_does_not(self):
        """A pointer move may append its own commit, 7 to 40 hex digits of it, to a series' harness: nothing else,
        or it would widen the series to rows of another harness. Any other change fails: a new, changed or removed
        metric, a new key dimension, or the source text."""
        harness = lambda n: n["series"][0]["key"]["harness"]
        for commit in (NEW[:7], NEW[:12], NEW):
            with self.subTest(append=commit):
                self.fresh()
                self.assertPasses(self.moved_with(lambda: self.edit("bench/noise.json",
                                                                    lambda n: harness(n).append(commit))))
        with self.subTest(change="an empty harness removed"):
            self.fresh()
            self.edit("bench/noise.json", lambda n: harness(n).clear())
            self.assertMeasured(self.moved_with(lambda: self.edit("bench/noise.json",
                                                                  lambda n: n["series"][0]["key"].pop("harness"))),
                                "bench/noise.json")
        for what, change in (("a value", lambda n: n["series"][0]["noise"].update(greedy_med=0.006)),
                             ("a new metric", lambda n: n["series"][1]["noise"].update(t1_tot=0.01)),
                             ("a removed metric", lambda n: n["series"][1]["noise"].pop("t1_med")),
                             ("a new key dimension", lambda n: n["series"][0]["key"].update(harness_also=[NEW[:12]])),
                             ("reordered series", lambda n: n["series"].reverse()),
                             ("a keyless series that gains the new pointer", lambda n: n["series"][1]["key"].update(
                                 harness=[NEW[:7]])),
                             ("a key that gains an effort", lambda n: n["series"][1]["key"].update(effort=["low"])),
                             ("the source text", lambda n: n.update(source="other rows")),
                             ("an unrelated commit appended", lambda n: harness(n).append("0000000")),
                             ("6 digits of the new pointer appended", lambda n: harness(n).append(NEW[:6])),
                             ("a replaced harness", lambda n: harness(n).__setitem__(0, NEW[:12])),
                             ("a dropped harness", lambda n: harness(n).clear()),
                             ("a new series", lambda n: n["series"].append({"key": {}, "noise": {"t1_med": 0.01}}))):
            with self.subTest(change=what):
                self.fresh()
                self.assertMeasured(self.moved_with(lambda: self.edit("bench/noise.json", change)), "bench/noise.json")

    def test_a_file_it_cannot_read_fails_beside_a_move(self):
        rc, out = self.moved_with(lambda: self.write("bench/noise.json", "{"))
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL harness PR scope: cannot compare what the harness measures: JSONDecodeError", out)

    def test_a_named_file_the_tree_does_not_hold_fails_beside_a_move(self):
        """A settings or noise path inside the submodule, or missing, would read as no file and hide every change:
        named so by the branch (HEAD) or already at the base."""
        for k, path in (("settings", "deep-mountain/bench/settings.json"), ("noise", "bench/missing.json")):
            for at_base in (False, True):
                with self.subTest(**{k: path}, at_base=at_base):
                    self.fresh()
                    repoint = lambda: self.edit("recipe.json", lambda r: r["bench"].update({k: path}))
                    if at_base:
                        repoint()
                    self.branch(OLD)
                    base = self.git("rev-parse", "HEAD").stdout[:12]
                    repoint()
                    self.commit(NEW)
                    rc, out = self.rules()
                    self.assertEqual(rc, 1, out)
                    self.assertIn("FAIL harness PR scope: cannot compare what the harness measures: LookupError: "
                                  f"recipe.json at {base if at_base else 'HEAD'} names bench.{k} '{path}', which that "
                                  "commit's tree does not hold", out)

    def test_a_recipe_new_beside_a_move_reads_as_measured(self):
        """A base with the pointer but no recipe yet holds no settings or noise; the new recipe is what changed."""
        for f in ("recipe.json", "bench/settings.json", "bench/noise.json"):
            (self.repo / f).unlink()
        self.branch(OLD)
        for path, obj in (("recipe.json", RECIPE), ("bench/settings.json", SETTINGS), ("bench/noise.json", NOISE)):
            self.json(path, obj)
        self.commit(NEW)
        self.assertMeasured(self.rules(), "recipe.json's engine, weights or launch, bench/settings.json, bench/noise.json")

    def test_ignored_submodules_still_show_the_move(self):
        """submodule.*.ignore in .gitmodules and diff.ignoreSubmodules hide a gitlink from git diff, not from the rule."""
        for gitmodules, config in (("\tignore = all\n", False), ("", True), ("\tignore = all\n", True)):
            with self.subTest(gitmodules=gitmodules.strip(), config=config):
                self.fresh(gitmodules)
                if config:
                    self.git("config", "diff.ignoreSubmodules", "all")
                self.assertMeasured(self.moved_with(lambda: self.write("bench/configs/control.json", '{"set": 1}\n')),
                                    "bench/configs/")

    def test_what_main_gained_after_the_fork_is_not_the_branch(self):
        """The branch is judged from its merge-base, not from main as it stands."""
        for main_change, pr_change, pointers in (
                ("bench/configs/control.json", None, (OLD, NEW)),  # main changed a config; the branch moves the pointer
                (None, "bench/configs/control.json", (NEW, OLD))):  # main moved the pointer; the branch changes a config
            with self.subTest(main=main_change, pr=pr_change):
                self.fresh()
                self.branch(OLD)
                self.git("checkout", "-q", "main")
                if main_change:
                    self.write(main_change, '{"set": 1}\n')
                self.commit(pointers[0])
                self.git("checkout", "-q", "pr")
                if pr_change:
                    self.write(pr_change, '{"set": 2}\n')
                self.commit(pointers[1])
                self.assertPasses(self.rules())

    def test_what_it_measures_may_change_without_a_move(self):
        self.branch(OLD)
        self.write("bench/configs/control.json", '{"set": {"--kv-quant": "8"}}\n')
        self.edit("recipe.json", lambda r: r["launch"]["args"].update({"--kv-quant": "8"}))
        self.commit(OLD)
        self.assertPasses(self.rules())

    def test_a_pin_bump_passes(self):
        """A new patch and the bin it builds, under the same pointer."""
        self.branch(OLD)
        self.write("patches/fix.patch", "x\n")
        self.edit("bench/settings.json", lambda s: s.update(bin="~/b2/mlx-serve"))
        self.commit(OLD)
        self.assertPasses(self.rules())

    def test_a_bad_base_fails(self):
        self.branch(OLD)
        self.commit(NEW)
        for base in ("no-such-branch", self.git("rev-parse", "HEAD^{tree}").stdout.strip()):
            with self.subTest(base=base):
                rc, out = self.rules(base)
                self.assertEqual(rc, 1, out)
                self.assertIn(f"FAIL harness PR scope: BASE {base} is not a commit", out)

    def test_a_base_with_no_common_commit_fails(self):
        self.commit(OLD)
        self.git("checkout", "-q", "--orphan", "other")
        self.commit(NEW)
        rc, out = self.rules("main")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL harness PR scope: main and HEAD have no merge-base", out)

    def path_without_python3(self):
        """A PATH, in a folder outside the scratch repo, with what the script runs but python3."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        bin_ = Path(tmp.name)
        for tool in ("git", "mktemp", "rm", "grep", "cat"):
            (bin_ / tool).symlink_to(shutil.which(tool))
        return bin_

    def test_without_python3_it_fails(self):
        """Even a branch that moves nothing."""
        self.branch(OLD)
        self.commit(OLD)
        rc, out = self.rules(env=dict(os.environ, PATH=str(self.path_without_python3())))
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL harness PR scope: python3 is missing", out)

    def test_a_python3_that_exits_127_fails_with_a_reason(self):
        """First on a full PATH, as a broken python3 install would be."""
        bin_ = self.path_without_python3()
        (bin_ / "python3").write_text("#!/bin/sh\nexit 127\n")
        (bin_ / "python3").chmod(0o755)
        self.branch(OLD)
        self.commit(NEW)
        rc, out = self.rules(env=dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}"))
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL harness PR scope: python3 failed with status 127; its error is above", out)

    def test_a_python3_that_fails_silently_fails_with_a_reason(self):
        bin_ = self.path_without_python3()
        (bin_ / "python3").write_text("#!/bin/sh\nexit 3\n")
        (bin_ / "python3").chmod(0o755)
        self.branch(OLD)
        self.commit(NEW)
        rc, out = self.rules(env=dict(os.environ, PATH=str(bin_)))
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL harness PR scope: python3 failed with status 3; its error is above", out)


if __name__ == "__main__":
    unittest.main()
