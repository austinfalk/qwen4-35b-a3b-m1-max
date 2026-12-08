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
            "python": {"mlx": "~/v/bin/python"}, "panel": {"name": "p1", "efforts": {"think": "low"}},
            "watch": {"match": "fix", "hf": {"o/n": "d" * 40}}}
NOISE = {"source": "rows", "series": [{"key": {"model": ["P"], "harness": ["aaaaaaaaaaaa"]},
                                       "noise": {"greedy_med": 0.007}, "windows": ["w1"]}]}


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

    def test_the_recipe_outside_its_launch_may_change_beside_a_move(self):
        self.assertPasses(self.moved_with(lambda: self.edit("recipe.json", lambda r: r.update(evidence={"r": 1}))))

    def test_reformatted_files_with_the_same_values_pass_beside_a_move(self):
        """Minified, keys sorted: no value changes."""
        def minify():
            for path, obj in (("recipe.json", RECIPE), ("bench/settings.json", SETTINGS), ("bench/noise.json", NOISE)):
                self.json(path, obj, minified=True)
        self.assertPasses(self.moved_with(minify))

    def test_a_settings_change_fails_beside_a_move_but_where_files_are_does_not(self):
        self.assertMeasured(self.moved_with(lambda: self.edit("bench/settings.json",
                                                              lambda s: s["panel"]["efforts"].update(think="high"))),
                            "bench/settings.json")
        for key, value in (("bin", "~/b2/mlx-serve"), ("pack", "~/p2"), ("src", "~/src2"), ("reference", "~/r"),
                           ("python", {"mlx": "~/v2/bin/python"}), ("watch", {"match": "fix", "hf": {}})):
            with self.subTest(key=key):
                self.fresh()
                self.assertPasses(self.moved_with(lambda: self.edit("bench/settings.json",
                                                                    lambda s: s.update({key: value}))))

    def test_a_noise_change_fails_beside_a_move_but_an_appended_harness_does_not(self):
        harness = lambda n: n["series"][0]["key"]["harness"]
        self.assertPasses(self.moved_with(lambda: self.edit("bench/noise.json",
                                                            lambda n: harness(n).append("bbbbbbbbbbbb"))))
        for what, change in (("a value", lambda n: n["series"][0]["noise"].update(greedy_med=0.006)),
                             ("a replaced harness", lambda n: harness(n).__setitem__(0, "bbbbbbbbbbbb")),
                             ("a dropped harness", lambda n: harness(n).clear()),
                             ("a new series", lambda n: n["series"].append({"key": {}, "noise": {"t1_med": 0.01}}))):
            with self.subTest(change=what):
                self.fresh()
                self.assertMeasured(self.moved_with(lambda: self.edit("bench/noise.json", change)), "bench/noise.json")

    def test_a_file_it_cannot_read_fails_beside_a_move(self):
        rc, out = self.moved_with(lambda: self.write("bench/noise.json", "{"))
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL harness PR scope: cannot compare what the harness measures: JSONDecodeError", out)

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

    def test_without_python3_it_fails(self):
        """On a PATH that has what the script runs but python3, even a branch that moves nothing fails."""
        self.branch(OLD)
        self.commit(OLD)
        bin_ = self.repo / ".bin"
        bin_.mkdir()
        for tool in ("git", "mktemp", "rm", "grep", "cat"):
            (bin_ / tool).symlink_to(shutil.which(tool))
        rc, out = self.rules(env=dict(os.environ, PATH=str(bin_)))
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL harness PR scope: python3 is missing", out)


if __name__ == "__main__":
    unittest.main()
