#!/usr/bin/env python3
"""check-rules.sh's scope rule: a branch that moves the deep-mountain pointer (the harness) does not also change what
the harness measures. Each case commits a branch in a scratch repo that holds the rule's script, a recipe.json and a
config, and runs the script against its base. Standard library and git only:

  python3 scripts/test_check_rules.py
"""
import json, subprocess, tempfile, unittest
from pathlib import Path

RULES = Path(__file__).resolve().parent / "check-rules.sh"
OLD, NEW = "1" * 40, "2" * 40  # two deep-mountain commits, as the gitlink records them


class Scope(unittest.TestCase):
    def setUp(self):
        self.fresh()

    def fresh(self):
        """A new scratch repo, uncommitted: the rule's script, the control and a recipe."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.git("init", "-q", "-b", "main")
        self.write("scripts/check-rules.sh", RULES.read_text())
        self.write("bench/configs/control.json", "{}\n")
        self.recipe("a" * 64)

    def git(self, *args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=self.repo,
                              check=True, capture_output=True, text=True)

    def write(self, path, text):
        p = self.repo / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def recipe(self, launch, evidence=None):
        self.write("recipe.json", json.dumps({"launch_sha256": launch, "evidence": evidence}, indent=2) + "\n")

    def commit(self, pointer=None):
        """Commits the files, and the deep-mountain gitlink at pointer when given."""
        self.git("add", "-A", "--", ".", ":!deep-mountain")
        if pointer:
            self.git("update-index", "--add", "--cacheinfo", f"160000,{pointer},deep-mountain")
        self.git("commit", "-q", "-m", "c")

    def branch(self, base_pointer):
        """The base commit on main, with the pointer when given, and a branch from it."""
        self.commit(base_pointer)
        self.git("checkout", "-q", "-b", "pr")

    def rules(self):
        r = subprocess.run(["sh", "scripts/check-rules.sh", "main"], cwd=self.repo, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def test_the_pr_that_adds_the_submodule_is_exempt(self):
        self.branch(None)
        self.write("bench/configs/control.json", '{"set": {"--kv-quant": "8"}}\n')
        self.recipe("b" * 64)
        self.commit(NEW)
        rc, out = self.rules()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("harness PR scope", out)

    def test_a_pointer_move_with_a_config_or_patch_fails(self):
        for path in ("bench/configs/control.json", "bench/configs/kv8.json", "patches/fix.patch"):
            with self.subTest(path=path):
                self.fresh()
                self.branch(OLD)
                self.write(path, '{"set": {"--kv-quant": "8"}}\n')
                self.commit(NEW)
                rc, out = self.rules()
                self.assertEqual(rc, 1, out)
                self.assertIn(f"deep-mountain pointer) moves with what it measures ({path} ", out)

    def test_a_pointer_move_with_a_new_launch_fails(self):
        self.branch(OLD)
        self.recipe("b" * 64)
        self.commit(NEW)
        rc, out = self.rules()
        self.assertEqual(rc, 1, out)
        self.assertIn("recipe.json's engine, weights or launch", out)

    def test_a_pointer_move_alone_passes(self):
        """The recipe may change outside its launch (its evidence, say) beside the move."""
        self.branch(OLD)
        self.recipe("a" * 64, evidence={"release": "r1"})
        self.commit(NEW)
        rc, out = self.rules()
        self.assertEqual(rc, 0, out)
        self.assertIn("harness PR scope", out)

    def test_what_it_measures_may_change_without_a_move(self):
        self.branch(OLD)
        self.write("bench/configs/control.json", '{"set": {"--kv-quant": "8"}}\n')
        self.recipe("b" * 64)
        self.commit(OLD)
        rc, out = self.rules()
        self.assertEqual(rc, 0, out)
        self.assertIn("harness PR scope", out)


if __name__ == "__main__":
    unittest.main()
