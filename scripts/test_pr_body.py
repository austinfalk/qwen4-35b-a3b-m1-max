#!/usr/bin/env python3
"""Tests for the PR body checks: check-tradeoffs.sh, which CI runs on every PR body, and decision-card.sh.

  python3 scripts/test_pr_body.py
"""
import subprocess, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sh(script, body, *args):
    r = subprocess.run(["sh", str(HERE / script), *args], input=body, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


BODY = """## Why
The window needs it.

## Tradeoffs
<!-- What this costs. -->
- Costs a minute.
- The 8-bit KV row is pending its second window.

## Verification
- [x] The tests pass.
- [ ] The 8-bit KV row is pending its second window.
"""


class Tradeoffs(unittest.TestCase):
    def test_states_its_tradeoffs(self):
        self.assertEqual(sh("check-tradeoffs.sh", "## Tradeoffs\nNone\n"), (0, "ok   the PR body states its tradeoffs\n"))
        self.assertEqual(sh("check-tradeoffs.sh", "## Tradeoffs: None\n")[0], 0)
        for body, why in (("## Why\nx\n", "no \"## Tradeoffs\""), ("## Tradeoffs\n<!-- a\nb -->\n\n## Verification\n", "is empty"),
                          ("## Tradeoffs\n## Verification\nNone\n", "is empty")):
            code, out = sh("check-tradeoffs.sh", body)
            self.assertEqual(code, 1, body)
            self.assertIn(why, out)

    def test_a_pending_item_is_a_tradeoff(self):
        """A pending line in Verification passes once Tradeoffs repeats it, list marker and checkbox aside."""
        code, out = sh("check-tradeoffs.sh", BODY)
        self.assertEqual((code, out), (0, "ok   the PR body states its tradeoffs, its 1 pending item(s) among them\n"))
        dropped = BODY.replace("- The 8-bit KV row is pending its second window.\n\n", "\n")
        code, out = sh("check-tradeoffs.sh", dropped)
        self.assertEqual(code, 1)
        self.assertIn("not repeated word for word in Tradeoffs: The 8-bit KV row is pending its second window\n", out)
        reworded = BODY.replace("- The 8-bit KV row is pending its second", "- The 8-bit KV row waits for its second")
        self.assertEqual(sh("check-tradeoffs.sh", reworded)[0], 1)

    def test_pending_counts_as_a_word_and_outside_comments_only(self):
        for line, code in (("- Pending: the long gates.", 1), ("- PENDING the long gates", 1),
                           ("- The suspending step passed.", 0), ("<!-- pending -->", 0), ("1. [ ] pending", 1)):
            body = f"## Tradeoffs\nNone\n\n## Verification\n{line}\n"
            self.assertEqual(sh("check-tradeoffs.sh", body)[0], code, line)

    def test_review_cases(self):
        """A short pending line is not repeated by a longer line that merely holds it; a Tradeoffs item that begins
        with it, its end punctuation aside, repeats it; a wrapped item and an inline comment read as one line;
        "Nothing is pending" is no item; a "## " line in a code block ends no section."""
        def check(trade, ver):
            return sh("check-tradeoffs.sh", f"## Tradeoffs\n{trade}\n\n## Verification\n{ver}\n")[0]
        self.assertEqual(check("- Some checks are still pending.", "- [ ] pending"), 1)
        self.assertEqual(check("- The row is pending its window; we accept that.", "- [ ] The row is pending its window."), 0)
        self.assertEqual(check("- The row is pending its second window.", "- [ ] The row is pending its\n  second window."), 0)
        self.assertEqual(check("- The row is pending its window.", "- The row <!-- x --> is pending its window."), 0)
        self.assertEqual(check("None", "- Nothing is pending."), 0)
        self.assertEqual(check("None", "```\n## Scope\n```\n- Pending: the gates."), 1)
        self.assertEqual(check("None", "```\n<!-- x\n```\n- Pending: the gates."), 1)
        self.assertEqual(check("- The row is pending its\nsecond window.", "- The row is pending its second window."), 0)
        self.assertEqual(check("None", "- No items are pending."), 0)

    def test_only_verification_is_read_for_pending(self):
        body = "## Tradeoffs\nNone\n\n## Scope\n- Pending upstream's fix.\n\n## Verification\n- The tests pass.\n"
        self.assertEqual(sh("check-tradeoffs.sh", body)[0], 0)


class DecisionCard(unittest.TestCase):
    def test_prints_tradeoffs_then_every_flagged_line(self):
        body = BODY + "## Blast Radius\nThe count is a floor: 30 of 100 read.\nInferred, not measured: the cost.\n"
        code, out = sh("decision-card.sh", body, "-")
        self.assertEqual(code, 0, out)
        trade, flagged = out.split("\n## Pending, inferred, not measured, floor, provisional (4)\n")
        self.assertEqual(trade, "## Tradeoffs\n\n- Costs a minute.\n"
                                "- The 8-bit KV row is pending its second window.\n\n")
        self.assertEqual(flagged.splitlines(), ["- The 8-bit KV row is pending its second window.",
                                                "- [ ] The 8-bit KV row is pending its second window.",
                                                "The count is a floor: 30 of 100 read.",
                                                "Inferred, not measured: the cost."])

    def test_says_when_there_is_no_tradeoffs_section(self):
        code, out = sh("decision-card.sh", "## Why\nProvisional bounds.\n", "-")
        self.assertEqual(code, 0)
        self.assertIn("(none: the body has no such section)", out)
        self.assertIn("(1)\nProvisional bounds.\n", out)

    def test_usage(self):
        self.assertEqual(sh("decision-card.sh", "")[0], 2)


if __name__ == "__main__":
    unittest.main(verbosity=1)
