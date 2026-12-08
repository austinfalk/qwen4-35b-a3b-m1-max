#!/bin/sh
# Run every check CI runs on the tree and the commits. Run it before each commit.
# CI also scans the PR's title and body and requires its ## Tradeoffs section.
#
#     sh scripts/check.sh [BASE]
#
# With BASE (origin/main for a branch), it also checks the branch's commit messages
# and the files it changes against BASE.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1
rc=0
run() { "$@" || { printf 'FAIL: %s\n' "$*"; rc=1; }; }
# The scans read tracked files only, so an untracked new file passes here and fails in CI.
new=$(git ls-files --others --exclude-standard)
if [ -n "$new" ]; then
	printf 'FAIL: untracked, so not scanned: %s. git add them first.\n' "$(echo "$new" | tr '\n' ' ')"
	rc=1
fi
# shellcheck disable=SC2046 # one path a word: tracked paths have no spaces
run shellcheck -x -s sh $(git ls-files '*.sh')
run python3 bench/test_bench.py
run python3 scripts/test_refusals.py
run python3 scripts/test_refusal_judge.py
run python3 scripts/test_weight_diff.py
run python3 scripts/test_check_rules.py
run python3 scripts/test_default_model.py
run python3 scripts/test_pr_body.py
run sh scripts/check-public.sh
run sh scripts/check-rules.sh "$@"
if [ $# -gt 0 ]; then
	git log --format=%B "$1"..HEAD | sh scripts/check-public.sh --stdin || { echo 'FAIL: commit messages'; rc=1; }
fi
exit $rc
