#!/bin/sh
# Run every check CI runs on the tree and the commits: deep-mountain's
# scripts/check.sh, which runs shellcheck, every test_*.py, the public scan,
# the recipe check and this repo's scripts/check-*.sh. Run it before each
# commit. CI also scans the PR's title and body and requires its ## Tradeoffs
# section.
#
#     sh scripts/check.sh [BASE]
#
# With BASE (origin/main for a branch), it also checks the branch's commit
# messages and the files it changes against BASE.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1
[ -f deep-mountain/scripts/check.sh ] || { echo 'FAIL: deep-mountain is not checked out: git submodule update --init'; exit 1; }
exec sh deep-mountain/scripts/check.sh "$@"
