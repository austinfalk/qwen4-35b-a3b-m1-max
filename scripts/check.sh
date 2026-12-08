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
# The checks are deep-mountain's at the commit this repo records: a submodule
# at another commit, in a conflict or with local edits or new files would run
# another's, and one not checked out (status -) has no files.
case $(git submodule status deep-mountain 2>/dev/null) in
+*) echo 'FAIL: deep-mountain is checked out at another commit than this repo records: git submodule update, or git add deep-mountain to record the one it is at'; exit 1 ;;
U*) echo 'FAIL: deep-mountain has a merge conflict: settle the pointer, then git submodule update'; exit 1 ;;
esac
[ -f deep-mountain/scripts/check.sh ] || { echo 'FAIL: deep-mountain is not checked out: git submodule update --init'; exit 1; }
# Local edits or new files in the submodule would run checks no commit holds.
if ! git -C deep-mountain diff --quiet HEAD || [ -n "$(git -C deep-mountain ls-files --others --exclude-standard)" ]; then
	echo 'FAIL: deep-mountain has local changes, so its checks are not the recorded ones: commit them in deep-mountain, or set them aside with git -C deep-mountain stash -u'
	exit 1
fi
exec sh deep-mountain/scripts/check.sh "$@"
