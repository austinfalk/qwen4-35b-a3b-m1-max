#!/bin/sh
# What a PR leaves open, before anyone merges it: its "## Tradeoffs" section,
# then every line anywhere in its body that says pending, inferred, not
# measured, floor or provisional, each word for word.
#
#     sh scripts/decision-card.sh PR     a PR number or URL, read with gh
#     sh scripts/decision-card.sh -      a PR body on stdin
set -eu
if [ $# -ne 1 ]; then
	echo "usage: sh scripts/decision-card.sh PR|-" >&2
	exit 2
fi
if [ "$1" = - ]; then
	body=$(cat)
else
	body=$(gh pr view "$1" --json body --jq .body)
fi
printf '%s\n' "$body" | awk '
{ sub(/\r$/, "") }
/^## / { t = ($0 ~ /^## Tradeoffs([[:space:]:]|$)/) }
t { trade = trade $0 "\n" }
tolower($0) ~ /pending|inferred|not measured|floor|provisional/ { flagged = flagged $0 "\n"; n++ }
END {
	printf "%s", (trade == "" ? "## Tradeoffs\n(none: the body has no such section)\n" : trade)
	printf "\n## Pending, inferred, not measured, floor, provisional (%d)\n%s", n, flagged
}'
