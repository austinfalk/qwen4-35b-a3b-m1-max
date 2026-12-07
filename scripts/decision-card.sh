#!/bin/sh
# What a PR leaves open, before anyone merges it: its "## Tradeoffs" section,
# then every line anywhere in its body that says pending, inferred, not
# measured, floor or provisional, each word for word. HTML comments are left
# out, as check-tradeoffs.sh leaves them out.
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
{
	sub(/\r$/, "")
	if (c) { if (i = index($0, "-->")) { $0 = substr($0, i + 3); c = 0 } else next }
	while (i = index($0, "<!--")) {
		rest = substr($0, i + 4)
		if (j = index(rest, "-->")) $0 = substr($0, 1, i - 1) substr(rest, j + 3)
		else { $0 = substr($0, 1, i - 1); c = 1 }
	}
}
/^[[:space:]]*(```|~~~)/ { fence = !fence }
/^## / && !fence { t = ($0 ~ /^## Tradeoffs([[:space:]:]|$)/) }
t { trade = trade $0 "\n" }
tolower($0) ~ /pending|inferred|not measured|floor|provisional/ { flagged = flagged $0 "\n"; n++ }
END {
	printf "%s", (trade == "" ? "## Tradeoffs\n(none: the body has no such section)\n" : trade)
	printf "\n## Pending, inferred, not measured, floor, provisional (%d)\n%s", n, flagged
}'
