#!/bin/sh
# Fails unless the PR body on stdin has a "## Tradeoffs" section with text in
# it ("None" counts); HTML comments, such as the template's, do not.
#
#     printf '%s\n' "$PR_BODY" | sh scripts/check-tradeoffs.sh
awk '
{ sub(/\r$/, "") }
/^## Tradeoffs([[:space:]:]|$)/ { t = 1; found = 1; sub(/^## Tradeoffs[[:space:]:]*/, ""); if ($0 ~ /[^[:space:]]/) text = 1; next }
t && /^## / { t = 0 }
t {
	line = $0
	if (c) { if (i = index(line, "-->")) { line = substr(line, i + 3); c = 0 } else next }
	while (i = index(line, "<!--")) {
		rest = substr(line, i + 4)
		if (j = index(rest, "-->")) line = substr(line, 1, i - 1) substr(rest, j + 3)
		else { line = substr(line, 1, i - 1); c = 1 }
	}
	if (line ~ /[^[:space:]]/) text = 1
}
END {
	if (!found) { print "FAIL: the PR body has no \"## Tradeoffs\" section"; exit 1 }
	if (!text) { print "FAIL: the \"## Tradeoffs\" section is empty; write what the change costs, or \"None\""; exit 1 }
	print "ok   the PR body states its tradeoffs"
}'
