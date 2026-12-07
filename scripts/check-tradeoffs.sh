#!/bin/sh
# Fails unless the PR body on stdin has a "## Tradeoffs" section with text in
# it ("None" counts), and every line of "## Verification" that says "pending"
# is repeated word for word in Tradeoffs: what is still to be checked is a cost
# the reader weighs, not a footnote. A line is compared without its list marker
# and checkbox. HTML comments, such as the template's, do not count.
#
#     printf '%s\n' "$PR_BODY" | sh scripts/check-tradeoffs.sh
awk '
function item(s) {
	sub(/^[[:space:]]*([-*+]|[0-9]+[.)])[[:space:]]+/, "", s)
	sub(/^\[[ xX]\][[:space:]]+/, "", s)
	sub(/[[:space:]]+$/, "", s)
	return s
}
{
	sub(/\r$/, "")
	line = $0
	if (c) { if (i = index(line, "-->")) { line = substr(line, i + 3); c = 0 } else next }
	while (i = index(line, "<!--")) {
		rest = substr(line, i + 4)
		if (j = index(rest, "-->")) line = substr(line, 1, i - 1) substr(rest, j + 3)
		else { line = substr(line, 1, i - 1); c = 1 }
	}
}
line ~ /^## / {
	sec = ""
	if (line ~ /^## Tradeoffs([[:space:]:]|$)/) { sec = "t"; found = 1; sub(/^## Tradeoffs[[:space:]:]*/, "", line) }
	else if (line ~ /^## Verification([[:space:]:]|$)/) { sec = "v"; sub(/^## Verification[[:space:]:]*/, "", line) }
	else next
}
sec == "t" && line ~ /[^[:space:]]/ { text = 1; trade = trade "\n" item(line) }
sec == "v" && tolower(line) ~ /(^|[^a-z])pending([^a-z]|$)/ { pending[++np] = item(line) }
END {
	if (!found) { print "FAIL: the PR body has no \"## Tradeoffs\" section"; exit 1 }
	if (!text) { print "FAIL: the \"## Tradeoffs\" section is empty; write what the change costs, or \"None\""; exit 1 }
	for (k = 1; k <= np; k++) if (!index(trade, pending[k])) {
		print "FAIL: a pending item in Verification is not repeated word for word in Tradeoffs: " pending[k]
		bad = 1
	}
	if (bad) exit 1
	print "ok   the PR body states its tradeoffs" (np ? ", its " np " pending item(s) among them" : "")
}'
