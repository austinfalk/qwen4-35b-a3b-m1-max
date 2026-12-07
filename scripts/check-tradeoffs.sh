#!/bin/sh
# Fails unless the PR body on stdin has a "## Tradeoffs" section with text in
# it ("None" counts), and every item of "## Verification" that says "pending"
# is repeated word for word in Tradeoffs: what is still to be checked is a cost
# the reader weighs, not a footnote. An item is compared without its list
# marker, checkbox, end punctuation and extra spaces, and with its wrapped
# lines joined; a Tradeoffs item that begins with it repeats it. "Nothing is
# pending" is not an item. HTML comments, such as the template's, and code
# blocks do not count.
#
#     printf '%s\n' "$PR_BODY" | sh scripts/check-tradeoffs.sh
awk '
function norm(s) {
	sub(/^[[:space:]]*([-*+]|[0-9]+[.)])[[:space:]]+/, "", s)
	sub(/^\[[ xX]\][[:space:]]+/, "", s)
	gsub(/[[:space:]]+/, " ", s)
	sub(/^ /, "", s)
	sub(/[ .;:,]+$/, "", s)
	return s
}
function close_item() {
	if (cur == "") return
	s = norm(cur)
	if (cursec == "t") trade[++nt] = s
	else if (tolower(s) ~ /(^|[^a-z])pending([^a-z]|$)/ && tolower(s) !~ /^(nothing|none|no item)( is| are)?( still)? pending$/) pending[++np] = s
	cur = ""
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
line ~ /^[[:space:]]*(```|~~~)/ { fence = !fence; next }
fence { next }
line ~ /^## / {
	close_item()
	sec = ""
	if (line ~ /^## Tradeoffs([[:space:]:]|$)/) { sec = "t"; found = 1; sub(/^## Tradeoffs[[:space:]:]*/, "", line) }
	else if (line ~ /^## Verification([[:space:]:]|$)/) { sec = "v"; sub(/^## Verification[[:space:]:]*/, "", line) }
	else next
}
sec == "" { next }
line !~ /[^[:space:]]/ { close_item(); next }
{
	if (sec == "t") text = 1
	if (cur != "" && line ~ /^[[:space:]]/ && line !~ /^[[:space:]]*([-*+]|[0-9]+[.)])[[:space:]]/) { cur = cur " " line; next }
	close_item()
	cur = line; cursec = sec
}
END {
	close_item()
	if (!found) { print "FAIL: the PR body has no \"## Tradeoffs\" section"; exit 1 }
	if (!text) { print "FAIL: the \"## Tradeoffs\" section is empty; write what the change costs, or \"None\""; exit 1 }
	for (k = 1; k <= np; k++) {
		ok = 0
		for (t = 1; t <= nt; t++) if (index(trade[t], pending[k]) == 1) ok = 1
		if (!ok) { print "FAIL: a pending item in Verification is not repeated word for word in Tradeoffs: " pending[k]; bad = 1 }
	}
	if (bad) exit 1
	print "ok   the PR body states its tradeoffs" (np ? ", its " np " pending item(s) among them" : "")
}'
