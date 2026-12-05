#!/bin/sh
# Each pinned source's newest revision against its pin, then mlx-serve's
# commits since the pinned one that name Qwen4, MTP, M1, sampling or a fix.
# It reads public APIs and changes nothing.
#
#   sh bench/watch.sh
#
# A line marked NEW is a candidate to measure. Needs gh and curl.
set -u
R=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/pins.sh
. "$R/scripts/pins.sh"

# line NAME PINNED LATEST [NOTE]. Two commit hashes match on a common prefix.
line() {
	if [ -z "$3" ]; then
		state='??? '
	elif [ "$2" = "$3" ]; then
		state='    '
	else
		state='NEW '
		case $2$3 in
		*[!0-9a-f]*) ;;
		*) case $2 in "$3"*) state='    ' ;; esac; case $3 in "$2"*) state='    ' ;; esac ;;
		esac
	fi
	printf '%s%-52s pinned %-12.12s latest %-12.12s %s\n' "$state" "$1" "$2" "$3" "${4:-}"
}
hf_line() {  # REPO PINNED-REVISION: the repo's current revision against the pin
	got=$(curl -fsS -m 30 "https://huggingface.co/api/models/$1" 2>/dev/null \
		| python3 -c 'import json, sys; j = json.load(sys.stdin); print(j["sha"], j.get("lastModified", ""))' 2>/dev/null)
	line "$1" "$2" "${got%% *}" "${got#* }"
}
files_line() {  # REPO PINNED-REVISION LIST: how many of LIST's files differ between the pin and main
	n=$(for rev in "$2" main; do
		curl -fsS -m 30 "https://huggingface.co/api/models/$1/revision/$rev?blobs=true" 2>/dev/null | python3 -c '
import json, sys
want = {l.split()[2] for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")}
for e in json.load(sys.stdin)["siblings"]:
    if e["rfilename"] in want:
        print(e["rfilename"], (e.get("lfs") or {}).get("sha256") or e.get("blobId"))
' "$3" 2>/dev/null | sort
	done | sort | uniq -u | awk '{print $1}' | sort -u | wc -l | tr -d ' ')
	got=$(awk '!/^#/ && NF {n++} END {print n}' "$3")
	printf '%s%-52s %s of %s downloaded files changed\n' "$([ "$n" = 0 ] && echo '    ' || echo 'NEW ')" "  its files" "$n" "$got"
}
# A new revision counts only if a file scripts/fetch.sh downloads changed.
hf_line "$LLM_SOURCE_REPO" "$LLM_SOURCE_REVISION"
files_line "$LLM_SOURCE_REPO" "$LLM_SOURCE_REVISION" "$R/config/model-source.sha256"
hf_line "$ADAPTER_OU_REPO" "$ADAPTER_OU_REVISION"
files_line "$ADAPTER_OU_REPO" "$ADAPTER_OU_REVISION" "$R/config/adapter-openuncensored.sha256"
hf_line "$ADAPTER_OU_EDIT_REPO" "$ADAPTER_OU_EDIT_REVISION"
files_line "$ADAPTER_OU_EDIT_REPO" "$ADAPTER_OU_EDIT_REVISION" "$R/config/adapter-openuncensored-edit.sha256"
hf_line "$ADAPTER_EG_REPO" "$ADAPTER_EG_REVISION"
files_line "$ADAPTER_EG_REPO" "$ADAPTER_EG_REVISION" "$R/config/adapter-electroglyph.sha256"

tag=$(gh release list -R ddalcu/mlx-serve -L 1 --json tagName --jq '.[0].tagName' 2>/dev/null)
line "ddalcu/mlx-serve release" "$MLX_SERVE_TAG" "$tag"

echo
echo "mlx-serve main since ${MLX_SERVE_COMMIT%"${MLX_SERVE_COMMIT#????????}"}, commits that name qwen4, mtp, m1, sampl or fix:"
gh api "repos/ddalcu/mlx-serve/compare/$MLX_SERVE_COMMIT...main" \
	--jq '"\(.ahead_by) commits ahead of the pin in all", (.commits[] | "\(.sha[:8]) \(.commit.committer.date[:10]) \(.commit.message | split("\n")[0])")' \
	| awk 'NR == 1 || tolower($0) ~ /qwen4|mtp|m1|sampl|fix/ { print "  " $0 }'
