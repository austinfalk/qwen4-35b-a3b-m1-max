#!/bin/sh
# Fail on a break of a repo rule that a pattern can catch.
#
#     sh scripts/check-rules.sh [BASE]
#
# In tracked shell scripts:
#   - an Authorization header reaches curl only through curl_hdr, on stdin,
#     so the key never shows on a command line
#   - no echo or printf prints the key, and the Hugging Face token is read
#     only into a curl_hdr header
#   - under scripts/, only lib.sh calls `launchctl bootout` or `bootstrap`:
#     the others use start_job and stop_job, which wait for the job to go
#   - a script that starts or restarts mlx-serve takes gpu_lock first, so it
#     cannot boot production under a bench window
# With BASE, the commits since BASE, once BASE holds the harness (the
# deep-mountain submodule):
#   - a move of the deep-mountain pointer does not ride with a change to what
#     the harness measures (patches/, bench/configs/, or recipe.json's engine,
#     weights or launch, which its launch_sha256 hashes)
#
# POSIX sh, and it sources nothing, so it also runs on Linux.
set -u
cd "$(git rev-parse --show-toplevel)" || exit 1

out=$(mktemp) || exit 1
trap 'rm -f "$out"' EXIT

fail() { printf 'FAIL %s\n' "$1" >>"$out"; }

# code FLAGS... -e PATTERN -- PATHS: `file:line:text` matches outside comment
# lines and outside this file, whose comments and patterns name what it bans.
code() { git grep -n -I "$@" ':!scripts/check-rules.sh' | grep -v -E '^[^:]+:[0-9]+:[[:space:]]*#'; }

code -e 'Authorization' -- '*.sh' | grep -v 'curl_hdr "Authorization' \
	| while IFS= read -r l; do fail "$l: send the header with curl_hdr"; done

# shellcheck disable=SC2016 # the pattern names shell variables, unexpanded
code -E -e '(^|[^A-Za-z0-9_])(echo|printf)[^|]*(\$KEY([^A-Za-z0-9_]|$)|\$\{KEY\}|\$\(key\)|\$\(head -1 "?\$\{?KEY_FILE)' -- '*.sh' \
	| while IFS= read -r l; do fail "$l: prints the API key"; done
# Only lib.sh's key() reads the key file; a redirect into it writes, not reads.
code -E -e '(^|[^A-Za-z0-9_])(cat|head|tail|less|more)[[:space:]]([^|>]*[[:space:]])?"?\$\{?KEY_FILE' -- '*.sh' ':!scripts/lib.sh' \
	| while IFS= read -r l; do fail "$l: reads the API key: use key() or curl_hdr from lib.sh"; done
# The Hugging Face token is read only into a curl_hdr header.
code -E -e '(cat|head|tail|less|more)[[:space:]]([^|>]*[[:space:]])?"?\$\{?HF_TOKEN_FILE' -- '*.sh' | grep -v 'curl_hdr "Authorization' \
	| while IFS= read -r l; do fail "$l: reads the Hugging Face token outside a curl_hdr header"; done

code -E -e '(^|[;&|({!]|\$\(|(then|do|else|if|until|while)[[:space:]])[[:space:]]*(/bin/)?launchctl[[:space:]]+(bootout|bootstrap)' -- 'scripts/*.sh' ':!scripts/lib.sh' \
	| while IFS= read -r l; do fail "$l: use start_job or stop_job from lib.sh"; done

for f in $(code -l -e 'MLX_SERVE_LABEL' -- 'scripts/*.sh' ':!scripts/lib.sh'); do
	code -E -e 'start_job|launchctl +(kickstart|bootstrap)' -- "$f" | grep -q . || continue
	code -E -e 'gpu_lock|mkdir[^#]*(window\.lock|LOCK)' -- "$f" | grep -q . || fail "$f: starts mlx-serve without gpu_lock"
done

# The change that adds the submodule brings the recipe with it.
scope=
if [ $# -gt 0 ] && git ls-tree "$1" -- deep-mountain | grep -q .; then
	scope=', harness PR scope'
	base=$(git merge-base "$1" HEAD) || exit 1
	changed=$(git diff --name-only "$base" HEAD) || exit 1
	measured=$(printf '%s\n' "$changed" | grep -E '^(patches/|bench/configs/)' | tr '\n' ' ')
	launch() { git show "$1:recipe.json" 2>/dev/null | grep '"launch_sha256"'; }
	[ "$(launch "$base")" = "$(launch HEAD)" ] || measured="${measured}recipe.json's engine, weights or launch"
	if printf '%s\n' "$changed" | grep -qx 'deep-mountain' && [ -n "$measured" ]; then
		fail "the harness (the deep-mountain pointer) moves with what it measures ($measured): open them as two PRs"
	fi
fi

if [ -s "$out" ]; then
	cat "$out"
	exit 1
fi
printf 'ok   rules: key handling, launchd helpers, GPU lock%s\n' "$scope"
