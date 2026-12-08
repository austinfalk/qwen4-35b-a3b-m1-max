#!/bin/sh
# Fail on a break of a repo rule that a pattern can catch.
#
#     sh scripts/check-rules.sh [BASE]
#
# In this repo's tracked shell scripts, all in scripts/ (git grep does not
# enter the deep-mountain submodule: deep-mountain lints the harness in its
# own CI):
#   - an Authorization header reaches curl only through curl_hdr, on stdin,
#     so the key never shows on a command line
#   - no echo or printf prints the key, and the Hugging Face token is read
#     only into a curl_hdr header
#   - under scripts/, only lib.sh calls `launchctl bootout` or `bootstrap`:
#     the others use start_job and stop_job, which wait for the job to go
#   - a script that starts or restarts mlx-serve takes gpu_lock first, so it
#     cannot boot production under a bench window
# With BASE, the harness PR scope: a branch that moves the deep-mountain
# pointer (the harness) does not also change what the harness measures, so a
# verdict that moves between two rows has one cause. The branch is read from
# its merge-base with BASE, so what main gained since the fork is not its.
# What the harness measures is any of:
#   - a change under patches/ or bench/configs/
#   - recipe.json's engine, weights or launch, which launch_sha256 hashes,
#     compared by value as canonical JSON, so a reformat is no change
#   - the settings file recipe.json's bench.settings names, by value, but for
#     bin, pack, src, reference, python and watch: where the files are and
#     which upstream revisions to watch, not what a run does
#   - the noise file bench.noise names, in anything but harness commits
#     appended to a series' key.harness, which a pointer move adds for itself
# The pointer is compared as the gitlink each commit records (rev-parse), not
# by git diff, which submodule.*.ignore and diff.ignoreSubmodules can silence.
# The PR that adds the pointer (none at the merge-base) is exempt. python3
# reads the JSON; without it the rule fails.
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

# measured BASE: what the commits since BASE change of what the harness
# measures, as a comma-separated list; on a file it cannot read, why, and fails.
measured() {
	python3 - "$1" <<'PY'
import json, subprocess, sys

base = sys.argv[1]
canon = lambda v: json.dumps(v, sort_keys=True, separators=(",", ":"))
PLACES = ("bin", "pack", "src", "reference", "python", "watch")  # settings keys that say where, not what runs


def at(rev, path):
    """The object id of path in rev (a blob, a tree or a gitlink), or None."""
    r = subprocess.run(["git", "rev-parse", "-q", "--verify", f"{rev}:{path}"], capture_output=True, text=True)
    return r.stdout.strip() or None


def json_at(rev, path):
    """The JSON file at path in rev, or None when rev has none."""
    if not isinstance(path, str) or not at(rev, path):
        return None
    return json.loads(subprocess.run(["git", "cat-file", "blob", f"{rev}:{path}"], capture_output=True, text=True,
                                     check=True).stdout)


try:
    revs = (base, "HEAD")
    out = [f"{d}/" for d in ("patches", "bench/configs") if at(base, d) != at("HEAD", d)]
    recipe = [json_at(r, "recipe.json") or {} for r in revs]
    if any(canon(recipe[0].get(k)) != canon(recipe[1].get(k)) for k in ("engine", "weights", "launch")):
        out.append("recipe.json's engine, weights or launch")
    named = [[(rc.get("bench") or {}).get(k) for rc in recipe] for k in ("settings", "noise")]
    (s_old, s_new), (n_old, n_new) = ([json_at(r, p) for r, p in zip(revs, paths)] for paths in named)
    strip = lambda s: {k: v for k, v in s.items() if k not in PLACES} if isinstance(s, dict) else s
    if canon(strip(s_old)) != canon(strip(s_new)):
        out.append(named[0][1] or named[0][0])
    for o, n in zip((n_old or {}).get("series", []), (n_new or {}).get("series", [])):
        h, g = o["key"].get("harness", []), n["key"].get("harness", [])
        if g[:len(h)] == h and all(isinstance(x, str) for x in g[len(h):]):
            n["key"]["harness"] = h
    if canon(n_old) != canon(n_new):
        out.append(named[1][1] or named[1][0])
except Exception as e:  # a file that does not read as the rule expects fails the rule, never passes it
    print(f"cannot compare what the harness measures: {type(e).__name__}: {e}")
    sys.exit(1)
print(", ".join(out))
PY
}

scope=
if [ $# -gt 0 ]; then
	if ! command -v python3 >/dev/null 2>&1; then
		fail 'harness PR scope: python3 is missing, and the rule reads JSON with it'
	elif ! git rev-parse -q --verify "$1^{commit}" >/dev/null 2>&1; then
		fail "harness PR scope: BASE $1 is not a commit"
	elif ! base=$(git merge-base "$1" HEAD 2>/dev/null); then
		fail "harness PR scope: $1 and HEAD have no merge-base"
	elif old=$(git rev-parse -q --verify "$base:deep-mountain"); then
		scope=', harness PR scope'
		if [ "$old" != "$(git rev-parse -q --verify HEAD:deep-mountain)" ]; then
			if ! what=$(measured "$base"); then
				fail "harness PR scope: $what"
			elif [ -n "$what" ]; then
				fail "the harness (the deep-mountain pointer) moves with what it measures ($what): open them as two PRs"
			fi
		fi
	fi
fi

if [ -s "$out" ]; then
	cat "$out"
	exit 1
fi
printf 'ok   rules: key handling, launchd helpers, GPU lock%s\n' "$scope"
