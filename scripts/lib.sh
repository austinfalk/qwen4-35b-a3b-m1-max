# shellcheck shell=sh disable=SC2034
#
# Shared by the shell scripts in scripts/. Callers set LLM_REPO first:
#
#     LLM_REPO=$(cd "$(dirname "$0")/.." && pwd)
#     . "$LLM_REPO/scripts/lib.sh"
#
# A script is idempotent: a second run changes nothing and says so. It checks
# its own result before it reports success.

: "${LLM_REPO:?set LLM_REPO before sourcing lib.sh}"

# --- PATH -------------------------------------------------------------------
# sudo does not reliably carry Homebrew's bin directory, so set it explicitly.
BREW_PREFIX=
for _p in /opt/homebrew /usr/local; do
	if [ -x "$_p/bin/brew" ]; then BREW_PREFIX=$_p; break; fi
done
: "${BREW_PREFIX:=/opt/homebrew}"
PATH="$BREW_PREFIX/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export PATH

# --- configuration ------------------------------------------------------------
if [ -f "$LLM_REPO/config.env" ]; then
	# shellcheck source=/dev/null
	. "$LLM_REPO/config.env"
fi
: "${LLM_USER:=${SUDO_USER:-$(id -un)}}"

LLM_HOME=$(dscl . -read "/Users/$LLM_USER" NFSHomeDirectory 2>/dev/null | sed -n 's/^NFSHomeDirectory: //p')
# A Hugging Face read token, optional: it lifts the anonymous rate limit.
HF_TOKEN_FILE=$LLM_HOME/.cache/huggingface/token
# shellcheck source=scripts/pins.sh
. "$LLM_REPO/scripts/pins.sh"

# mlx-serve, stock: the pinned tag with no patches, in a folder of its own
# beside the sibling repo's builds.
MLX_SERVE_HOME=$LLM_HOME/.mlx-serve/builds
MLX_SERVE_BUILD=${MLX_SERVE_TAG#v}-stock
MLX_SERVE_BIN=$MLX_SERVE_HOME/$MLX_SERVE_BUILD/mlx-serve
# The source tree deep-mountain/bench/build.sh builds it in, this repo's own.
MLX_SERVE_SRC=$MLX_SERVE_HOME/qwen4-src
# The release as downloaded. Every pinned Hugging Face repo lands in
# MODELS/OWNER/NAME, where mlx-serve finds it by name.
MODELS=$LLM_HOME/.mlx-serve/models
LLM_SOURCE_DIR=$MODELS/$LLM_SOURCE_REPO

# --- output -----------------------------------------------------------------
# A terminal that went away, such as an SSH session dropped mid-download,
# must not stop a script halfway under set -e.
step() { printf '\n== %s\n' "$*" || :; }
ok()   { printf '  ok    %s\n' "$*" || :; }
info() { printf '        %s\n' "$*" || :; }
warn() { printf '  WARN  %s\n' "$*" >&2 || :; }
bad()  { printf '  FAIL  %s\n' "$*" >&2 || :; }
die()  { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

need_user() { [ "$(id -u)" != 0 ] || die "run as your normal user, without sudo"; }

check_user() {
	[ "$LLM_USER" != root ] || die "LLM_USER resolved to root. Run via sudo from your own account, or set LLM_USER in config.env."
	[ -n "$LLM_HOME" ] && [ -d "$LLM_HOME" ] || die "no home directory found for user '$LLM_USER'"
}

# curl_hdr HEADER CURL-ARGS...
# The header, which carries the Hugging Face token, reaches curl on stdin
# rather than its command line: any local account can read command lines with
# ps.
curl_hdr() {
	_h=$1; shift
	printf 'header = "%s"\n' "$_h" | curl -K - "$@"
}

# gpu_lock: take ~/.mlx-serve/window.lock, held by one GPU job a machine (a
# bench window, or anything that starts mlx-serve), until the script exits.
GPU_LOCK=$LLM_HOME/.mlx-serve/window.lock
gpu_lock() {
	mkdir -p "$LLM_HOME/.mlx-serve"
	mkdir "$GPU_LOCK" 2>/dev/null || {
		holder="such as a bench window of this repo or of the sibling inkling-2-mini-m1-max repo"
		if [ -f "$GPU_LOCK/refusal-judge.py" ]; then
			_pid=$(sed -n 1p "$GPU_LOCK/refusal-judge.py")
			if [ -n "$_pid" ] && kill -0 "$_pid" 2>/dev/null; then
				holder="deep-mountain/bench/refusal-judge.py pid $_pid in $(sed -n 2p "$GPU_LOCK/refusal-judge.py"): wait for it to end"
			else
				holder="deep-mountain/bench/refusal-judge.py pid $_pid, which no longer runs"
			fi
		elif [ -f "$GPU_LOCK/window" ]; then
			_pid=$(sed -n 1p "$GPU_LOCK/window")
			if [ -n "$_pid" ] && kill -0 "$_pid" 2>/dev/null; then
				holder="deep-mountain/bench/window.sh pid $_pid in $(sed -n 2p "$GPU_LOCK/window"): wait for it to end"
			else
				holder="deep-mountain/bench/window.sh pid $_pid, which no longer runs"
			fi
		elif [ -f "$GPU_LOCK/bench.py" ]; then
			_pid=$(sed -n 2p "$GPU_LOCK/bench.py")
			_where=$(sed -n 3p "$GPU_LOCK/bench.py")
			_where=${_where:-the checkout whose pidfile is $(head -1 "$GPU_LOCK/bench.py")}
			if [ -n "$_pid" ] && kill -0 "$_pid" 2>/dev/null; then
				holder="bench.py pid $_pid (a serve or kldref) in $_where: wait for it to end"
			else
				holder="a server bench.py serve started in $_where: run python3 deep-mountain/bench/bench.py stop there"
			fi
		fi
		die "another GPU job holds $GPU_LOCK, $holder. If none runs, free it with: rm -r $GPU_LOCK"
	}
	trap 'rmdir "$GPU_LOCK" 2>/dev/null' EXIT
	trap 'exit 1' INT TERM HUP
	info "took $GPU_LOCK"
}

json_value() { printf '%s' "$1" | plutil -extract "$2" raw -o - - 2>/dev/null || :; }
