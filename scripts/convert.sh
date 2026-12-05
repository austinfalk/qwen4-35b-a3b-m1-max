#!/bin/sh
# Convert the release into the 8-bit pack mlx-serve loads, MTP head included.
#
#     sh scripts/convert.sh               the original: local/Qwen4-35B-A3B-8bit
#     sh scripts/convert.sh atomicchat    AtomicChat's adapter merged first:
#                                         local/Qwen4-35B-A3B-Uncensored-8bit
#     sh scripts/convert.sh obliterated   OBLITERATUS's weights for the release's, a
#                                         comparison: local/Qwen4-35B-A3B-Obliterated-8bit
#
# Skips a pack already converted from the same recipe: the release, the
# converter's pins, the converter's own scripts and, for a merge, the adapter's
# revision and scale, or for edited weights their revision. Otherwise it takes
# the GPU lock (the conversion runs on the GPU), refuses while an mlx-serve runs
# or the disk is short, makes the converter's environment from scripts/pins.sh
# once, and converts.
# scripts/convert.py says what the conversion does.
set -eu
LLM_REPO=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/lib.sh
. "$LLM_REPO/scripts/lib.sh"
need_user
check_user

case ${1:-} in
'')
	name=Qwen4-35B-A3B-8bit
	scripts=$(shasum -a 256 <"$LLM_REPO/scripts/convert.py" | cut -c1-64)
	extra=
	set --
	;;
atomicchat)
	name=Qwen4-35B-A3B-Uncensored-8bit
	adapter=$MODELS/$ADAPTER_AC_REPO/$ADAPTER_AC_FILE
	[ -f "$MODELS/$ADAPTER_AC_REPO/.verified-$ADAPTER_AC_REVISION" ] || die "AtomicChat's adapter is not downloaded and checked: sh scripts/fetch.sh"
	pinned=$(awk -v f="$ADAPTER_AC_FILE" '$3 == f {print $1}' "$LLM_REPO/config/adapter-atomicchat.sha256")
	[ -n "$pinned" ] || die "config/adapter-atomicchat.sha256 lists no $ADAPTER_AC_FILE"
	scripts=$(cat "$LLM_REPO/scripts/convert.py" "$LLM_REPO/scripts/merge-uncensoring.py" | shasum -a 256 | cut -c1-64)
	extra=", \"adapter\": \"$ADAPTER_AC_REVISION\", \"scale\": $ADAPTER_AC_SCALE"
	set -- --merge "$adapter" --scale "$ADAPTER_AC_SCALE" --merge-sha256 "$pinned"
	;;
obliterated)
	name=Qwen4-35B-A3B-Obliterated-8bit
	weights=$MODELS/$CANDIDATE_OB_REPO
	[ -f "$weights/.verified-$CANDIDATE_OB_REVISION" ] \
		|| die "OBLITERATUS's weights are not downloaded and checked: sh scripts/fetch.sh $CANDIDATE_OB_REPO $CANDIDATE_OB_REVISION config/model-obliterated.sha256"
	scripts=$(shasum -a 256 <"$LLM_REPO/scripts/convert.py" | cut -c1-64)
	extra=", \"weights\": \"$CANDIDATE_OB_REVISION\""
	set -- --weights "$weights"
	;;
*) die "usage: sh scripts/convert.sh [atomicchat|obliterated]" ;;
esac
[ -f "$LLM_SOURCE_DIR/.verified-$LLM_SOURCE_REVISION" ] || die "the release is not downloaded and checked: sh scripts/fetch.sh"
dst=$MODELS/local/$name
recipe="{\"release\": \"$LLM_SOURCE_REVISION\", \"mlx\": \"$MLX_VERSION\", \"mlx_lm\": \"$MLXLM_COMMIT\", \"transformers\": \"$TRANSFORMERS_VERSION\", \"scripts_sha256\": \"$scripts\"$extra}"

step "$name"
# Every key of this recipe must hold the same value in the pack's .converted.
if [ -f "$dst/.converted" ] && /usr/bin/python3 -I -c '
import json, sys
have, want = json.load(open(sys.argv[1])), json.loads(sys.argv[2])
sys.exit(any(have.get(k) != v for k, v in want.items()))' "$dst/.converted" "$recipe"; then
	ok "already converted from the same recipe: $dst"
	exit 0
fi

gpu_lock
! pgrep -x mlx-serve >/dev/null || die "an mlx-serve runs: stop it first; the conversion needs the memory a loaded pack holds"
# The new pack (about 61 GB) goes beside the old one until it is complete. A failed run's .partial, which
# convert.py removes first, counts as free.
free_gb=$({ df -k "$MODELS" | awk 'NR == 2 {print $4}'; [ ! -d "$dst.partial" ] || du -sk "$dst.partial" | awk '{print $1}'; } \
	| awk '{k += $1} END {print int(k / 1048576)}')
[ "$free_gb" -ge 70 ] || die "$free_gb GB free under $MODELS: the conversion writes about 61 GB before it removes an old pack; free 70 GB"

V=$MLX_SERVE_HOME/venv-qwen4-convert
py=$V/bin/python
if ! "$py" -I -c "import importlib.metadata as m, sys; sys.exit(m.version('mlx') != '$MLX_VERSION' or m.version('transformers') != '$TRANSFORMERS_VERSION' or '$MLXLM_COMMIT' not in (m.distribution('mlx-lm').read_text('direct_url.json') or ''))" 2>/dev/null; then
	info "making the converter's environment in $V"
	py312=$(brew --prefix python@3.12 2>/dev/null || :)/bin/python3.12
	[ -x "$py312" ] || die "the converter needs Homebrew's Python 3.12: brew install python@3.12"
	rm -rf "$V"
	"$py312" -m venv "$V" || die "could not make $V"
	"$V/bin/pip" install -q "mlx==$MLX_VERSION" "mlx-metal==$MLX_VERSION" "transformers==$TRANSFORMERS_VERSION" \
		"mlx-lm @ git+$MLXLM_GIT@$MLXLM_COMMIT" \
		|| die "could not install mlx $MLX_VERSION, transformers $TRANSFORMERS_VERSION and mlx-lm $MLXLM_COMMIT"
fi

info "converting into $dst: about 61 GB, a quarter of an hour or more"
"$py" -I "$LLM_REPO/scripts/convert.py" "$LLM_SOURCE_DIR" "$dst" --recipe "$recipe" "$@" \
	|| die "the conversion failed; $dst.partial holds what it wrote, if anything"
ok "converted: $dst"
