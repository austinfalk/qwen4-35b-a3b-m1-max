#!/bin/sh
# Build mlx-serve at the pinned tag (scripts/pins.sh) as upstream's release
# workflow builds it, in this repo's own source tree.
#
#   sh bench/build.sh                     # stock, no patches: MLX_SERVE_BIN
#   sh bench/build.sh NAME [DIFF...]      # a candidate: the tag plus each DIFF,
#                                         # in order, in ~/.mlx-serve/builds/qwen4-dev-NAME
#   sh bench/build.sh --mlx NAME DIFF...  # a DIFF changes MLX (lib/mlx-src): rebuild MLX too
#
# Stock is idempotent: once built, a second run changes nothing. It builds in
# ~/.mlx-serve/builds/qwen4-src. A candidate builds in qwen4-dev-src, a
# copy-on-write clone of that tree, so it leaves the stock build and its
# source alone; point a config's "bin" at it. A DIFF is a git diff against the
# tag (paths a/src/...). A build loads every core, so it takes the GPU lock
# and refuses while a window or another GPU job holds it.
set -eu
LLM_REPO=$(cd "$(dirname "$0")/.." && pwd)
. "$LLM_REPO/scripts/lib.sh"
need_user
check_user

mlx=no
if [ "${1:-}" = --mlx ]; then
	mlx=yes
	shift
	[ $# -ge 2 ] || die "usage: sh bench/build.sh --mlx NAME DIFF..."
fi

need_tools() {  # what upstream's Brewfile and build-mlx.sh need
	command -v cmake >/dev/null || die "cmake is missing: brew install cmake"
	[ -f "$(brew --prefix webp)/lib/libwebp.dylib" ] || die "webp is missing: brew install webp"
	xcrun -sdk macosx metal --version >/dev/null 2>&1 \
		|| die "the Metal compiler is missing: xcodebuild -downloadComponent MetalToolchain"
}

own_tree() {  # TREE: git clean only runs where TREE is a checkout of its own
	[ "$(git -C "$1" rev-parse --show-toplevel 2>/dev/null)" = "$(cd "$1" && pwd -P)" ] \
		|| die "$1 is not a git checkout of its own: move it away and run again"
}

fetch_zig() {  # TREE: the pinned Zig, checked, where upstream's fetch-zig.sh stages it
	grep -qxF "ZIG_VERSION=\"\${ZIG_VERSION:-$ZIG_VERSION}\"" "$1/scripts/fetch-zig.sh" \
		|| die "$MLX_SERVE_TAG's scripts/fetch-zig.sh pins another Zig than $ZIG_VERSION: update ZIG_VERSION and ZIG_SHA256 in scripts/pins.sh"
	if [ "$(cat "$1/.zig-toolchain/.version" 2>/dev/null)" = "$ZIG_VERSION" ] && [ -x "$1/.zig-toolchain/zig" ]; then
		return 0
	fi
	_d=$1/.zig-download
	rm -rf "$_d"
	mkdir "$_d"
	curl -fsSL --retry 3 -o "$_d/zig.tar.xz" "https://ziglang.org/download/$ZIG_VERSION/zig-aarch64-macos-$ZIG_VERSION.tar.xz" \
		|| die "could not download Zig $ZIG_VERSION"
	_got=$(shasum -a 256 "$_d/zig.tar.xz" | awk '{print $1}')
	[ "$_got" = "$ZIG_SHA256" ] || die "the Zig $ZIG_VERSION tarball has SHA-256 $_got, not the pinned $ZIG_SHA256"
	tar -xf "$_d/zig.tar.xz" -C "$_d" || die "could not unpack Zig"
	rm -rf "$1/.zig-toolchain" "$1/.zig-cache"
	mv "$_d/zig-aarch64-macos-$ZIG_VERSION" "$1/.zig-toolchain"
	echo "$ZIG_VERSION" >"$1/.zig-toolchain/.version"
	rm -rf "$_d"
}

check_llama() {  # TREE
	_got=$(shasum -a 256 "$1/lib/llama/lib/libllama.dylib" | awk '{print $1}')
	[ "$_got" = "$LLAMA_DYLIB_SHA256" ] || die "the staged libllama.dylib has SHA-256 $_got, not the pinned $LLAMA_DYLIB_SHA256"
}

compile() {  # TREE VERSION: release.yml's command. Its -Dgit-sha keys the round-cost
	# table, which a server keeps only with MLX_SERVE_ROUND_COST_PERSIST=1.
	(cd "$1" && PATH="$1/.zig-toolchain:$PATH" zig build -Doptimize=ReleaseFast -Dstrip \
		-Dversion="$2" -Dgit-sha="$MLX_SERVE_COMMIT") >>"$log" 2>&1 || die "building mlx-serve failed: see $log"
}

install_build() {  # TREE OUT VERSION: laid out beside OUT, then moved into place
	rm -rf "$2.staging"
	lay_out_build "$1" "$2.staging" "$3" "$log"
	rm -rf "${2:?}"
	mv "$2.staging" "$2"
}

mkdir -p "$MLX_SERVE_HOME"

if [ $# -eq 0 ]; then
	step "mlx-serve $MLX_SERVE_BUILD"
	if [ "$(mlx_serve_version)" = "$MLX_SERVE_BUILD" ]; then
		ok "already built: $MLX_SERVE_BIN"
		exit 0
	fi
	need_tools
	gpu_lock
	S=$MLX_SERVE_SRC
	log=$MLX_SERVE_HOME/$MLX_SERVE_BUILD.log
	: >"$log"
	info "building $MLX_SERVE_TAG, no patches: about 10 minutes the first time (log: $log)"
	if [ ! -d "$S/.git" ]; then
		git -c advice.detachedHead=false clone -q --depth 1 --branch "$MLX_SERVE_TAG" "$MLX_SERVE_GIT" "$S" \
			|| die "could not clone $MLX_SERVE_GIT"
	else
		# --force: a tag upstream moved replaces the local one, so the commit
		# check below reports the move instead of the fetch failing.
		git -C "$S" fetch -q --force --depth 1 origin tag "$MLX_SERVE_TAG" || die "could not fetch $MLX_SERVE_TAG"
	fi
	own_tree "$S"
	# Back to the tag as committed. Build outputs, which git ignores, stay.
	{ git -C "$S" checkout -q -f "$MLX_SERVE_TAG" && git -C "$S" clean -q -f -d; } || die "could not check out $MLX_SERVE_TAG in $S"
	[ "$(git -C "$S" rev-parse HEAD)" = "$MLX_SERVE_COMMIT" ] \
		|| die "$MLX_SERVE_TAG is commit $(git -C "$S" rev-parse HEAD), not the pinned $MLX_SERVE_COMMIT. Upstream moved the tag: read what changed before you bump the pin in scripts/pins.sh"
	git -C "$S" submodule update -q --init --depth 1 --jobs 8 || die "could not fetch mlx-serve's submodules"
	fetch_zig "$S"
	(cd "$S" && bash scripts/build-mlx.sh) >>"$log" 2>&1 || die "building MLX failed: see $log"
	(cd "$S" && bash scripts/fetch-llama.sh) >>"$log" 2>&1 || die "fetching libllama failed: see $log"
	check_llama "$S"
	compile "$S" "$MLX_SERVE_BUILD"
	install_build "$S" "$MLX_SERVE_HOME/$MLX_SERVE_BUILD" "$MLX_SERVE_BUILD"
	ok "built $MLX_SERVE_BIN"
	exit 0
fi

name=$1
shift
case $name in
'' | *[!A-Za-z0-9._-]*) die "a NAME takes letters, digits, dots, dashes and underscores" ;;
esac
for d in "$@"; do [ -f "$d" ] || die "no such diff: $d"; done
[ "$(mlx_serve_version)" = "$MLX_SERVE_BUILD" ] || die "build stock first: sh bench/build.sh"
need_tools
gpu_lock
D=$MLX_SERVE_HOME/qwen4-dev-src
out=$MLX_SERVE_HOME/qwen4-dev-$name
log=$out.log
version=${MLX_SERVE_TAG#v}-qwen4-dev-$name
: >"$log"
if [ ! -d "$D/.git" ]; then
	info "cloning $MLX_SERVE_SRC to $D (copy-on-write: only its build outputs take space)"
	cp -Rc "$MLX_SERVE_SRC" "$D" || die "could not clone $MLX_SERVE_SRC"
fi
own_tree "$D"
{ git -C "$D" checkout -q -f "$MLX_SERVE_COMMIT" && git -C "$D" clean -q -f -d; } || die "could not reset $D to $MLX_SERVE_TAG"
git -C "$D" submodule foreach -q 'git checkout -q -f . && git clean -q -f -d' || die "could not reset the submodules in $D"
for d in "$@"; do
	git -C "$D" apply "$(cd "$(dirname "$d")" && pwd)/$(basename "$d")" || die "$d does not apply to $MLX_SERVE_TAG"
done
info "building $version: a few minutes, more with --mlx (log: $log)"
fetch_zig "$D"
# MLX skips its build while its stamp matches the submodules' commits, which a
# diff does not change: with --mlx the stamp goes before and after, so the next
# candidate builds MLX from clean sources again.
[ $mlx = no ] || rm -f "$D/lib/mlx/.version"
(cd "$D" && bash scripts/build-mlx.sh) >>"$log" 2>&1 || die "building MLX failed: see $log"
check_llama "$D"
compile "$D" "$version"
[ $mlx = no ] || rm -f "$D/lib/mlx/.version"
install_build "$D" "$out" "$version"
ok "built $out/mlx-serve"
echo "In a config: \"bin\": \"~/.mlx-serve/builds/qwen4-dev-$name/mlx-serve\""
