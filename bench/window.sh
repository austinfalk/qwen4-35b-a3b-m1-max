#!/bin/sh
# A measuring window: take the machine's GPU lock, stop any production
# server, and run each step in turn on :8002. A step that fails stops the
# window. The production server stays stopped when the window ends.
#
#   sh bench/window.sh NAME STEP...            in this shell
#   sh bench/window.sh --detach NAME STEP...   as a launchd job, so it
#                                              survives the terminal closing
#
# A STEP is a config (a speed run), CMD:CONFIG with CMD one of warm, gates,
# longgates, odd, refuse or seedcheck, or grow:CONFIG:TARGET[:restart]. Each
# config is checked (it exists, its keys are known, its binary and pack are
# there) before anything stops. A path resolves against the folder you call
# from, then bench/. Example, a warm-up and a candidate between controls:
#
#   sh bench/window.sh --detach nomtp warm:configs/control.json \
#       configs/control.json nomtp.json configs/control.json nomtp.json
#
# The log is bench/out/logs/window-NAME.log. A window killed hard keeps the
# lock, and its step server may still run: run python3 bench/bench.py stop
# in its checkout, check no window runs, then rm -r ~/.mlx-serve/window.lock.
caller=$(pwd)
cd "$(dirname "$0")" || exit 1
H=$(pwd)
mkdir -p out/logs

detach=no
if [ "${1:-}" = --detach ]; then
	detach=yes
	shift
fi
if [ $# -lt 2 ]; then
	echo "usage: sh bench/window.sh [--detach] NAME STEP..."
	exit 2
fi
name=$1
shift
steps=$(python3 bench.py check --from "$caller" "$@") || {
	echo "window $name not started: nothing stopped"
	exit 1
}
nl='
'
set -f
IFS=$nl
# shellcheck disable=SC2086 # one resolved step a line
set -- $steps
unset IFS
set +f

if [ $detach = yes ]; then
	# Not the sibling inkling-2-mini-m1-max repo's com.llmserver.bench-window:
	# a detached window here must not boot out one detached there.
	L=com.llmserver.bench-window-qwen4
	P=$H/out/logs/$L.plist
	launchctl bootout "gui/$(id -u)/$L" 2>/dev/null
	sleep 1
	{
		printf '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
		printf '<plist version="1.0"><dict><key>Label</key><string>%s</string><key>ProgramArguments</key><array>' "$L"
		printf '<string>/bin/sh</string><string>%s/window.sh</string><string>%s</string>' "$H" "$name"
		for a in "$@"; do printf '<string>%s</string>' "$a"; done
		# Interactive: launchd throttles other jobs.
		printf '</array><key>WorkingDirectory</key><string>%s</string><key>RunAtLoad</key><true/><key>ProcessType</key><string>Interactive</string>' "$H"
		printf '<key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>'
		printf '<key>StandardOutPath</key><string>%s/out/logs/window-%s.log</string><key>StandardErrorPath</key><string>%s/out/logs/window-%s.log</string>' "$H" "$name" "$H" "$name"
		printf '</dict></plist>\n'
	} >"$P"
	launchctl bootstrap "gui/$(id -u)" "$P" && echo "started $name; log bench/out/logs/window-$name.log"
	exit
fi

# One lock for the machine, shared with the sibling repo: a window run from
# any checkout or worktree must block every other GPU job.
LOCK=$HOME/.mlx-serve/window.lock
mkdir -p "$HOME/.mlx-serve"
mkdir "$LOCK" 2>/dev/null || {
	if [ -f "$LOCK/bench.py" ]; then
		echo "another GPU job holds $LOCK: bench.py in the checkout with $(head -1 "$LOCK/bench.py"). Wait for it, or run python3 bench/bench.py stop there"
	else
		echo "another GPU job holds $LOCK: another window, a build, or a script that took the lock. If none runs, rm -r $LOCK"
	fi
	exit 1
}
export BENCH_LOCK_HELD=1  # bench.py's servers run under this window's lock
release() {
	trap '' INT TERM HUP  # finish: an interrupted release would leave a step server running or the lock held
	python3 bench.py stop
	rmdir "$LOCK"  # last, so no queued job starts beside this window's server
}
trap release EXIT
trap 'exit 1' INT TERM HUP

D=gui/$(id -u)
L=com.llmserver.mlx-serve
if launchctl print "$D/$L" >/dev/null 2>&1; then
	launchctl bootout "$D/$L" 2>/dev/null
	n=0
	while launchctl print "$D/$L" >/dev/null 2>&1 && [ $n -lt 60 ]; do
		sleep 0.5
		n=$((n + 1))
	done
	echo "$(date +%T) window $name: stopped $L, the sibling inkling-2-mini-m1-max repo's production server; it stays stopped: start it with sh scripts/3-services.sh in that repo"
fi
n=0
while pids=$(pgrep -x mlx-serve); do
	if [ $n -ge 120 ]; then
		echo "$(date +%T) window $name not run: mlx-serve still runs as pid $(echo "$pids" | tr '\n' ' ')after 120 s. Stop it, then start the window again"
		exit 1
	fi
	sleep 1
	n=$((n + 1))
done
sleep 5
while [ $# -gt 0 ]; do
	s=$1
	shift
	echo "$(date +%T) step $s"
	if ! python3 bench.py step "$s"; then
		echo "$(date +%T) FAIL $s"
		[ $# -eq 0 ] || echo "$(date +%T) window $name stopped; not run: $*"
		exit 1
	fi
	sleep 10
done
echo "$(date +%T) WINDOW_DONE $name"
