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
# longgates, odd, refuse, seedcheck, kld or kvmem, grow:CONFIG:TARGET[:restart],
# or probe, which takes no config. Each step is checked (a config exists, its
# keys are known, its binary and pack are there) before anything stops. A path
# resolves against the folder you call from, then bench/. Example, a warm-up
# and a candidate between controls:
#
#   sh bench/window.sh --detach nomtp warm:configs/control.json \
#       configs/control.json nomtp.json configs/control.json nomtp.json
#
# Results and logs go to BENCH_OUT, ~/.mlx-serve/bench/qwen4 unless set: one
# place for every checkout, so no worktree keeps a ledger of its own. A window
# refuses to start from a checkout under /tmp, or at a commit origin/main does
# not hold: its rows must name a harness anyone can check out again.
#
# The log is BENCH_OUT/logs/window-NAME.log. --detach refuses while the lock
# is held or the window's launchd job still runs, so it never boots out a
# running window. Stopped (INT, TERM or launchctl bootout), a window kills
# its step, stops the step's server and frees the lock; the job gets 240 s
# for that before launchd kills it. A window killed hard (KILL) keeps the
# lock, and its step server may still run: once its pid in
# ~/.mlx-serve/window.lock/window is gone, run python3 bench/bench.py stop in
# its checkout, then rm -r ~/.mlx-serve/window.lock.
caller=$(pwd)
cd "$(dirname "$0")" || exit 1
H=$(pwd)
export BENCH_OUT="${BENCH_OUT:-$HOME/.mlx-serve/bench/qwen4}"
tmp=${TMPDIR:-/tmp}
case $H in
/tmp/* | /private/tmp/* | /var/folders/* | /private/var/folders/* | "${tmp%/}"/*)
	echo "window not started: $H is in a temporary folder; run it from a checkout that stays"
	exit 1
	;;
esac
if ! git merge-base --is-ancestor HEAD origin/main 2>/dev/null; then
	echo "window not started: the harness commit $(git rev-parse --short HEAD 2>/dev/null) is not on origin/main; merge it, or git fetch"
	exit 1
fi
if ! git diff --quiet HEAD 2>/dev/null; then
	echo "window not started: the checkout has uncommitted changes, so its rows would name a commit that did not run; commit or stash them"
	exit 1
fi
mkdir -p "$BENCH_OUT/logs"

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

# One lock for the machine, shared with the sibling repo: a window run from
# any checkout or worktree must block every other GPU job.
LOCK=$HOME/.mlx-serve/window.lock
# Who holds the lock and what to do, as bench.py's held() says it.
held_by() {
	if [ -f "$LOCK/window" ]; then
		_pid=$(sed -n 1p "$LOCK/window")
		_where=$(sed -n 2p "$LOCK/window")
		if [ -n "$_pid" ] && kill -0 "$_pid" 2>/dev/null; then
			echo "window.sh pid $_pid in $_where; wait for it to end"
		else
			echo "window.sh pid $_pid in $_where, which no longer runs. Run python3 bench/bench.py stop in that checkout, then rm -r $LOCK"
		fi
	elif [ -f "$LOCK/refusal-judge.py" ]; then
		_pid=$(sed -n 1p "$LOCK/refusal-judge.py")
		_where=$(sed -n 2p "$LOCK/refusal-judge.py")
		if [ -n "$_pid" ] && kill -0 "$_pid" 2>/dev/null; then
			echo "scripts/refusal-judge.py pid $_pid in $_where; wait for it to end"
		else
			echo "scripts/refusal-judge.py pid $_pid in $_where, which no longer runs. rm -r $LOCK"
		fi
	elif [ -f "$LOCK/bench.py" ]; then
		_pid=$(sed -n 2p "$LOCK/bench.py")
		if [ -n "$_pid" ] && kill -0 "$_pid" 2>/dev/null; then
			echo "bench.py pid $_pid in the checkout with $(head -1 "$LOCK/bench.py"); wait for it to end"
		else
			echo "a server bench.py serve started in the checkout with $(head -1 "$LOCK/bench.py"). Run python3 bench/bench.py stop there; if that checkout is gone and no server runs, rm -r $LOCK"
		fi
	else
		echo "another window, a build, or a script that took the lock. If none runs, rm -r $LOCK"
	fi
}

if [ $detach = yes ]; then
	# Not the sibling inkling-2-mini-m1-max repo's com.llmserver.bench-window:
	# a detached window here must not boot out one detached there.
	L=com.llmserver.bench-window-qwen4
	P=$BENCH_OUT/logs/$L.plist
	J=gui/$(id -u)/$L
	# Booting out a running window would leave its step server and the lock
	# behind; a finished one stays loaded and is booted out to load anew.
	if launchctl print "$J" 2>/dev/null | grep -Eq '^[[:space:]]*state = running'; then
		echo "window $name not started: $L still runs a window; its log is in $BENCH_OUT/logs"
		exit 1
	fi
	if [ -d "$LOCK" ]; then
		echo "window $name not started: another GPU job holds $LOCK: $(held_by)"
		exit 1
	fi
	launchctl bootout "$J" 2>/dev/null
	sleep 1
	{
		printf '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
		printf '<plist version="1.0"><dict><key>Label</key><string>%s</string><key>ProgramArguments</key><array>' "$L"
		printf '<string>/bin/sh</string><string>%s/window.sh</string><string>%s</string>' "$H" "$name"
		for a in "$@"; do printf '<string>%s</string>' "$a"; done
		# Interactive: launchd throttles other jobs.
		# ExitTimeOut: the time a bootout's TERM leaves the window to stop its
		# step and server (bench.py stop waits up to 180 s) before KILL.
		printf '</array><key>WorkingDirectory</key><string>%s</string><key>RunAtLoad</key><true/><key>ProcessType</key><string>Interactive</string><key>ExitTimeOut</key><integer>240</integer>' "$H"
		printf '<key>EnvironmentVariables</key><dict><key>PATH</key><string>/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>'
		# launchd passes nothing else on: probe's MLX python, when check found it here.
		[ -z "${BENCH_MLX_PY:-}" ] || printf '<key>BENCH_MLX_PY</key><string>%s</string>' "$BENCH_MLX_PY"
		printf '<key>BENCH_OUT</key><string>%s</string>' "$BENCH_OUT"
		printf '</dict>'
		printf '<key>StandardOutPath</key><string>%s/logs/window-%s.log</string><key>StandardErrorPath</key><string>%s/logs/window-%s.log</string>' "$BENCH_OUT" "$name" "$BENCH_OUT" "$name"
		printf '</dict></plist>\n'
	} >"$P"
	launchctl bootstrap "gui/$(id -u)" "$P" && echo "started $name; log $BENCH_OUT/logs/window-$name.log"
	exit
fi

mkdir -p "$HOME/.mlx-serve"
mkdir "$LOCK" 2>/dev/null || {
	echo "another GPU job holds $LOCK: $(held_by)"
	exit 1
}
# Who holds the lock, for bench.py stop run outside this window: it refuses
# while this pid lives.
printf '%s\n%s\n' $$ "$H" >"$LOCK/window"
export BENCH_LOCK_HELD=1  # bench.py's servers run under this window's lock
export BENCH_WINDOW="$name"  # run() records it in each ledger row, so bench.py noise can count windows
step=
release() {
	trap '' INT TERM HUP  # finish: an interrupted release would leave a step server running or the lock held
	if [ -n "$step" ]; then
		kill "$step" 2>/dev/null
		wait "$step"
	fi
	python3 bench.py stop
	rm -f "$LOCK/window"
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
	# In the background, so a signal reaches the traps now, not when the
	# step ends: sh defers a trap until its foreground child exits.
	python3 bench.py step "$s" &
	step=$!
	wait "$step"
	rc=$?
	step=
	if [ $rc -ne 0 ]; then
		echo "$(date +%T) FAIL $s"
		[ $# -eq 0 ] || echo "$(date +%T) window $name stopped; not run: $*"
		exit 1
	fi
	sleep 10
done
echo "$(date +%T) WINDOW_DONE $name"
