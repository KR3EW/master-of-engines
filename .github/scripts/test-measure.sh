#!/usr/bin/env bash
# What scripts/measure.sh does on a machine: both starts one after the other, one file without
# private data, and a safe end whatever happens. Needs no network, no GPU and no model: the server is
# the toy server of moe-bench, and the GPU is a directory with the files Linux would show.
#
# usage: test-measure.sh <moe-bench>      for example target/debug/moe-bench
set -euo pipefail
export LC_ALL=C
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BENCH="$(cd "$(dirname "${1:?the program moe-bench is missing}")" && pwd)/$(basename "$1")"
W="$(mktemp -d)"
S="$W/scripts"
export HOME="$W/home"
unset XDG_DATA_HOME XDG_CACHE_HOME MOE_HOST MOE_INSTALL_DIR
M="$HOME/my model"
OUT="$W/out"
mkdir -p "$M" "$OUT" "$HOME/.cache/moe" "$W/proc"
echo '{}' >"$M/params.json"
packed="$HOME/.cache/moe/fast-v1-0.p00.moepack"
: >"$packed"
n=0
running=""
over=""
PORT=$((20000 + RANDOM % 20000))
LIMIT_S=60 # how long measure.sh may take to end after something that has to end it
CALL_S=180 # and how long a whole call may take

# Everything that belongs to this test and runs, whoever started it.
processes() {
  local all
  all="$(ps -axo pid=,command=)"
  grep -F -e "$W/" -e "--port $PORT" -e "127.0.0.1:$PORT" -e "sleep 9$PORT" <<<"$all" || true
}
clean_up() {
  local pid rest
  processes | while read -r pid rest; do kill -KILL "$pid" 2>/dev/null || true; done
}
trap clean_up EXIT

fail() {
  echo "FAILED: $*" >&2
  exit 1
}
passed() {
  n=$((n + 1))
  echo "PASSED $n: $*"
}

# The scripts, looking at a GPU that is a directory, with short waits.
cp -R "$ROOT/scripts" "$S"
change() {
  [ "$(grep -cE "^$1=" "$S/measure.sh")" = 1 ] || fail "measure.sh has no line $1="
  sed -i.before -E "s#^$1=[^ ]*#$1=$2#" "$S/measure.sh"
}
change SYS "$W/sys"
change PROC "$W/proc"
change IDLE_S 0
change PAUSE_S 0
change FREE_S 3
change STOP_S 2
cat >"$S/install.sh" <<EOF
#!/bin/sh
echo "\$*" >>"$W/checked"
cat "$W/system"
grep -q '^error' "$W/system" && exit 1
echo "would install 0.3.1 to $HOME/somewhere"
EOF
chmod +x "$S/install.sh"
fine="ok       Linux on x86-64
ok       Mesa 26.3.2 (vulkaninfo)"
echo "$fine" >"$W/system"
GPU="$W/sys/class/drm/card1/device"
mkdir -p "$GPU/hwmon/hwmon3"
echo 0x1002 >"$GPU/vendor"
echo 0x1586 >"$GPU/device"
echo 1000000 >"$GPU/mem_info_vram_used"
echo 1000000 >"$GPU/mem_info_gtt_used"
echo 41000 >"$GPU/hwmon/hwmon3/temp1_input"

# The program: what it is called with goes to a file, and the word in "$W/behave" says what happens.
V="$HOME/.local/share/moe/v"
mkdir -p "$V/moe-kernel-cache-radeon-8060s/kernel-cache"
ln -s v "$HOME/.local/share/moe/current"
cat >"$V/moe" <<EOF
#!/usr/bin/env bash
W="$W" BENCH="$BENCH" GPU="$GPU"
EOF
cat >>"$V/moe" <<'EOF'
case "$1" in
--version) echo "moe $(cat "$W/version")"; exit ;;
prepare) exit 0 ;;
esac
if [ "$*" = "serve --help" ]; then
  # Options serve.sh asks for. Newer versions have more of them.
  [ "$(cat "$W/version")" != 0.9.0 ] || echo "      --ready-switches <READY_SWITCHES>"
  exit
fi
echo "$*" >>"$W/calls"
env | grep '^MOE_' >>"$W/variables"
mode="$(cat "$W/behave")"
port=""
for word in "$@"; do [ "$before" != --port ] || port="$word"; before="$word"; done
[ ! -e "$W/alive" ] || echo twice >>"$W/two-at-once"
echo "$$" >"$W/alive"
echo 70000000000 >"$GPU/mem_info_gtt_used"
end() {
  [ -z "$toy" ] || kill "$toy" 2>/dev/null
  rm -f "$W/alive"
  [ "$mode" = keeps-memory ] || echo 1000000 >"$GPU/mem_info_gtt_used"
  echo "stopped" >>"$W/calls"
  exit "$1"
}
toy=""
case "$mode:$(cat "$W/deaf")" in
stubborn:*) trap 'echo asked >>"$W/calls"' TERM ;;
*:once) trap 'echo asked >>"$W/calls"; trap "end 0" TERM' TERM ;;
*) trap 'end 0' TERM ;;
esac
echo "{\"event\":\"model\",\"directory\":\"$HOME/my model\"}" >&2
if [ "$mode" = packs ]; then
  echo '{"event":"accuracy","state":"waiting","weights":"fast-v0"}' >&2
else
  echo '{"event":"accuracy","state":"used","weights":"fast-v1"}' >&2
fi
[ "$mode" != screens ] || echo '{"event":"preparation","state":"waiting"}' >&2
if [ "$mode" = no-start ]; then
  echo "error: safety stop: a submission took 0.412 s (abort limit 0.300 s)" >&2
  end 1
fi
if [ "$(cat "$W/deaf")" = always ]; then
  # One process that answers and ignores the signal, as a server that hangs in the driver would.
  trap '' TERM
  exec "$BENCH" toy-server --port "$port" --tok-per-s 4000 --first-token-ms 20 >/dev/null 2>&1
fi
if [ "$mode" != never-ready ]; then
  speed=4000
  [ "$mode" != slow ] || speed=5
  "$BENCH" toy-server --port "$port" --tok-per-s "$speed" --first-token-ms 20 >/dev/null 2>&1 &
  toy=$!
  echo "$toy" >"$W/toy"
fi
while :; do
  if [ "$mode" = dies ] && [ -e "$W/measuring" ]; then end 1; fi
  sleep 0.1
done
EOF
cat >"$V/moe-bench" <<EOF
#!/usr/bin/env bash
case "\$1 \$*" in
machine*)
  "$BENCH" "\$@" || exit
  for file in "\$@"; do :; done
  [ ! -f "\$file" ] || sed -i.before -E "s/\"idle_cpu_pct\": [0-9.]+/\"idle_cpu_pct\": \$(cat "$W/idle")/" "\$file"
  exit ;;
*--url*--scenarios*)
  : >"$W/measuring"
  # The second task takes as long as it likes.
  if [ "\$(cat "$W/behave")" = one-task ] && [[ "\$*" = *agent-prose* ]]; then
    : >"$W/second-task"
    exec sleep 9$PORT
  fi
  ;;
esac
exec "$BENCH" "\$@"
EOF
chmod +x "$V/moe" "$V/moe-bench"

# Everything as it should be.
fresh() {
  rm -f "$W/calls" "$W/variables" "$W/measuring" "$W/two-at-once" "$W/alive" "$W/checked" "$W/second-task"
  rm -f "$GPU/hwmon/hwmon3/temp1_crit"
  echo no >"$W/deaf"
  : >"$W/calls"
  echo works >"$W/behave"
  echo 0.3.1 >"$W/version"
  echo 1.5 >"$W/idle"
  echo "$fine" >"$W/system"
  echo 1000000 >"$GPU/mem_info_gtt_used"
  echo 41000 >"$GPU/hwmon/hwmon3/temp1_input"
  OUT="$W/out/$((n + 1))-$RANDOM"
  mkdir "$OUT"
}
# Calls measure.sh, which has to end with this status: $out is all it says.
call() {
  local want="$1" got=0
  shift
  out="$(cd "$OUT" && perl -e 'alarm shift; exec @ARGV' "$CALL_S" "$S/measure.sh" --port "$PORT" "$@" 2>&1 </dev/null)" || got=$?
  [ "$got" != 142 ] || fail "measure.sh did not end within $CALL_S s${over:+, although $over}: $* $out"
  [ "$got" = "$want" ] || fail "status $got, expected $want: measure.sh $* $out"
}
says() { grep -qF -- "$1" <<<"$out" || fail "the output does not have: $1: $out"; }
starts() { [ "$(grep -c '^serve ' "$W/calls" || true)" = "$1" ] || fail "not $1 starts: $(cat "$W/calls")"; }
nothing_left() {
  [ ! -e "$W/alive" ] || fail "a server is still running"
  [ ! -e "$W/two-at-once" ] || fail "two servers at the same time"
}
# The directory that stays after a failure, with the log of the server.
kept() {
  ls "$OUT"/*.part/server-*.log >/dev/null || fail "the log is gone"
  mv "$OUT"/*.part "$W/kept-$RANDOM$RANDOM"
}
# The one file, as an expression of Python over d.
holds() {
  local files
  files="$(ls -A "$OUT")"
  [ "$(wc -l <<<"$files")" -eq 1 ] && [ -n "$files" ] || fail "not one file: $files $out"
  python3 -c 'import json, sys
d = json.load(open(sys.argv[1]))
if not eval(sys.argv[2]): sys.exit("not true: %s\n%s" % (sys.argv[2], json.dumps(d)[:3000]))' "$OUT/$files" "$1" || fail "the file is not as it should be"
}
no_file() { [ -z "$(ls -A "$OUT")" ] || fail "something was written: $(ls -A "$OUT")"; }

fresh
export MOE_API_KEY=a-key MOE_DEFAULT_TEMPERATURE=0.3
call 0 --yes "$M"
unset MOE_API_KEY MOE_DEFAULT_TEMPERATURE
starts 2
nothing_left
first="$(grep '^serve ' "$W/calls" | head -n 1)"
second="$(grep '^serve ' "$W/calls" | tail -n 1)"
[[ "$first" = *" --device-profile radeon-8060s --kernel-cache "* ]] || fail "the first start has switches: $first"
[[ "$second" = *"/radeon-8060s-all-0.3.1.json --kernel-cache "*" --pass-rule cost --join-prompts 8 --copy-blocks "* ]] || fail "the second start lacks switches: $second"
[ "$(sort -u "$W/variables")" = "MOE_HOST=127.0.0.1" ] || fail "variables of the caller reach the server: $(cat "$W/variables")"
holds 'd["format"] == "moe-measure" and d["moe"] == "0.3.1" and d["mesa"] == "26.3.2" and d["weights"] == "prepared"'
holds '[s["name"] for s in d["starts"]] == ["defaults", "switches"] and all(s["result"] == "complete" for s in d["starts"])'
holds 'all([t["task"] for t in s["tasks"]] == ["decode-short", "agent-prose", "agent-code", "prefill-8k"] for s in d["starts"])'
holds 'all(t["report"]["scenarios"][0]["counted_runs"] == 5 and t["report"]["machine"] is None for s in d["starts"] for t in s["tasks"])'
holds 'd["starts"][0]["options"] == "--model-id mistral5-nano" and d["starts"][1]["options"].startswith("--pass-rule cost --join-prompts 8 --copy-blocks")'
holds 'd["starts"][1]["profile"] == "radeon-8060s-all-0.3.1.json" and d["machine"]["hardware"]["cpu"] and d["starts"][0]["gpu_temp_c"] == {"before": 41, "highest": 41}'
holds 'd["created_utc"].endswith(":00:00Z")'
says "Nothing was sent"
says " median "
passed "both starts are measured one after the other and give one file"

# What is in the file is public. The rules are those of the leaderboard, and the names of this machine.
holds 'not __import__("re").search("/home|/Users|/tmp|my model|127[.]0[.]0", json.dumps(d))'
python3 - "$ROOT/leaderboard/tools" "$OUT"/*.json "$(hostname)" "$(id -un)" "$HOME" <<'EOF' || fail "private data in the file"
import json, sys
sys.path.insert(0, sys.argv[1])
import validate
text = open(sys.argv[2]).read()
found = [f"{f}" for f in validate.scan_private(json.loads(text))]
found += ["a name of this machine" for name in sys.argv[3:] if len(name) >= 3 and name.lower() in text.lower()]
sys.exit("\n".join(found) or 0)
EOF
passed "the file has no path, no address and no name of this machine"

fresh
before="$(find "$W/home" "$W/scripts" | sort)"
call 0 --dry-run "$M"
starts 0
no_file
[ "$before" = "$(find "$W/home" "$W/scripts" | sort)" ] || fail "--dry-run wrote something"
says "defaults: radeon-8060s --model-id mistral5-nano"
says "switches: radeon-8060s-all-0.3.1.json --pass-rule cost"
says "Recorded about this machine"
says "0 errors, 0 warnings. Nothing was started or written."
grep -q -- "--dry-run --no-link" "$W/checked" || fail "the system was not looked at"
echo "warning  the kernel can hang the GPU" >>"$W/system"
call 1 --dry-run "$M"
says "would not start"
call 0 --dry-run --anyway "$M"
passed "--dry-run shows the plan and the machine, and starts and writes nothing"

# Nothing starts where it should not.
refused() {
  local want="$1" why="$2"
  shift 2
  call "$want" "$@"
  says "$why"
  starts 0
  no_file
  }
fresh
refused 1 "--yes starts without the question" "$M"
echo "warning  the kernel can hang the GPU" >>"$W/system"
refused 1 "1 warnings above" --yes "$M"
echo "error    this is no Linux" >>"$W/system"
refused 1 "1 errors above" --yes --anyway "$M"
fresh
echo 30.0 >"$W/idle"
refused 1 "other programs take 30 %" --yes "$M"
fresh
echo 9000000000 >"$GPU/mem_info_gtt_used"
refused 1 "9 GB of memory of the GPU are in use" --yes "$M"
fresh
mkdir "$W/proc/77"
ln -s /somewhere/moe "$W/proc/77/exe"
refused 1 "moe is running already" --yes "$M"
rm -r "$W/proc/77"
mv "$GPU/hwmon" "$GPU/away"
refused 1 "temperature of the GPU cannot be read" --yes "$M"
mv "$GPU/away" "$GPU/hwmon"
mv "$packed" "$packed.away"
refused 1 "scripts/serve.sh --prepare once" --yes --anyway "$M"
mv "$packed.away" "$packed"
"$BENCH" toy-server --port "$PORT" >/dev/null &
running=$!
until (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do sleep 0.1; done
refused 1 "port $PORT is in use" --yes --anyway "$M"
kill "$running"
wait "$running" 2>/dev/null || true
running=""
echo mine >"$W/mine.json"
refused 1 "exists already" --yes --out "$W/mine.json" "$M"
[ "$(cat "$W/mine.json")" = mine ] || fail "a file was overwritten"
refused 1 "no model in" --yes "$W/none"
for wrong in "--minutes 0" "--minutes 500" "--minutes 1x" "--max-temp 120" "--port 80" "--only both" "--users 4" "--out"; do
  # shellcheck disable=SC2086 # several words on purpose
  refused 2 "--help" $wrong
done
refused 2 "more than one directory" "$M" "$M"
passed "warnings, a busy machine, another server, a missing file and wrong calls are refused before a start"

fresh
echo "warning  the kernel can hang the GPU" >>"$W/system"
call 0 --yes --anyway --only switches --no-board --out "$OUT/mine.json" "$M"
starts 1
holds 'd["system_warnings"] == 1 and [s["name"] for s in d["starts"]] == ["switches"] and "board" not in d["machine"]["hardware"]'
[ -f "$OUT/mine.json" ] || fail "not the file that was named"
fresh
mv "$packed" "$packed.away"
call 0 --yes --plain --only defaults "$M"
mv "$packed.away" "$packed"
grep -q -- "--accuracy plain --head-screen off" "$W/calls" || fail "other weights than named: $(cat "$W/calls")"
holds 'd["weights"] == "plain" and "--accuracy plain" in d["starts"][0]["options"]'
fresh
echo 0.9.0 >"$W/version"
call 0 --yes "$M"
starts 1
says "no switches for moe 0.9.0"
holds '[s["name"] for s in d["starts"]] == ["defaults"] and "--ready-switches off" in d["starts"][0]["options"]'
passed "--only, --plain, --anyway and --out do what they say, and a version without switches has one start"

# The limit for the temperature.
CRIT="$GPU/hwmon/hwmon3/temp1_crit"
limit() {
  fresh
  [ "$1" = none ] || echo "$1" >"$CRIT"
  local text="$2"
  shift 2
  call 0 --dry-run "$@" "$M"
  says "$text"
}
limit none "at 95 this script stops. Linux names no limit for this GPU, so 95 is a guess"
limit 100000 "at 90 this script stops, 10 below the limit of the GPU"
limit 105000 "at 95 this script stops, 10 below the limit of the GPU"
limit 125000 "at 100 this script stops"
for nonsense in 0 50000 200000 none-at-all; do limit "$nonsense" "so 95 is a guess"; done
limit 100000 "at 85 this script stops, as you said" --max-temp 85
fresh
echo 90000 >"$CRIT"
refused 1 "--max-temp 90 is not below the limit of the GPU, 90" --yes --anyway --max-temp 90 "$M"
fresh
echo 100000 >"$CRIT"
call 0 --yes --only defaults "$M"
holds 'd["max_temp_c"] == 90 and d["max_temp_from"] == "gpu"'
fresh
mv "$GPU/hwmon" "$GPU/away"
blind="it will NOT stop when the GPU gets too hot"
refused 1 "$blind" --anyway "$M"
says "nobody is here to answer"
[[ "$out" = *"$blind"*"nobody is here to answer"* ]] || fail "said after the question: $out"
call 0 --yes --anyway --only defaults "$M"
says "$blind"
holds 'd["max_temp_c"] is None and d["max_temp_from"] == "no-sensor"'
mv "$GPU/away" "$GPU/hwmon"
passed "the limit for the temperature comes from the GPU, and a missing sensor is named before the question"

# This goes, here and there, after the first run on a real device.
never="This script has never run on a real device"
fresh
call 0 --help
says "$never"
call 0 --dry-run "$M"
says "$never"
refused 1 "$never" "$M"
[[ "$out" = *"$never"*"nobody is here to answer"* ]] || fail "said after the question: $out"
grep -qF "$never" "$ROOT/docs/help-us-test.md" || fail "docs/help-us-test.md does not say: $never"
passed "the script and its page say that it has never run on a real device"

# After a start that failed there is no second one.
fresh
echo no-start >"$W/behave"
call 1 --yes "$M"
starts 1
nothing_left
says "The last lines of its log"
says "abort limit 0.300 s"
kept
holds 'len(d["starts"]) == 1 and d["starts"][0]["result"] == "did-not-start" and d["starts"][0]["reason"] == "work-over-the-time-limit" and d["starts"][0]["exit_status"] == 1'
fresh
echo dies >"$W/behave"
call 1 --yes "$M"
starts 1
nothing_left
kept
holds 'd["starts"][0]["result"] == "ended" and d["starts"][0]["ready_s"] is not None'
passed "a server that fails is not started again, and the file says why it ended"

for mode in packs screens; do
  fresh
  echo "$mode" >"$W/behave"
  call 1 --yes "$M"
  starts 1
  nothing_left
  kept
  holds 'd["starts"][0]["result"] == "not-prepared" and d["starts"][0]["tasks"] == []'
done
fresh
echo keeps-memory >"$W/behave"
call 1 --yes "$M"
starts 1
says "Later: --only switches"
holds 'len(d["starts"]) == 1 and d["starts"][0]["result"] == "complete"'
fresh
echo stubborn >"$W/behave"
call 1 --yes "$M"
starts 1
[ "$(grep -c '^asked$' "$W/calls")" = 2 ] || fail "not asked twice: $(cat "$W/calls")"
says "had to be killed"
kill "$(cat "$W/toy")"
passed "no second start while the memory is not back or after a server that had to be killed"

# The machine switches off in the middle: nothing runs to the end, and what was measured is there.
fresh
(cd "$OUT" && exec "$S/measure.sh" --port "$PORT" --yes "$M") >"$W/said" 2>&1 </dev/null &
running=$!
until compgen -G "$OUT/*.part/defaults-decode-short/entry" >/dev/null; do
  kill -0 "$running" || fail "it ended by itself: $(cat "$W/said")"
  sleep 0.1
done
kill -KILL "$running"
wait "$running" 2>/dev/null || true
running=""
python3 -c 'import json, sys; assert json.load(open(sys.argv[1]))["report"]["scenarios"]' "$OUT"/*.part/defaults-decode-short/entry
kill "$(cat "$W/alive")"
until [ ! -e "$W/alive" ]; do sleep 0.1; done
passed "if everything ends at once, the tasks that were done are still there"

# An end from outside, while a task is measured.
interrupted() {
  local why="$1" signal="$2" want="$3" got=0
  shift 3
  fresh
  echo slow >"$W/behave"
  # A shell starts what runs in the background deaf to Ctrl-C.
  (cd "$OUT" && exec perl -e '$SIG{INT} = "DEFAULT"; exec @ARGV' "$S/measure.sh" --port "$PORT" --yes "$M") >"$W/said" 2>&1 </dev/null &
  running=$!
  until [ -e "$W/measuring" ]; do
    kill -0 "$running" || fail "it ended by itself: $(cat "$W/said")"
    sleep 0.1
  done
  "$@"
  [ "$signal" = none ] || kill -"$signal" "$running"
  for _ in $(seq $((LIMIT_S * 5))); do
    kill -0 "$running" 2>/dev/null || break
    sleep 0.2
  done
  ! kill -0 "$running" 2>/dev/null || fail "measure.sh goes on $LIMIT_S s after: $why. It said: $(cat "$W/said")"
  wait "$running" || got=$?
  running=""
  out="$(cat "$W/said")"
  [ "$got" = "$want" ] || fail "status $got, expected $want: $out"
  starts 1
  nothing_left
  grep -q '^stopped$' "$W/calls" || fail "the server did not end by itself"
  }
interrupted "Ctrl-C" INT 130 true
holds 'd["starts"][0]["result"] == "stopped" and d["starts"][0]["tasks"] == []'
interrupted "SIGTERM" TERM 143 true
holds 'd["starts"][0]["result"] == "stopped"'
hot() { echo 96000 >"$GPU/hwmon/hwmon3/temp1_input"; }
interrupted "the GPU has 96 degrees" none 1 hot
holds 'd["starts"][0]["result"] == "too-hot" and d["starts"][0]["gpu_temp_c"] == {"before": 41, "highest": 96}'
says "The GPU has 96 degrees: stopped."
lost() { rm "$GPU/hwmon/hwmon3/temp1_input"; }
interrupted "the sensor is gone" none 1 lost
holds 'd["starts"][0]["result"] == "no-temperature" and d["starts"][0]["gpu_temp_c"] == {"before": 41, "highest": 41}'
says "The temperature of the GPU can no longer be read: stopped."

# Ctrl-C in a terminal with "| tee": tee ends first, and nobody reads what is said from then on.
fresh
echo slow >"$W/behave"
(cd "$OUT" && exec perl -e '$SIG{INT} = "DEFAULT"; setpgrp(0, 0); exec @ARGV' \
  bash -c '"$@" 2>&1 | tee said-by-tee >/dev/null' - "$S/measure.sh" --port "$PORT" --yes --out "$OUT/mine.json" "$M") >/dev/null 2>&1 </dev/null &
running=$!
until [ -e "$W/measuring" ]; do
  kill -0 "$running" || fail "it ended by itself: $(cat "$OUT/said-by-tee")"
  sleep 0.1
done
kill -INT -- "-$running"
wait "$running" 2>/dev/null || true
running=""
for _ in $(seq $((LIMIT_S * 5))); do
  [ -e "$W/alive" ] || [ -e "$OUT/mine.json.part" ] || break
  sleep 0.2
done
[ ! -e "$W/alive" ] || fail "the server goes on after Ctrl-C with | tee"
rm "$OUT/said-by-tee"
holds 'd["starts"][0]["result"] == "stopped"'

# The same with one task done, and a server that does not end when it is asked.
#   ended_by WHY STATUS RESULT DEAF [options]      DEAF: once or always
ended_by() {
  local why="$1" want="$2" result="$3" deaf="$4" got=0
  shift 4
  fresh
  echo one-task >"$W/behave"
  echo "$deaf" >"$W/deaf"
  [ "$why" != "the GPU is at 91 of 100 degrees" ] || echo 100000 >"$GPU/hwmon/hwmon3/temp1_crit"
  # A process group of its own, because Ctrl-C reaches everything in the terminal.
  (cd "$OUT" && exec perl -e '$SIG{INT} = "DEFAULT"; setpgrp(0, 0); exec @ARGV' "$S/measure.sh" --port "$PORT" --yes "$@" "$M") \
    >"$W/said" 2>&1 </dev/null &
  running=$!
  for _ in $(seq $((LIMIT_S * 10))); do
    [ ! -e "$W/second-task" ] || break
    kill -0 "$running" 2>/dev/null || fail "it ended before the second task: $(cat "$W/said")"
    sleep 0.1
  done
  [ -e "$W/second-task" ] || fail "no second task after $LIMIT_S s: $(cat "$W/said")"
  case "$why" in
  "the GPU is at 91 of 100 degrees") echo 91000 >"$GPU/hwmon/hwmon3/temp1_input" ;;
  Ctrl-C) kill -INT -- "-$running" ;;
  esac
  for _ in $(seq $((LIMIT_S * 5))); do
    kill -0 "$running" 2>/dev/null || break
    sleep 0.2
  done
  ! kill -0 "$running" 2>/dev/null || fail "measure.sh goes on $LIMIT_S s after: $why (server deaf: $deaf). It said: $(cat "$W/said")"
  wait "$running" || got=$?
  running=""
  out="$(cat "$W/said")"
  [ "$got" = "$want" ] || fail "status $got, expected $want, after: $why: $out"
  starts 1
  if [ "$deaf" = always ]; then
    says "had to be killed"
  else
    [ "$(grep -cE '^(asked|stopped)$' "$W/calls")" = 2 ] || fail "not ended by the second signal after: $why: $(cat "$W/calls")"
    nothing_left
  fi
  sleep 0.5
  [ -z "$(processes)" ] || fail "still running after: $why (server deaf: $deaf): $(processes)"
  holds 'len(d["starts"]) == 1 and d["starts"][0]["result"] == "'"$result"'"'
  holds '[(t["task"], t["result"], t["report"]["scenarios"][0]["counted_runs"]) for t in d["starts"][0]["tasks"]] == [("decode-short", "complete", 5)]'
}
for deaf in once always; do
  ended_by "the GPU is at 91 of 100 degrees" 1 too-hot "$deaf"
  ended_by Ctrl-C 130 stopped "$deaf"
done
# The end of the time, in seconds instead of minutes.
sed -i.before 's/SECONDS + MINUTES \* 60/SECONDS + MINUTES/' "$S/measure.sh"
for deaf in once always; do
  ended_by "the time is over" 1 time-limit "$deaf" --minutes 20
done
passed "a server that does not listen is ended too, no process is left, and the task that was done is in the file"
fresh
echo never-ready >"$W/behave"
over="the time was over after 5 s"
call 1 --yes --minutes 5 "$M"
over=""
starts 1
nothing_left
kept
holds 'd["starts"][0]["result"] == "time-limit" and d["starts"][0]["ready_s"] is None'
passed "Ctrl-C, the temperature and the end of the time stop the server and keep the file"

if grep -nE '\b(curl|wget|nc|ssh|scp|git|ftp|telnet|socat)\b' "$S/measure.sh" | grep -v '^[0-9]*:#'; then fail "a program that could send something"; fi
# shellcheck disable=SC2016 # the port stays a name
[ "$(grep -oE '/dev/tcp/[^ "/]+|https?://[^/" ]+' "$S/measure.sh" | sort -u | tr '\n' ' ')" = '/dev/tcp/127.0.0.1 http://127.0.0.1:$PORT https://github.com ' ] ||
  fail "another address in measure.sh"
passed "the script names no address but this machine, and the form it only prints"

echo "ALL $n PASSED"
