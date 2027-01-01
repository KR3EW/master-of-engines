#!/usr/bin/env bash
# Measures MoE on this machine, without and with the switches of scripts/serve.sh, and writes one file.
# Opens no connection but the one to the server it starts itself, on 127.0.0.1.
#
# See usage() below, or run: scripts/measure.sh --help
set -euo pipefail
export LC_ALL=C
umask 022

usage() {
  cat <<'EOF'
Measures MoE on this machine and writes one file with the result. Sends nothing: what happens with the
file is up to you.

usage: scripts/measure.sh [--dry-run] [options] [MODEL_DIR]

It looks at the system, starts the server as the program is made (serve.sh --switches-off), measures
four short tasks, stops it, and does the same with nearly all switches on (serve.sh). One server at a
time, on 127.0.0.1 only. Do not use that server for anything else meanwhile.

This script has never run on a real device, only with stand-ins for the server and the GPU.

  MODEL_DIR    the directory of the model (default: the one of scripts/get-model.sh)
  --dry-run    look at the system and say what would be done; start, load and write nothing
  --yes        do not ask before the first start
  --only NAME  only one of the two starts: defaults or switches
  --plain      measure without the files of "serve.sh --prepare", with --accuracy plain in both starts
  --minutes N  stop after so many minutes, 5 to 120 (default 45). What is measured by then is kept
  --max-temp C stop when the GPU reports this temperature, 60 to 100 degrees (default: 10
               below the critical limit Linux names for the GPU, and 95 if it names none)
  --port N     the port of the server (default 18080)
  --out FILE   the file to write (default: moe-measure-VERSION-HOUR.json in this directory)
  --no-board   leave out the model name of the computer or its board
  --anyway     go on although the look at the system found something
  --help       this text

WHAT IT GUARDS
  - It asks first, and it does not start beside another server of MoE, with too little free memory, on
    another GPU or Mesa, on a version of Linux that can hang this GPU, or while the machine is busy.
    --anyway overrules these, but never a port in use or a missing model.
  - The server stops itself if a piece of work takes the GPU longer than 0.3 seconds, as always.
  - The second start comes only if the first went well, its server has ended and the GPU has its
    memory back. A server that failed is never started again.
  - Ctrl-C, the end of the time and the temperature stop the server and keep what was measured. The
    temperature is read once a second where Linux shows it; that does not replace good cooling. A server
    that does not end when it is asked twice is killed after a minute.

WHAT IS IN THE FILE
  - the versions of MoE and Mesa, the number of warnings about the system, the options of this call
    that matter, and the time in UTC, cut to the hour
  - the description of the machine by "moe-bench machine": processor, memory, GPU, model of the computer
    (not with --no-board), power source and profile, Linux, drivers, how busy it was
  - for each start: the switches, how it ended, seconds until the first answer, temperature of the GPU
    before and at most, and the report of moe-bench for each task, with every single run
WHAT IS NOT
  - host name, user name, addresses, paths, serial numbers, variables, the log of the server, and any text
    the model wrote. moe-bench checks its parts for such things before it writes them, this script its own.
    docs/bench-privacy.md has the whole list.

While it runs there is a directory beside the file, with .part at the end of its name. It stays if a start
fails, for the log of the server in it, and if the machine hangs or switches off: then it has the reports
of the tasks that were done. The log can have paths in it.

Variables: MOE_INSTALL_DIR, if scripts/install.sh was called with --dir. All others that begin with
MOE_ are left out, so that everybody measures the same.

Exit status: 0 everything was measured, 1 something was not (the file says what), 2 a wrong call,
130 or 143 stopped by you.
EOF
}
die() {
  printf 'error    %s\n' "$*" >&2
  exit 1
}
wrong_call() {
  printf 'error    %s\nTry: scripts/measure.sh --help\n' "$*" >&2
  exit 2
}
# Whoever read the output is gone, as with Ctrl-C and "| tee": the server has to be stopped all the same.
# The empty line takes along what an old bash still holds back, or it would end up in the next file.
unheard() {
  exec >/dev/null
  echo
}
# A terminal that was closed gives an error and no signal.
say() { printf '%s\n' "$*" || unheard; }

# Where Linux shows the machine, and how long things may take, in seconds.
SYS=/sys
PROC=/proc
IDLE_S=10  # how long the load of the machine is watched
PAUSE_S=60 # between the two starts, to cool down
FREE_S=60  # until the GPU has its memory back
STOP_S=45  # until a server that was asked to stop has ended; serve.sh gives a service the same
TASKS="decode-short agent-prose agent-code prefill-8k"
MODEL_ID=mistral5-nano

DRY=0 YES=0 ONLY="" PLAIN=0 MINUTES=45 MAX_TEMP="" PORT=18080 OUT="" BOARD=1 ANYWAY=0 model=""
# A whole number from $2 to $3.
number() { [[ "$1" =~ ^[1-9][0-9]{0,4}$ ]] && [ "$1" -ge "$2" ] && [ "$1" -le "$3" ]; }
while [ "$#" -gt 0 ]; do
  case "$1" in
  --dry-run) DRY=1 ;;
  --yes) YES=1 ;;
  --plain) PLAIN=1 ;;
  --no-board) BOARD=0 ;;
  --anyway) ANYWAY=1 ;;
  --only | --minutes | --max-temp | --port | --out)
    [ "$#" -ge 2 ] && [ -n "$2" ] || wrong_call "$1 needs a value"
    case "$1" in
    --only) ONLY="$2" ;;
    --minutes) MINUTES="$2" ;;
    --max-temp) MAX_TEMP="$2" ;;
    --port) PORT="$2" ;;
    --out) OUT="$2" ;;
    esac
    shift
    ;;
  -h | --help)
    usage
    exit 0
    ;;
  -*) wrong_call "unknown option: $1" ;;
  *)
    [ -n "$1" ] || wrong_call "the directory of the model has no name"
    [ -z "$model" ] || wrong_call "more than one directory of a model"
    model="$1"
    ;;
  esac
  shift
done
case "$ONLY" in "" | defaults | switches) ;; *) wrong_call "--only takes defaults or switches, not $ONLY" ;; esac
number "$MINUTES" 5 120 || wrong_call "--minutes takes a number from 5 to 120"
[ -z "$MAX_TEMP" ] || number "$MAX_TEMP" 60 100 || wrong_call "--max-temp takes a number from 60 to 100"
number "$PORT" 1024 65535 || wrong_call "--port takes a number from 1024 to 65535"

[ -n "${HOME:-}" ] || die "HOME is not set"
# Everybody measures the same, whatever is set here.
for name in ${!MOE_@}; do [ "$name" = MOE_INSTALL_DIR ] || unset "$name"; done
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data="${XDG_DATA_HOME:-$HOME/.local/share}"
install="${MOE_INSTALL_DIR:-$data/moe}"
moe="$install/current/moe"
bench="$install/current/moe-bench"
[ -x "$moe" ] && [ -x "$bench" ] || die "no complete installation in $install. scripts/install.sh makes one;" \
  "if it was called with --dir, set MOE_INSTALL_DIR"
[ -n "$model" ] || model="$data/moe-models/NemoChonk-Nano-95B-A7B-Preview"
[ -f "$model/params.json" ] || die "no model in $model. scripts/get-model.sh loads it"
model="$(cd -- "$model" && pwd)"
version="$("$moe" --version 2>/dev/null || true)"
version="${version#moe }"
[[ "$version" =~ ^[0-9]+(\.[0-9]+)+(-rc\.[0-9]+)?$ ]] || die "the program in $install does not say its version"
"$moe" prepare --help >/dev/null 2>&1 || die "moe $version is too old for this; scripts/install.sh installs a newer one"

# ---------------------------------------------------------------- the two starts

# Sets ARGS to the call of serve.sh for a start.
arguments() {
  ARGS=()
  [ "$1" = switches ] || ARGS+=(--switches-off)
  [ "$2" = start ] || ARGS+=(--print)
  ARGS+=("$model" --model-id "$MODEL_ID" --port "$PORT")
  [ "$PLAIN" = 0 ] || ARGS+=(--accuracy plain --head-screen off)
}
# What serve.sh makes of it, without the directories: sets PROFILE and OPTIONS.
describe() {
  local line
  arguments "$1" print
  line="$("$here/serve.sh" "${ARGS[@]}")" || exit 1
  OPTIONS="${line##*/kernel-cache }"
  OPTIONS="${OPTIONS/ --port $PORT/}"
  PROFILE=radeon-8060s
  if [[ "$line" =~ /(radeon-8060s-all[-0-9.]*\.json)\ --kernel-cache\  ]]; then PROFILE="${BASH_REMATCH[1]}"; fi
  [[ "$OPTIONS" =~ ^[a-z0-9\ .=-]+$ ]] || die "the options of serve.sh are not understood"
}
describe switches
STARTS="defaults switches"
# The switches are in a file for each version. The options alone do not tell: --switches-off can name
# one that is off anyway.
if [ "$PROFILE" = radeon-8060s ]; then
  [ "$ONLY" != switches ] || die "scripts/serve.sh has no switches for moe $version"
  say "note     scripts/serve.sh has no switches for moe $version, so there is only one start"
  STARTS=defaults
fi
[ -z "$ONLY" ] || STARTS="$ONLY"

# ---------------------------------------------------------------- the look at the system

WARNINGS=0
ERRORS=0
warn() {
  printf 'warning  %s\n' "$*"
  WARNINGS=$((WARNINGS + 1))
}
bad() {
  printf 'error    %s\n' "$*"
  ERRORS=$((ERRORS + 1))
}

# The first file of these that holds a number: sets READ, or nothing.
number_in() {
  local file
  READ=""
  for file in "$@"; do
    [ -r "$file" ] && read -r READ <"$file" && [[ "$READ" =~ ^[0-9]{1,15}$ ]] && return 0
    READ=""
  done
  return 1
}
GPU=""
for card in "$SYS"/class/drm/card[0-9]*/device; do
  [ -r "$card/vendor" ] && [ -r "$card/device" ] || continue
  if [ "$(cat "$card/vendor")" = 0x1002 ] && [ "$(cat "$card/device")" = 0x1586 ]; then
    GPU="$card"
    break
  fi
done
# Bytes of memory the GPU has in use: sets USED, or nothing.
gpu_memory() {
  local own
  USED=""
  number_in "$GPU/mem_info_vram_used" || return 1
  own="$READ"
  number_in "$GPU/mem_info_gtt_used" || return 1
  USED=$((own + READ))
}
gpu_temperature() {
  local sensor
  TEMP=""
  for sensor in "$GPU"/hwmon/hwmon*/temp1_input; do
    number_in "$sensor" || continue
    TEMP=$((READ / 1000))
    SENSOR="${sensor%_input}"
    return 0
  done
  return 1
}
# Where this script stops: what the call says, or 10 degrees below the critical limit of the same sensor,
# or 95. The kernel driver names no such limit for every GPU, and 95 is a guess.
temperature_limit() {
  local critical=""
  if number_in "${SENSOR}_crit" && [ "$READ" -ge 80000 ] && [ "$READ" -le 125000 ]; then critical=$((READ / 1000)); fi
  if [ -n "$MAX_TEMP" ]; then
    LIMIT_FROM=option
    LIMIT_TEXT=", as you said"
    [ -z "$critical" ] || [ "$MAX_TEMP" -lt "$critical" ] ||
      bad "--max-temp $MAX_TEMP is not below the limit of the GPU, $critical"
  elif [ -n "$critical" ]; then
    LIMIT_FROM=gpu
    MAX_TEMP=$((critical - 10))
    LIMIT_TEXT=", 10 below the limit of the GPU"
    if [ "$MAX_TEMP" -gt 100 ]; then
      MAX_TEMP=100
      LIMIT_TEXT="; the limit of the GPU is $critical"
    fi
  else
    LIMIT_FROM=default
    MAX_TEMP=95
    LIMIT_TEXT=". Linux names no limit for this GPU, so 95 is a guess"
  fi
}
port_in_use() { (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; }

look() {
  local status=0 text exe
  # The same look as before an installation; it writes nothing.
  text="$("$here/install.sh" --dry-run --no-link --dir "$install" 2>&1)" || status=$?
  grep -E '^(ok|warning|error) ' <<<"$text" || true
  WARNINGS="$(grep -c '^warning ' <<<"$text" || true)"
  ERRORS="$(grep -c '^error ' <<<"$text" || true)"
  [ "$status" = 0 ] || [ "$ERRORS" -gt 0 ] || bad "the look at the system by install.sh failed"
  MESA="$(sed -n -E 's/^(ok|warning) +Mesa ([0-9]+(\.[0-9]+)+) .*/\2/p' <<<"$text" | head -n 1)"

  for exe in "$PROC"/[0-9]*/exe; do
    case "$(readlink -- "$exe" 2>/dev/null || true)" in
    */moe | "*/moe (deleted)")
      warn "moe is running already. Stop it first: two at once do not fit into the memory"
      break
      ;;
    esac
  done
  if gpu_memory && [ "$USED" -gt 4294967296 ]; then
    warn "$((USED / 1000000000)) GB of memory of the GPU are in use. Close what uses it"
  fi
  if gpu_temperature; then
    temperature_limit
    say "ok       the GPU has $TEMP degrees; at $MAX_TEMP this script stops$LIMIT_TEXT"
  else
    MAX_TEMP=95
    warn "the temperature of the GPU cannot be read, so this script cannot stop when it gets too hot"
  fi
  if port_in_use; then bad "port $PORT is in use. Choose another one with --port"; fi
  if [ "$PLAIN" = 0 ] && ! compgen -G "${XDG_CACHE_HOME:-$HOME/.cache}/moe/fast-v1-*.moepack" >/dev/null; then
    bad "the closer weights are not made yet. The server would make them while it is measured, and the second" \
      "start would use others than the first. Run scripts/serve.sh --prepare once (ten minutes to an hour), or" \
      "measure with --plain"
  fi
}
MESA="" SENSOR="" LIMIT_FROM=no-sensor LIMIT_TEXT=""
look

# ---------------------------------------------------------------- the file

hour="$(date -u +%Y-%m-%dT%H)"
if [ -z "$OUT" ]; then
  OUT="moe-measure-$version-${hour//[-:]/}.json"
  for ((i = 2; i < 100; i++)); do
    [ -e "$OUT" ] || [ -e "$OUT.part" ] || break
    OUT="moe-measure-$version-${hour//[-:]/}-$i.json"
  done
fi
case "$OUT" in /*) ;; *) OUT="./$OUT" ;; esac # also for a name that begins with -
out_dir="$(dirname -- "$OUT")"
if [ -e "$OUT" ] || [ -L "$OUT" ] || [ -e "$OUT.part" ]; then
  bad "$OUT or $OUT.part exists already; name another file with --out"
elif [ ! -d "$out_dir" ] || [ ! -w "$out_dir" ]; then
  bad "this user cannot write to $out_dir; name another file with --out"
fi

plan() {
  local name
  say ""
  say "The plan: at most $MINUTES minutes, most of it loading. Each start is measured with"
  say "  $TASKS"
  say "six times each, the first does not count."
  for name in $STARTS; do
    describe "$name"
    say "  $name: $PROFILE $OPTIONS"
  done
  say "The result goes to $OUT. Nothing is sent."
  say ""
  # This sentence goes, here, in usage() and in docs/help-us-test.md, after the first run on a device.
  say "This script has never run on a real device, only with stand-ins for the server and the GPU."
  [ "$LIMIT_FROM" != no-sensor ] ||
    say "It cannot read the temperature, so it will NOT stop when the GPU gets too hot. Watch it yourself."
}
plan

if [ "$DRY" = 1 ]; then
  say ""
  board=()
  [ "$BOARD" = 1 ] || board=(--no-board)
  "$bench" machine --idle-seconds 0 ${board[@]+"${board[@]}"} ||
    say "note     the machine cannot be described without private data; the file would have no description"
  say ""
  say "$ERRORS errors, $WARNINGS warnings. Nothing was started or written."
  if [ "$ERRORS" = 0 ] && { [ "$WARNINGS" = 0 ] || [ "$ANYWAY" = 1 ]; }; then exit 0; fi
  say "With them it would not start. --anyway overrules warnings, not errors."
  exit 1
fi
[ "$ERRORS" = 0 ] || die "$ERRORS errors above. Nothing was started or written"
stop_on_warnings() {
  [ "$WARNINGS" = 0 ] || [ "$ANYWAY" = 1 ] ||
    die "$WARNINGS warnings above. Nothing was started. If you want to measure in spite of them: --anyway"
}
stop_on_warnings

if [ "$YES" = 0 ]; then
  say ""
  say "This is full load for the GPU and the memory. The machine this was developed on failed under load, and"
  say "we do not know why. Save your work, close everything else, and do not do this on a machine you cannot do"
  say "without. You do it at your own risk. docs/help-us-test.md says more."
  [ -t 0 ] || die "nobody is here to answer. --yes starts without the question"
  read -r -p "Start? Type yes: " answer || answer=""
  [ "$answer" = yes ] || die "nothing was started"
fi

# ---------------------------------------------------------------- measuring

# Beside the result and not in /tmp: if the machine hangs, what was measured until then is still here.
mkdir -- "$OUT.part" || die "$OUT.part could not be made"
WORK="$(cd -- "$OUT.part" && pwd)"
SERVER="" BENCH_PID="" KEEP_LOG=0 BEGUN=0 WRITTEN=0 FORCED=0
NAME="" RESULT="" REASON="" STATUS=null READY=null BEFORE=null HIGHEST=null
ALL_COMPLETE=1

alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }

# Waits until the process $1 has ended, at most $2 seconds.
gone_within() {
  local i
  for ((i = 0; i < $2 * 5; i++)); do
    alive "$1" || return 0
    sleep 0.2
  done
  ! alive "$1"
}

stop_bench() {
  [ -n "$BENCH_PID" ] || return 0
  kill -TERM "$BENCH_PID" 2>/dev/null || true
  wait "$BENCH_PID" 2>/dev/null || true
  BENCH_PID=""
}

# The first signal lets running answers end, the second ends them. SIGKILL is the last resort, as
# systemd does it with the service of serve.sh.
stop_server() {
  [ -n "$SERVER" ] || return 0
  if alive "$SERVER"; then
    say "Stopping the server."
    kill -TERM "$SERVER" 2>/dev/null || true
    if ! gone_within "$SERVER" "$STOP_S"; then
      kill -TERM "$SERVER" 2>/dev/null || true
      if ! gone_within "$SERVER" "$(((STOP_S + 2) / 3))"; then
        FORCED=1
        kill -KILL "$SERVER" 2>/dev/null || true
        say "The server did not end and had to be killed. Better restart the machine before the next start."
        # One that hangs in the driver does not end even now, and waiting for it would never end either.
        if ! gone_within "$SERVER" 10; then
          say "It is still there. Only a restart of the machine ends it."
          SERVER="" KEEP_LOG=1
          return 0
        fi
      fi
    fi
  fi
  wait "$SERVER" 2>/dev/null || true
  SERVER=""
}

# Why a server ended, in one of our own words: the log itself can have paths in it.
reason_of() {
  if grep -q "safety stop" "$1"; then
    REASON=work-over-the-time-limit
  elif grep -qi -e "device.lost" -e "device_lost" "$1"; then
    REASON=gpu-lost
  elif grep -qi -e "out.of.memory" -e "out_of_.*memory" -e "cannot allocate" "$1"; then
    REASON=out-of-memory
  elif grep -qi "mesa" "$1"; then
    REASON=driver
  else
    REASON=unknown
  fi
}

# Whether the log of the server has a line with this event and this state.
logged() { awk -v event="\"event\":\"$1\"" -v state="\"state\":\"$2\"" 'index($0, event) && index($0, state) { found = 1 } END { exit !found }' "$log"; }

# Waits for the process $1. If something else ends the wait, RESULT says what.
watch() {
  local blind=0
  while alive "$1"; do
    if ! alive "$SERVER"; then
      RESULT="$2"
    elif [ "$SECONDS" -ge "$DEADLINE" ]; then
      RESULT=time-limit
    elif gpu_temperature; then
      if [ "$HIGHEST" = null ] || [ "$TEMP" -gt "$HIGHEST" ]; then HIGHEST="$TEMP"; fi
      [ "$TEMP" -lt "$MAX_TEMP" ] || RESULT=too-hot
      blind=0
    elif [ "$LIMIT_FROM" != no-sensor ]; then
      # It could be read when this script asked whether to start. One look may fail, five in a row do not.
      blind=$((blind + 1))
      [ "$blind" -lt 5 ] || RESULT=no-temperature
    fi
    [ -z "$RESULT" ] || return 1
    sleep 1
  done
  wait "$1"
}

# One line of JSON from a file of moe-bench. Its strings have no line breaks.
one_line() { sed -E 's/^ +//' "$1" | tr -d '\n'; }

# What is known about the start that runs. Every part is a file of its own that is there as a whole or
# not at all, so a signal at any moment leaves sound JSON.
end_of_start() {
  local quoted=null task comma=""
  [ -z "$REASON" ] || quoted="\"$REASON\""
  [ "$RESULT" = complete ] || ALL_COMPLETE=0
  {
    printf '{"name":"%s","profile":"%s","options":"%s","tasks":[' "$NAME" "$PROFILE" "$OPTIONS"
    for task in $TASKS; do
      [ -f "$WORK/$NAME-$task/entry" ] || continue
      printf '%s\n' "$comma"
      cat "$WORK/$NAME-$task/entry"
      comma=,
    done
    printf '],"result":"%s","reason":%s,"exit_status":%s,"ready_s":%s,' "$RESULT" "$quoted" "$STATUS" "$READY"
    printf '"gpu_temp_c":{"before":%s,"highest":%s}}' "$BEFORE" "$HIGHEST"
  } >"$WORK/start-$NAME"
  NAME=""
}

write_file() {
  local machine=null name comma="" limit="$MAX_TEMP"
  [ "$LIMIT_FROM" != no-sensor ] || limit=null
  [ "$BEGUN" = 1 ] && [ "$WRITTEN" = 0 ] || return 0
  WRITTEN=1
  [ ! -s "$WORK/machine.json" ] || machine="$(one_line "$WORK/machine.json")"
  {
    printf '{"format":"moe-measure","format_version":"0.1","created_utc":"%s:00:00Z",\n' "$hour"
    printf '"moe":"%s","mesa":"%s","weights":"%s",' "$version" "${MESA:-unknown}" "$([ "$PLAIN" = 1 ] && echo plain || echo prepared)"
    printf '"system_warnings":%s,"time_limit_min":%s,' "$WARNINGS" "$MINUTES"
    printf '"max_temp_c":%s,"max_temp_from":"%s",\n' "$limit" "$LIMIT_FROM"
    printf '"machine":%s,\n"starts":[\n' "$machine"
    for name in $STARTS; do
      [ -f "$WORK/start-$name" ] || continue
      printf '%s' "$comma"
      cat "$WORK/start-$name"
      comma=$',\n'
    done
    printf '\n]}\n'
  } >"$WORK/result"
  # moe-bench has checked its parts. This is for the rest, which has only words from above.
  if grep -qF -e "$HOME/" -e "$WORK" -e "://" "$WORK/result" || grep -qE '/(home|root|Users)/' "$WORK/result"; then
    KEEP_LOG=1
    say "error    the result has a path in it, so it was not written. That is an error of this script: please report it." >&2
    return 1
  fi
  if ! (set -C && cat "$WORK/result" >"$OUT"); then
    KEEP_LOG=1
    say "error    $OUT could not be written. The result is in $WORK/result" >&2
    return 1
  fi
}

finish() {
  local code=$?
  trap '' INT TERM HUP
  trap unheard PIPE
  trap - EXIT
  set +e
  stop_bench
  stop_server
  if [ -n "$NAME" ]; then
    RESULT="${RESULT:-stopped}"
    end_of_start
  fi
  if [ "$BEGUN" = 1 ]; then
    write_file || code=1
    if [ -s "$WORK/table" ]; then
      say ""
      cat "$WORK/table"
    fi
    say ""
    [ ! -f "$OUT" ] || {
      say "The result is in $OUT."
      say "Nothing was sent. Read the file, and if you want us to have it, attach it to this form:"
      say "https://github.com/KR3EW/master-of-engines/issues/new?template=test-report.yml"
    }
  fi
  if [ "$KEEP_LOG" = 1 ]; then
    say "The log of the server stays here, and only here: $WORK"
  else
    rm -rf -- "$WORK"
  fi
  exit "$code"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
trap 'unheard; exit 141' PIPE

# moe-bench refuses to write a file with the name of this machine or user in it. If that is a common
# word, such as amd or moe, it refuses every file: better to know before an hour of work.
mkdir "$WORK/try"
if ! "$bench" run --toy --toy-tok-per-s 4000 --scenarios decode-short --runs 1 --warmup 0 --no-determinism --remote \
  --label defaults --out-dir "$WORK/try" --quiet >"$WORK/try/said" 2>&1; then
  tail -n 2 "$WORK/try/said" >&2
  die "moe-bench cannot write a report here, see above. If it is about the host name or user name of this" \
    "machine, that name is also a word of every report. Nothing was started"
fi
board=()
[ "$BOARD" = 1 ] || board=(--no-board)
if "$bench" machine --idle-seconds "$IDLE_S" ${board[@]+"${board[@]}"} --out "$WORK/machine.json" >"$WORK/said" 2>&1; then
  busy="$(sed -n -E 's/^ *"idle_cpu_pct": ([0-9]+)(\.[0-9]+)?,?$/\1/p' "$WORK/machine.json")"
  if [ "${busy:-0}" -ge 5 ]; then
    warn "other programs take $busy % of the processor. Close them"
    stop_on_warnings
  fi
else
  rm -f -- "$WORK/machine.json"
  tail -n 1 "$WORK/said"
  say "note     the machine cannot be described without private data, so the file has no description of it"
fi

# One start: $1 is its name. Returns 0 if another one may follow.
measure() {
  local log="$WORK/server-$1.log" began=$SECONDS task report got state
  if port_in_use; then die "port $PORT is in use now"; fi
  describe "$1"
  arguments "$1" start
  NAME="$1" RESULT="" REASON="" STATUS=null READY=null BEFORE=null HIGHEST=null
  if gpu_temperature; then BEFORE="$TEMP" HIGHEST="$TEMP"; fi
  say ""
  say "Starting: $NAME. Loading takes minutes. Ctrl-C stops everything and keeps what was measured."
  BEGUN=1
  sync
  "$here/serve.sh" "${ARGS[@]}" >"$log" 2>&1 </dev/null &
  SERVER=$!
  "$bench" ready --url "http://127.0.0.1:$PORT" --model "$MODEL_ID" --timeout-s "$((MINUTES * 60 + 60))" >"$WORK/said" 2>&1 &
  BENCH_PID=$!
  if watch "$BENCH_PID" did-not-start; then
    BENCH_PID=""
    READY=$((SECONDS - began))
    say "It answers after $READY seconds."
    # With other weights than those asked for, or while it makes them, the numbers would say nothing.
    if [ "$PLAIN" = 0 ] && { ! logged accuracy used || logged preparation waiting; }; then
      RESULT=not-prepared
    fi
  elif [ -z "$RESULT" ]; then
    RESULT=no-answer
  fi

  local first=1
  for task in $TASKS; do
    [ -z "$RESULT" ] || break
    say "Measuring: $task"
    mkdir "$WORK/$NAME-$task"
    # One report per task, so that an early end costs one task only. The fixed text is written once.
    more=()
    [ "$first" = 1 ] || more=(--no-determinism)
    "$bench" run --url "http://127.0.0.1:$PORT" --model "$MODEL_ID" --label "$NAME" --scenarios "$task" --remote --quiet \
      --out-dir "$WORK/$NAME-$task" ${more[@]+"${more[@]}"} >"$WORK/said" 2>&1 &
    BENCH_PID=$!
    got=0
    watch "$BENCH_PID" ended || got=$?
    [ -z "$RESULT" ] || break
    BENCH_PID=""
    report="$WORK/$NAME-$task/moe-bench-report-$NAME.json"
    state=complete
    [ "$got" = 0 ] || state=incomplete
    [ "$state" = complete ] || INCOMPLETE=1
    first=0
    {
      printf '{"task":"%s","result":"%s","report":' "$task" "$state"
      if [ -s "$report" ]; then one_line "$report"; else printf 'null'; fi
      printf '}'
    } >"$WORK/$NAME-$task/new"
    mv -- "$WORK/$NAME-$task/new" "$WORK/$NAME-$task/entry"
    sync
    { grep -E ' (median|no counted run) ' "$WORK/said" || tail -n 1 "$WORK/said"; } | sed "s/^/$NAME  /" | tee -a "$WORK/table"
  done

  stop_bench
  if ! alive "$SERVER"; then
    STATUS=0
    wait "$SERVER" || STATUS=$?
    SERVER=""
    # It can have ended between two looks.
    case "$RESULT" in did-not-start | ended) ;; *) RESULT=ended ;; esac
    reason_of "$log"
  fi
  stop_server
  [ -n "$RESULT" ] || RESULT="$([ "$INCOMPLETE" = 0 ] && echo complete || echo incomplete)"
  case "$RESULT" in
  complete | incomplete) ;;
  time-limit) say "The $MINUTES minutes are over." ;;
  too-hot) say "The GPU has $HIGHEST degrees: stopped." ;;
  no-temperature) say "The temperature of the GPU can no longer be read: stopped." ;;
  not-prepared) say "The server lacks a file that it would make while it is measured. Run scripts/serve.sh --prepare again, or use --plain." ;;
  *)
    say "That did not work: $RESULT${REASON:+, $REASON}. The last lines of its log:"
    tail -n 5 "$log"
    ;;
  esac
  case "$RESULT:$READY" in did-not-start:* | ended:* | no-answer:* | not-prepared:* | time-limit:null) KEEP_LOG=1 ;; esac
  TOOK=$((SECONDS - began))
  case "$RESULT" in complete | incomplete) got=0 ;; *) got=1 ;; esac
  end_of_start
  return "$got"
}

# Whether the GPU has its memory back: no more in use than before, and 1.5 GiB, three times in a row.
memory_is_back() {
  local i low=0
  for ((i = 0; i < FREE_S; i++)); do
    gpu_memory || return 1
    if [ "$USED" -le $((USED_BEFORE + 1610612736)) ]; then low=$((low + 1)); else low=0; fi
    [ "$low" -lt 3 ] || return 0
    sleep 1
  done
  return 1
}

DEADLINE=$((SECONDS + MINUTES * 60))
USED_BEFORE=""
if gpu_memory; then USED_BEFORE="$USED"; fi
TOOK=0
INCOMPLETE=0
left="$STARTS"
for name in $STARTS; do
  left="${left#"$name"}"
  left="${left# }"
  INCOMPLETE=0
  measure "$name" || break
  [ -n "$left" ] || break
  if [ "$FORCED" = 1 ]; then
    say "So there is no second start. Later: --only $left"
    break
  fi
  if [ -z "$USED_BEFORE" ] || ! memory_is_back; then
    say "It is not certain that the GPU has its memory back, so there is no second start. Later: --only $left"
    break
  fi
  if [ $((SECONDS + PAUSE_S + TOOK)) -ge "$DEADLINE" ]; then
    say "There is not enough time left for the second start. Later: --only $left"
    break
  fi
  say "The next start follows in $PAUSE_S seconds."
  sleep "$PAUSE_S"
done
[ -z "$left" ] && [ "$ALL_COMPLETE" = 1 ] || exit 1
