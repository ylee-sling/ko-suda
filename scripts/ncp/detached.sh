#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# detached.sh <env-file> <log> <command...> -- what a tmux session started by env.sh's start_tmux runs (tmux execs
# it directly, with no shell in between, so the command's words arrive as they were given).
#
#   * The environment. A session gets the tmux server's environment, which can be older than the shell that asked
#     for the job (a server started days ago keeps its PATH and its variables). So everything exported here is
#     dropped except what tmux sets for the pane (TMUX, TMUX_PANE, TERM), and the environment start_tmux wrote is
#     read instead: <env-file>, mode 600 because it can hold HF_TOKEN, deleted as soon as it is read.
#   * The log. Everything the command prints, stdout and stderr, is shown in the pane and appended to <log>, between
#     a "job started" line and a "job exited with N" line. Nothing else is written there.
#   * Stopping. `tmux kill-session` sends SIGHUP to this script only. So the command runs in the background (stdin
#     from /dev/null) while this script waits, and SIGHUP, SIGTERM or SIGINT to this script stops it: SIGTERM to
#     every process of the session's group but this script (an attached Ctrl-C also reaches the command itself).
#     A killed session never leaves the job running without it. (A llama-server runs in a session of its own:
#     ko_suda.stage0 stops its servers when it gets SIGTERM or SIGHUP.)
#   * The exit code. When the command ends, also when it is stopped, its exit code is written to <log> with ".exit"
#     in place of ".log" (stage0.log -> stage0.exit), after the log's last line.
set -uo pipefail
envfile="$1"
logfile="$2"
shift 2
status="${logfile%.log}.exit"
stamp() { date '+%F %T'; }

if [[ ! -f "$envfile" ]]; then
  echo "[$(stamp)] detached.sh: $envfile is missing: the job did not start" | tee -a "$logfile" >&2
  echo 97 > "$status"
  exit 97
fi
for name in $(compgen -e); do
  case "$name" in
    TMUX|TMUX_PANE|TERM) ;;
    *) unset "$name" ;;
  esac
done
# shellcheck disable=SC1090 # written by start_tmux
source "$envfile"
rm -f "$envfile"

stopped_by=""
# shellcheck disable=SC2329 # called by the traps below
stop_job() {
  stopped_by="$1"
  trap '' INT TERM HUP
  kill -TERM 0 2>/dev/null || true        # this script ignores it now; the command, its subshell and tee do not
}
trap 'stop_job HUP' HUP
trap 'stop_job TERM' TERM
trap 'stop_job INT' INT

# The command's exit code is written by its own subshell, which outlives it: wait's status is not reliable once a
# signal has interrupted it. TERM and HUP are trapped there (a trap is not inherited by the command), and PIPE too:
# when the command dies of a signal, bash reports it on stderr, which is the pipe to a tee that may be gone.
code_file="${logfile%.log}.code"
rm -f "$code_file"
(
  trap ':' TERM HUP PIPE
  echo "[$(stamp)] job started on $(hostname) in tmux session '${KO_SUDA_SESSION:-?}': $*"
  "$@"
  echo "$?" > "$code_file"
) < /dev/null 2>&1 | tee -a "$logfile" &
pipeline=$!
wait "$pipeline" 2>/dev/null
while [[ -n "$(jobs -pr)" ]]; do          # a signal cut the wait short: the job is still ending
  wait "$pipeline" 2>/dev/null || sleep 0.2
done
code="$(cat "$code_file" 2>/dev/null || true)"
rm -f "$code_file"
[[ "$code" =~ ^[0-9]+$ ]] || code=125     # the command's subshell was killed before it could say

ending="job exited with $code"
if [[ -n "$stopped_by" ]]; then ending="$ending (stopped: SIG$stopped_by to this session)"; fi
echo "[$(stamp)] $ending" >> "$logfile"
echo "$code" > "$status.tmp" && mv -f "$status.tmp" "$status"
echo "[$(stamp)] $ending (log: $logfile)" 2>/dev/null || true
exit "$code"
