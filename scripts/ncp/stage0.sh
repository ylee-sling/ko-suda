#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# The shape of this script follows ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): scripts/ncp/e2_qat_stage0.sh.
# Rewritten for ko-suda; Apache-2.0 by the copyright holder's authorisation (6 December 2026; docs/provenance.md).
#
# stage0.sh -- ko-suda's Stage 0 (docs/stage0.md): the baseline audit of google/gemma-3-1b-it in llama.cpp b13002,
# before anything is trained. On ko-suda's VM (ylee@suda-l4, one L4) about 1 hour 15 minutes (predicted), most of it
# the first time's downloads and the L4's banter cells.
#
#   bash scripts/ncp/stage0.sh setup   prepare this machine; idempotent, and every action below does it first:
#                                      the repository's .venv (created with uv if missing; what it lacks is
#                                      installed), llama.cpp b13002 found under KO_SUDA_LLAMA_CPP and described in
#                                      runs/assets/llama-backend.json, the release's CPU build fetched beside it if
#                                      there is no CPU-only build (25 MB), gguf-py from its source
#   bash scripts/ncp/stage0.sh dry     in the foreground, CPU only, a few minutes: the whole pipeline on tiny
#                                      stand-ins built here (runs/dry; no model is downloaded, the GPU is not
#                                      touched). It checks the code and the builds, and measures nothing
#   bash scripts/ncp/stage0.sh check   is everything in place for the run: Python, llama.cpp b13002 (a CPU-only
#                                      build and a build that lists the L4), the Hub's answer for the three Gemma 3
#                                      repositories with this machine's token, the terms pages, free space, tmux ls
#                                      and nvidia-smi
#   bash scripts/ncp/stage0.sh run     the run detached in tmux (session ko-suda-s0), its output in RUN/stage0.log
#                                      and its exit code in RUN/stage0.exit; the first START_WAIT [30] seconds are
#                                      shown, and a run that fails in them stops this with its error. The default
#   bash scripts/ncp/stage0.sh show    the reading (what the author pastes back), or where the run stands: running,
#                                      failed (with the log's last lines) or finished
#   bash scripts/ncp/stage0.sh fg      the run in the foreground (what the tmux session executes; no log file)
#   bash scripts/ncp/stage0.sh tests   the test suite (CPU, a few minutes)
#
# Its parts (PARTS), in this order, each cell skipped once done (a cell that stops is run again whole):
#   models   the three repositories looked up (id, commit, files), downloaded at that commit, every LFS file hashed
#            against the Hub; the model cards and the Gemma terms pages archived with their hashes; the conversions
#            (BF16, Q4_0, Q4_K_M; the QAT checkpoint to BF16 and Q4_0); the inventories; RUN/models.json
#   cpu      tok, rss/*, ppl/*, speed-cpu/* with THREADS threads (the CPU-only build)
#   gpu      speed-gpu/*, banter/*/* (the GPU build; tmux ls and nvidia-smi are checked again first)
#   read     gates S and M and the tables: RUN/stage0.md
# The run's first part writes RUN/backend.json: the builds it uses and this machine. A later part that finds another
# source, build or machine stops (finish a run with the builds it started with, or start another RUN).
#
# Variables (defaults in brackets): RUN [runs/stage0]   ASSETS [runs/assets]   PARTS ["models cpu gpu read"]
# THREADS [4]   SESSION [ko-suda-s0]   KO_SUDA_LLAMA_CPP, PY, ALLOW_BUSY_GPU, ALLOW_OTHER_TMUX, START_WAIT (env.sh)
# HF_TOKEN
# (Gemma 3 is gated on the Hub; or `hf auth login`). For the dry run: DRY [runs/dry]. Never shuts the machine down.
# Do not git pull while it runs.
set -euo pipefail
PASS_VARS="RUN ASSETS PARTS THREADS SESSION"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-run}"
SESSION="${SESSION:-ko-suda-s0}"
THREADS="${THREADS:-4}"
PARTS="${PARTS:-models cpu gpu read}"
if [[ "$ACTION" == dry ]]; then
  export REQUIRE_GPU=0
  DRY="$(runs_dir "${DRY:-runs/dry}")"
  RUN="$DRY/stage0"
  ASSETS="$DRY/assets"
fi
RUN="$(runs_dir "${RUN:-runs/stage0}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
STAGE0=(-m ko_suda.stage0)

# need: what the parts need of llama.cpp (ko_suda/env.py's ready): the GPU build too if they include the GPU cells.
need() {
  if [[ " $PARTS " == *" gpu "* ]]; then echo gpu; else echo cpu; fi
}

# models_done: RUN/models.json lists the files (the models part has finished).
models_done() {
  [[ -f "$RUN/models.json" ]] \
    && "$PY" -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get('variants') else 1)" "$RUN/models.json"
}

fg() {
  mkdir -p "$RUN"
  ensure_setup "$(need)"
  "$PY" -m ko_suda.env pin --resolved "$BACKEND_JSON" --run "$RUN/backend.json" \
    || die "llama.cpp or the machine is not what $RUN started with (above): finish it with those, or set RUN to start another"
  log "ko-suda Stage 0: $RUN (parts: $PARTS)"
  local part
  for part in $PARTS; do
    log "== $part"
    if [[ "$part" != models ]] && ! models_done; then
      die "the $part part needs the files of the models part, which has not finished ($RUN/models.json): PARTS must include models"
    fi
    case "$part" in
      models) if models_done; then
                log "models: done ($RUN/models.json)"
              else
                ( online; "$PY" "${STAGE0[@]}" models --run "$RUN" --assets "$ASSETS" --backend "$RUN/backend.json" --threads "$THREADS" )
              fi ;;
      cpu)    "$PY" "${STAGE0[@]}" cells --run "$RUN" --backend "$RUN/backend.json" --device cpu --threads "$THREADS" \
                || log "cpu: not every cell finished (those that did are kept)" ;;
      gpu)    check_quiet
              "$PY" "${STAGE0[@]}" cells --run "$RUN" --backend "$RUN/backend.json" --device gpu --threads "$THREADS" \
                || log "gpu: not every cell finished (those that did are kept)" ;;
      read)   "$PY" "${STAGE0[@]}" read --run "$RUN" > /dev/null ;;
      *)      die "unknown part '$part'" ;;
    esac
  done
  log "Stage 0 finished: bash scripts/ncp/stage0.sh show"
}

# dry: the whole pipeline on stand-ins (ko_suda.tiny), every cell on the CPU build, the GPU not touched.
dry() {
  ensure_setup dry
  local others
  others="$(other_tmux)"
  [[ -z "$others" ]] || log "note: another ko-suda tmux session exists ($(echo "$others" | tr '\n' ' ')): the dry run uses 2 CPU threads for a few minutes and no GPU"
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  rm -rf "$DRY"
  mkdir -p "$RUN" "$ASSETS"
  "$PY" -m ko_suda.env pin --dry --resolved "$BACKEND_JSON" --run "$RUN/backend.json"
  "$PY" "${STAGE0[@]}" models --dry --run "$RUN" --assets "$ASSETS" --backend "$RUN/backend.json"
  "$PY" "${STAGE0[@]}" cells --dry --run "$RUN" --backend "$RUN/backend.json" --device cpu
  "$PY" "${STAGE0[@]}" cells --dry --run "$RUN" --backend "$RUN/backend.json" --device gpu
  "$PY" "${STAGE0[@]}" read --run "$RUN" > /dev/null
  "$PY" - "$RUN" <<'PYEOF'
import json, sys
from pathlib import Path

result = json.loads((Path(sys.argv[1]) / "stage0.json").read_text())
undone = [name for name, state in result["cells"].items() if state != "done"]
print(f"dry run: {len(result['cells']) - len(undone)} of {len(result['cells'])} cells done; verdict read: "
      f"{result['gates']['verdict']}; files: {', '.join(result['variants'])}")
if undone:
    sys.exit("dry run: cells not done: " + ", ".join(undone))
PYEOF
  log "dry run finished: $RUN/stage0.md (stand-ins: no number in it is about Gemma 3 1B)"
}

check() {
  ensure_setup gpu
  echo "--- tmux ls"
  tmux ls 2>/dev/null || echo "(no tmux session)"
  echo "--- nvidia-smi"
  nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "(nvidia-smi is not found)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
  echo "--- preflight"
  ( online; "$PY" "${STAGE0[@]}" preflight --backend "$BACKEND_JSON" --assets "$ASSETS" ) || die "the preflight found problems (above)"
  check_quiet
  log "ready: bash scripts/ncp/stage0.sh run"
}

case "$ACTION" in
  setup)  ensure_setup dry
          log "setup done (the line 'ready for:' above says what can run)" ;;
  run)    ensure_setup "$(need)"
          check_quiet
          start_tmux "$SESSION" "$RUN/stage0.log" "$BASH" "$ROOT/scripts/ncp/stage0.sh" fg
          echo "  then:   bash scripts/ncp/stage0.sh show" ;;
  fg)     fg ;;
  dry)    dry ;;
  check)  check ;;
  show)   [[ -x "$PY" ]] || die "$PY is missing (bash scripts/ncp/stage0.sh setup)"
          "$PY" "${STAGE0[@]}" show --run "$RUN"
          job_status "$SESSION" "$RUN/stage0.log" ;;
  tests)  ensure_setup dry tests
          "$PY" -m pytest -q -p no:cacheprovider --basetemp "$TMPDIR/pytest" ;;
  *)      die "usage: stage0.sh [setup|dry|check|run|show|fg|tests]" ;;
esac
