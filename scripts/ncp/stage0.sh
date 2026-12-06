#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# The shape of this script follows ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): scripts/ncp/e2_qat_stage0.sh.
# Rewritten for ko-suda; Apache-2.0 by the copyright holder's authorisation (6 December 2026; docs/provenance.md).
#
# stage0.sh -- ko-suda's Stage 0 (docs/stage0.md): the baseline audit of google/gemma-3-1b-it in llama.cpp b13002,
# before anything is trained. About 1 hour on the server (predicted), most of it the first time's downloads and the
# L4's banter cells.
#
#   bash scripts/ncp/stage0.sh dry     in the foreground, CPU only, a few minutes: the whole pipeline on tiny
#                                      stand-ins built here (runs/dry; no download, the GPU is not touched). It
#                                      checks the code and the builds, and measures nothing
#   bash scripts/ncp/stage0.sh check   is everything in place: Python, llama.cpp b13002, the Hub's answer for the
#                                      three Gemma 3 repositories with this machine's token, the terms pages,
#                                      free space, tmux ls and nvidia-smi
#   bash scripts/ncp/stage0.sh run     start in tmux (session ko-suda-s0) and return; the default action
#   bash scripts/ncp/stage0.sh show    the reading (what the author pastes back), or where the run stands
#   bash scripts/ncp/stage0.sh fg      the run in the foreground (what the tmux session executes)
#   bash scripts/ncp/stage0.sh tests   the test suite in the shared .venv (CPU, about two minutes)
#
# Its parts (PARTS), in this order, each cell skipped once done (a cell that stops is run again whole):
#   models   the three repositories looked up (id, commit, files), downloaded at that commit, every LFS file hashed
#            against the Hub; the model cards and the Gemma terms pages archived with their hashes; the conversions
#            (BF16, Q4_0, Q4_K_M; the QAT checkpoint to BF16 and Q4_0); the inventories; RUN/models.json
#   cpu      tok, rss/*, ppl/*, speed-cpu/* with THREADS threads (CPU build)
#   gpu      speed-gpu/*, banter/*/* (GPU build; nvidia-smi and tmux ls are checked again first)
#   read     gates S and M and the tables: RUN/stage0.md
#
# Variables (defaults in brackets): RUN [runs/stage0]   ASSETS [runs/assets]   PARTS ["models cpu gpu read"]
# THREADS [4]   SESSION [ko-suda-s0]   KO_SUDA_LLAMA, PY, ALLOW_BUSY_GPU, ALLOW_OTHER_TMUX (env.sh)   HF_TOKEN
# (Gemma 3 is gated on the Hub). For the dry run: DRY [runs/dry]. Never shuts the server down. Do not git pull
# while it runs.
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

check_llama() {
  [[ -f "$KO_SUDA_LLAMA/backend.json" ]] \
    || die "$KO_SUDA_LLAMA/backend.json is missing: chat-VPA's 'bash scripts/ncp/e2_qat_stage0.sh setup' places llama.cpp b13002 there (or set KO_SUDA_LLAMA)"
  [[ -f "$KO_SUDA_LLAMA/src/convert_hf_to_gguf.py" ]] || die "$KO_SUDA_LLAMA/src has no converter"
}

fg() {
  mkdir -p "$RUN"
  check_python
  check_llama
  ensure_deps
  log "ko-suda Stage 0: $RUN (parts: $PARTS)"
  local part
  for part in $PARTS; do
    log "== $part"
    case "$part" in
      models) if [[ -f "$RUN/models.json" ]] && "$PY" -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get('variants') else 1)" "$RUN/models.json"; then
                log "models: done ($RUN/models.json)"
              else
                ( online; "$PY" "${STAGE0[@]}" models --run "$RUN" --assets "$ASSETS" --llama "$KO_SUDA_LLAMA" --threads "$THREADS" )
              fi ;;
      cpu)    "$PY" "${STAGE0[@]}" cells --run "$RUN" --backend "$KO_SUDA_LLAMA/backend.json" --device cpu --threads "$THREADS" \
                || log "cpu: not every cell finished (those that did are kept)" ;;
      gpu)    check_quiet
              "$PY" "${STAGE0[@]}" cells --run "$RUN" --backend "$KO_SUDA_LLAMA/backend.json" --device gpu --threads "$THREADS" \
                || log "gpu: not every cell finished (those that did are kept)" ;;
      read)   "$PY" "${STAGE0[@]}" read --run "$RUN" > /dev/null ;;
      *)      die "unknown part '$part'" ;;
    esac
  done
  log "Stage 0 finished: bash scripts/ncp/stage0.sh show"
}

# dry: the whole pipeline on stand-ins (ko_suda.tiny), every cell on the CPU build, the GPU not touched.
dry() {
  check_python
  check_llama
  ensure_deps
  local others
  others="$(other_tmux)"
  [[ -z "$others" ]] || log "note: other tmux sessions exist ($(echo "$others" | tr '\n' ' ')): the dry run uses 2 CPU threads for a few minutes and no GPU"
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  rm -rf "$DRY"
  mkdir -p "$RUN" "$ASSETS"
  "$PY" - "$KO_SUDA_LLAMA/backend.json" "$RUN/backend.json" <<'PYEOF'
import json, sys
cpu = json.load(open(sys.argv[1]))["cpu"]
gpu = {**cpu, "stands_in": "the CPU build in place of the GPU build (dry run)"}
json.dump({"cpu": cpu, "gpu": gpu}, open(sys.argv[2], "w"), indent=2)
PYEOF
  "$PY" "${STAGE0[@]}" models --dry --run "$RUN" --assets "$ASSETS" --llama "$KO_SUDA_LLAMA"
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
  check_python
  check_llama
  ensure_deps
  echo "--- tmux ls"
  tmux ls 2>/dev/null || echo "(no tmux session)"
  echo "--- nvidia-smi"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "(nvidia-smi is not found)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
  echo "--- preflight"
  ( online; "$PY" "${STAGE0[@]}" preflight --llama "$KO_SUDA_LLAMA" --assets "$ASSETS" ) || die "the preflight found problems (above)"
  check_quiet
  log "ready: bash scripts/ncp/stage0.sh run"
}

case "$ACTION" in
  run)    check_python; check_llama; check_quiet
          start_tmux "$SESSION" "$RUN/stage0.log" "bash scripts/ncp/stage0.sh fg; bash scripts/ncp/stage0.sh show" ;;
  fg)     fg ;;
  dry)    dry ;;
  check)  check ;;
  show)   "$PY" "${STAGE0[@]}" show --run "$RUN"
          if [[ ! -f "$RUN/stage0.md" && -f "$RUN/stage0.log" ]]; then
            echo; echo "last lines of $RUN/stage0.log:"; tail -n 15 "$RUN/stage0.log"
          fi ;;
  tests)  check_python
          "$PY" -c "import pytest" 2>/dev/null || die "pytest is missing in $PY's environment"
          KO_SUDA_LLAMA="$KO_SUDA_LLAMA" "$PY" -m pytest -q -p no:cacheprovider --basetemp "$TMPDIR/pytest" ;;
  *)      die "usage: stage0.sh [dry|check|run|show|fg|tests]" ;;
esac
