#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# stage1.sh -- ko-suda's Stage 1 (docs/stage1.md): synthetic banter from a local Gemma 4 teacher, filtered; a LoRA
# fine-tune of Gemma 3 1B's QAT checkpoint; its Q4_0 file; Stage 0's banter measures on it. Two tiers: the pilot is
# read by the registered gates, and the full run starts only after the pilot's go.
#
#   bash scripts/ncp/stage1.sh dry     in the foreground, CPU only, a few minutes: every part on stand-ins and
#                                      composed text (runs/dry-s1; nothing downloaded, the GPU not touched). It
#                                      checks the code, and measures nothing
#   bash scripts/ncp/stage1.sh check   in the foreground: Stage 0's reading and files, the builds, torch on the L4,
#                                      the teacher's repository and licence tag, free space; then the teacher is
#                                      downloaded (14.4 GB the first time) and benchmarked on the L4 for a few
#                                      minutes, every time check runs: its GPU memory with every slot loaded, its
#                                      tokens per second, how many of 32 dialogues parse and pass the filters, and
#                                      what the filters saw (lengths, registers, openers). Paste its output back
#   bash scripts/ncp/stage1.sh pilot   the pilot detached in tmux (session ko-suda-s1): its output in
#                                      runs/stage1/pilot/stage1.log, its exit code in stage1.exit
#   bash scripts/ncp/stage1.sh run     the full run, detached; refused unless the pilot's verdict is go
#   bash scripts/ncp/stage1.sh show    the reading (what the author pastes back), or where the run stands.
#                                      PHASE=full shows the full run's
#   bash scripts/ncp/stage1.sh fg      a phase in the foreground (what the tmux session executes; PHASE)
#
# The parts (PARTS), in this order, each skipped once done; gen resumes from the chunks it has written:
#   teacher  the teacher's file and its benchmark (done by check; run again only if the request or the rules
#            changed since)
#   gen      dialogues in batches, filtered and judged, until the phase's number is kept (pilot 6,000; full 24,000)
#            or its time budget (pilot 10 h; full 36 h of writing) is spent
#   build    the training examples, and the check that the engine tokenises the same prompts
#   train    the LoRA fine-tune on the L4
#   export   the merge, the float and Q4_0 GGUF files, the block check
#   eval     Stage 0's banter cells on Stage 0's qat-q4_0 file and on the new one; llama-perplexity on the new files
#   read     the gates and the tables: runs/stage1/PHASE/stage1.md
#
# Variables (defaults in brackets): ROOT1 [runs/stage1]   STAGE0 [runs/stage0]   ASSETS [runs/assets]
# PHASE [pilot]   PARTS ["teacher gen build train export eval read"]   THREADS [4]   SESSION [ko-suda-s1]
# TEACHER [google/gemma-4-26B-A4B-it-qat-q4_0-gguf]   KO_SUDA_LLAMA_CPP, PY, ALLOW_BUSY_GPU, ALLOW_OTHER_TMUX,
# START_WAIT (env.sh)   HF_TOKEN. For the dry run: DRY [runs/dry-s1]. Never shuts the machine down. Do not git pull
# while it runs.
set -euo pipefail
PASS_VARS="ROOT1 STAGE0 ASSETS PHASE PARTS THREADS SESSION TEACHER"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-show}"
SESSION="${SESSION:-ko-suda-s1}"
THREADS="${THREADS:-4}"
PARTS="${PARTS:-teacher gen build train export eval read}"
TEACHER="${TEACHER:-google/gemma-4-26B-A4B-it-qat-q4_0-gguf}"
case "$ACTION" in
  pilot) PHASE=pilot ;;
  run)   PHASE=full ;;
esac
PHASE="${PHASE:-pilot}"
if [[ "$ACTION" == dry ]]; then
  export REQUIRE_GPU=0
  DRY="$(runs_dir "${DRY:-runs/dry-s1}")"
  ROOT1="$DRY/stage1"
  STAGE0="$DRY/stage0"
  ASSETS="$DRY/assets"
fi
ROOT1="$(runs_dir "${ROOT1:-runs/stage1}")"
STAGE0="$(runs_dir "${STAGE0:-runs/stage0}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
STAGE1=(-m ko_suda.stage1)

# part <name> [--dry]: one part of the phase.
part() {
  local name="$1"; shift
  "$PY" "${STAGE1[@]}" "$name" --root "$ROOT1" --phase "$PHASE" --stage0 "$STAGE0" --backend "$ROOT1/backend.json" \
    --assets "$ASSETS" --threads "$THREADS" --teacher "$TEACHER" "$@"
}

# pin_backend [--dry]: Stage 1 runs on the builds and the machine it started with (ROOT1/backend.json).
pin_backend() {
  mkdir -p "$ROOT1"
  "$PY" -m ko_suda.env pin "$@" --resolved "$BACKEND_JSON" --run "$ROOT1/backend.json" \
    || die "llama.cpp or the machine is not what $ROOT1 started with (above): finish it with those, or set ROOT1 to start another"
}

pilot_go() {
  "$PY" -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['gates']['verdict'] == 'go' else 1)" \
    "$ROOT1/pilot/stage1.json" 2>/dev/null
}

# require_go: the full run starts only after the pilot's go (asked before anything else is done).
require_go() {
  [[ "$PHASE" == full ]] || return 0
  ensure_python
  pilot_go || die "the full run starts only after the pilot's go ($ROOT1/pilot/stage1.json; docs/stage1.md, Section 8)"
}

fg() {
  require_go
  ensure_setup gpu
  pin_backend
  check_quiet
  log "ko-suda Stage 1 ($PHASE): $ROOT1/$PHASE (parts: $PARTS)"
  local name
  for name in $PARTS; do
    log "== $name"
    case "$name" in
      teacher) ( online; part teacher ) || die "the teacher is not ready (above)" ;;
      gen|build|train|export|read) part "$name" ;;
      eval)    part eval || log "eval: not every cell finished (those that did are kept)" ;;
      *)       die "unknown part '$name'" ;;
    esac
  done
  log "Stage 1 ($PHASE) finished: PHASE=$PHASE bash scripts/ncp/stage1.sh show"
}

# dry: every part on Stage 0's stand-ins (ko_suda.tiny), every server on the CPU build, the GPU not touched.
dry() {
  ensure_setup dry
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  rm -rf "$DRY"
  mkdir -p "$STAGE0" "$ASSETS"
  "$PY" -m ko_suda.env pin --dry --resolved "$BACKEND_JSON" --run "$STAGE0/backend.json"
  "$PY" -m ko_suda.stage0 models --dry --run "$STAGE0" --assets "$ASSETS" --backend "$STAGE0/backend.json"
  pin_backend --dry
  local name
  THREADS=2
  for name in teacher gen build train export eval read; do
    log "== $name (dry)"
    part "$name" --dry
  done
  PHASE=full part gen --dry
  "$PY" - "$ROOT1" <<'PYEOF'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
result = json.loads((root / "pilot" / "stage1.json").read_text())
undone = [name for name, state in result["cells"].items() if state != "done"]
pilot = [json.loads(line)["number"] for line in (root / "pilot" / "data" / "kept.jsonl").read_text().splitlines()]
full = [json.loads(line)["number"] for line in (root / "full" / "data" / "kept.jsonl").read_text().splitlines()]
print(f"dry run: {len(result['cells']) - len(undone)} of {len(result['cells'])} cells done; gates read: "
      f"{ {k: v for k, v in result['gates'].items()} }; pilot kept {len(pilot)}, full kept {len(full)}")
if undone:
    sys.exit("dry run: cells not done: " + ", ".join(undone))
if full[:len(pilot)] != pilot:
    sys.exit("dry run: the pilot's dialogues are not the first of the full run's")
PYEOF
  log "dry run finished: $ROOT1/pilot/stage1.md (stand-ins: no number in it is about any model)"
}

check() {
  ensure_setup gpu
  echo "--- tmux ls"
  tmux ls 2>/dev/null || echo "(no tmux session)"
  echo "--- nvidia-smi"
  nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "(nvidia-smi is not found)"
  echo "--- preflight"
  ( online; "$PY" "${STAGE1[@]}" preflight --root "$ROOT1" --stage0 "$STAGE0" --backend "$BACKEND_JSON" \
      --assets "$ASSETS" --teacher "$TEACHER" ) || die "the preflight found problems (above)"
  check_quiet
  pin_backend
  echo "--- teacher"
  ( online; part teacher --bench ) || die "the teacher is not ready (above)"
  log "ready: bash scripts/ncp/stage1.sh pilot   (once the author has read this benchmark)"
}

case "$ACTION" in
  pilot|run) require_go
             ensure_setup gpu
             check_quiet
             start_tmux "$SESSION" "$ROOT1/$PHASE/stage1.log" "$BASH" "$ROOT/scripts/ncp/stage1.sh" fg
             echo "  then:   PHASE=$PHASE bash scripts/ncp/stage1.sh show" ;;
  fg)        fg ;;
  dry)       dry ;;
  check)     check ;;
  show)      [[ -x "$PY" ]] || die "$PY is missing (bash scripts/ncp/stage0.sh setup)"
             "$PY" "${STAGE1[@]}" show --root "$ROOT1" --phase "$PHASE"
             job_status "$SESSION" "$ROOT1/$PHASE/stage1.log" ;;
  *)         die "usage: stage1.sh [dry|check|pilot|run|show|fg]" ;;
esac
