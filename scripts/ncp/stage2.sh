#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# stage2.sh -- ko-suda's Stage 2 (docs/stage2.md): which 4-bit file of Stage 1's fine-tuned model ships. Stage 1's
# Q4_0 file and a Q4_K_M file of the same checkpoint, beside Stage 0's base file and the fine-tuned float file:
# size, peak memory, CPU speed, the development scripts, the sealed suite, three diagnostics and a local judge.
#
#   bash scripts/ncp/stage2.sh dry     in the foreground, CPU only, a few minutes: Stage 0's and Stage 1's dry
#                                      runs as inputs, then every part on stand-ins (runs/dry-s2). It never opens
#                                      the sealed suite, checks the code, and measures nothing
#   bash scripts/ncp/stage2.sh check   in the foreground: the inputs and their hashes, the builds, free space, the
#                                      sealed file's hash (not its text), the registration's state; then the Q4_K_M
#                                      file (llama-quantize on the CPU, a minute or two) and the judge's benchmark on
#                                      Stage 1's development transcripts (the L4, a few minutes, every time check
#                                      runs). Paste its output back
#   bash scripts/ncp/stage2.sh run     the run, detached in tmux (session ko-suda-s2): its output in
#                                      runs/stage2/stage2.log, its exit code in stage2.exit. Refused unless the
#                                      checkout is the pushed registration (clean, HEAD on origin/main)
#   bash scripts/ncp/stage2.sh show    the reading (what the author pastes back), or where the run stands
#   bash scripts/ncp/stage2.sh fg      the run in the foreground (what the tmux session executes)
#
# The parts (PARTS), in this order, each skipped or resumed where done:
#   models   the four files: Stage 0's qat-q4_0 (base), Stage 1's float and Q4_0 files (hashes checked), and the
#            Q4_K_M file of the float file (done by check)
#   cpu      peak memory and greedy speed in llama.cpp's three load modes (base, q4_0, q4_k_m); llama-perplexity
#            with the KL divergence of the two candidates from the float file
#   gpu      the banter cells: Stage 0's development scripts (base, q4_0, q4_k_m), the sealed suite (all four
#            files) and the sealed suite with a memory slot (the two candidates). Opens the sealed suite
#   judge    the local judge (Stage 1's teacher) on the sealed transcripts: five pairs of files in both orders, and
#            the claims about the user in every conversation
#   read     the gates, the choice and the verdict: runs/stage2/stage2.md; the blind sheet in runs/stage2/blind
#
# Variables (defaults in brackets): ROOT2 [runs/stage2]   ROOT1 [runs/stage1]   STAGE0 [runs/stage0]
# ASSETS [runs/assets]   FROM_PHASE [full] (Stage 1's phase)   PARTS ["models cpu gpu judge read"]   THREADS [4]
# SESSION [ko-suda-s2]   KO_SUDA_LLAMA_CPP, PY, ALLOW_BUSY_GPU, ALLOW_OTHER_TMUX, START_WAIT (env.sh). For the dry
# run: DRY [runs/dry-s2]. Never shuts the machine down. Do not git pull while it runs.
set -euo pipefail
PASS_VARS="ROOT2 ROOT1 STAGE0 ASSETS FROM_PHASE PARTS THREADS SESSION"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-show}"
SESSION="${SESSION:-ko-suda-s2}"
THREADS="${THREADS:-4}"
PARTS="${PARTS:-models cpu gpu judge read}"
FROM_PHASE="${FROM_PHASE:-full}"
if [[ "$ACTION" == dry ]]; then
  export REQUIRE_GPU=0
  DRY="$(runs_dir "${DRY:-runs/dry-s2}")"
  ROOT2="$DRY/stage2"
  ROOT1="$DRY/stage1"
  STAGE0="$DRY/stage0"
  ASSETS="$DRY/assets"
  FROM_PHASE=pilot
fi
ROOT2="$(runs_dir "${ROOT2:-runs/stage2}")"
ROOT1="$(runs_dir "${ROOT1:-runs/stage1}")"
STAGE0="$(runs_dir "${STAGE0:-runs/stage0}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"
STAGE2=(-m ko_suda.stage2)

# part <name> [--dry]: one part.
part() {
  local name="$1"; shift
  "$PY" "${STAGE2[@]}" "$name" --root "$ROOT2" --stage0 "$STAGE0" --stage1 "$ROOT1" --stage1-phase "$FROM_PHASE" \
    --backend "$ROOT2/backend.json" --assets "$ASSETS" --threads "$THREADS" "$@"
}

# pin_backend [--dry]: Stage 2 runs on the builds and the machine it started with (ROOT2/backend.json).
pin_backend() {
  mkdir -p "$ROOT2"
  "$PY" -m ko_suda.env pin "$@" --resolved "$BACKEND_JSON" --run "$ROOT2/backend.json" \
    || die "llama.cpp or the machine is not what $ROOT2 started with (above): finish it with those, or set ROOT2 to start another"
}

# require_registration: the run opens the sealed suite only from the pushed registration (docs/stage2.md, R12).
require_registration() {
  ensure_python
  "$PY" "${STAGE2[@]}" registration >/dev/null \
    || { "$PY" "${STAGE2[@]}" registration || true; die "the sealed suite is read only from the pushed registration: commit and push, then git pull --ff-only (docs/stage2.md, R12)"; }
  log "registration: $(git -C "$ROOT" rev-parse --short=12 HEAD), clean and on origin/main"
}

fg() {
  require_registration
  ensure_setup gpu
  pin_backend
  check_quiet
  log "ko-suda Stage 2: $ROOT2 (parts: $PARTS; Stage 1's $FROM_PHASE run in $ROOT1)"
  local name
  for name in $PARTS; do
    log "== $name"
    case "$name" in
      models|read) part "$name" ;;
      cpu|gpu)     part "$name" || log "$name: not every cell finished (those that did are kept)" ;;
      judge)       part judge || log "judge: not every set is complete (what is written is kept; run again to resume)" ;;
      *)           die "unknown part '$name'" ;;
    esac
  done
  log "Stage 2 finished: bash scripts/ncp/stage2.sh show"
}

# dry: Stage 0's and Stage 1's dry runs as the inputs, then every part on the stand-ins, every server on the CPU
# build, the GPU not touched, the sealed suite not opened.
dry() {
  ensure_setup dry
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  log "== Stage 1's dry run (Stage 0's stand-ins, Stage 1's pilot): the inputs"
  DRY="$DRY" "$BASH" "$ROOT/scripts/ncp/stage1.sh" dry
  pin_backend --dry
  local name
  THREADS=2
  for name in models bench cpu gpu judge read; do
    log "== $name (dry)"
    part "$name" --dry
  done
  "$PY" - "$ROOT2" <<'PYEOF'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
result = json.loads((root / "stage2.json").read_text())
undone = [name for name, state in result["cells"].items() if state != "done"]
gates = result["gates"]
print(f"dry run: {len(result['cells']) - len(undone)} of {len(result['cells'])} cells and judge sets done; verdict "
      f"{gates['verdict']}, choice {gates['choice']}; " + "; ".join(
          f"{n}: {gates[n]['status']}" for n in ("q4_0", "q4_k_m")))
if undone:
    sys.exit("dry run: not done: " + ", ".join(undone))
if (root / "sealed_access.jsonl").exists():
    sys.exit("dry run: the sealed suite was opened")
PYEOF
  log "dry run finished: $ROOT2/stage2.md (stand-ins: no number in it is about any model)"
}

check() {
  ensure_setup gpu
  echo "--- tmux ls"
  tmux ls 2>/dev/null || echo "(no tmux session)"
  echo "--- nvidia-smi"
  nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "(nvidia-smi is not found)"
  echo "--- preflight"
  "$PY" "${STAGE2[@]}" preflight --root "$ROOT2" --stage0 "$STAGE0" --stage1 "$ROOT1" --stage1-phase "$FROM_PHASE" \
    --backend "$BACKEND_JSON" --assets "$ASSETS" || die "the preflight found problems (above)"
  check_quiet
  pin_backend
  echo "--- models"
  part models
  echo "--- the judge's benchmark"
  part bench || die "the judge is not ready (above)"
  log "ready: bash scripts/ncp/stage2.sh run   (once the author has read this and confirmed docs/stage2.md's decisions)"
}

case "$ACTION" in
  run)   require_registration
         ensure_setup gpu
         check_quiet
         start_tmux "$SESSION" "$ROOT2/stage2.log" "$BASH" "$ROOT/scripts/ncp/stage2.sh" fg
         echo "  then:   bash scripts/ncp/stage2.sh show" ;;
  fg)    fg ;;
  dry)   dry ;;
  check) check ;;
  show)  [[ -x "$PY" ]] || die "$PY is missing (bash scripts/ncp/stage0.sh setup)"
         "$PY" "${STAGE2[@]}" show --root "$ROOT2"
         job_status "$SESSION" "$ROOT2/stage2.log" ;;
  *)     die "usage: stage2.sh [dry|check|run|show|fg]" ;;
esac
