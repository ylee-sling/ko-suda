#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# stage1_1.sh -- ko-suda's Stage 1.1 (docs/stage1_1.md): the patch for replies that invent what the user said.
# The diagnostic first (where the claims come from), then the patch phase (Stage 1's full run's dialogues, whole,
# with the empty memory slot written out), then its reading on the sealed suite v2 with Stage 2's machinery: the
# patch's Q4_0 file against Stage 0's base, the patch's float file and Stage 1's full Q4_0 file (v1.0).
#
#   bash scripts/ncp/stage1_1.sh dry    in the foreground, CPU only, several minutes: Stage 1's dry run as the
#                                       inputs, then the diagnostic, the filter, the patch phase and the reading on
#                                       stand-ins (runs/dry-s11). It never opens the sealed suite v2, checks the
#                                       code, and measures nothing
#   bash scripts/ncp/stage1_1.sh diag   in the foreground, the L4 for about 15 to 20 minutes: the diagnostic
#                                       (docs/stage1_1.md, Section 4) on the full run's kept dialogues and Stage 0's
#                                       development scripts; resumable. Its reading decides the filter. Paste its
#                                       output back
#   bash scripts/ncp/stage1_1.sh run    the rest, detached in tmux (session ko-suda-s11): its output in
#                                       runs/stage1_1/stage1_1.log, its exit code in stage1_1.exit. Refused unless
#                                       the diagnostic is read and the checkout is the pushed registration (clean,
#                                       HEAD on origin/main)
#   bash scripts/ncp/stage1_1.sh show   the diagnostic, the patch's Stage 1 reading and the reading on v2 (what
#                                       the author pastes back), or where the run stands
#   bash scripts/ncp/stage1_1.sh fg     the run in the foreground (what the tmux session executes)
#
# The run's parts (PARTS), in this order, each skipped or resumed where done:
#   filter   the claims judge on every kept dialogue, whole, if the diagnostic's registered rule takes the filter
#            (about 1.8 h of the L4); nothing otherwise
#   patch    Stage 1's phase patch (PATCH_PARTS: gen build train export eval read): its data from the full run
#            (less the dialogues that hold a line of v2 and those the filter flags), whole dialogues, the empty
#            slot written out, 10 dialogues a batch; read by Stage 1's gates (runs/stage1/patch/stage1.md)
#   eval     Stage 2's parts with the design stage1_1 (EVAL_PARTS: models cpu gpu judge read) in runs/stage1_1,
#            from the patch's go. Opens the sealed suite v2 (gpu)
#
# Variables (defaults in brackets): ROOT1 [runs/stage1]   ROOT11 [runs/stage1_1]   ROOT2 [runs/stage2]
# STAGE0 [runs/stage0]   ASSETS [runs/assets]   PARTS ["filter patch eval"]
# PATCH_PARTS ["gen build train export eval read"]   EVAL_PARTS ["models cpu gpu judge read"]   THREADS [4]
# SESSION [ko-suda-s11]   KO_SUDA_LLAMA_CPP, PY, ALLOW_BUSY_GPU, ALLOW_OTHER_TMUX, START_WAIT (env.sh). For the dry
# run: DRY [runs/dry-s11]. Never shuts the machine down. Do not git pull while it runs.
set -euo pipefail
PASS_VARS="ROOT1 ROOT11 ROOT2 STAGE0 ASSETS PARTS PATCH_PARTS EVAL_PARTS THREADS SESSION"
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-show}"
SESSION="${SESSION:-ko-suda-s11}"
THREADS="${THREADS:-4}"
PARTS="${PARTS:-filter patch eval}"
PATCH_PARTS="${PATCH_PARTS:-gen build train export eval read}"
EVAL_PARTS="${EVAL_PARTS:-models cpu gpu judge read}"
REFERENCE=full
if [[ "$ACTION" == dry ]]; then
  export REQUIRE_GPU=0
  DRY="$(runs_dir "${DRY:-runs/dry-s11}")"
  ROOT1="$DRY/stage1"
  ROOT11="$DRY/stage1_1"
  ROOT2="$DRY/stage2"
  STAGE0="$DRY/stage0"
  ASSETS="$DRY/assets"
  REFERENCE=pilot                       # the dry run's Stage 1 has a pilot's files and a full run's data only
fi
ROOT1="$(runs_dir "${ROOT1:-runs/stage1}")"
ROOT11="$(runs_dir "${ROOT11:-runs/stage1_1}")"
ROOT2="$(runs_dir "${ROOT2:-runs/stage2}")"
STAGE0="$(runs_dir "${STAGE0:-runs/stage0}")"
ASSETS="$(runs_dir "${ASSETS:-runs/assets}")"

# callbacks <diag|filter> [--dry]: the diagnostic or the filter (ko_suda.callbacks), on Stage 1's builds.
callbacks() {
  local name="$1"; shift
  "$PY" -m ko_suda.callbacks "$name" --root "$ROOT1" --stage0 "$STAGE0" --stage2 "$ROOT2" \
    --reference-phase "$REFERENCE" --backend "$ROOT1/backend.json" --assets "$ASSETS" --threads "$THREADS" "$@"
}

# patch_part <name> [--dry]: one of Stage 1's parts in the phase patch.
patch_part() {
  local name="$1"; shift
  "$PY" -m ko_suda.stage1 "$name" --root "$ROOT1" --phase patch --stage0 "$STAGE0" --backend "$ROOT1/backend.json" \
    --assets "$ASSETS" --threads "$THREADS" "$@"
}

# eval_part <name> [--dry]: one of Stage 2's parts with the design stage1_1.
eval_part() {
  local name="$1"; shift
  "$PY" -m ko_suda.stage2 "$name" --design stage1_1 --root "$ROOT11" --stage0 "$STAGE0" --stage1 "$ROOT1" \
    --stage1-phase patch --reference-phase "$REFERENCE" --backend "$ROOT11/backend.json" --assets "$ASSETS" \
    --threads "$THREADS" "$@"
}

# pin_stage1 [--dry]: the diagnostic, the filter and the patch run on the builds and the machine Stage 1 ran on.
pin_stage1() {
  [[ -f "$ROOT1/backend.json" ]] || die "$ROOT1/backend.json is missing: Stage 1.1 starts from Stage 1's run"
  "$PY" -m ko_suda.env pin "$@" --resolved "$BACKEND_JSON" --run "$ROOT1/backend.json" \
    || die "llama.cpp or the machine is not what Stage 1 ran on (above)"
}

# pin_eval [--dry]: the reading on v2 runs on the builds and the machine it started with (ROOT11/backend.json).
pin_eval() {
  mkdir -p "$ROOT11"
  "$PY" -m ko_suda.env pin "$@" --resolved "$BACKEND_JSON" --run "$ROOT11/backend.json" \
    || die "llama.cpp or the machine is not what $ROOT11 started with (above): finish it with those, or set ROOT11 to start another"
}

# require_registration: v2 is opened only from the pushed registration (docs/stage1_1.md, Section 5).
require_registration() {
  ensure_python
  "$PY" -m ko_suda.stage2 registration --design stage1_1 >/dev/null \
    || { "$PY" -m ko_suda.stage2 registration --design stage1_1 || true; die "the sealed suite v2 is read only from the pushed registration: commit and push, then git pull --ff-only (docs/stage1_1.md, Section 5)"; }
  log "registration: $(git -C "$ROOT" rev-parse --short=12 HEAD), clean and on origin/main"
}

# require_diag: the patch trains only after the diagnostic is read (docs/stage1_1.md, D4).
require_diag() {
  ensure_python
  "$PY" - "$ROOT1/patch/diag/diag.json" <<'PYEOF' || die "the patch trains only after the diagnostic is read: bash scripts/ncp/stage1_1.sh diag (docs/stage1_1.md, D4)"
import json, sys
from pathlib import Path

path = Path(sys.argv[1])
rules = json.loads(path.read_text())["rules"] if path.exists() else {}
sys.exit(0 if rules.get("filter") is not None else 1)
PYEOF
}

diag() {
  ensure_setup gpu
  pin_stage1
  check_quiet
  if "$PY" -m ko_suda.stage2 registration --design stage1_1 >/dev/null 2>&1; then
    log "registration: $(git -C "$ROOT" rev-parse --short=12 HEAD), clean and on origin/main"
  else
    log "registration: NOTE, run will refuse until the checkout is the pushed registration (git pull --ff-only)"
  fi
  log "ko-suda Stage 1.1: the diagnostic in $ROOT1/patch/diag (the full run's kept dialogues; v1.0 = Stage 1's $REFERENCE Q4_0 file)"
  callbacks diag
  log "read: bash scripts/ncp/stage1_1.sh show   then, once the author has confirmed it: bash scripts/ncp/stage1_1.sh run"
}

fg() {
  require_registration
  require_diag
  ensure_setup gpu
  pin_stage1
  check_quiet
  log "ko-suda Stage 1.1: the patch in $ROOT1/patch, its reading on v2 in $ROOT11 (parts: $PARTS)"
  local name step
  for name in $PARTS; do
    case "$name" in
      filter) log "== filter"
              callbacks filter ;;
      patch)  for step in $PATCH_PARTS; do
                log "== patch: $step"
                case "$step" in
                  eval) patch_part eval || log "patch eval: not every cell finished (those that did are kept)" ;;
                  *)    patch_part "$step" ;;
                esac
              done ;;
      eval)   pin_eval
              for step in $EVAL_PARTS; do
                log "== v2: $step"
                case "$step" in
                  models|read) eval_part "$step" ;;
                  cpu|gpu)     eval_part "$step" || log "$step: not every cell finished (those that did are kept)" ;;
                  judge)       eval_part judge || log "judge: not every set is complete (what is written is kept; run again to resume)" ;;
                  *)           die "unknown part '$step'" ;;
                esac
              done ;;
      *)      die "unknown part '$name'" ;;
    esac
  done
  log "Stage 1.1 finished: bash scripts/ncp/stage1_1.sh show"
}

# dry: Stage 1's dry run as the inputs, then the diagnostic, the filter, the patch phase and the reading on v2's
# stand-ins, every server on the CPU build, the GPU not touched, the sealed suite v2 not opened.
dry() {
  ensure_setup dry
  export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  log "== Stage 1's dry run (Stage 0's stand-ins, Stage 1's pilot and the full run's data): the inputs"
  DRY="$DRY" "$BASH" "$ROOT/scripts/ncp/stage1.sh" dry
  pin_stage1 --dry
  THREADS=2
  log "== diag (dry)"
  callbacks diag --dry
  log "== filter (dry)"
  callbacks filter --dry
  local name
  for name in gen build train export eval read; do
    log "== patch: $name (dry)"
    patch_part "$name" --dry
  done
  pin_eval --dry
  for name in models cpu gpu judge read; do
    log "== v2: $name (dry)"
    eval_part "$name" --dry
  done
  "$PY" - "$ROOT1" "$ROOT11" <<'PYEOF'
import json, sys
from pathlib import Path

root1, root11 = Path(sys.argv[1]), Path(sys.argv[2])
diag = json.loads((root1 / "patch" / "diag" / "diag.json").read_text())
patch = json.loads((root1 / "patch" / "stage1.json").read_text())
built = json.loads((root1 / "patch" / "sft" / "sft.json").read_text())
chosen = json.loads((root1 / "patch" / "data" / "selection.json").read_text())
result = json.loads((root11 / "stage1_1.json").read_text())
undone = [name for name, state in {**patch["cells"], **result["cells"]}.items() if state != "done"]
gates = result["gates"]
print(f"dry run: diag rules {diag['rules']['windows_confirmed']}, {diag['rules']['filter']} (windows, filter); "
      f"the patch: {chosen['kept']} dialogues ({chosen['filter']['left_out']} left out by the filter, "
      f"{chosen['filter']['sealed_v2']['left_out']} by v2), policy {built['policy']}, empty slot "
      f"{built['empty_slot']}, Stage 1's verdict {patch['gates']['verdict']}; on v2: {len(result['cells'])} cells and "
      f"judge sets, verdict {gates['verdict']}, choice {gates['choice']}; v11: {gates['v11']['status']}")
if undone:
    sys.exit("dry run: not done: " + ", ".join(undone))
if (built["policy"], built["empty_slot"]) != ("whole", True):
    sys.exit("dry run: the patch was not built from whole dialogues with the empty slot")
if (root11 / "sealed_access.jsonl").exists():
    sys.exit("dry run: the sealed suite v2 was opened")
PYEOF
  log "dry run finished: $ROOT11/stage1_1.md (stand-ins: no number in it is about any model)"
}

case "$ACTION" in
  run)   require_registration
         require_diag
         ensure_setup gpu
         check_quiet
         start_tmux "$SESSION" "$ROOT11/stage1_1.log" "$BASH" "$ROOT/scripts/ncp/stage1_1.sh" fg
         echo "  then:   bash scripts/ncp/stage1_1.sh show" ;;
  fg)    fg ;;
  dry)   dry ;;
  diag)  diag ;;
  show)  [[ -x "$PY" ]] || die "$PY is missing (bash scripts/ncp/stage0.sh setup)"
         "$PY" -m ko_suda.callbacks show --root "$ROOT1"
         if [[ -f "$ROOT1/patch/stage1.md" ]]; then
           echo
           "$PY" -m ko_suda.stage1 show --root "$ROOT1" --phase patch
         fi
         if [[ -d "$ROOT11" ]]; then
           echo
           "$PY" -m ko_suda.stage2 show --design stage1_1 --root "$ROOT11"
         fi
         job_status "$SESSION" "$ROOT11/stage1_1.log" ;;
  *)     die "usage: stage1_1.sh [dry|diag|run|show|fg]" ;;
esac
