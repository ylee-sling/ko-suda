#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# release.sh -- ko-suda's release (docs/release.md): v1.0's Q4_0 file, the one Stage 2 chose, on the Hugging Face
# Hub with its model card (release/model_card.md), in a private repository until the author makes it public there.
#
#   bash scripts/ncp/release.sh check     offline: the file is the one Stage 1 exported and Stage 2 chose (its
#                                         records agree, and the file on disk has their hash)
#   bash scripts/ncp/release.sh bundle    offline: the repository's files under runs/release/v1.0/, to read first:
#                                         the GGUF (a hard link), README.md (the card), NOTICE, prompts/, SHA256SUMS
#   bash scripts/ncp/release.sh upload    online, with a write token: the bundle into a private model repository
#                                         (created private if it does not exist; a public one is refused), then
#                                         every file on the Hub checked against the bundle
#   bash scripts/ncp/release.sh archive   online, optional: the runs' records (readings, conversations, the
#                                         adapter, the float file, the kept dialogues) into a second private
#                                         repository, before the machine's disk goes
#
# Variables (defaults in brackets): HF_REPO [<user>/ko-suda-1b-gguf]   HF_ARCHIVE_REPO [<user>/ko-suda-archive]
# HF_TOKEN [the token of hf auth login]   RUNS [runs]   OUT [runs/release/v1.0]   PY (env.sh). No GPU is used.
# Nothing is made public: that is done on the Hub, by the author, after reading the repository there.
set -euo pipefail
PASS_VARS=""
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-check}"
RUNS="$(runs_dir "${RUNS:-runs}")"
OUT="$(runs_dir "${OUT:-runs/release/v1.0}")"
[[ -x "$PY" ]] || die "$PY is missing (bash scripts/ncp/stage0.sh setup)"

# release <part> [args]: one part of ko_suda.release.
release() {
  local part="$1"; shift
  "$PY" -m ko_suda.release "$part" --runs "$RUNS" "$@"
}

case "$ACTION" in
  check)   release check ;;
  bundle)  release bundle --out "$OUT" ${HF_REPO:+--repo "$HF_REPO"} ;;
  upload)  online
           release upload --out "$OUT" ${HF_REPO:+--repo "$HF_REPO"} ;;
  archive) online
           release archive ${HF_ARCHIVE_REPO:+--repo "$HF_ARCHIVE_REPO"} ;;
  *)       die "usage: release.sh [check|bundle|upload|archive]" ;;
esac
