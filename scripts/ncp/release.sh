#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# release.sh -- ko-suda's release (docs/release.md) in three Hugging Face repositories, each created private: the
# model (v1.0's Q4_0 file, the one Stage 2 chose, with release/model_card.md) and the dataset (v1.0's 24,000
# training dialogues, with release/dataset_card.md), which the author makes public on the Hub after reading them
# there; and a research archive, which stays private.
#
#   bash scripts/ncp/release.sh check           offline: the file is the one Stage 1 exported and Stage 2 chose (its
#                                               records agree, and the file on disk has their hash)
#   bash scripts/ncp/release.sh bundle          offline: the model repository's files under runs/release/v1.0/, to
#                                               read first: the GGUF (a hard link), README.md (the card), NOTICE,
#                                               prompts/, SHA256SUMS
#   bash scripts/ncp/release.sh upload          online, with a write token: the bundle into a private model
#                                               repository (created private if it does not exist; a public one is
#                                               refused), then every file on the Hub checked against the bundle
#   bash scripts/ncp/release.sh dataset-scan    offline: every line of the kept dialogues against the guardrail's
#                                               lists and further personal-data patterns; prints the counts and a
#                                               few matches a rule, writes every match to
#                                               runs/release/dataset-scan.json and .md, and changes nothing
#   bash scripts/ncp/release.sh dataset-bundle  offline, after the scan: the dataset repository's files under
#                                               runs/release/dataset-v1.0/, to read first: data/train.jsonl (the
#                                               kept file byte for byte, less EXCLUDE's dialogues), README.md (the
#                                               card, with the scan's counts), LICENSE, SHA256SUMS
#   bash scripts/ncp/release.sh dataset-upload  online, with a write token: the dataset bundle into a private
#                                               dataset repository, with upload's checks
#   bash scripts/ncp/release.sh archive         online, optional: the runs' records (readings, conversations, the
#                                               adapter, the float file, the kept dialogues, the scan) into a third
#                                               private repository, which stays private
#
# Variables (defaults in brackets): HF_REPO [<user>/ko-suda-1b-gguf]
# HF_DATASET_REPO [HF_REPO's owner/ko-suda-banter-24k]   HF_ARCHIVE_REPO [<user>/ko-suda-archive]
# HF_TOKEN [the token of hf auth login]   EXCLUDE [none: a file of dialogue numbers, one a line, to leave out of the
# dataset after reading the scan]   RUNS [runs]   OUT [runs/release/v1.0]   DATASET_OUT [runs/release/dataset-v1.0]
# PY (env.sh). No GPU is used. Nothing is made public: that is done on the Hub, by the author.
set -euo pipefail
PASS_VARS=""
if [[ -n "${EXCLUDE:-}" ]]; then
  EXCLUDE="$(realpath -e -- "$EXCLUDE")"                       # before env.sh moves to the repository
fi
# shellcheck source=scripts/ncp/env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ACTION="${1:-check}"
RUNS="$(runs_dir "${RUNS:-runs}")"
OUT="$(runs_dir "${OUT:-runs/release/v1.0}")"
DATASET_OUT="$(runs_dir "${DATASET_OUT:-runs/release/dataset-v1.0}")"
[[ -x "$PY" ]] || die "$PY is missing (bash scripts/ncp/stage0.sh setup)"

# release <part> [args]: one part of ko_suda.release.
release() {
  local part="$1"; shift
  "$PY" -m ko_suda.release "$part" --runs "$RUNS" "$@"
}

# The repositories' ids, as given (each card links the other: give the same ids to the model's and the dataset's
# actions).
REPOS=(${HF_REPO:+--repo "$HF_REPO"} ${HF_DATASET_REPO:+--dataset-repo "$HF_DATASET_REPO"})
DROP=(${EXCLUDE:+--exclude "$EXCLUDE"})

case "$ACTION" in
  check)          release check ;;
  bundle)         release bundle --out "$OUT" "${REPOS[@]}" ;;
  upload)         online
                  release upload --out "$OUT" "${REPOS[@]}" ;;
  dataset-scan)   release dataset-scan ;;
  dataset-bundle) release dataset-bundle --out "$DATASET_OUT" "${REPOS[@]}" "${DROP[@]}" ;;
  dataset-upload) online
                  release dataset-upload --out "$DATASET_OUT" "${REPOS[@]}" "${DROP[@]}" ;;
  archive)        online
                  release archive ${HF_ARCHIVE_REPO:+--repo "$HF_ARCHIVE_REPO"} ;;
  *)              die "usage: release.sh [check|bundle|upload|dataset-scan|dataset-bundle|dataset-upload|archive]" ;;
esac
