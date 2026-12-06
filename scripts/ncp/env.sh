# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# Ported from ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): scripts/ncp/env.sh. Relicensed from GPL-3.0-only
# to Apache-2.0 for ko-suda by the copyright holder (6 December 2026; docs/provenance.md).
#
# env.sh -- sourced by every script in scripts/ncp/: the rules of the NCP server (vpa-gpu-l4-01, one NVIDIA L4,
# shared with chat-VPA) in one place.
#
#   * No script shuts the server down (monthly plan).
#   * One interpreter: the shared .venv of text-VPA (Python 3.12). Nothing that pins torch or transformers is ever
#     installed; ensure_deps adds two small packages without their dependencies if they are missing (sentencepiece,
#     and gguf-py from the pinned llama.cpp source) and says so.
#   * PYTHONPATH and friends are cleared: ROS 2 Humble's Python 3.10 paths must not reach Python 3.12.
#   * Everything is written under <repository>/runs/ (on the server: ~/ko-suda/runs/). chat-VPA is read only: its
#     llama.cpp at b13002 is used where it is (KO_SUDA_LLAMA) and nothing is written there.
#   * One GPU job at a time, and the L4 is shared: a script that needs the GPU refuses to start while another
#     process holds its memory (nvidia-smi) or while a tmux session that is not ko-suda's exists (tmux ls: a
#     chat-VPA pipeline between two of its cells holds no GPU memory for a moment).
#   * tmux targets are matched exactly ("=name"; a bare -t matches by prefix).
#
# Variables (defaults in brackets):
#   TEXT_VPA        [$HOME/text-VPA]                          the checkout whose .venv is shared
#   PY              [$TEXT_VPA/.venv/bin/python]              the interpreter
#   KO_SUDA_LLAMA   [$HOME/chat-VPA/runs/assets/llama.cpp]    llama.cpp b13002 as chat-VPA's setup left it: src/,
#                                                             cpu/, a GPU build and backend.json (read only)
#   REQUIRE_GPU     [1]    0: run on the CPU (the dry run)
#   ALLOW_BUSY_GPU  [0]    1: start although another process holds GPU memory
#   ALLOW_OTHER_TMUX [0]   1: start although another tmux session exists

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

unset PYTHONPATH PYTHONHOME PYTHONSTARTUP VIRTUAL_ENV CONDA_PREFIX
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
# Nothing is written outside runs/: no bytecode next to the sources, temporary files under runs/tmp, and no
# download unless a part asks for it (online).
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$ROOT/runs/tmp"
mkdir -p "$TMPDIR"

TEXT_VPA="${TEXT_VPA:-$HOME/text-VPA}"
PY="${PY:-$TEXT_VPA/.venv/bin/python}"
KO_SUDA_LLAMA="${KO_SUDA_LLAMA:-$HOME/chat-VPA/runs/assets/llama.cpp}"
export REQUIRE_GPU="${REQUIRE_GPU:-1}"
ALLOW_BUSY_GPU="${ALLOW_BUSY_GPU:-0}"
ALLOW_OTHER_TMUX="${ALLOW_OTHER_TMUX:-0}"
export ALLOW_BUSY_GPU ALLOW_OTHER_TMUX        # the GPU check before each GPU cell reads ALLOW_BUSY_GPU too

log() { echo "[$(date '+%F %T')] $*"; }
die() { echo "error: $*" >&2; exit 1; }

# runs_dir <path>: the absolute path of an output directory, which must lie under <repository>/runs/.
runs_dir() {
  local path
  path="$(realpath -m "$1")"
  [[ "$path" == "$ROOT/runs" || "$path" == "$ROOT/runs/"* ]] || die "$1 is not under $ROOT/runs/ (this repository writes nowhere else)"
  echo "$path"
}

# online: downloads only. The Hub's caches stay under runs/assets, the installers keep no cache.
online() {
  export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_HUB_CACHE="$ROOT/runs/assets/hub-cache"
  export HF_XET_CACHE="$ROOT/runs/assets/hub-cache/xet" PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 UV_NO_CACHE=1
}

# check_python: the interpreter exists, is Python 3.12 or later, has no foreign paths, and has the packages.
check_python() {
  [[ -x "$PY" ]] || die "$PY is missing: these scripts use the shared .venv of text-VPA (set TEXT_VPA or PY)"
  "$PY" - <<'PYEOF' || die "the Python environment is not what these scripts need (above)"
import importlib, os, sys
if sys.version_info[:2] < (3, 12):
    sys.exit(f"{sys.executable} runs Python {sys.version.split()[0]}; expected 3.12 or later")
stray = [p for p in sys.path if "/opt/ros" in p or "python3.10" in p]
if stray:
    sys.exit(f"foreign paths on sys.path: {stray}")
missing = []
for name in ("torch", "transformers", "numpy", "safetensors", "huggingface_hub"):
    try:
        importlib.import_module(name)
    except ImportError:
        missing.append(name)
if missing:
    sys.exit(f"missing in {sys.prefix}: {', '.join(missing)} (these are not installed by ko-suda: tell the author)")
import torch, transformers
if not hasattr(transformers, "Gemma3ForCausalLM"):
    sys.exit(f"transformers {transformers.__version__} has no Gemma 3")
gpu = ""
if os.environ.get("REQUIRE_GPU", "1") == "1":
    if not torch.cuda.is_available():
        sys.exit("PyTorch does not see the GPU (REQUIRE_GPU=0 runs without one: only the dry run does)")
    gpu = f", {torch.cuda.get_device_name(0)}"
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, transformers {transformers.__version__}{gpu}")
PYEOF
}

# venv_install <what...>: packages into the shared .venv without their dependencies. That .venv was made by uv and
# has no pip on the server: pip where there is one, else uv (on PATH or in ~/.local/bin).
venv_install() {
  local uv
  if "$PY" -m pip --version >/dev/null 2>&1; then
    "$PY" -m pip install -q --no-deps "$@" || die "pip could not install $*"
    return 0
  fi
  uv="$(command -v uv || true)"
  if [[ -z "$uv" && -x "$HOME/.local/bin/uv" ]]; then uv="$HOME/.local/bin/uv"; fi
  [[ -n "$uv" ]] || die "$PY has no pip and uv is not found (PATH, ~/.local/bin): $* cannot be installed"
  "$uv" pip install -q --python "$PY" --no-deps "$@" || die "uv could not install $*"
}

# ensure_deps: the two small packages Stage 0 needs beyond torch and transformers. sentencepiece reads Gemma 3's
# tokenizer.model in llama.cpp's converter; gguf-py comes from the pinned source (chat-VPA's setup installs it).
ensure_deps() {
  ( online
    if ! "$PY" -c "import sentencepiece" 2>/dev/null; then
      log "adding sentencepiece to $("$PY" -c 'import sys; print(sys.prefix)') with --no-deps (tell the author)"
      venv_install sentencepiece
    fi
    if ! "$PY" -c "import gguf" 2>/dev/null; then
      [[ -d "$KO_SUDA_LLAMA/src/gguf-py" ]] || die "gguf-py is not installed and $KO_SUDA_LLAMA/src/gguf-py is missing"
      log "adding gguf-py from $KO_SUDA_LLAMA/src/gguf-py with --no-deps (tell the author)"
      venv_install "$KO_SUDA_LLAMA/src/gguf-py"
    fi )
  "$PY" -c "import sentencepiece, gguf, yaml, tqdm, requests" \
    || die "sentencepiece, gguf-py or one of gguf-py's dependencies (pyyaml, tqdm, requests) is missing in $PY"
}

# other_tmux: the tmux sessions that are not ko-suda's (one per line; nothing if there are none).
other_tmux() {
  command -v tmux >/dev/null || return 0
  tmux ls -F '#{session_name}' 2>/dev/null | grep -v '^ko-suda' || true
}

# check_quiet: the shared L4 is free for a ko-suda run. tmux ls first (a chat-VPA pipeline holds no GPU memory
# between two of its cells), then nvidia-smi.
check_quiet() {
  local others used
  others="$(other_tmux)"
  if [[ -n "$others" && "$ALLOW_OTHER_TMUX" != 1 ]]; then
    die "other tmux sessions exist: $(echo "$others" | tr '\n' ' ')(tmux ls). The L4 is shared with chat-VPA: wait for them, or set ALLOW_OTHER_TMUX=1 if none of them uses the GPU or is being timed"
  fi
  [[ "$REQUIRE_GPU" == 1 ]] || return 0
  command -v nvidia-smi >/dev/null || die "nvidia-smi is not found"
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  if [[ "${used:-0}" -ge 1024 && "$ALLOW_BUSY_GPU" != 1 ]]; then
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
    die "another process holds ${used} MiB of GPU memory (nvidia-smi); wait for it or set ALLOW_BUSY_GPU=1"
  fi
  log "the L4 is free: ${used:-0} MiB in use, no other tmux session"
}

# start_tmux <session> <log> <command...>: run a command detached, its variables passed explicitly (a running
# tmux server would otherwise hand its own, older environment to the new session).
start_tmux() {
  local session="$1" logfile="$2"; shift 2
  command -v tmux >/dev/null || die "tmux is not installed; run the script with 'fg' in the foreground"
  if tmux has-session -t "=$session" 2>/dev/null; then
    die "tmux session '$session' already exists (tmux attach -t '=$session')"
  fi
  mkdir -p "$(dirname "$logfile")"
  local env_args=() name
  for name in $PASS_VARS TEXT_VPA PY KO_SUDA_LLAMA REQUIRE_GPU ALLOW_BUSY_GPU ALLOW_OTHER_TMUX HF_TOKEN; do
    if [[ -n "${!name:-}" ]]; then env_args+=(-e "$name=${!name}"); fi
  done
  tmux new-session -d -s "$session" -c "$ROOT" "${env_args[@]}" "$* 2>&1 | tee -a '$logfile'"
  echo "started in tmux session '$session'"
  echo "  watch:  tmux attach -t '=$session'      (detach: Ctrl-b d)"
  echo "  log:    tail -n 20 $logfile"
}
