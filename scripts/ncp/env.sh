# shellcheck shell=bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 SLING AI Inc.
#
# Ported from ylee-sling/chat-VPA (branch e2-qat, commit ad90cc4): scripts/ncp/env.sh. Relicensed from GPL-3.0-only
# to Apache-2.0 for ko-suda by the copyright holder (6 December 2026; docs/provenance.md).
#
# env.sh -- sourced by every script in scripts/ncp/ (the directory's name is historical): the rules of the machine
# ko-suda runs on, in one place. That machine is its own GCP VM, ylee@suda-l4 (g2-standard-8, one NVIDIA L4 with
# 24 GB, 200 GB disk), with the repository at ~/ko-suda, its Python in ~/ko-suda/.venv (uv) and its llama.cpp b13002
# in ~/ko-suda/runs/assets/llama.cpp (KO_SUDA_LLAMA_CPP).
#
#   * No script shuts the machine down.
#   * One interpreter, the first of: PY; the repository's .venv; ~/text-VPA/.venv (the NCP server's shared
#     environment, a fallback for an older checkout there). The repository's .venv is ko-suda's own: setup creates
#     it with uv if it is missing and installs what is missing from it (ko_suda/env.py's REQUIREMENTS, the same as
#     requirements.txt), and never upgrades what is there. Any other environment is not changed, except for
#     sentencepiece and gguf-py added with --no-deps.
#   * llama.cpp: the first of KO_SUDA_LLAMA_CPP (KO_SUDA_LLAMA, its former name); runs/assets/llama.cpp;
#     ~/chat-VPA/runs/assets/llama.cpp (the NCP server's, a read-only fallback); runs/assets/llama.cpp. What it holds
#     is found by ko_suda/env.py and written to runs/assets/llama-backend.json, which every part reads. What is
#     missing (the source, a CPU-only build) goes beside it under runs/assets/, never into it.
#   * PYTHONPATH and friends are cleared: no foreign paths reach Python 3.12.
#   * Everything is written under <repository>/runs/.
#   * One GPU job at a time: a GPU part does not start while another process holds at least 1,024 MiB of the GPU's
#     memory (nvidia-smi) or while another ko-suda tmux session exists (tmux ls). Other tmux sessions are listed and
#     do not block: the GPU is not shared with another project.
#   * Long jobs run detached in tmux through detached.sh (start_tmux): with the environment of the shell that started
#     them, not the tmux server's; everything they print in their log; their exit code beside it. The first
#     START_WAIT seconds are watched, so that a job that fails at once is reported, not announced as started.
#   * tmux targets are matched exactly ("=name"; a bare -t matches by prefix).
#
# Variables (defaults in brackets):
#   PY                 [the repository's .venv]          the interpreter
#   KO_SUDA_LLAMA_CPP  [runs/assets/llama.cpp]            llama.cpp b13002: its source and its builds
#   KO_SUDA_LLAMA_SRC, KO_SUDA_LLAMA_CPU_BIN, KO_SUDA_LLAMA_GPU_BIN   for a layout ko_suda/env.py does not find
#   REQUIRE_GPU        [1]    0: run without a GPU (the dry run)
#   ALLOW_BUSY_GPU     [0]    1: start although another process holds GPU memory
#   ALLOW_OTHER_TMUX   [0]    1: start although another ko-suda tmux session exists
#   START_WAIT         [30]   seconds of a detached job watched before start_tmux returns

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

unset PYTHONPATH PYTHONHOME PYTHONSTARTUP VIRTUAL_ENV CONDA_PREFIX
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1
# Nothing is written outside runs/: no bytecode next to the sources, temporary files under runs/tmp, and no
# download unless a part asks for it (online).
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# No layer is swapped for a kernel fetched from the Hub, online or not: transformers 5.26 kernelizes every model it
# loads unless this is 0 (ko_suda.train.load_student also asks for none).
export USE_HUB_KERNELS=0
export TMPDIR="$ROOT/runs/tmp"
mkdir -p "$TMPDIR"

LLAMA_TAG="b13002"
LLAMA_COMMIT="e339c7d31d5c8eeba9d874277289071a4600c6f3"
RELEASE_CPU_ASSET="llama-$LLAMA_TAG-bin-ubuntu-x64.tar.gz"
RELEASE_CPU_SHA256="8d88cbbc5b1b9aa4071163146145c8099e3fb920c9b95dcb8c2efabc1f3a0bbf"   # 23,788,288 bytes
OWN_CPU="$ROOT/runs/assets/llama-$LLAMA_TAG-cpu"          # ko-suda's copy of the release's CPU build
OWN_SRC="$ROOT/runs/assets/llama-$LLAMA_TAG-src"          # ko-suda's clone of the source, if none is found
BACKEND_JSON="$ROOT/runs/assets/llama-backend.json"       # what ko_suda/env.py found

home_path() { local value="$1"; echo "${value/#\~/$HOME}"; }

# The interpreter (VENV_OWNED=1: the repository's own .venv, which setup may create and complete).
VENV_OWNED=1
if [[ -n "${PY:-}" ]]; then
  PY="$(home_path "$PY")"
  [[ "$PY" == "$ROOT/.venv/"* ]] || VENV_OWNED=0
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PY="$ROOT/.venv/bin/python"
elif [[ -x "$HOME/text-VPA/.venv/bin/python" ]]; then
  PY="$HOME/text-VPA/.venv/bin/python"                    # the NCP server's shared environment (fallback)
  VENV_OWNED=0
else
  PY="$ROOT/.venv/bin/python"                             # setup creates it
fi

# llama.cpp (ko_suda/env.py's llama_dir, the same order).
if [[ -n "${KO_SUDA_LLAMA_CPP:-}" ]]; then
  LLAMA_CPP="$(home_path "$KO_SUDA_LLAMA_CPP")"
elif [[ -n "${KO_SUDA_LLAMA:-}" ]]; then
  LLAMA_CPP="$(home_path "$KO_SUDA_LLAMA")"
elif [[ -d "$ROOT/runs/assets/llama.cpp" ]]; then
  LLAMA_CPP="$ROOT/runs/assets/llama.cpp"
elif [[ -d "$HOME/chat-VPA/runs/assets/llama.cpp" ]]; then
  LLAMA_CPP="$HOME/chat-VPA/runs/assets/llama.cpp"        # the NCP server's (fallback, read only)
else
  LLAMA_CPP="$ROOT/runs/assets/llama.cpp"
fi
export KO_SUDA_LLAMA_CPP="$LLAMA_CPP"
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

# find_uv: uv on PATH, in ~/.local/bin or in ~/.cargo/bin (printed; nothing if none).
find_uv() {
  local candidate
  for candidate in "$(command -v uv || true)" "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

# venv_install [--no-deps] <what...>: packages into $PY's environment, with pip where it has one, else with uv.
venv_install() {
  local uv
  if "$PY" -m pip --version >/dev/null 2>&1; then
    ( online; "$PY" -m pip install -q "$@" ) || die "pip could not install $*"
    return 0
  fi
  uv="$(find_uv)" || die "$PY has no pip and uv is not found (PATH, ~/.local/bin, ~/.cargo/bin): $* cannot be installed"
  ( online; "$uv" pip install -q --python "$PY" "$@" ) || die "uv could not install $*"
}

# ensure_python [tests]: the interpreter exists (the repository's .venv is created with uv if missing) and has what
# ko_suda/env.py's REQUIREMENTS name (with "tests", TEST_REQUIREMENTS too). The repository's .venv gets what it
# lacks, the tests' requirements included; another environment is only told about it (sentencepiece aside).
ensure_python() {
  local uv missing
  if [[ ! -x "$PY" ]]; then
    [[ "$VENV_OWNED" == 1 ]] || die "$PY is missing (set PY to a Python 3.12 interpreter)"
    uv="$(find_uv)" || die "$PY is missing and uv is not found: install uv (https://docs.astral.sh/uv/), or set PY"
    log "creating $ROOT/.venv (Python 3.12) with $uv"
    ( online; "$uv" venv -q --python 3.12 "$ROOT/.venv" ) || die "uv could not create $ROOT/.venv"
  fi
  if [[ "$VENV_OWNED" == 1 ]]; then
    missing="$("$PY" -m ko_suda.env packages --tests)" || die "$PY cannot run ko_suda.env (is it Python 3.12?)"
  else
    missing="$("$PY" -m ko_suda.env packages ${1:+--tests})" || die "$PY cannot run ko_suda.env (is it Python 3.12?)"
  fi
  [[ -n "$missing" ]] || return 0
  # shellcheck disable=SC2086 # one requirement per word
  if [[ "$VENV_OWNED" == 1 ]]; then
    log "installing into $ROOT/.venv what it lacks: $(echo $missing) (torch with CUDA is a few GB the first time)"
    venv_install $missing
  elif [[ "$(echo $missing)" == "sentencepiece" ]]; then
    log "adding sentencepiece to $PY's environment with --no-deps (tell the author)"
    venv_install --no-deps sentencepiece
  else
    die "missing in $PY's environment, which ko-suda does not change: $(echo $missing) (use the repository's .venv, or add them)"
  fi
}

# check_python: the interpreter is Python 3.12 or later, has no foreign paths, and has transformers with Gemma 3.
# Whether torch sees the GPU is shown: Stage 0 does not need it (llama.cpp has its own CUDA build); training does.
check_python() {
  [[ -x "$PY" ]] || die "$PY is missing (bash scripts/ncp/stage0.sh setup creates the repository's .venv)"
  "$PY" - <<'PYEOF' || die "the Python environment is not what these scripts need (above)"
import importlib, sys
if sys.version_info[:2] < (3, 12):
    sys.exit(f"{sys.executable} runs Python {sys.version.split()[0]}; expected 3.12 or later")
stray = [p for p in sys.path if "/opt/ros" in p or "python3.10" in p]
if stray:
    sys.exit(f"foreign paths on sys.path: {stray}")
missing = []
for name in ("torch", "transformers", "numpy", "safetensors", "huggingface_hub", "sentencepiece"):
    try:
        importlib.import_module(name)
    except ImportError:
        missing.append(name)
if missing:
    sys.exit(f"missing in {sys.prefix}: {', '.join(missing)} (bash scripts/ncp/stage0.sh setup)")
import torch, transformers
if not hasattr(transformers, "Gemma3ForCausalLM"):
    sys.exit(f"transformers {transformers.__version__} has no Gemma 3")
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU: Stage 0 does not need one in torch"
print(f"python {sys.version.split()[0]} ({sys.prefix}), torch {torch.__version__} ({gpu}), "
      f"transformers {transformers.__version__}")
PYEOF
}

# fetch_cpu_release: llama.cpp's release CPU build of b13002 into runs/assets/llama-b13002-cpu (a CPU-only build:
# the CPU cells and gate M are not to carry CUDA's libraries). About 25 MB.
fetch_cpu_release() {
  local url="https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_TAG/$RELEASE_CPU_ASSET"
  local download="$ROOT/runs/assets/downloads/$RELEASE_CPU_ASSET"
  if [[ ! -f "$download" ]]; then
    mkdir -p "$(dirname "$download")"
    log "downloading $url"
    curl -fsSL --retry 3 -o "$download.part" "$url" || { rm -f "$download.part"; return 1; }
    mv "$download.part" "$download"
  fi
  if ! echo "$RELEASE_CPU_SHA256  $download" | sha256sum -c --quiet - >/dev/null 2>&1; then
    log "$download does not have the pinned sha256 ($RELEASE_CPU_SHA256): removed"
    rm -f "$download"
    return 1
  fi
  rm -rf "$OWN_CPU.part"
  mkdir -p "$OWN_CPU.part"
  tar -xzf "$download" -C "$OWN_CPU.part" --strip-components 1 || return 1
  rm -rf "$OWN_CPU"
  mv "$OWN_CPU.part" "$OWN_CPU"
  log "llama.cpp's release CPU build of $LLAMA_TAG is in $OWN_CPU"
}

# clone_source: llama.cpp's source at b13002 into runs/assets/llama-b13002-src (the converter and gguf-py).
clone_source() {
  rm -rf "$OWN_SRC"
  log "cloning llama.cpp $LLAMA_TAG into $OWN_SRC"
  git -c advice.detachedHead=false clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp.git \
    "$OWN_SRC" || return 1
  [[ "$(git -C "$OWN_SRC" rev-parse HEAD)" == "$LLAMA_COMMIT" ]] || { log "$OWN_SRC is not at $LLAMA_COMMIT"; return 1; }
}

# ensure_llama <dry|cpu|gpu>: llama.cpp's source and builds found (ko_suda/env.py) and described in $BACKEND_JSON; a
# missing source or CPU-only build is fetched beside them under runs/assets/. Stops if what <need> needs is not there.
ensure_llama() {
  local need="$1" wants
  mkdir -p "$ROOT/runs/assets"
  wants="$("$PY" -m ko_suda.env llama --dir "$LLAMA_CPP" --write "$BACKEND_JSON" --wants)" \
    || die "ko_suda.env could not look at $LLAMA_CPP"
  if [[ " $wants " == *" src "* ]]; then
    clone_source || log "the source could not be cloned (network?)"
  fi
  if [[ " $wants " == *" cpu "* ]]; then
    fetch_cpu_release || log "the release's CPU build could not be fetched (network?)"
  fi
  "$PY" -m ko_suda.env llama --dir "$LLAMA_CPP" --write "$BACKEND_JSON" --need "$need" \
    || die "llama.cpp is not ready (above): KO_SUDA_LLAMA_CPP, or KO_SUDA_LLAMA_SRC / KO_SUDA_LLAMA_CPU_BIN / KO_SUDA_LLAMA_GPU_BIN, name what is elsewhere"
}

# ensure_gguf: gguf-py from the pinned source (--no-deps: its dependencies are in REQUIREMENTS).
ensure_gguf() {
  local want have gguf_py
  gguf_py="$("$PY" -c 'import json, sys; s = json.load(open(sys.argv[1]))["src"]; print(s["gguf_py"] if s and s["gguf_py"] else "")' "$BACKEND_JSON")"
  [[ -n "$gguf_py" ]] || die "no gguf-py in llama.cpp's source ($BACKEND_JSON)"
  want="$(sed -n 's/^version = "\(.*\)"/\1/p' "$gguf_py/pyproject.toml" | head -n 1)"
  have="$("$PY" -c 'import importlib.metadata as m; print(m.version("gguf"))' 2>/dev/null || true)"
  if [[ "$have" != "$want" ]]; then
    log "adding gguf $want (llama.cpp's gguf-py at $LLAMA_TAG, --no-deps) to $("$PY" -c 'import sys; print(sys.prefix)')"
    venv_install --no-deps "$gguf_py"
  fi
  "$PY" -c "import gguf, yaml, tqdm, requests" || die "gguf-py or one of its dependencies (pyyaml, tqdm, requests) is missing in $PY"
}

# ensure_setup <dry|cpu|gpu> [tests]: everything a part needs, idempotent: the interpreter and its packages,
# llama.cpp, gguf-py.
ensure_setup() {
  ensure_python "${2:-}"
  check_python
  ensure_llama "$1"
  ensure_gguf
}

# other_tmux: the ko-suda tmux sessions other than the one this runs in (one per line; nothing if there are none).
# A job started by start_tmux knows its session from KO_SUDA_SESSION; an interactive tmux shell asks tmux.
other_tmux() {
  local own="${KO_SUDA_SESSION:-}"
  command -v tmux >/dev/null || return 0
  if [[ -z "$own" && -n "${TMUX:-}" ]]; then own="$(tmux display-message -p '#S' 2>/dev/null || true)"; fi
  tmux ls -F '#{session_name}' 2>/dev/null | grep '^ko-suda' | grep -vxF "${own:-}" || true
}

# check_quiet: the L4 is free for a ko-suda GPU part: tmux ls (another ko-suda job), then nvidia-smi.
check_quiet() {
  local others used
  if command -v tmux >/dev/null && tmux ls >/dev/null 2>&1; then
    log "tmux sessions: $(tmux ls -F '#{session_name}' | tr '\n' ' ')"
  fi
  others="$(other_tmux)"
  if [[ -n "$others" && "$ALLOW_OTHER_TMUX" != 1 ]]; then
    die "another ko-suda tmux session exists: $(echo "$others" | tr '\n' ' ')(tmux ls); wait for it, or set ALLOW_OTHER_TMUX=1 if it does not use the GPU"
  fi
  [[ "$REQUIRE_GPU" == 1 ]] || return 0
  command -v nvidia-smi >/dev/null || die "nvidia-smi is not found"
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  if [[ "${used:-0}" -ge 1024 && "$ALLOW_BUSY_GPU" != 1 ]]; then
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
    die "another process holds ${used} MiB of GPU memory (nvidia-smi); wait for it or set ALLOW_BUSY_GPU=1"
  fi
  log "the L4 is free: ${used:-0} MiB in use"
}

# log_size <file>: its size in bytes (0 if it does not exist).
log_size() {
  if [[ -f "$1" ]]; then wc -c < "$1" | tr -d ' '; else echo 0; fi
}

# job_env <session>: this shell's exported environment as lines bash can source, the variables a script names in
# PASS_VARS and PY exported too, and KO_SUDA_SESSION naming the session (what detached.sh gives the job).
job_env() {
  local name
  for name in $(compgen -e); do
    case "$name" in
      _|PWD|OLDPWD|SHLVL|TMUX|TMUX_PANE|TERM|SHELLOPTS|BASHOPTS|BASH_*|KO_SUDA_SESSION) continue ;;
    esac
    printf 'export %s=%q\n' "$name" "${!name-}"
  done
  for name in ${PASS_VARS:-} PY; do
    if [[ -n "${!name+set}" ]]; then printf 'export %s=%q\n' "$name" "${!name}"; fi
  done
  printf 'export KO_SUDA_SESSION=%q\n' "$1"
}

# watch_job <session> <log> <seconds> <offset>: the first <seconds> of a detached job, what it appends to <log>
# after byte <offset> shown as it comes. Returns 0 if the job is still running at the end, or has ended with 0;
# otherwise 1, after saying how it ended.
watch_job() {
  local session="$1" logfile="$2" seconds="$3" shown="$4" status="${2%.log}.exit" waited=0 code="" size
  while :; do
    if [[ -f "$status" ]]; then code="$(<"$status")"; fi
    size="$(log_size "$logfile")"
    if (( size > shown )); then              # exactly the bytes up to size; tail may meet SIGPIPE when the log grows
      tail -c "+$((shown + 1))" "$logfile" | head -c "$((size - shown))" || true
      shown="$size"
    fi
    if [[ -n "$code" ]]; then
      if [[ "$code" == 0 ]]; then
        log "the job in tmux session '$session' has already finished (exit 0); its log: $logfile"
        return 0
      fi
      echo "error: the job in tmux session '$session' exited with $code after about ${waited} s (above); its log: $logfile" >&2
      return 1
    fi
    if ! tmux has-session -t "=$session" 2>/dev/null; then
      sleep 1
      if [[ -f "$status" ]]; then continue; fi
      echo "error: tmux session '$session' ended without recording an exit code (killed?); its log: $logfile" >&2
      return 1
    fi
    if (( waited >= seconds )); then return 0; fi
    sleep 1
    waited=$((waited + 1))
  done
}

# start_tmux <session> <log> <command...>: run a command in a new detached tmux session through detached.sh (its
# rules: this shell's environment, everything printed appended to <log>, the exit code in <log>'s .exit file), then
# watch its first START_WAIT [30] seconds. Stops with the job's exit code and log if it ends badly in that time;
# otherwise says where it runs. tmux execs the words given directly: no shell parses them.
start_tmux() {
  local session="$1" logfile="$2" envfile offset word
  shift 2
  command -v tmux >/dev/null || die "tmux is not installed; run the script with 'fg' in the foreground"
  if tmux has-session -t "=$session" 2>/dev/null; then
    die "tmux session '$session' already exists: a job runs there (tmux attach -t '=$session')"
  fi
  for word in "$@"; do
    [[ "$word" != *";" ]] || die "start_tmux: '$word' ends with ';', which tmux takes for a command separator"
  done
  mkdir -p "$(dirname "$logfile")" "$TMPDIR"
  rm -f "${logfile%.log}.exit"
  offset="$(log_size "$logfile")"
  envfile="$(mktemp "$TMPDIR/job-$session.XXXXXX")"                     # mode 600: it can hold HF_TOKEN
  job_env "$session" > "$envfile"
  if ! tmux new-session -d -s "$session" -c "$ROOT" "$BASH" "$ROOT/scripts/ncp/detached.sh" "$envfile" "$logfile" "$@"; then
    rm -f "$envfile"
    die "tmux could not start session '$session'"
  fi
  if ! watch_job "$session" "$logfile" "${START_WAIT:-30}" "$offset"; then
    rm -f "$envfile"                          # left only if the job never read it
    exit 1
  fi
  if tmux has-session -t "=$session" 2>/dev/null; then
    echo "started in tmux session '$session': running after ${START_WAIT:-30} s"
    echo "  watch:  tmux attach -t '=$session'      (detach: Ctrl-b d)"
    echo "  log:    tail -f $logfile"
  fi
}

# job_status <session> <log>: where the detached job of <session> stands (printed; never written to <log>).
job_status() {
  local session="$1" logfile="$2" status="${2%.log}.exit" code
  if command -v tmux >/dev/null && tmux has-session -t "=$session" 2>/dev/null; then
    echo
    echo "running in tmux session '$session' (tmux attach -t '=$session'); last lines of $logfile:"
    tail -n 15 "$logfile" 2>/dev/null || true
  elif [[ -f "$status" ]]; then
    code="$(<"$status")"
    echo
    if [[ "$code" == 0 ]]; then
      echo "the last detached run finished (exit 0); its log: $logfile"
    else
      echo "the last detached run FAILED (exit $code); last lines of $logfile:"
      tail -n 30 "$logfile" 2>/dev/null || true
    fi
  elif [[ -f "$logfile" ]]; then
    echo
    echo "no tmux session '$session' and no exit code recorded; last lines of $logfile:"
    tail -n 15 "$logfile" 2>/dev/null || true
  fi
  return 0
}
