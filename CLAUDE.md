# ko-suda

A Korean ~1B on-device casual chat model for a free, 100% offline mobile app on llama.cpp. `docs/plan.md` holds
the confirmed decisions; each stage's pre-registration (`docs/stage0.md`) is its ground truth.

**Status: Stage 0 (the baseline audit of `google/gemma-3-1b-it`) is registered, built and dry-run in the sandbox
(6 December 2026), including on a copy of the VM's layout. It has not run on `suda-l4`; no number about Gemma 3 1B
exists yet.**

## Working agreements

1. **Trustworthy over flattering.** Report failures, surprises and uncertainty plainly.
2. **Rules before runs.** Gates and reading rules are written in `docs/` before a run and results are read by them.
3. **Every number says what it is**: measured (by which run), reported (by which source) or predicted.
4. **The development scripts and the casual corpus never enter training data.** The sealed suite is written once
   at Stage 1's registration and read only by Stage 2.
5. **The author decides** licences, product choices, gates and anything that costs significant GPU time; ask
   first and record the decision with its date. Routine engineering is decided, recorded and reported.
6. **Isolation.** This repository is standalone: nothing is imported from chat-VPA, and chat-VPA is never
   modified, committed to or pushed. Its code may be read and ported with a provenance header
   (`docs/provenance.md`). ko-suda runs on its own machine with its own Python and llama.cpp; no stage reads
   chat-VPA's files, builds or caches on any machine.
7. **Data policy.** Local Apache-2.0 teacher only (Gemma 4); no commercial API output; public datasets denied by
   default; no CC BY-SA data in the guardrail.
8. **Language.** Code, comments and documents are English. Korean text lives in `data/` and in test data.
9. **Git.** Work goes to `main`. Every commit message ends with one block of trailers, with no blank line inside
   it: first `Co-authored-by: Yeonseok Lee <ylee@sling.ai.kr>`, then the attribution lines the session's
   instructions give.

## Commands

```bash
python -m pytest        # must pass; the end-to-end dry run needs llama.cpp b13002 (KO_SUDA_LLAMA_CPP), else it is skipped
ruff check .            # must pass
shellcheck -x scripts/ncp/stage0.sh scripts/ncp/detached.sh
```

## Tests

- A reference is computed independently of the function under test: by hand, by an explicit loop, or by another
  library (gguf-py's quantisers, Jinja's rendering, SentencePiece). Fixed seeds; values, not only shapes; CPU.
- The dry run (`tests/test_stage0.py::test_dry_run_end_to_end`) runs the machine's own script on stand-ins.
- `tests/test_env.py` builds llama.cpp layouts from fake executables and runs copies of `env.sh` in bash; its
  detached-job tests run on a private tmux server (`TMUX_TMPDIR`) and are skipped without tmux.
- No ported test is dropped or weakened silently.

## The machine (`ylee@suda-l4`; `scripts/ncp/env.sh` enforces what a script can)

The directory's name `scripts/ncp/` is historical: the scripts run on ko-suda's own GCP VM, not on the NCP server.

- `suda-l4`: g2-standard-8 (8 vCPUs), one NVIDIA L4 (24 GB), 200 GB disk, user `ylee`. **Dedicated to ko-suda**:
  chat-VPA runs on its own NCP server and is managed in another chat. No script shuts the machine down.
- The repository is cloned to `~/ko-suda` and writes only under `~/ko-suda/runs/`.
- Python: ko-suda's own `~/ko-suda/.venv` (Python 3.12, managed with uv). `bash scripts/ncp/stage0.sh setup`
  (which every action runs first) creates it if it is missing and installs what it lacks from
  `requirements.txt`; it never upgrades what is there. gguf-py comes from the pinned llama.cpp source.
- llama.cpp `b13002` (`e339c7d`): `~/ko-suda/runs/assets/llama.cpp` (`KO_SUDA_LLAMA_CPP`), ko-suda's own source and
  CUDA build. `ko_suda/env.py` finds what is in it (the source, a CPU-only build, a build that lists the L4) and
  writes `runs/assets/llama-backend.json`; setup fetches what is missing beside it (the release's CPU build, hash
  pinned; the source), never into it. The CPU cells run on the release's CPU-only build (S2); a run records the
  builds and the machine in `RUN/backend.json` and stops if they change.
- Fallbacks so an older checkout still runs (never used on `suda-l4`): `~/text-VPA/.venv` and
  `~/chat-VPA/runs/assets/llama.cpp` are read, after ko-suda's own paths, only where those do not exist.
- One GPU job at a time: `tmux ls` and `nvidia-smi` are checked before any GPU part. Another `ko-suda-*` tmux
  session blocks a run (other sessions are listed, not blocking); so does another process holding 1,024 MiB or
  more of the L4. Targets are `-t "=name"`. Never `git pull` while a script runs.
- Long jobs run detached through `start_tmux` (env.sh) and `scripts/ncp/detached.sh`: tmux execs the wrapper
  directly; the job gets the environment of the shell that started it (not the tmux server's); everything it
  prints goes to its log (`RUN/stage0.log`) and its exit code to `RUN/stage0.exit`. `run` shows the first
  `START_WAIT` (30) seconds and fails with the job's error if it ends badly in them. `tmux kill-session` or Ctrl-C
  stops the job, and ko_suda.stage0 stops its llama-servers on SIGTERM or SIGHUP. `show` says whether the job is
  running, failed or finished, and never writes to the log.
- Gemma 3 is gated on the Hub: `HF_TOKEN` or `hf auth login` on the machine, with the terms accepted.
- Commands for the author are short: anything long goes into a script.
