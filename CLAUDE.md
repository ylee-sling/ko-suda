# ko-suda

A Korean ~1B on-device casual chat model for a free, 100% offline mobile app on llama.cpp. `docs/plan.md` holds
the confirmed decisions; each stage's pre-registration (`docs/stage0.md`, `docs/stage1.md`) is its ground truth,
and `docs/guardrail_spec.md` is the guardrail's.

**Status: Stage 0 ran on `suda-l4` on 6 December 2026: go, with `qat-q4_0` (our Q4_0 of Google's QAT checkpoint)
as the student path; its figures are in `docs/stage0.md`, Section 9, as the author reported them. Stage 1 is
registered, built and dry-run in the sandbox; the author confirmed T10 to T20 on 7 December 2026 after its first
`check` on `suda-l4`, with the length band, the register rule (`ko_suda.endings`), G5, G6 and the teacher's request
amended before the pilot (`docs/stage1.md`, Section 2a). The pilot started on 7 December 2026: `teacher`, `gen`
and `build` finished; `train` stopped at its first step on a Hub-kernel fetch, now fixed (Section 13), and the
pilot resumes at `train`. No number about a fine-tuned model exists.**

## Working agreements

1. **Trustworthy over flattering.** Report failures, surprises and uncertainty plainly.
2. **Rules before runs.** Gates and reading rules are written in `docs/` before a run and results are read by them.
3. **Every number says what it is**: measured (by which run), reported (by which source) or predicted.
4. **The development scripts and the casual corpus never enter training data** (`ko_suda.filters`' leak rule).
   The sealed suite (`data/sealed/`) was written once at Stage 1's registration and is read only by Stage 2:
   no module of `ko_suda` opens it, and the filters know its lines only as hashes. Never edit it or its bank.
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
shellcheck -x scripts/ncp/stage0.sh scripts/ncp/stage1.sh scripts/ncp/detached.sh
python -m ko_suda.guard vectors --check      # the guardrail's vectors are what the reference gives
python scripts/make_banter_sealed.py --check  # the sealed suite is what its bank gives
```

## Tests

- A reference is computed independently of the function under test: by hand, by an explicit loop, or by another
  library (gguf-py's quantisers, Jinja's rendering, SentencePiece). Fixed seeds; values, not only shapes; CPU.
- The dry runs (`tests/test_stage0.py::test_dry_run_end_to_end`, `tests/test_stage1.py::test_dry_run_end_to_end`)
  run the machine's own scripts on stand-ins.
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
- No Hub kernels: `env.sh` exports `USE_HUB_KERNELS=0`, and `ko_suda.train.load_student` loads with
  `use_kernels=False` and SDPA attention (transformers 5.26 kernelizes every model it loads otherwise).
- Stage 1 (`scripts/ncp/stage1.sh dry | check | pilot | run | show`) runs under `runs/stage1/`: the teacher's file
  under `runs/assets/models/`, the raw answers under `runs/stage1/rollouts/` (shared by the pilot and the full
  run), each phase under `runs/stage1/pilot/` or `full/`. `run` is refused until the pilot's verdict is go.
- Commands for the author are short: anything long goes into a script.
