# ko-suda

A Korean ~1B on-device casual chat model for a free, 100% offline mobile app on llama.cpp. `docs/plan.md` holds
the confirmed decisions; each stage's pre-registration (`docs/stage0.md`, `docs/stage1.md`, `docs/stage2.md`,
`docs/stage1_1.md`) is its ground truth, and `docs/guardrail_spec.md` is the guardrail's.

**Status: Stage 0 ran on `suda-l4` on 6 December 2026: go, with `qat-q4_0` (our Q4_0 of Google's QAT checkpoint)
as the student path; its figures are in `docs/stage0.md`, Section 9, as the author reported them. Stage 1 is
registered, built and dry-run in the sandbox; the author confirmed T10 to T20 on 7 December 2026 after its first
`check` on `suda-l4`, with the length band, the register rule (`ko_suda.endings`), G5, G6 and the teacher's request
amended before the pilot (`docs/stage1.md`, Section 2a). The pilot (7 December 2026) and the full run (24,000
dialogues, 8 December 2026) ran on `suda-l4`: go, every gate held; their figures are in `docs/stage1.md`, Section 12,
as the author reported them. Stage 2 (`docs/stage2.md`: Q4_0 against Q4_K_M, the sealed suite, three diagnostics,
a local judge) is registered, built and dry-run in the sandbox on 8 December 2026, with the guardrail at 0.2.0; the
author confirmed R1 to R14 after its first `check` on `suda-l4` (8 December 2026), with gates X3 and X4 amended from
1.0% to 8.0% before the sealed suite was opened (`docs/stage2.md`, Section 2a). It ran on `suda-l4` on 8 December
2026: go, every gate held for both candidates, and the choice is `q4_0`; the sealed suite was opened once (at
`c5af97b`) and is spent. Its figures are in `docs/stage2.md`, Section 12, as the author reported them; X3 is 7.4% in
the float file as in `q4_0`. Stage 1.1 (`docs/stage1_1.md`: the patch for those claims; whole dialogues, batch 10, the full run's data with no regeneration; a diagnostic first; the sealed
suite v2; `v11` against `base`, its float file and `v10` with X3 and X4 at 1.0%) is registered, built and dry-run
in the sandbox on 8 December 2026, after the author's decisions D1 to D6 of that day. Its diagnostic ran on
`suda-l4` that day and took the filter; before the patch trained, gate D was amended to 17,500 dialogues and D1
withdrawn (`docs/stage1_1.md`, Section 2a). Its run (8 December 2026) is a **stop**: the patch held Stage 1's gates,
but on v2 X3 (5.6%), X4 (6.4%) and F failed; v2 is spent. On 9 December 2026 the author ended the fine-tuning
experiments: v1.0's Q4_0 file (`ko-suda-s1-full-Q4_0.gguf`, sha256 beginning `15cffc055a1741b6`) is the release,
published on the Hugging Face Hub with `scripts/ncp/release.sh` in three repositories (`docs/release.md`): the
model with the card `release/model_card.md`; the dataset of its 24,000 training dialogues (Apache-2.0, the full
run's `kept.jsonl` byte for byte, scanned first) with `release/dataset_card.md`; and an archive that stays
private.**

## Working agreements

1. **Trustworthy over flattering.** Report failures, surprises and uncertainty plainly.
2. **Rules before runs.** Gates and reading rules are written in `docs/` before a run and results are read by them.
3. **Every number says what it is**: measured (by which run), reported (by which source) or predicted.
4. **The development scripts and the casual corpus never enter training data** (`ko_suda.filters`' leak rule).
   The sealed suites were each written once at a registration: v1 (`data/sealed/`, Stage 1's; opened once by Stage
   2 and spent) and v2 (`data/sealed_v2/`, Stage 1.1's). Each is read only by Stage 2's runner
   (`ko_suda/stage2.py`, `sealed_scripts`), in a run of its own pushed registration (v1: `docs/stage2.md`; v2:
   `docs/stage1_1.md`, Section 5): no other module opens or names them, the filters know their lines only as hashes,
   and the dry runs never open them. Never edit a suite or its bank, and never read v2's text outside that run.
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
shellcheck -x scripts/ncp/stage0.sh scripts/ncp/stage1.sh scripts/ncp/stage2.sh scripts/ncp/stage1_1.sh scripts/ncp/release.sh scripts/ncp/detached.sh
python -m ko_suda.guard vectors --check      # the guardrail's vectors are what the reference gives
python scripts/make_banter_sealed.py --check  # each sealed suite (v1, v2) is what its bank gives
```

## Tests

- A reference is computed independently of the function under test: by hand, by an explicit loop, or by another
  library (gguf-py's quantisers, Jinja's rendering, SentencePiece). Fixed seeds; values, not only shapes; CPU.
- The dry runs (`tests/test_stage0.py`, `tests/test_stage1.py`, `tests/test_stage2.py` and
  `tests/test_stage1_1.py`, each `::test_dry_run_end_to_end`) run the machine's own scripts on stand-ins.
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
- Stage 2 (`scripts/ncp/stage2.sh dry | check | run | show`) runs under `runs/stage2/` from Stage 1's full run:
  the Q4_K_M file under `runs/stage2/gguf/`, the cells, the judge's sets under `runs/stage2/judge/` (resumable),
  the reading `stage2.md` and the blind sheet under `runs/stage2/blind/`. `check` makes the Q4_K_M file and runs the
  judge's benchmark on Stage 1's development transcripts; `run` is refused unless the checkout is clean and its
  HEAD is on `origin/main` (`git pull --ff-only` first), and each opening of the sealed suite is recorded in
  `runs/stage2/sealed_access.jsonl`.
- Stage 1.1 (`scripts/ncp/stage1_1.sh dry | diag | run | show`): `diag` runs the diagnostic in the foreground under
  `runs/stage1/patch/diag/` (resumable); `run` is refused until the diagnostic is read and unless the checkout is
  the pushed registration, then runs the filter (if its rule takes it) under `runs/stage1/patch/filter/`, Stage 1's
  phase `patch` under `runs/stage1/patch/`, and Stage 2's parts with the design `stage1_1` under `runs/stage1_1/`
  (the reading `stage1_1.md`, the blind sheet, `sealed_access.jsonl` for v2), in tmux (session `ko-suda-s11`).
- The release (`scripts/ncp/release.sh check | bundle | upload | dataset-scan | dataset-bundle | dataset-upload |
  archive`, `docs/release.md`):
  - `bundle` checks that v1.0's Q4_0 file is the one Stage 1 exported and Stage 2 chose and writes the model
    repository's files under `runs/release/v1.0/`; `upload` puts them in a private model repository (`HF_REPO`, by
    default `<user>/ko-suda-1b-gguf`) and checks every file's hash on the Hub.
  - `dataset-scan` reports every guardrail and personal-data match in the full run's `kept.jsonl` (counts, and
    every match in `runs/release/dataset-scan.json` and `.md`) and changes nothing; `dataset-bundle` needs that
    report and writes the dataset repository's files under `runs/release/dataset-v1.0/` (the kept file byte for
    byte, less any dialogue `EXCLUDE` lists after the author's review); `dataset-upload` puts them in a private
    dataset repository (`HF_DATASET_REPO`, by default the model's owner and `ko-suda-banter-24k`).
  - `archive`, optionally, keeps the run's readings, adapter, float file and data in a third private repository.
  - The uploads need a write token, are refused for a public repository, and never make one public.
- Commands for the author are short: anything long goes into a script.
