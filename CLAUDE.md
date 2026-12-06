# ko-suda

A Korean ~1B on-device casual chat model for a free, 100% offline mobile app on llama.cpp. `docs/plan.md` holds
the confirmed decisions; each stage's pre-registration (`docs/stage0.md`) is its ground truth.

**Status: Stage 0 (the baseline audit of `google/gemma-3-1b-it`) is registered, built and dry-run in the sandbox
(6 December 2026). It has not run on the server; no number about Gemma 3 1B exists yet.**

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
   (`docs/provenance.md`); its llama.cpp builds are used read-only.
7. **Data policy.** Local Apache-2.0 teacher only (Gemma 4); no commercial API output; public datasets denied by
   default; no CC BY-SA data in the guardrail.
8. **Language.** Code, comments and documents are English. Korean text lives in `data/` and in test data.
9. **Git.** Work goes to `main`. Every commit message ends with one block of trailers, with no blank line inside
   it: first `Co-authored-by: Yeonseok Lee <ylee@sling.ai.kr>`, then the attribution lines the session's
   instructions give.

## Commands

```bash
python -m pytest        # must pass; the dry run end to end needs llama.cpp b13002 (KO_SUDA_LLAMA) and is skipped without it
ruff check .            # must pass
shellcheck -x scripts/ncp/stage0.sh
```

## Tests

- A reference is computed independently of the function under test: by hand, by an explicit loop, or by another
  library (gguf-py's quantisers, Jinja's rendering, SentencePiece). Fixed seeds; values, not only shapes; CPU.
- The dry run (`tests/test_stage0.py::test_dry_run_end_to_end`) runs the server's own script on stand-ins.
- No ported test is dropped or weakened silently.

## The server (NCP `vpa-gpu-l4-01`; `scripts/ncp/env.sh` enforces what a script can)

- One NVIDIA L4 (24 GB), user `ylee`, **shared with chat-VPA. Monthly plan: never shut it down.**
- Python: the shared `~/text-VPA/.venv` only (Python 3.12, managed with `~/.local/bin/uv`; it has no pip). Never
  install anything that pins torch or transformers. `ensure_deps` adds `sentencepiece` and gguf-py with
  `--no-deps` if they are missing, and says so.
- llama.cpp `b13002` is at `~/chat-VPA/runs/assets/llama.cpp` (`KO_SUDA_LLAMA`): `src/`, `cpu/` (the release's
  CPU build, with `llama-perplexity`), a CUDA build, `backend.json`. Read only.
- This repository is cloned to `~/ko-suda` and writes only under `~/ko-suda/runs/`.
- One GPU job at a time: `nvidia-smi` and `tmux ls` are checked before any GPU part, and a tmux session that is
  not `ko-suda-*` blocks a run (a chat-VPA pipeline holds no GPU memory between two of its cells). Long jobs run
  detached in tmux; targets are `-t "=name"`. Never `git pull` while a script runs.
- Commands for the author are short: anything long goes into a script.
