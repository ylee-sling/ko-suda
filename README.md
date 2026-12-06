# ko-suda

A Korean ~1B on-device casual chat model for a free, 100% offline iOS and Android app, running in
[llama.cpp](https://github.com/ggml-org/llama.cpp) from one GGUF file. This repository is the training and
evaluation pipeline; the app is elsewhere, and no model weights are here.

- Base model: `google/gemma-3-1b-it` (Gemma Terms of Use: `docs/licenses/gemma.md`).
- Limits: a model file of at most 900 MB and at most 1.5 GB of peak memory at a context of 2,048 tokens.
- Plan and decisions: `docs/plan.md`. Stage 0 (the baseline audit) is registered in `docs/stage0.md`.

**Status (7 December 2026): Stage 0 ran on `suda-l4` (verdict go; `docs/stage0.md`, Section 9). Stage 1 is
registered and its decisions confirmed; its pilot has not run.** No number about a fine-tuned model exists yet.

## Layout

| Path | Contents |
|---|---|
| `ko_suda/engine.py` | `llama-server` as the engine: one server per cell, sampler presets, tokenizer and template endpoints, peak memory |
| `ko_suda/gguf_io.py`, `quant.py` | GGUF inventories; GGML's Q4_0 and Q8_0 quantisers bit for bit; a file's Q4_0 blocks against a float checkpoint |
| `ko_suda/korean.py`, `chat_metrics.py` | Korean text by code point; the banter measures (length, loops, collapse turn, drift, boilerplate, register) |
| `ko_suda/prompting.py` | Gemma's chat prompt (reference rendering; the engine renders the real one) |
| `ko_suda/stage0.py`, `tiny.py` | Stage 0's runner; the dry run's stand-ins |
| `ko_suda/dialogue.py`, `filters.py`, `endings.py` | Stage 1's teacher request and parser; the data filters; the register rule (polite, plain, neutral sentences) |
| `ko_suda/rollouts.py`, `sft.py`, `train.py`, `export.py`, `stage1.py` | Stage 1's resumable writer, examples, LoRA trainer, merge and export, runner |
| `ko_suda/guard/` | the offline guardrail's reference (`docs/guardrail_spec.md`) |
| `ko_suda/hub.py`, `stats.py`, `common.py` | pinned downloads with hashes; bootstrap intervals; helpers |
| `data/probes/`, `data/lexicons/` | the Korean probes and phrase lists, written for this repository |
| `scripts/ncp/` | the machine's scripts (`env.sh` holds its rules; the name is historical) |
| `docs/` | the plan, the pre-registrations, the licence audit, provenance |

## Commands

```bash
python -m pytest            # unit tests; the end-to-end dry run too where llama.cpp b13002 is present
ruff check .
```

On ko-suda's own VM (`ylee@suda-l4`: one L4, `~/ko-suda/.venv`, llama.cpp b13002 in
`~/ko-suda/runs/assets/llama.cpp`):

```bash
bash scripts/ncp/stage0.sh setup    # the .venv and llama.cpp found or completed (every action does it first)
bash scripts/ncp/stage0.sh dry      # the whole pipeline on tiny stand-ins, CPU only, a few minutes
bash scripts/ncp/stage0.sh check    # Python, llama.cpp, Hub access, free space, tmux ls, nvidia-smi
bash scripts/ncp/stage0.sh run      # Stage 0 in tmux (session ko-suda-s0), about 1 hour 15 minutes;
                                    # its output in runs/stage0/stage0.log, its exit code in runs/stage0/stage0.exit
bash scripts/ncp/stage0.sh show     # the reading, or whether the run is running, failed or finished
```

`python -m ko_suda.env llama` says what it finds of llama.cpp and what it is ready for.

Stage 1 (`docs/stage1.md`): the teacher's dialogues, the filters, the LoRA fine-tune, the export, the gates.

```bash
bash scripts/ncp/stage1.sh dry      # every part on stand-ins, CPU only, about a minute
bash scripts/ncp/stage1.sh check    # Stage 0's reading, the teacher's file and its benchmark on the L4
bash scripts/ncp/stage1.sh pilot    # the pilot in tmux (session ko-suda-s1), read by the registered gates
bash scripts/ncp/stage1.sh run      # the full run; refused until the pilot's verdict is go
bash scripts/ncp/stage1.sh show     # the reading (PHASE=full for the full run's)
```

The guardrail (`docs/guardrail_spec.md`): `ko_suda/guard/` is the reference, `data/guard/vectors.json` the test
vectors for the Swift and Kotlin ports; `python -m ko_suda.guard scan "..."` reads one text.

## Licence

Apache-2.0 (`LICENSE`, `NOTICE`). Parts were ported from chat-VPA and relicensed by their copyright holder:
`docs/provenance.md`.
