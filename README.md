# ko-suda

A Korean ~1B on-device casual chat model for a free, 100% offline iOS and Android app, running in
[llama.cpp](https://github.com/ggml-org/llama.cpp) from one GGUF file. This repository is the training and
evaluation pipeline; the app is elsewhere, and no model weights are here.

- Base model: `google/gemma-3-1b-it` (Gemma Terms of Use: `docs/licenses/gemma.md`).
- Limits: a model file of at most 900 MB and at most 1.5 GB of peak memory at a context of 2,048 tokens.
- Plan and decisions: `docs/plan.md`. Each stage is pre-registered: `docs/stage0.md` (the baseline audit),
  `docs/stage1.md` (data and fine-tune), `docs/stage2.md` (which 4-bit file ships, read on the sealed suite).

**Status (8 December 2026): Stage 0 ran on `suda-l4` (verdict go; `docs/stage0.md`, Section 9). Stage 1's
pilot and full run: go (`docs/stage1.md`, Section 12). Stage 2 is registered (`docs/stage2.md`), built and
dry-run; it has not run, and the sealed suite has not been opened.**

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
| `ko_suda/stage2.py` | Stage 2's runner: the Q4_K_M file, memory and speed, the sealed suite (the only module that opens it), the diagnostics, the local judge, the gates and the choice |
| `ko_suda/guard/` | the offline guardrail's reference (`docs/guardrail_spec.md`) |
| `ko_suda/hub.py`, `stats.py`, `common.py` | pinned downloads with hashes; bootstrap intervals; helpers |
| `data/probes/`, `data/lexicons/`, `data/stage1/`, `data/stage2/` | the Korean probes, phrase lists, seed bank and judge's requests, written for this repository |
| `data/sealed/` | the sealed suite, frozen on 6 December 2026 and read only by Stage 2's run |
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

Stage 2 (`docs/stage2.md`): Q4_0 against Q4_K_M of Stage 1's model, beside the base and the float file, on the
sealed suite.

```bash
bash scripts/ncp/stage2.sh dry      # Stage 1's dry run, then every part on stand-ins; never opens the sealed suite
bash scripts/ncp/stage2.sh check    # the inputs, the Q4_K_M file, the judge's benchmark on development transcripts
bash scripts/ncp/stage2.sh run      # in tmux (session ko-suda-s2); refused unless the checkout is the pushed registration
bash scripts/ncp/stage2.sh show     # the reading; the blind sheet is in runs/stage2/blind/
```

The guardrail (`docs/guardrail_spec.md`): `ko_suda/guard/` is the reference, `data/guard/vectors.json` the test
vectors for the Swift and Kotlin ports; `python -m ko_suda.guard scan "..."` reads one text.

## Licence

Apache-2.0 (`LICENSE`, `NOTICE`). Parts were ported from chat-VPA and relicensed by their copyright holder:
`docs/provenance.md`.
