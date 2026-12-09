# ko-suda

A Korean ~1B on-device casual chat model for a free, 100% offline iOS and Android app, running in
[llama.cpp](https://github.com/ggml-org/llama.cpp) from one GGUF file. This repository is the training and
evaluation pipeline; the app is elsewhere, and no model weights are here.

- Base model: `google/gemma-3-1b-it` (Gemma Terms of Use: `docs/licenses/gemma.md`).
- Limits: a model file of at most 900 MB and at most 1.5 GB of peak memory at a context of 2,048 tokens.
- Plan and decisions: `docs/plan.md`. Each stage is pre-registered: `docs/stage0.md` (the baseline audit),
  `docs/stage1.md` (data and fine-tune), `docs/stage2.md` (which 4-bit file ships, read on the sealed suite),
  `docs/stage1_1.md` (the patch for replies that invent what the user said, read on the sealed suite v2).

**Status (9 December 2026): Stage 0 ran on `suda-l4` (verdict go; `docs/stage0.md`, Section 9). Stage 1's
pilot and full run: go (`docs/stage1.md`, Section 12). Stage 2: go, and the app's file is the Q4_0 file
(`docs/stage2.md`, Section 12). Stage 1.1: stop (`docs/stage1_1.md`, Section 12), and the fine-tuning ends there.
The release is v1.0's Q4_0 file on the Hugging Face Hub with its model card, beside the dataset of its 24,000
training dialogues and a private archive (`docs/release.md`).**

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
| `ko_suda/stage2.py` | Stage 2's runner: the Q4_K_M file, memory and speed, the sealed suites (the only module that opens them), the diagnostics, the local judge, the gates and the choice; Stage 1.1's reading on v2 (the design `stage1_1`) |
| `ko_suda/callbacks.py` | Stage 1.1's diagnostic, its filter and the patch's data |
| `ko_suda/release.py`, `release/model_card.md`, `release/dataset_card.md` | the release: the chosen file checked; the training dialogues scanned and checked; the Hub repositories' files and their cards; the uploads to private repositories |
| `ko_suda/guard/` | the offline guardrail's reference (`docs/guardrail_spec.md`) |
| `ko_suda/hub.py`, `stats.py`, `common.py` | pinned downloads with hashes; bootstrap intervals; helpers |
| `data/probes/`, `data/lexicons/`, `data/stage1/`, `data/stage2/` | the Korean probes, phrase lists, seed bank and judge's requests, written for this repository |
| `data/release/` | the model card's example (`card.json`) and the dataset scan's further personal-data patterns (`scan.json`) |
| `data/sealed/`, `data/sealed_v2/` | the sealed suites: v1, frozen on 6 December 2026 and spent by Stage 2's run; v2, frozen on 8 December 2026 for Stage 1.1's |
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

Stage 1.1 (`docs/stage1_1.md`): the diagnostic, then the patch (the full run's dialogues, whole, the teacher's
own claims filtered out) and its reading on the sealed suite v2 against the base, its float file and v1.0.

```bash
bash scripts/ncp/stage1_1.sh dry    # Stage 1's dry run, then every part on stand-ins; never opens v2
bash scripts/ncp/stage1_1.sh diag   # the diagnostic in the foreground (about 15 to 20 minutes); paste it back
bash scripts/ncp/stage1_1.sh run    # after the author's confirmation, in tmux (session ko-suda-s11)
bash scripts/ncp/stage1_1.sh show   # the diagnostic, the patch's Stage 1 reading and the reading on v2
```

The release (`docs/release.md`): v1.0's Q4_0 file and the dataset of its training dialogues on the Hugging Face
Hub, each private until the author makes it public there, and an archive that stays private.

```bash
bash scripts/ncp/release.sh check            # offline: the file is the one Stage 1 exported and Stage 2 chose
bash scripts/ncp/release.sh dataset-scan     # offline: the dialogues against the guardrail's lists; a report only
bash scripts/ncp/release.sh bundle           # offline: the model repository's files under runs/release/v1.0/
bash scripts/ncp/release.sh dataset-bundle   # offline: the dataset repository's files (EXCLUDE=file to leave some out)
bash scripts/ncp/release.sh upload           # a private model repository (a write token in HF_TOKEN), every file checked
bash scripts/ncp/release.sh dataset-upload   # a private dataset repository, every file checked
bash scripts/ncp/release.sh archive          # optional: the runs' records in a third private repository
```

The guardrail (`docs/guardrail_spec.md`): `ko_suda/guard/` is the reference, `data/guard/vectors.json` the test
vectors for the Swift and Kotlin ports; `python -m ko_suda.guard scan "..."` reads one text.

## Licence

Apache-2.0 (`LICENSE`, `NOTICE`). Parts were ported from chat-VPA and relicensed by their copyright holder:
`docs/provenance.md`.
