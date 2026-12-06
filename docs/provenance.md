# Provenance

## What came from chat-VPA

ko-suda reuses infrastructure that `ylee-sling/chat-VPA` built and verified for its E2 Track 2 (branch `e2-qat`,
commit `ad90cc4`, read on 6 December 2026). chat-VPA is licensed GPL-3.0-only. Its sole copyright holder
(SLING AI Inc.; Yeonseok Lee) authorised on 6 December 2026 the relicensing of the ported modules to Apache-2.0
for ko-suda. Each ported file names its source in its header; nothing is imported across the two repositories,
and chat-VPA itself is unchanged.

| ko-suda | From chat-VPA | What changed |
|---|---|---|
| `ko_suda/quant.py` | `chat_vpa/e2_qat_quant.py` | the header only |
| `tests/test_quant.py` | `tests/test_e2_qat_quant.py` | the header and the import |
| `ko_suda/gguf_io.py` | `chat_vpa/e2_qat_gguf.py`: `inventory`, `row_chunks`, `read_tensor`, `gguf_name`, `compare_checkpoint` | the inventory adds bits per weight, the vocabulary size and the token table's type; `mirror_weights` and the drafter's mirror are not ported |
| `ko_suda/engine.py` | `chat_vpa/e2_qat_engine.py` (the server, its command line, its requests); `chat_vpa/e2_qat_rollouts.py` (`run_requests`) | the drafter and its counters are dropped; sampler presets, the template and tokenizer endpoints and the process's memory are added |
| `ko_suda/hub.py` | `chat_vpa/e2_qat_stage0.py`: `_hub_info`, `_marker`, `_download`, `_verify` | the licence tag is read; `fetch_url` is new |
| `ko_suda/stats.py` | `chat_vpa/e2_qat_bench.py`: `paired_speedup` | generalised to any statistic over units |
| `ko_suda/tiny.py` | the idea of `e2_qat_stage0.build_tiny` | rewritten: Gemma 3, a SentencePiece tokenizer, stand-ins trained on the probes |
| `ko_suda/stage0.py` | the shape of `chat_vpa/e2_qat_stage0.py` (models, cells skipped once done, read, show) | rewritten for this audit |
| `scripts/ncp/env.sh` | `scripts/ncp/env.sh` | the GPU and tmux checks (only another ko-suda session blocks), `online`; `start_tmux` rewritten around the new `scripts/ncp/detached.sh` (the job's own environment, a complete log, its exit code, its first seconds watched); the model checks dropped; the interpreter and llama.cpp are ko-suda's own, found and completed by `setup` with the new `ko_suda/env.py` |
| `scripts/ncp/stage0.sh` | the shape of `scripts/ncp/e2_qat_stage0.sh` | rewritten; it compiles nothing: `setup` uses ko-suda's own llama.cpp and fetches the release's CPU build (hash pinned) if it is missing; nothing of chat-VPA's is used |
| `tests/test_engine.py` | `tests/test_e2_qat_engine.py` (command lines, requests) | adapted; the pool and memory tests are new |

Not ported yet (Stage 1 and Stage 2 will need them): the low-memory LoRA trainer, the tensor-by-tensor merge and
`quantize_like` (`e2_qat_target.py`), the rollout chunk writer (`e2_qat_rollouts.py`), `mirror_weights`
(`e2_qat_gguf.py`), the standalone benchmark (`e2_qat_bench.py`).

Not carried over at all: speculative decoding, drafters and their counters, the mirror's counts, everything
specific to Gemma 4's architecture.

## What is new in ko-suda

`ko_suda/korean.py`, `ko_suda/chat_metrics.py`, `ko_suda/prompting.py`, `ko_suda/common.py`, the tests of each,
`scripts/make_banter_dev.py`, and everything under `data/` and `docs/`.

## The data

Everything under `data/` was written for this repository on 6 December 2026 by the assistant at the author's
request and is Apache-2.0 like the code. No line comes from a dataset, a website or a person's messages.

- `data/probes/casual_ko.txt`: 189 lines of casual Korean (fertility and bits per syllable).
- `data/probes/banter_bank.txt`: 60 topics of five user turns and six pools of context-free moves;
  `banter_dev.jsonl` is built from it by `scripts/make_banter_dev.py` and frozen.
- `data/probes/persona.json`: the persona prompts.
- `data/lexicons/`: phrase lists for the boilerplate and register readings.

## Third-party software used, not included

llama.cpp `b13002` (MIT) and its gguf-py; PyTorch, Transformers, SentencePiece, safetensors, huggingface_hub.
No model weights are in this repository.
