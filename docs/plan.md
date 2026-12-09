# ko-suda: plan

Confirmed by the author (Yeonseok Lee, SLING AI Inc.) on 6 December 2026. This file holds the decisions and the
roadmap; each stage has its own pre-registration (`docs/stage0.md`, `docs/stage1.md`, `docs/stage2.md`), which wins
where the two disagree.
Budgets are *predicted* unless a stage's document says *measured*.

## Product

A free, 100% offline Korean casual-chat app for iOS and Android: short turn-by-turn banter of 1 to 3 sentences
with a witty buddy, no server, nothing leaves the phone. The model runs in llama.cpp from one GGUF file.

Hard limits:

| | Limit |
|---|---|
| Model file | at most 900 × 10^6 bytes |
| Peak resident memory | at most 1.5 × 10^9 bytes at `n_ctx` = 2,048 |
| Speed | 15 to 25 tok/s or more on the phone |
| Reference devices | a budget Samsung Galaxy; an iPhone SE |
| Decoding | plain; no speculative decoding, no drafter |

## Decisions

| | Decision |
|---|---|
| P1 | **Base model: `google/gemma-3-1b-it`**, and its official QAT checkpoint where it helps. No other candidate, no tournament. Gemma 4 E2B is not a student (3.35 GB at Q4_0). |
| P2 | **Teacher and judge: Gemma 4** (Apache-2.0; `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`, `docs/stage1.md` T10), run locally on the L4 with the stock `b13002` build. No output of a commercial API is used anywhere. Public datasets are denied by default. |
| P3 | **Runtime: llama.cpp `b13002`**, ko-suda's own source and builds on its own VM (P9). A newer tag is built under `~/ko-suda/runs/assets/` only if something strictly needs it. *Until 6 December 2026: chat-VPA's builds, reused read-only.* |
| P4 | **Persona**: banmal, a same-age buddy, by default; jondaemal as a selectable style. No romantic mode in the app, and no romance-specific training in Stage 1: Stage 1 is natural, witty banter only. |
| P5 | **Safety is the app's layer**: an offline, deterministic guardrail built from our own lexicons, normalisers and rules. No CC BY-SA dataset (K-MHaS, BEEP!) is used for it. |
| P6 | **Google Play's reporting rule**: an in-app report button on every reply, feeding a local queue that the user can export or send by email or the share sheet. Nothing is sent by itself. |
| P7 | **Repository**: `ylee-sling/ko-suda`, public, Apache-2.0. Modules ported from chat-VPA are relicensed by their copyright holder (`docs/provenance.md`). chat-VPA's code may be read and ported; its machine, files, builds and caches are not used. Everything ko-suda writes is under `~/ko-suda/runs/`. |
| P8 | **Licence of the weights**: Gemma 3 is under the Gemma Terms of Use, not Apache-2.0. What that asks of the app is in `docs/licenses/gemma.md`. |
| P9 | **Machine** (the author, 6 December 2026): ko-suda runs on its own GCP VM, `ylee@suda-l4` (g2-standard-8, one NVIDIA L4 with 24 GB, 200 GB disk), with its own Python (`~/ko-suda/.venv`, uv) and llama.cpp (`~/ko-suda/runs/assets/llama.cpp`, `KO_SUDA_LLAMA_CPP`). It shares nothing with chat-VPA, which stays on the NCP server. Every stage assumes this machine. |

## Stages

### Stage 0: baseline audit (about 1 hour; `docs/stage0.md`)

`google/gemma-3-1b-it` as it is: file size and peak memory against the limits, tokenizer fertility, bits per
syllable, the cost of 4 bits (float, PTQ Q4_0, PTQ Q4_K_M, Google's QAT Q4_0), decode speed, and a 60-script ×
12-turn banter baseline. Go if a 4-bit file passes both limits.

### Stage 1: data, SFT, guardrail

- **Data**: the teacher writes whole dialogues through the multi-slot engine: register × topic × situation ×
  the user's manner and mood × 6 to 12 turns, the buddy's side held to 1 to 3 sentences; filtered by Stage 0's
  measures, the guardrail and the judge; caps on stock openers so that the loop is not trained in. **A pilot of
  5,000 to 8,000 dialogues is gated before the full 20,000 to 30,000.** Registered in `docs/stage1.md`.
- **SFT**: LoRA on the base's chat template, loss on the buddy's turns, histories cut to 6 to 10 turns as the app
  will, a compact memory slot. Starting checkpoint: Google's QAT checkpoint, since Stage 0 showed `qat-q4_0`
  passing both limits (the author, 6 December 2026). Preference tuning only if SFT misses its gates.
- **Guardrail**: a specification, a Python reference and test vectors for the Swift and Kotlin ports: the
  normaliser, tiered lexicons and rules, an output gate with regeneration and a varied fallback pool, a fixed
  human-written crisis response, the report queue, the attribution screen.
- **Sealed suite**: 200 scripts written once at Stage 1's registration (`data/sealed/`, 6 December 2026) and
  read only by Stage 2, which spent it; v2 (`data/sealed_v2/`, 8 December 2026) is Stage 1.1's.
- Ported from chat-VPA: the low-memory LoRA trainer and the tensor-by-tensor merge (`e2_qat_target.py`), the
  resumable rollout writer (`e2_qat_rollouts.py`).

### Stage 2: quantisation, blind evaluation, bundle

Registered on 8 December 2026 in `docs/stage2.md` for the first four points below: the two 4-bit files of Stage 1's
model on memory, speed, the development scripts and the sealed suite; three diagnostics (another script, a word
said twice, claims the user never made, with and without a memory slot); a local judge's preferences; the
guardrail's `script` check hardened (version 0.2.0). The load mode is reported there and decided with the bundle;
the bundle and the device gates are a later registration, once the reference devices are chosen.

- Float against Q4_0 and Q4_K_M on Stage 0's readings and a judged non-inferiority test, with the block check.
- If 4 bits cost too much: QAT recovery with the Q4_0 fake quantiser (`ko_suda/quant.py`); that path ships Q4_0.
- Blind evaluation on the sealed suite; the author's own blind sheet.
- The app's load mode (mmap, CPU weight repacking), from Stage 0's three memory readings and its CPU speeds with
  and without repacking (`docs/stage0.md`, S14).
- The bundle for the phones: the GGUF file with its hash, the sampler and template preset, the guardrail assets,
  a standard-library benchmark, build notes for iOS and Android, the licence and notice pack. The device gates
  (speed, memory on the Galaxy and the iPhone SE) are read there.

### Stage 1.1: replies that invent what the user said

Registered on 8 December 2026 in `docs/stage1_1.md`, after Stage 2's reading: Stage 1's model claims things the
user never said in 7.4% of its sealed replies (the float file as the Q4_0 file). The patch trains whole
dialogues instead of Stage 1's windows (the app keeps whole turns up to its token budget), with a batch of 10 and
the full run's 24,000 dialogues (no regeneration). A diagnostic runs first and decides, by a registered rule, a
filter of the teacher's own unfounded claims. It ran on 8 December 2026 and took the filter; gate D for the
patch became 17,500 dialogues, and the plan to write the empty memory slot out was withdrawn (`docs/stage1_1.md`,
Section 2a). A fresh sealed suite v2 reads the patch's Q4_0 file against the base,
its float file and v1.0, with X3 and X4 at 1.0%; `q4_k_m` is not read again. Its run was a stop (X3 5.6%, X4 6.4%
and F failed, and the judge preferred v1.0), and on 9 December 2026 the author ended the fine-tuning there.

### The release

v1.0's Q4_0 file (`ko-suda-s1-full-Q4_0.gguf`, the file Stage 2 chose) is the app's file and the public release,
on the Hugging Face Hub with a model card that discloses its known fault (`docs/release.md`).

| Stage | L4 time | Disk |
|---|---|---|
| 0 | about 1 h | about 12 GB kept |
| 1 pilot | 8 to 10 h | about 25 GB |
| 1 full | 20 to 30 h, resumable | about 5 GB more |
| 2 | 4 to 7 h | about 12 GB kept |
| 1.1 | about 6 h; about 8 with the filter | about 5 GB more |

## Open, for the stages that need them

- Which iPhone SE generation and which Galaxy model are the reference devices (Stage 2's device gates).
- The age rating the store listing targets, and the wording of the crisis response (a draft is in
  `data/guard/responses.json`; `docs/guardrail_spec.md`, Section 10).
- The persona's name, if it has one.
