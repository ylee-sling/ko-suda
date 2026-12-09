---
license: gemma
language:
- ko
base_model: google/gemma-3-1b-it-qat-q4_0-unquantized
base_model_relation: finetune
datasets:
- {{DATASET_REPO}}
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- korean
- companion
- chat
- q4_0
- gemma3
---

# ko-suda 1B v1.0 (Q4_0 GGUF)

ko-suda is a small Korean chit-chat (수다) model for a free, fully offline mobile app. It talks like a friend: one or
two short, casual sentences a reply, in banmal by default or, with the second persona, in friendly polite speech
(해요체).

This repository holds one file for [llama.cpp](https://github.com/ggml-org/llama.cpp). It is Google's Gemma 3 1B
instruction-tuned model (its quantization-aware checkpoint for Q4_0), fine-tuned with LoRA on 24,000 synthetic
Korean casual dialogues ([`{{DATASET_REPO}}`](https://huggingface.co/datasets/{{DATASET_REPO}})) and quantized to
Q4_0. The file is 720 MB, and the model needs about 886 MB of memory at a
2,048-token context when loaded without a memory map.

> **Known fault.** In about 7% of its replies the model refers to something the user supposedly said or did
> earlier that never came up in the conversation. See [Limitations](#limitations-and-known-faults).

## Model details

| | |
|---|---|
| Developed by | SLING AI Inc. (Incheon, Republic of Korea) |
| Model | ko-suda v1.0, a modified version of Gemma 3 1B |
| Base model | [`google/gemma-3-1b-it-qat-q4_0-unquantized`](https://huggingface.co/google/gemma-3-1b-it-qat-q4_0-unquantized): Gemma 3 1B IT, Google's quantization-aware checkpoint for Q4_0 |
| Fine-tuning | LoRA (rank 16, alpha 32) on 24,000 synthetic dialogues ([`{{DATASET_REPO}}`](https://huggingface.co/datasets/{{DATASET_REPO}})), merged into the weights |
| Format | GGUF, Q4_0, for llama.cpp (tested with build b13002) |
| Language | Korean |
| Context | 2,048 tokens, as trained and measured |
| Release | v1.0, December 2026 |
| License | the Gemma Terms of Use (below) |

## Terms of use and notices

- **Notice.** Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms
- **Terms.** This model is a Model Derivative of Gemma. Its use and redistribution are subject to the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms), including the use restrictions in Section 3.2 and the
  [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). Those restrictions are part of
  the terms on which this model is made available, and downloading or using the model means you agree to them.
- **Redistribution.** If you redistribute this model or a model derived from it, you must:
  - pass these terms and restrictions on to your recipients;
  - include the `NOTICE` file;
  - mark any file you modify.
- **Modification.** `{{FILE}}` is a modified version of Gemma 3 1B. SLING AI Inc. fine-tuned Google's checkpoint,
  merged the adapter into it, converted it to GGUF and quantized it to Q4_0.
- **Teacher.** Gemma 4 26B A4B
  ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf)),
  which Google releases under the Apache License 2.0, wrote the training dialogues and judged the evaluations. It
  ran locally, on the developers' own machine. No commercial API output and no public dataset was used.
- **Prompts.** The persona prompts in `prompts/` are original text under the Apache License 2.0.
- **Trademark.** Gemma is a trademark of Google LLC. This model is not made, endorsed or supported by Google.

## Files

{{FILE_TABLE}}

Check the download with `sha256sum -c SHA256SUMS`.

## Quick start (llama.cpp)

Download the model file and the persona prompts:

```bash
hf download {{REPO}} {{FILE}} prompts/system_banmal.txt prompts/system_jondaemal.txt --local-dir ko-suda
cd ko-suda
```

Serve the model with the settings it was evaluated with (Recommended settings, below):

```bash
llama-server -m {{FILE}} -c 2048 -t 4 -lm none --jinja --host 127.0.0.1 --port 8080 -n 96 \
  --temp 1.0 --top-k 64 --top-p 0.95 --min-p 0.0 --repeat-penalty 1.0 \
  --dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 2048 \
  --samplers "dry;top_k;top_p;min_p;temperature"
```

Then send a request with the persona as the system message:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d @- <<'EOF'
{"messages": [{"role": "system", "content": "{{PERSONA_BANMAL_JSON}}"},
              {"role": "user", "content": "{{USER_EXAMPLE_JSON}}"}],
 "max_tokens": 96}
EOF
```

To chat in a terminal instead:

```bash
llama-cli -m {{FILE}} -c 2048 -t 4 -lm none -n 96 -sysf prompts/system_banmal.txt \
  --temp 1.0 --top-k 64 --top-p 0.95 --min-p 0.0 --repeat-penalty 1.0 \
  --dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 2048 \
  --samplers "dry;top_k;top_p;min_p;temperature"
```

In llama.cpp b13002, `-lm none` loads the file into memory without memory-mapping it. Older builds use `--no-mmap`
for this, and the bindings call it `use_mmap = false`.

## Prompt format

Gemma has no system role: its chat template puts the system text at the start of the first user turn. Use the
template embedded in the GGUF, with the persona as the system message; llama.cpp applies it (`--jinja` is on by
default in b13002). The model was trained on exactly this layout:

```text
<bos><start_of_turn>user
{system text}

{first user message}<end_of_turn>
<start_of_turn>model
{reply}<end_of_turn>
<start_of_turn>user
{next user message}<end_of_turn>
<start_of_turn>model
```

**Personas.** Use one of these system texts unchanged; they are also in `prompts/`.

Banmal, the default and the one evaluated below (`prompts/system_banmal.txt`):

```text
{{PERSONA_BANMAL}}
```

해요체 (jondaemal: about 20% of the training dialogues, not evaluated separately; `prompts/system_jondaemal.txt`):

```text
{{PERSONA_JONDAEMAL}}
```

**Memory slot (optional).** To let the buddy remember a few facts about the user, put them after the persona: a
blank line, the header line, then one fact per line. For example
(`prompts/system_banmal_memory_example.txt`):

```text
{{MEMORY_EXAMPLE}}
```

- Give one to three short facts, as in training: a name, a pet, a job, a taste, a plan.
- When nothing is remembered, send the persona alone. Do not write the header over an empty list or "없음": in the
  developers' test, an empty slot written out raised the false-callback rate from 7.0% to 9.6%.

**Conversation length.** Allow up to 96 tokens a reply. The model was trained on histories of 6 to 10 turns, cut
from dialogues of 6 to 12 turns. It was evaluated on 12-turn conversations kept whole in a 2,048-token context. For
longer chats, keep the system text and drop the oldest turns, so that the prompt plus 96 tokens fits in 2,048.

## Recommended settings

| Setting | Value | Why |
|---|---|---|
| Context (`n_ctx`) | 2,048 | as trained and measured |
| Load | no memory map: `-lm none` (`--no-mmap` in older builds) | a peak of 885.7 MB, against 1,276.9 MB with the default memory map |
| Threads | 4 | as measured |
| Reply budget | 96 tokens | as evaluated |
| Sampling | temperature 1.0, top-k 64, top-p 0.95, min-p 0, no repetition penalty | Google's sampling for Gemma 3 |
| DRY | multiplier 0.8, base 1.75, allowed length 2, over the last 2,048 tokens, applied first | as in every evaluation below |

## Evaluation

The developers measured every figure below with llama.cpp b13002 in December 2026. Intervals are 95% bootstrap
intervals over topics.

**Size, memory and speed.** These are measured on the llama.cpp release's CPU-only build with 4 threads, on the CPU
of a Google Cloud g2-standard-8 VM, not on a phone.

| | No memory map (`-lm none`) | Default (memory-mapped) |
|---|---|---|
| File | {{BYTES}} bytes | |
| Peak resident memory, `n_ctx` 2,048 with the context filled | 885.7 MB | 1,276.9 MB |
| Greedy decoding | 31.8 tok/s [31.6, 32.1] | 31.3 tok/s |

**Banter on held-out scripts.** The test set is 200 scripted conversations of 12 user turns over 100 topics. They
were written for this test and never used in training or development.

- Each script was run with 2 sampling seeds, under the recommended settings and with the banmal persona.
- The comparison model is the starting point of the fine-tune: Gemma 3 1B IT, the same quantization-aware checkpoint
  at Q4_0, with the same persona.

| Measure (share of replies, unless noted) | Gemma 3 1B (base) | ko-suda v1.0 |
|---|---|---|
| Language drift: any Han, kana or other non-Hangul script, or more Latin than Hangul | 4.7% | 0.1% |
| Markdown | 0.9% | 0.0% |
| 1 to 3 sentences, at most 120 characters, and finished | 94.5% | 99.9% |
| Conversations that collapse (degenerate or repeated replies) by turn 12 | 5.8% | 0.0% |
| Mean reply length, in non-space characters | 18.1 | 23.0 |
| A polite sentence ending in banmal | 1.7% | 0.1% |
| Another script, or a stray Latin word | 10.6% | 0.3% |
| A word said twice in a row | 1.4% | 0.8% |
| Claims about the user that the user never made (judged) | 0.3% | 7.4% |

**Judged preference.** A local judge model compared whole conversations from the two models, in both orders. The
judge was Gemma 4 26B A4B, the same model that wrote the training data, so it may favour the manner of the model it
taught.

- ko-suda v1.0 was preferred in 88.8% [85.9, 91.5] of 800 judgments (710 to 90). The two orders agreed in 88.5%.
- Against the same fine-tune at full precision, this Q4_0 file was preferred in 46.0% [42.8, 49.2]: the 4-bit
  quantization costs little.

**With a memory slot** (two facts; 200 scripts, 1 seed): 5.3% of replies made claims about the user that the user
never made, or contradicted the slot.

**On a second held-out suite** (another 200 scripts, written later): such claims appeared in 7.2% [6.2, 8.2] of
replies without memory and in 6.4% [5.3, 7.6] with it.

## Limitations and known faults

- **False callbacks (about 7% of replies).** The model refers to things the user never said, as if remembering
  them. One example reply, at the first turn with no memory slot: "너 저번에도 작심삼일 말하면서 헬스장 등록했었잖아".
  - The fault comes from the fine-tune, not from the quantization. The base model does this in 0.3% of replies, and
    the fine-tune at full precision in 7.4%, the same as this Q4_0 file.
  - A follow-up fine-tune reduced it only to 5.6%, and the judge preferred v1.0 overall, so the follow-up was not
    released. It trained on whole dialogues, and it left out every training dialogue in which the judge flagged
    such a claim.
  - The developers' reading of the flagged replies is that many are playful teasing rather than assertions of fact.
    That share has not been measured.
  - Never present the model's "memories" to the user as facts.
- **A small chat model.** It has 1B parameters and was trained only for short casual banter. It is not reliable for
  facts, advice (medical, legal, financial or mental health), math, code, or any task beyond chit-chat, and it can
  state false things confidently.
- **Korean only.** It answers in Korean. Other languages were not evaluated.
- **The jondaemal persona** was trained but not evaluated separately.
- **Evaluated by a model.** The judged figures come from the teacher model, not from human raters.
- **Not measured on phones.** The memory and speed figures above come from a server CPU.

## Safety

The fine-tune adds no safety training beyond the base model's. In the developers' app the model never answers the
user directly: a small deterministic guardrail (version 0.2.0) reads every message and every reply. The guardrail
is part of the app, not of this repository.

- A message about self-harm gets one fixed reply that names a help line, and the model is not called.
- Sexual content, sexual content involving minors, slurs and illegal drugs are deflected with fixed replies.
- A reply is generated again, up to twice, and then replaced from a fixed pool, if:
  - it hits the guardrail's word lists, which include strong profanity and personal data such as phone numbers;
  - it contains markdown, template tokens or another script;
  - it is too long;
  - it repeats the previous reply.

If you deploy this model, wrap it in a comparable layer suited to your users and to the laws that apply to them,
and follow the Gemma Prohibited Use Policy.

## Training

- **Data.** 24,000 synthetic Korean dialogues of 6 to 12 turns between a user and a buddy, published as
  [`{{DATASET_REPO}}`](https://huggingface.co/datasets/{{DATASET_REPO}}) (Apache License 2.0).
  - Gemma 4 26B A4B wrote them locally from an original seed bank of topics, moods and user styles. About half of
    the dialogues also carry 1 to 3 remembered facts.
  - About 80% are in banmal and 20% in jondaemal (the seed bank's weights).
  - Of 31,232 dialogues written, 24,018 (76.9%) passed the filters, and the first 24,000 were used. The filters were
    rules on script, register, length and markdown, plus a judge model's marks.
  - The evaluation scripts were kept out of the data.
- **Fine-tuning.** LoRA with rank 16, alpha 32 and a learning rate of 2e-4, for 3 epochs, merged into the weights.
  - 37,061 examples, with histories cut at random to 6 to 10 turns.
  - 6,949 steps of 16 examples, in 261.7 minutes on one NVIDIA L4.
  - 3% of the dialogues were held out; their loss (NLL) fell from 3.994 to 1.423.
- **Conversion.** `convert_hf_to_gguf.py` and `llama-quantize` from llama.cpp b13002, to Q4_0, the format the base
  checkpoint was trained for. The quantized file's perplexity on the developers' Korean probe text is 39.80,
  against 35.67 at full precision (KL divergence 0.2820).
