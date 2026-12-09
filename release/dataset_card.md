---
license: apache-2.0
language:
- ko
task_categories:
- text-generation
size_categories:
- {{SIZE_CATEGORY}}
tags:
- synthetic
- korean
- conversational
- banter
pretty_name: ko-suda-banter-24k
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
---

# ko-suda-banter-24k

{{DIALOGUES}} synthetic Korean casual dialogues (수다, chit-chat) between a user and a friendly buddy, {{TURNS}} turns
each. A language model wrote every line. They are the training corpus of
[ko-suda v1.0](https://huggingface.co/{{MODEL_REPO}}), a small Korean chat model for a free, fully offline mobile
app. {{EXACT}}

## Disclaimers

1. **100% synthetic, with no real user data.** Gemma 4 26B A4B
   ([`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf),
   Apache License 2.0) generated every line, user turns included. It ran locally, from an original seed bank written
   by the developers.
   - No real conversation was collected, and no personal data was used.
   - Any people, names and situations in it are fictional. Real place or brand names appear only as the everyday
     references of small talk.
2. **Automated filtering only, and known limitations.** The dialogues passed automated quality and safety rules,
   and a pre-release scan for personal-data patterns and severe toxicity (both below). They were **not manually
   audited in full.**
   - They hold casual Korean banter in banmal (반말) and 해요체 (jondaemal), with slang and playful teasing.
   - Some buddy replies refer to things the user never said, as if remembering them. A judge model counted such
     ungrounded claims in **3.8%** [3.2, 4.4] of the replies of a stratified sample of 600 dialogues. Reading all
     24,000 dialogues in full, the same judge flagged at least one such reply in 5,523 of them (23.0%).
3. **"AS IS", and the downstream user's responsibility.** The dataset is provided "AS IS", without warranties or
   conditions of any kind, under the Apache License 2.0. If you use it, you are responsible for the safety
   filtering your own application needs.
4. **Reports and takedown.** If you find a problematic sample, report it in this repository's **Community
   (Discussions)** tab, with its `number`. Reports are reviewed, and samples are removed where warranted.

## Contents

{{STATS}}

The file is the corpus as it was filtered, in the order of the dialogues' numbers. ko-suda's training held
dialogues out by a hash of their number: {{HELDOUT}} of these dialogues were held out, for the loss curve only.

```python
import hashlib

def held_out(number: int) -> bool:  # ko-suda v1.0's split: 30 per 1,000 dialogues
    return int(hashlib.sha256(f"heldout:{number}".encode()).hexdigest(), 16) % 1000 < 30
```

{{OVERLAP}}

## Schema

One JSON object a line, in `data/train.jsonl`:

| Field | Type | What |
|---|---|---|
| `number` | int | the dialogue's number (its seed); unique, increasing, not contiguous |
| `spec` | object | the request the dialogue was written from (below) |
| `pairs` | list of `{"user": str, "buddy": str}` | the turns, in order: what the user said, and the buddy's reply |
| `judge` | object | the judge model's marks, 1 to 5: `자연스러움` (naturalness), `재치` (wit) and `일관성` (consistency) |

`spec`, drawn from the seed bank by number:

| Field | Type | What |
|---|---|---|
| `id`, `number`, `stream` | str, int, str | the request's name, its number, and `train` |
| `register` | str | `banmal` (friend's casual speech) or `jondaemal` (해요체) |
| `group`, `topic` | str | the topic's group ({{GROUPS}}) and the topic, in Korean |
| `twist`, `archetype`, `mood` | str | the user's situation, way of talking and mood, as told to the writer, in Korean |
| `turns` | int | the turns asked for ({{TURNS_ASKED}}) |
| `facts` | list of str | what the buddy remembers about the user (empty for about half the dialogues) |
| `moves` | list of str | two moves the buddy makes, of {{MOVES}} |
| `wrap` | bool | whether the user ends the chat, and the buddy says goodbye |
| `english` | bool | whether the user mixes in an English word or abbreviation once |

## Loading

```python
from datasets import load_dataset

dialogues = load_dataset("{{DATASET_REPO}}", split="train")
first = dialogues[0]
print(first["spec"]["register"], first["pairs"][0]["user"], first["pairs"][0]["buddy"])
```

## How it was made

- **The writer.** For each number, a seed spec was drawn: a topic, a register, a turn count, a user's situation,
  way of talking and mood, and, for about half, 1 to 3 facts the buddy remembers. Gemma 4 26B A4B wrote one whole
  dialogue from each spec.
- **The filters.** Of 31,232 dialogues written, 24,018 (76.9%) passed, and the first 24,000 by number were kept.
  The filters were:
  - rules on format and turn count, script, register, reply length and sentences, markdown and template tokens,
    loops, near duplicates and parroting, and assistant-like boilerplate;
  - the word lists and patterns of ko-suda's app guardrail, on every line, the user's and the buddy's: a dialogue
    was left out if any line matched (self-harm, sexual content, slurs, drugs, strong profanity and violent
    phrasing, phone and resident registration numbers, e-mail addresses, links);
  - the same model as a judge, giving the three marks above, with a minimum for each ({{JUDGE_MINIMUM}} of 5, in
    that order);
  - a cap on repeated lines and repeated openings across the corpus;
  - a leak rule: no line near a line of the developers' evaluation scripts, and no line of their first held-out
    test suite.
- **Prompts in training.** ko-suda v1.0 was trained with the persona below as the system text. When `facts` is not
  empty, the system text continues with a memory slot: a blank line, the header `{{MEMORY_HEADER}}`, then one
  `- fact` line per fact. A dialogue longer than a window of {{WINDOW}} turns, drawn at random, was trained as two
  windows, its first turns and its last, as the app keeps only the last turns of a chat.

Banmal persona:

```text
{{PERSONA_BANMAL}}
```

해요체 persona:

```text
{{PERSONA_JONDAEMAL}}
```

## The pre-release scan

Every user and buddy line was scanned again before release, and nothing was removed by the scan itself. The
filters had already applied the guardrail's lists to every line; the scan applies them to the file as published,
and adds further patterns. It used:

- the word lists and patterns of ko-suda's app guardrail (lexicon version {{GUARD_VERSION}}, a seed list): self-harm,
  sexual content, slurs, drugs, strong profanity and violent phrasing, and personal data (phone and resident
  registration numbers, e-mail addresses, links);
- further personal-data patterns: landline, card-like and long digit numbers, bare web addresses, social-media
  handles, apartment units, and mentions of IDs or account numbers.

Word lists and patterns miss things, and match harmless lines; a count here is a line that matched, not a confirmed
problem. Mild slang, the register of the dialogues, is not listed.

{{SCAN_TABLE}}

{{EXCLUDED}}

## Intended use

- Fine-tuning and evaluating small Korean chat models for casual, friendly banter.
- Research on synthetic dialogue data: its style, its filters, and its ungrounded callbacks.

Out of scope: facts, advice and any task beyond small talk, and presenting a model trained on it as a real person.

## License

Apache License 2.0 (`LICENSE`). The writer model, Gemma 4 26B A4B, is Google's, under the Apache License 2.0;
Gemma is a trademark of Google LLC, and this dataset is not made, endorsed or supported by Google. The seed bank
and the personas are the developers' original text, under the Apache License 2.0.
