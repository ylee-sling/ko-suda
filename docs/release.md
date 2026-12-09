# The release: v1.0 on the Hugging Face Hub

Status: **written on 9 December 2026, after the author's decision of that day: the fine-tuning experiments end and
v1.0's Q4_0 file, the file Stage 2 chose, is the release (`docs/stage1_1.md`, Section 12). Extended the same day,
after the author's second decision of that day (Section 1), to three repositories: the model, the dataset of v1.0's
training dialogues, and a private archive. Nothing is uploaded yet.**

Every number says what it is. Every figure in the model card is one the author reported from the runs on
`suda-l4`, recorded in `docs/stage1.md`, `docs/stage2.md` and `docs/stage1_1.md`. The dataset card has two kinds:

- figures the author reported, from the same records: the writing and filtering counts, and the ungrounded claims;
- figures the bundle *measures* on the file it publishes: the counts, the turns, the registers, the held-out
  dialogues, the overlap with v2, and the scan's counts.

Nothing in either card is predicted. The model card's commands were tried in the sandbox (Section 3).

## 1. What is released

The author's decisions (9 December 2026):

- **Three repositories.**

  | Repository | Default id | Visibility |
  |---|---|---|
  | The model | `<user>/ko-suda-1b-gguf` | created private; the author makes it public on the Hub |
  | The dataset | `<owner>/ko-suda-banter-24k` (the model's owner) | created private; the author makes it public on the Hub |
  | The research archive | `<user>/ko-suda-archive` | private, and stays private |

  The model card names the dataset (`datasets:` in its YAML, and links), and the dataset card links the model.
- **The dataset is the full run's kept file, byte for byte**, so v1.0 can be reproduced from it. That includes
  the 2 dialogues with a line of v2, which the dataset card notes.
- **Its licence is the Apache License 2.0.** The teacher that wrote it, Gemma 4, is under the Apache License 2.0.
- **The scan reports; it removes nothing.** A dialogue leaves the dataset only through a list the author writes
  after reading the scan (`EXCLUDE`). The dataset card then lists it by number.
- **The dataset card carries four disclaimers:**
  1. 100% synthetic, with no real user data;
  2. automated filtering only, and known limitations;
  3. "AS IS", with the downstream user responsible;
  4. reports and takedown through the repository's Community tab.

The model repository holds exactly these files:

| File | What |
|---|---|
| `ko-suda-s1-full-Q4_0.gguf` | v1.0, the file Stage 2 chose: 720,425,632 bytes, sha256 beginning `15cffc055a1741b6` |
| `README.md` | the model card: `release/model_card.md`, filled in by `ko_suda.release` |
| `NOTICE` | the notice the Gemma Terms of Use require, and the statement that the file is modified |
| `prompts/system_banmal.txt`, `prompts/system_jondaemal.txt`, `prompts/system_banmal_memory_example.txt` | the trained system texts, with no final newline (the template adds the separator) |
| `SHA256SUMS` | the SHA-256 of every file above but the card |

The dataset repository holds exactly these files:

| File | What |
|---|---|
| `data/train.jsonl` | the full run's `kept.jsonl`: 24,000 dialogues, one JSON object a line (`number`, `spec`, `pairs`, `judge`), byte for byte, less any dialogue the author leaves out |
| `README.md` | the dataset card: `release/dataset_card.md`, filled in by `ko_suda.release`, with the scan's counts |
| `LICENSE` | the Apache License 2.0: this repository's own `LICENSE` |
| `SHA256SUMS` | the SHA-256 of `data/train.jsonl` and `LICENSE` |

What the release leaves out, and why:

- **The LoRA adapter.** It is `adapter.pt`, a pickled PyTorch state of this repository's own layout, not a PEFT
  adapter in safetensors. Publishing it would take a conversion that was never evaluated, and pickles are flagged
  on the Hub. The gated, measured artifact is the Q4_0 file.
- **The float GGUF and the merged checkpoint.** They are not what was chosen, and they add 2 GB for little use.
  The archive keeps the float file (Section 6).
- **v1.1, the patch, and its data.** Its reading on v2 was a stop.
- **The raw dialogues, the judge's answers and the evaluation conversations.** They stay in the archive.
- **The guardrail.** It ships inside the app: its lexicon is a seed list and its crisis reply a draft, which the
  author confirms before the app ships (`docs/guardrail_spec.md`, Section 10).

## 2. The terms

**The model.** The base model is Gemma 3, so the model is a Model Derivative under the Gemma Terms of Use (last
modified on 1 April 2026). For a redistribution, the Terms ask four things, and the release does each:

| What the Terms ask (Section 3.1, paraphrased) | Where |
|---|---|
| The use restrictions of Section 3.2 are an enforceable part of the terms of use, and later users are told that they apply | the card's "Terms of use and notices", with links to the Terms and the Prohibited Use Policy |
| Recipients get a copy of the Terms | the card links to them (`license: gemma` also links them on the Hub) |
| Modified files carry a prominent notice | the card and `NOTICE` say that the file is modified, and how |
| A `NOTICE` text file with the sentence the Terms give | `NOTICE`, whose first line is that sentence |

**The dataset.** Gemma 4 26B A4B, the teacher, is under the Apache License 2.0, and the dialogues it wrote carry no
Gemma Terms obligations of their own. The rest of each record is the developers' own text: the seed bank's topics,
situations and facts, and the judge's marks. The dataset is released under the Apache License 2.0, and its card
credits the teacher.

Notes:

- **The app is a distribution too.** Its terms of use must include the Gemma use restrictions, and it must ship
  the `NOTICE`.
- This reading of the terms is the assistant's, not a lawyer's. The author reads them before either repository
  goes public.

## 3. The checks (`ko_suda/release.py`)

**The model.**

- **The file is the one chosen** (`check`, and again before every bundle). These must agree:
  - Stage 1's export record of the full run;
  - Stage 2's `models.json`;
  - Stage 2's reading (verdict go, choice `q4_0`);
  - the constants (720,425,632 bytes, sha256 beginning `15cffc055a1741b6`).

  The file on disk must also have the recorded hash.
- **The card is the trained prompt.** Its persona and memory texts come from:
  - `data/probes/persona.json`, the text every stage used;
  - `ko_suda.dialogue.system_text`, the layout the builder trained;
  - `data/release/card.json`, whose memory facts come from the seed bank.

  Its llama.cpp flags are the deploy sampler of `ko_suda.engine` and Stage 0's context and load mode; the tests
  check all of these. The commands were run on llama.cpp b13002's CPU build (*measured* in the sandbox on 9
  December 2026, with a stand-in model): the flags parse, the server takes the sampler and the context as its
  defaults, and its chat endpoint lays out the persona as trained.

**The dataset** (`dataset-bundle`, and again before every dataset upload).

- **The scan comes first.** The bundle needs the scan's report of the same file (its SHA-256) under the same lists
  (a hash of the lexicon and `data/release/scan.json`).
- **The file is v1.0's corpus.** It must agree with:
  - Stage 1's build record (`stage1/full/sft/sft.json`): its dialogues, and the held-out split;
  - the patch's record of the file's hash (`stage1/patch/data/selection.json`), where there is one.

  `data/train.jsonl` must be the kept file byte for byte, unless the author leaves dialogues out.
- **The card describes the file.** Every record must have the card's fields and types: the marks 1 to 5, and the
  numbers unique and increasing. Otherwise the bundle stops rather than publish a card that misdescribes the data.
  The card's figures about the file are measured on it, and its prompts, turn limits, window and judge minimums
  come from the code that made the data (`ko_suda.dialogue`, `ko_suda.sft`).
- **The overlap with v2** is found by hashes only (`ko_suda.callbacks.overlap`). v2's text is not read.

**Both.**

- **A bundle is its repository.** It holds no other file, and `sha256sum -c SHA256SUMS` passes.
- **An upload is private and checked.** Each repository is handled the same way:
  - created private if it does not exist (`repo_type="dataset"` for the dataset); a public one is refused, and the
    tool never changes a repository's visibility;
  - only with a token that can write;
  - sent in one commit;
  - read back file by file: the size, and the SHA-256 the Hub lists for a file in LFS (a file it lists by its Xet
    hash alone is downloaded and hashed), or the git blob id of a small file kept in git;
  - recorded in `runs/release/`: `v1.0-upload.json`, `dataset-v1.0-upload.json` or `archive.json`.

## 4. The dataset's pre-release scan

`dataset-scan` reads every user and buddy line of the kept file: about 430,000 lines (*predicted*: the patch's
18,475 dialogues held 166,789 replies, about 9 a dialogue). On a stand-in of 24,000 dialogues and 461,738 lines,
it took 165 seconds, and the bundle 6 seconds in 0.5 GB (*measured* in the sandbox on 9 December 2026). It checks
each line against two sets of rules:

- **The guardrail's lists** (`data/guard/lexicon.json`, version 0.2.0), by tier:
  - `crisis`: self-harm and suicide (severe);
  - `block`: sexual content, minors, slurs, illegal drugs (severe);
  - `strong`: strong profanity and violent phrasing. The guardrail lets a user swear but not the buddy, so a hit
    in a user line is the register of some dialogues, and one in a buddy reply is the thing to read;
  - `pii`: mobile and resident registration numbers, e-mail addresses, links.
- **Further personal-data patterns** (`data/release/scan.json`): landline, card-like and long digit numbers, bare
  web addresses, social-media handles, apartment units, and mentions of messenger IDs or account numbers.

Stage 1's filters already left out every dialogue in which the guardrail's lists matched any line, the user's or
the buddy's (`docs/stage1.md`, Section 5; `guard:TIER` in `ko_suda.filters`). They used version 0.1.0, whose lists 0.2.0 kept unchanged (0.2.0
changed only the output check `script`, which the scan does not use). So the guardrail's rows should be zero
(*predicted*), and the scan checks that on the file as published; the further patterns are new.

Mild slang (ㅋㅋ, 대박, 미쳤다, 개웃겨) is the persona's own register and is on neither list; the tests check that
it matches nothing.

The scan prints the counts by tier and by rule, user and buddy apart, with three matches a rule. It writes:

- `runs/release/dataset-scan.md`: the counts, and up to 20 matches a rule;
- `runs/release/dataset-scan.json`: every match, with its dialogue's number, turn and speaker.

It changes nothing. A count is a line that matched, not a confirmed problem: lists miss things and match harmless
lines.

**The review.** The author reads the report:

- If nothing needs to go, the bundle is the kept file byte for byte.
- If a dialogue must go, its number goes in a text file, one number a line (`#` starts a comment). The bundle is
  then made with `EXCLUDE=that-file`:
  - the dialogue leaves `data/train.jsonl`;
  - the card lists it by number, and says the file is v1.0's corpus less those dialogues;
  - the card gives the corpus's own SHA-256.

  Give the same `EXCLUDE` to `dataset-upload`.

## 5. Commands (`suda-l4`)

```bash
cd ~/ko-suda && git pull --ff-only
bash scripts/ncp/release.sh check            # offline: the file is the one chosen
bash scripts/ncp/release.sh dataset-scan     # offline: read the counts and matches (runs/release/dataset-scan.md)
bash scripts/ncp/release.sh bundle           # offline: read runs/release/v1.0/README.md
bash scripts/ncp/release.sh dataset-bundle   # offline: read runs/release/dataset-v1.0/README.md
read -rsp "Hugging Face write token: " HF_TOKEN && export HF_TOKEN && echo
bash scripts/ncp/release.sh upload           # <user>/ko-suda-1b-gguf, private
bash scripts/ncp/release.sh dataset-upload   # <owner>/ko-suda-banter-24k, private
bash scripts/ncp/release.sh archive          # <user>/ko-suda-archive, private for good
unset HF_TOKEN
```

- **The ids.** `HF_REPO`, `HF_DATASET_REPO` and `HF_ARCHIVE_REPO` (`owner/name`) override the defaults. Give the
  same `HF_REPO` and `HF_DATASET_REPO` to `bundle`, `upload`, `dataset-bundle` and `dataset-upload`, so that each
  card links the other repository. Offline, the bundles write `<user>` for the owner; the uploads use the token's
  user.
- **The token.** It needs write access: a classic "write" token, or a fine-grained one with write access to the
  namespace. Kept in the shell for these commands only, it is not stored on the machine; `hf auth login` would
  store it.
- **Offline by default.** `env.sh` sets `HF_HUB_OFFLINE=1` for every script; `upload`, `dataset-upload` and
  `archive` turn it off for themselves (`online`).
- **Making a repository public.** That is done on its Settings page on the Hub, by the author, after reading its
  card there. The archive stays private.

## 6. Before the machine's disk goes

Stopping `suda-l4` keeps its disk and `runs/`. Deleting the VM or its disk loses them.

`release.sh archive` keeps what cannot be cheaply made again in a third private repository (by default
`<user>/ko-suda-archive`; a few GB, mostly the float file):

- every stage's reading and records, the release's records and the dataset scan's report;
- the conversations of the evaluation cells, and the judge's answers;
- the full run's 24,000 kept dialogues (17.6 hours of the teacher's writing);
- the adapter, and the float GGUF.

What it holds is `ko_suda.release.ARCHIVE`. The models' downloads and llama.cpp's builds are not kept: they can be
fetched again.
