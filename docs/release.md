# The release: v1.0 on the Hugging Face Hub

Status: **written on 9 December 2026, after the author's decision of that day: the fine-tuning experiments end and
v1.0's Q4_0 file, the file Stage 2 chose, is the release (`docs/stage1_1.md`, Section 12). Nothing is uploaded
yet.**

Every number says what it is: here, every figure in the card is one the author reported from the runs on
`suda-l4`, recorded in `docs/stage1.md`, `docs/stage2.md` and `docs/stage1_1.md`. Nothing in the card is
predicted. The card's commands were tried in the sandbox (Section 3).

## 1. What is released

The model repository holds exactly these files:

| File | What |
|---|---|
| `ko-suda-s1-full-Q4_0.gguf` | v1.0, the file Stage 2 chose: 720,425,632 bytes, sha256 beginning `15cffc055a1741b6` |
| `README.md` | the model card: `release/model_card.md`, filled in by `ko_suda.release` |
| `NOTICE` | the notice the Gemma Terms of Use require, and the statement that the file is modified |
| `prompts/system_banmal.txt`, `prompts/system_jondaemal.txt`, `prompts/system_banmal_memory_example.txt` | the trained system texts, with no final newline (the template adds the separator) |
| `SHA256SUMS` | the SHA-256 of every file above but the card |

What it leaves out, and why:

- **The LoRA adapter.** It is `adapter.pt`, a pickled PyTorch state of this repository's own layout, not a PEFT
  adapter in safetensors. Publishing it would take a conversion that was never evaluated, and pickles are flagged
  on the Hub. The gated, measured artifact is the Q4_0 file.
- **The float GGUF and the merged checkpoint.** They are not what was chosen, and they add 2 GB for little use.
  The optional archive keeps the float file (Section 5).
- **v1.1, the patch.** Its reading on v2 was a stop.
- **The training data and the guardrail.** The data are kept privately (the archive). The guardrail ships inside
  the app: its lexicon is a seed list and its crisis reply a draft, which the author confirms before the app ships
  (`docs/guardrail_spec.md`, Section 10).

## 2. The terms

The base model is Gemma 3, so the release is a Model Derivative under the Gemma Terms of Use (last modified on 1
April 2026). For a redistribution, the Terms ask four things, and the release does each:

| What the Terms ask (Section 3.1, paraphrased) | Where |
|---|---|
| The use restrictions of Section 3.2 are an enforceable part of the terms of use, and later users are told that they apply | the card's "Terms of use and notices", with links to the Terms and the Prohibited Use Policy |
| Recipients get a copy of the Terms | the card links to them (`license: gemma` also links them on the Hub) |
| Modified files carry a prominent notice | the card and `NOTICE` say that the file is modified, and how |
| A `NOTICE` text file with the sentence the Terms give | `NOTICE`, whose first line is that sentence |

Notes:

- The teacher, Gemma 4 26B A4B, is under the Apache License 2.0. The dialogues it wrote carry no Gemma Terms
  obligations of their own, and the card credits the teacher.
- **The app is a distribution too.** Its terms of use must include the same use restrictions, and it must ship
  the `NOTICE`.
- This reading of the Terms is the assistant's, not a lawyer's. The author reads the Terms before the repository
  goes public.

## 3. The checks (`ko_suda/release.py`)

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
- **The bundle is the repository.** It holds no other file, and `sha256sum -c SHA256SUMS` passes.
- **The upload is private and checked.** Each repository is handled the same way:
  - created private if it does not exist; a public one is refused, and the tool never changes a repository's
    visibility;
  - sent in one commit;
  - read back file by file: size, and SHA-256 for a file in LFS or the git blob id otherwise;
  - recorded in `runs/release/v1.0-upload.json`, or `archive.json` for the archive.

## 4. Commands (`suda-l4`)

```bash
cd ~/ko-suda && git pull --ff-only
bash scripts/ncp/release.sh check      # offline: the file is the one chosen
bash scripts/ncp/release.sh bundle     # offline: read runs/release/v1.0/README.md before uploading
read -rsp "Hugging Face write token: " HF_TOKEN && export HF_TOKEN && echo
bash scripts/ncp/release.sh upload     # into <user>/ko-suda-1b-gguf, private; HF_REPO=owner/name for another
bash scripts/ncp/release.sh archive    # optional (Section 5)
unset HF_TOKEN
```

- **The token.** It needs write access: a classic "write" token, or a fine-grained one with write access to the
  namespace. Kept in the shell for these commands only, it is not stored on the machine; `hf auth login` would
  store it.
- **Offline by default.** `env.sh` sets `HF_HUB_OFFLINE=1` for every script; `upload` and `archive` turn it off
  for themselves (`online`).
- **Making it public.** That is done on the repository's Settings page on the Hub, by the author, after reading the
  card there.

## 5. Before the machine's disk goes

Stopping `suda-l4` keeps its disk and `runs/`. Deleting the VM or its disk loses them.

`release.sh archive` keeps what cannot be cheaply made again in a second private repository (by default
`<user>/ko-suda-archive`; a few GB, mostly the float file):

- every stage's reading and records;
- the conversations of the evaluation cells, and the judge's answers;
- the full run's 24,000 kept dialogues (17.6 hours of the teacher's writing);
- the adapter, and the float GGUF.

What it holds is `ko_suda.release.ARCHIVE`. The models' downloads and llama.cpp's builds are not kept: they can be
fetched again.
