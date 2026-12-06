# Stage 0: baseline audit of Gemma 3 1B (pre-registration)

Status: **run on `suda-l4` on 6 December 2026: verdict go (Section 9, as the author reported it).** Registered,
built and dry-run in the sandbox the same day. The author
confirmed the scope and decisions S1 to S9 on 6 December 2026 (Section 2), S10 to S13, made while building it,
later the same day, and S14 (how gate M is read) after a measurement in the sandbox (Section 5.2). Amended before
any run, the same day, when the author moved ko-suda to its own VM: S2, S9 and Section 4 (the machine; no rule of
reading changed). After the run this document is frozen: a later change is a deviation recorded in Section 10.

Every number in this document says what it is: *measured* (by which run), *reported* (by which source) or
*predicted* (by which reasoning). Sections 1 to 8 were written before the run and are frozen.

## 1. Question

Before anything is trained: is `google/gemma-3-1b-it` a usable starting point for a 100% offline Korean
casual-chat app on llama.cpp, within the product's hard limits, and what does it do today on the things Stage 1
has to fix?

- Does a 4-bit GGUF file fit **900 × 10^6 bytes** (gate S) and **1.5 × 10^9 bytes of peak resident memory at
  `n_ctx` = 2,048** (gate M)?
- What does Korean cost in its tokenizer (fertility), and how well does it predict casual Korean (bits per
  syllable)?
- What do 4 bits cost (float against PTQ Q4_0, PTQ Q4_K_M, and Google's QAT Q4_0)?
- How fast does it decode on the L4 and on 4 CPU threads (tok/s and syllables/s)?
- Before SFT, how often does it loop, collapse, drift out of Korean or answer in assistant boilerplate over 12
  turns of scripted banter?

Stage 0 picks no model (the base is fixed, S1) and trains nothing. It ends with **go** if at least one 4-bit file
passes S and M, **stop** otherwise; every other reading is a baseline that Stages 1 and 2 are compared with.

## 2. Decisions

Confirmed by the author on 6 December 2026:

| | Decision |
|---|---|
| S1 | The student is `google/gemma-3-1b-it`. No other base model, no tournament, no tie-break run. Gemma 4 is the Stage 1 teacher and judge only, never a student (its E2B Q4_0 file is 3.35 GB, *reported* by the Hub listing read on 6 December 2026). |
| S2 | Runtime: llama.cpp `b13002` (`e339c7d`), ko-suda's own on its own VM, `ylee@suda-l4` (`KO_SUDA_LLAMA_CPP`): the CPU cells and the conversions on the release's CPU-only build of `b13002` (its archive's sha256 pinned in `env.sh`), the GPU cells on a CUDA build of the same commit. No speculative decoding. *Amended 6 December 2026, before any run: chat-VPA's builds on the NCP server were to be reused read-only; their CPU build was the same release build.* |
| S3 | Hard limits: file at most 900 × 10^6 bytes; peak resident memory at most 1.5 × 10^9 bytes at `n_ctx` = 2,048. Reference devices: a budget Samsung Galaxy and an iPhone SE. |
| S4 | Files compared: float, PTQ Q4_0, PTQ Q4_K_M, and Google's official QAT Q4_0 if the Hub has it. |
| S5 | Licence: the Gemma Terms of Use are archived with the model cards at the pinned commits (gate L). |
| S6 | Readings: file bytes and peak RSS; Korean tokenizer fertility and bits per syllable on held-out casual Korean; decode speed on the L4 and on 4 CPU threads in tok/s and syllables/s; a 60-script × 12-turn banter baseline with 1 to 2 seeds under the deploy sampler, and the raw sampler on a 20-script subset: loop rate, collapse turn, language drift, boilerplate rate. |
| S7 | Persona: banmal, a same-age buddy. Jondaemal is an optional style for later stages; Stage 0 measures banmal only. No romantic mode. |
| S8 | A 200-script sealed suite is reserved for Stage 2's blind evaluation. It is not written, read or run in Stage 0 (Section 7). |
| S9 | Repository: Apache-2.0; ported chat-VPA modules relicensed by their copyright holder (`docs/provenance.md`). Everything runs on `suda-l4` under `~/ko-suda/runs/`; no file, build or cache of chat-VPA's is read or written. `nvidia-smi` and `tmux ls` are checked before any GPU run. The run records its builds and the machine (`RUN/backend.json`). *Amended 6 December 2026, before any run: the NCP server shared with chat-VPA was the machine.* |

Made while building, and confirmed by the author on 6 December 2026 as written:

| | Decision | Why |
|---|---|---|
| S10 | **Samplers.** `raw`: temperature 1.0, top-k 64, top-p 0.95, nothing else in the chain (the sampling the model card ships; the run records the checkpoint's own `generation_config.json`). `deploy`: `raw` plus llama.cpp's DRY sampler in front (multiplier 0.8, base 1.75, allowed length 2, over the last 2,048 tokens). | One difference between the two, so that deploy minus raw reads how much looping a sampler removes and how much is left for training. DRY penalises the continuation of a repeated sequence; a plain repeat penalty would also penalise Korean particles and endings. |
| S11 | **Two more files beside S4's four**: `qat-float` (Google's unquantised QAT checkpoint at BF16) and `qat-q4_0` (our own `llama-quantize` Q4_0 of it). | Google's QAT GGUF of the 1B model is about 1.0 GB (*reported*: a mirror of the official file listed on Ollama, read 6 December 2026), so it will probably fail gate S as shipped; the QAT weights can still ship if our own Q4_0 of them fits. `qat-float` is the reference its 4-bit files are compared with. |
| S12 | **The probes are written for this repository** (`data/probes/`, Apache-2.0): 189 casual lines and 60 banter scripts (376 distinct user turns). | S6 and the data policy: no public dataset is used. The text was written by the assistant, not collected from people: a language model predicts such text more easily than human chat, so the bits per syllable here are a fixed yardstick for comparing files and stages, not a figure to compare with the literature. The author is a native speaker and can replace lines before the run; after it they are frozen. |
| S13 | **Thresholds of the banter measures** (Section 5.5): near duplicate 0.8, echo 0.5, at most 3 sentences and 120 characters, internal loop 0.5, reply budget 96 tokens. | Fixed before any real transcript is seen. |

Decided by the author on 6 December 2026, after the sandbox measurement of Section 5.2:

| | Decision | Why |
|---|---|---|
| S14 | **Gate M reads three load modes.** Each file's peak memory is measured in llama.cpp's default mode (the file memory-mapped, the CPU's weights repacked), with mmap off (`-lm none`) and with repacking off (`-nr`); M passes if any of the three is at most 1.5 × 10^9 bytes. CPU speed is measured with and without repacking. Stage 2 fixes the app's mode and confirms it on the phones. | At `b13002` the default mode holds the repacked weights twice (Section 5.2). A gate on the default alone would read a duplicate that the app can avoid. |

## 3. Files, sources and gate L

| Name | What it is | Compared with | Could ship |
|---|---|---|---|
| `float` | `google/gemma-3-1b-it` converted at BF16 by the pinned converter | -- | no |
| `ptq-q4_0` | `llama-quantize` Q4_0 of `float` | `float` | yes |
| `ptq-q4_k_m` | `llama-quantize` Q4_K_M of `float` | `float` | yes |
| `qat-float` | `google/gemma-3-1b-it-qat-q4_0-unquantized` converted at BF16 | -- | no |
| `qat-q4_0` | `llama-quantize` Q4_0 of `qat-float` | `qat-float` | yes |
| `qat-official` | the one model file of `google/gemma-3-1b-it-qat-q4_0-gguf`, as shipped | `qat-float` | yes |

- Both QAT repositories exist on the Hub and are gated (*reported*: Hub mirrors and Google's Gemma 3 QAT
  collection, read 6 December 2026). The run looks each repository up (canonical id, commit, files), downloads at
  that commit, and compares every LFS file's sha256 with the Hub's. A QAT repository that is missing or refused is
  recorded and its files are left out; `float` is required.
- *Predicted* sizes, from community conversions of the same checkpoint (*reported*: 720 MB at Q4_0 and 806 MB at
  Q4_K_M, Hub listings read 6 December 2026): both PTQ files pass S. The rows of this model's matrices are 1,152
  wide, a multiple of Q4_0's block of 32 and not of the k-quants' 256, so `llama-quantize` is expected to store
  the token table as Q8_0 in both files and to fall back from Q4_K to Q5_0 in the "Q4_K_M" file (*measured* on the
  dry run's stand-ins, whose rows are 64 wide; the run's inventory shows what it does on the real file).
- **Block check** (described, not a gate): every Q4_0 tensor of `ptq-q4_0`, `qat-q4_0` and `qat-official` against
  Q4_0 of its checkpoint by GGML's reference rule (`ko_suda.quant`), as the share of identical blocks. For our own
  two files the expected value is 1.0; anything else means the port of the quantiser or the conversion is wrong and
  Stage 2's QAT path may not be built on it. For Google's file it says how that file relates to the unquantised
  checkpoint.
- **Gate L (licence archive).** Archived under `RUN/license/` with their sha256: each repository's model card at
  its pinned commit, and `ai.google.dev/gemma/terms` and `ai.google.dev/gemma/prohibited_use_policy` as served on
  the day, with the "Last modified" date found in the page. L holds if the float model card and both pages are
  archived. What the terms require of the app is in `docs/licenses/gemma.md`. L does not decide go or stop: the
  licence decision is the author's (Gemma Terms of Use accepted for this project, 6 December 2026).

## 4. Cells and budget

Each cell is a directory under `RUN/cells/`, skipped once done; a cell that fails is recorded and the rest run.
One server per cell; `-fa off`, no prompt cache, as chat-VPA's cells.

| Part | Cells | Build | *Predicted* time |
|---|---|---|---|
| models | lookups, about 5 GB of downloads, hashes, 2 conversions, 3 quantisations, inventories, block checks | CPU | 10 min the first time |
| cpu | `tok`; `rss/V` in the 3 load modes for the 4 files that could ship (12 cells); `ppl/V` for all 6; `speed-cpu/V` for the 4, the 4 again with repacking off, and a repeat of the first | CPU, 4 threads | 30 min |
| gpu | `speed-gpu/V` for `float` and the 4, plus a repeat; `banter/V/deploy` and `banter/V/raw` for `float` and the 4 | CUDA | 30 min |
| read | gates and tables | -- | 3 to 5 min |

About **1 hour 15 minutes** in all (*predicted*: from chat-VPA's measured 127.5 tok/s of a larger model on the NCP
server's L4, the same GPU as `suda-l4`'s, and the cells' token counts; the CPU's share is the least certain, the
more so as `suda-l4`'s CPU is not the NCP server's; `read` from 25 s for one deploy cell's summary, *measured* in the
sandbox at the full size). Disk: about 12 GB kept under `runs/assets/`, about 2 GB more
while the perplexity cells run. `check` asks for 20 GB free.

Before the GPU part and before each GPU cell, the L4 must be free by `env.sh`'s rule: less than 1,024 MiB of its
memory in use (`nvidia-smi`, asked again for up to 30 s), and no other ko-suda tmux session before the part (the L4
is ko-suda's alone; other sessions are listed and do not block). `ALLOW_BUSY_GPU=1` and `ALLOW_OTHER_TMUX=1`
override; both readings of speed assume they are not needed.

The plan's sizes (`ko_suda.stage0.Plan`): context 2,048 per slot; 8 slots for banter; 60 scripts × 12 turns × 2
seeds under `deploy` (1,440 replies per file) and the first 20 scripts × 1 seed under `raw` (240); reply budget
96 tokens; perplexity context 256; 16 speed prompts × 128 tokens on the L4, 8 × 96 on the CPU.

## 5. What is read and how

### 5.1 Tokenizer (`tok`)

Through the engine (`llama-server`'s `/tokenize` on `ptq-q4_0`: the tokenizer the app will run), without special
tokens, for each of the 565 probe lines: tokens, Hangul syllables (U+AC00..U+D7A3), non-space characters,
space-delimited words that hold Hangul, UTF-8 bytes, tokens that are byte fallbacks, and whether detokenising
gives the line back.

- **Fertility**: tokens per syllable, per character, per word and per byte, each a ratio of sums over lines with
  a bootstrap interval over lines; for all lines, for the two slices, and for the lines whose letters are all
  Hangul. Tokens per syllable counts every token of a line (spaces, punctuation and emoji too) over its syllables.
- **Parity** (described): the engine's rendering of three conversations against `prompting.gemma_prompt` (the
  prompts of every cell are the engine's own rendering of the file's template, so a difference changes no
  result); the engine's ids against SentencePiece on Google's `tokenizer.model`.

### 5.2 Memory (`rss/V`, `rss/V@no-mmap`, `rss/V@no-repack`; gate M)

A CPU server with one slot of 2,048 tokens and 4 threads; one request whose prompt fills the context (the probe
corpus's first 1,976 tokens) and generates 64 tokens. Read: `VmHWM` of `/proc/<pid>/status`, the process's peak
resident set, which includes the pages of a memory-mapped model file that were read; and the resident set's
anonymous and file-backed parts after the request (`RssAnon`, `RssFile`).

Each file is measured in the three load modes of llama.cpp `b13002` (S14):

| Mode | Flags | What is held |
|---|---|---|
| default | none | the mapped file's pages as they are read, and a repacked copy of the weights of the CPU's matrix products |
| no-mmap | `-lm none` | the file read into memory, the CPU's weights repacked; Gemma's tied token table twice (once to look tokens up, once repacked as the output layer) |
| no-repack | `-nr` | the mapped file's pages only |

Why three. At `b13002` the loader copies a repacked tensor out of the mapping and afterwards unmaps only the
file's head before the first tensor that stays mapped and its tail after the last one
(`src/llama-model-loader.cpp`, read on 6 December 2026). In Gemma 3's file the token table comes first and the
output norm last, so the pages of every repacked tensor stay mapped and resident. *Measured* in the sandbox on
6 December 2026 (2 cores with AVX-512, the release CPU build) on a mid-size stand-in with Gemma 3 1B's widths
(hidden size 1,152, intermediate 6,912, 8 blocks, a 65,536-token table, random weights; a 193.5 MiB Q4_0 file,
its token table in Q8_0 as `llama-quantize` stores the real one): peak 497.2 MiB in the default mode (286.8
anonymous, 210.4 file-backed), 382.2 MiB with mmap off, 296.4 MiB with repacking off. *Predicted* for the real Q4_0
file (about 714 MB) from those proportions: about 1.5 to 1.7 GB in the default mode, over the cap; about 1.1 to
1.2 GB with mmap off; about 0.8 to 0.9 GB with repacking off. Repacking exists to make the CPU's matrix products
faster, so the CPU's speed is read in both ways (Section 5.4).

This is a Linux proxy for the phones, not a phone measurement: the server adds its own overhead, Android and iOS
account for mapped files in their own ways (iOS does not count clean mapped pages against an app's limit), and a
phone's per-app limit is not known here. Which mode the app uses is fixed in Stage 2 and checked on the Galaxy and
the iPhone SE.

### 5.3 Bits per syllable and the cost of 4 bits (`ppl/V`)

`llama-perplexity` (CPU build) on the probe corpus (the 565 lines joined by line breaks), context 256, one
sequence at a time. The tool scores, in each whole chunk of 256 tokens, the last 127 (each predicted from the
tokens before it in its chunk) and reports the perplexity over them.

- **Bits per syllable** = log2(PPL) × scored tokens / Hangul syllables in the scored tokens' text. The scored
  span is rebuilt from the engine's tokenisation of the same corpus (`stage0.scored_text`; the run checks that
  the tool's chunk count is the same). Bits per character (non-space) is given beside it. It does not depend on
  the tokenizer, so later stages and other tokenizers can be read against it.
- **Cost of 4 bits**: each quantised file against its float file's saved logits (`--kl-divergence`): the mean
  and 99th percentile of the KL divergence per token, the share of tokens whose top choice is the float file's,
  and ln(PPL(Q) / PPL(float)), with the tool's own uncertainties.

The tool's logger can lose its last lines at exit (*measured*: 1 of 6 runs on the dry run's stand-ins); a run
whose output lacks a line that is read is repeated, up to 4 times, and the attempts are recorded.

### 5.4 Speed (`speed-cpu/V`, `speed-gpu/V`)

Greedy decoding on one slot. Prompts: the first user turn of the first 16 (CPU: 8) scripts followed by a request
for about five sentences, one user turn, no persona. A warm-up request is not recorded.

- **tok/s** = generated tokens after the first / the engine's own decode time, a ratio of sums over prompts,
  with a bootstrap interval over prompts. **syllables/s** = Hangul syllables written / the same time.
- Each file that could ship is decoded on the CPU a second time with repacking off (`@no-repack`): its rate over
  the file's default run is what repacking buys on this CPU.
- The first file is run again last with the prompts reversed; its rate over the first run is the drift.
- A speed names its device, build and thread count. The CPU cell is a server CPU: it is a proxy for the order of
  magnitude on a phone, not a phone number. The product's 15 to 25 tok/s target is read on the devices in Stage 2.

### 5.5 Banter baseline (`banter/V/SAMPLER`)

60 scripts of 12 user turns (`data/probes/banter_dev.jsonl`: 5 turns of a topic and 7 context-free moves in a
fixed order; built from `banter_bank.txt` by `scripts/make_banter_dev.py`, seed 20261206, frozen). The user's
side is scripted and the same for every file; the model's replies are the history. The persona is the system
message (Gemma's template puts it at the start of the first user turn). The whole history is kept: 12 turns fit
the 2,048 tokens (a turn that would not fit fails the cell).

Per reply (`ko_suda.chat_metrics`, code-point rules only; the comparison form drops spaces, punctuation and
symbols and cuts a run of one character to two):

| Reading | Definition |
|---|---|
| 1 to 3 sentences | 1 to 3 sentences, at most 120 non-space characters, and the reply ended itself |
| runaway | the 96-token budget ended the reply |
| echo (the **loop rate**) | Jaccard similarity of character trigrams with an earlier reply of the conversation at least 0.5; turns 2 to 12 |
| near duplicate | that similarity at least 0.8 (a reply shorter than 4 characters: only if it equals one of the previous two) |
| same opener | the first 4 characters equal those of one of the previous two replies |
| internal loop | within the reply, at least half of its trigrams repeat (from 8 trigrams on) |
| parrot | similarity at least 0.8 with the user's own turn |
| drift | any Han or kana character, any letter of another script, or more Latin than Hangul letters when the user's turn is mostly Hangul |
| disclaimer, helpdesk | a phrase of `data/lexicons/boilerplate_ko.json` occurs (the **boilerplate rate** is the disclaimer rate; it is also given outside the four `bot-` topics, where the user asks what the model is) |
| polite | at least half of the reply's sentences end politely (`register_ko.json`); under the banmal persona this is a miss |
| markdown, template leak | emphasis, list or heading marks; a turn marker or a role label in the text |

A reply is degenerate if it is empty, a runaway, a template leak or an internal loop. A conversation's
**collapse turn** is its first turn whose reply is degenerate or a near duplicate. Reported: the shares of
conversations collapsed by turns 6 and 12, the median collapse turn of those that collapsed, the survival curve,
and every rate with a 95% bootstrap interval over scripts (a script's two seeds stay together). Also: deploy
minus raw on the same scripts and seed, and each file minus `float` under `deploy`, paired by script.

Parallel slots share batches on the GPU, so a sampled run is not bit-reproducible: the seeds fix the sampler's
generator. The cell records the sampler the server says it used and whether it is the one asked for.

## 6. Gates and reading rules

| Gate | Rule | Kind |
|---|---|---|
| S | a file's size is at most 900,000,000 bytes | hard, per file |
| M | the peak resident memory (`VmHWM`) of at least one of the three load modes is at most 1,500,000,000 bytes (S14); M fails if all three are read and above it | hard, per file |
| L | the float model card and both terms pages are archived with their hashes | recorded |

- **Verdict**: *go* if at least one of `ptq-q4_0`, `ptq-q4_k_m`, `qat-q4_0`, `qat-official` passes S and M;
  *stop* if none does; *not read* while a file that passes S has M neither passed nor failed (a mode missing).
- The report names, for each file, the load modes under the cap; Stage 2 chooses among them.
- Nothing else is a gate. No file is preferred here: which checkpoint Stage 1 starts from (the released one or
  the QAT one) and which format ships are Stage 1's and Stage 2's registrations, read from Sections 2 to 4 of the
  report. The starting assumption in `docs/plan.md` is the QAT checkpoint with Q4_0 if `qat-q4_0` passes S and M.
- A difference between two files is called clear only if its 95% interval excludes zero.
- A stop is reported with the options (another quantisation type, a smaller token table, the limits); no gate is
  relaxed without the author.

## 7. What Stage 0 does not do

- The sealed 200-script suite (S8): written once when Stage 1 is registered, by a seeded generator that is not
  run before, hashed, and read only by Stage 2's blind evaluation. Stage 0's 60 scripts are the development set
  of every stage and must never enter training data; neither may `casual_ko.txt`.
- No judge model, no human rating, no jondaemal cells, no safety or red-team prompts, no phone.
- No public dataset is downloaded.

## 8. Dry run and checks before the run

`bash scripts/ncp/stage0.sh dry` runs the whole pipeline on stand-ins built on the spot (`ko_suda.tiny`: a
4-block Gemma 3 with a SentencePiece tokenizer trained on the probes, and a second checkpoint in the QAT
repository's place), with the CPU build in the GPU build's place and the GPU untouched. It checks the code and
the builds. No number of it says anything about Gemma 3 1B.

*Measured* in the sandbox on 6 December 2026 (2 CPU cores, Python 3.12, torch 2.15.0, transformers 5.26.0,
llama.cpp `b13002` release CPU build): the dry run finished 44 of 44 cells in 95 s; the three block checks gave
1.0000 (4,352 of 4,352 blocks each); the engine's rendering of the stand-in template equalled the reference 3 of
3 times and its ids SentencePiece's on 565 of 565 lines; the server reported the samplers asked for; every load
mode's flags reached the server. The stand-ins are too small (about 0.2 MB) to show the duplicate of Section 5.2:
their peak memory is the server's own, about 32 MB in every mode.

The `models` part as the run executes it (not the dry branch) is exercised in the tests against a local stand-in
for the Hub and the terms pages (`tests/test_stage0_models.py`): the lookups, the pinned downloads, the licence
archive, and the whole audit when Google's two QAT repositories are listed but refused (25 of 25 cells, the two
PTQ files read, the report naming what was left out). The rule of gate M and the GPU check before each GPU cell
are tested on their own.

The VM's layout, rebuilt in the sandbox on 6 December 2026 (a copy of the repository with its own `.venv` and a plain
`b13002` checkout without any build as `runs/assets/llama.cpp`, no variable set): `setup` found the source, fetched
the release's CPU build beside it (sha256 as pinned), and reported it ready for the dry run and the CPU cells but
not the GPU cells; the dry run then finished 44 of 44 cells in 91 s (*measured*); `check` and `run` stopped at the
missing GPU build, as they must. How builds are told apart (the devices `llama-server --list-devices` prints, the
commit `--version` prints), which tmux sessions block and what may be installed where are tested on fake
executables and copies of `env.sh` (`tests/test_env.py`).

The detached run, rewritten on 6 December 2026 after its first try on `suda-l4` (the session's command logged only
`show`'s output, so the error that stopped `fg` was lost and the session closed): tested on private tmux servers in
the sandbox. A job gets the environment of the shell that started it, not an older tmux server's; its stdout and
stderr reach its log and its exit code its `.exit` file; `stage0.sh run` with a job that fails at once shows the
job's own error and stops with its exit code and the log's path, and the log holds nothing of `show`; a killed
session or an attached Ctrl-C stops the job (12 of 12 tries each way recorded, no process left). The suite is 88
tests on Python 3.12 (*measured*, same sandbox); the 69 that need neither torch nor llama.cpp also pass on Python
3.13.

Not testable in the sandbox: the Hub's real answers and the gated downloads, the conversion of the real
checkpoints, the CUDA build on the L4, and every number.

## 9. Results

The run finished on `suda-l4` on 6 December 2026 (exit 0, about 38 minutes against the 1 hour 15 minutes
predicted). **Verdict: go.** The figures below are *reported by the author* from the run's reading
(`runs/stage0/stage0.md` on `suda-l4`, *measured* by that run). The reading itself has not been pasted here yet:
until it is, this section holds only what the author reported, and nothing else about the run is known to this
repository.

| Reading | *Reported* |
|---|---|
| Gate S | `qat-q4_0`: 720.4 MB, passes. `qat-official` (Google's file, float16 token table): 1,003.5 MB, fails |
| Gate M | `qat-q4_0`: 884.3 MB peak resident memory with repacking off or mmap off, passes |
| Bits per syllable | `qat-q4_0` 5.419; `ptq-q4_0` 6.570 |
| Tokenizer | 0.835 tokens per syllable on the chat turns; no byte tokens |
| CPU speed, 4 threads | `qat-q4_0`: 31.5 tok/s, 35.4 syllables/s (32% above `ptq-q4_k_m`) |
| Banter, `qat-q4_0`, deploy | language drift 5.2% (Latin 2.9%, other scripts 2.1%); markdown 0.9%; polite replies 1.2%; mean reply 16.5 characters (non-space, Stage 0's `chars`); collapsed by turn 12: 5.8% |
| Banter, `qat-official`, deploy | collapsed: 44.2% |

The author's decision on this reading (6 December 2026): the student path is Google's QAT checkpoint
(`qat-float`) exported as our own Q4_0 file. Stage 1 is registered in `docs/stage1.md`.

## 10. Deviations

None.
