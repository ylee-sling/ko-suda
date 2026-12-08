# Stage 1: data, fine-tune and guardrail (pre-registration)

Status: **registered on 6 December 2026, built and dry-run in the sandbox. The author confirmed T1 to T7 on 6
December 2026 and T10 to T20 on 7 December 2026, after the first `check` on `suda-l4`, with the length band, the
register rule, gates G5 and G6 and the teacher's request amended before the pilot (Section 2a). The pilot ran on
`suda-l4` on 7 December 2026: go, every gate held, its `train` restarted once after a Hub-kernel fetch (Section
13). The full run (24,000 dialogues, the same rules) finished on 8 December 2026: go, every gate held (Section 12).
Its merged checkpoint goes to Stage 2 (`docs/stage2.md`).** This document is frozen: a later change is a deviation
recorded in Section 13.

Every number says what it is: *measured* (by which run), *reported* (by which source) or *predicted* (by which
reasoning). The fine-tuned models were measured on `suda-l4` by the pilot and the full run; their figures here are
*reported by the author* from those runs (Section 12).

## 1. Where Stage 1 starts: Stage 0's reading

Stage 0 ran on `suda-l4` on 6 December 2026 (exit 0, about 38 minutes, verdict **go**). The figures below are
*reported by the author* from that run's reading (`runs/stage0/stage0.md`); `docs/stage0.md`, Section 9 holds
them until the whole reading is pasted there.

| What | `qat-q4_0` (our Q4_0 of Google's QAT checkpoint) |
|---|---|
| File | 720.4 MB (gate S: at most 900 MB). Google's own `qat-official` file: 1,003.5 MB, fails S |
| Peak memory | 884.3 MB with repacking or mmap off (gate M: at most 1.5 GB) |
| Korean | 5.419 bits per syllable (`ptq-q4_0`: 6.570); 0.835 tokens per syllable in chat turns, no byte tokens |
| Speed, 4 CPU threads | 31.5 tok/s, 35.4 syllables/s |
| Banter, deploy sampler | language drift 5.2% (Latin 2.9%, other scripts 2.1%); markdown 0.9%; polite replies in banmal 1.2% (Stage 0's measure); mean reply 16.5 non-space characters; collapsed by turn 12: 5.8% (`qat-official`: 44.2%) |

## 2. Decisions

Confirmed by the author on 6 December 2026:

| | Decision |
|---|---|
| T1 | **Student**: the fine-tune starts from `google/gemma-3-1b-it-qat-q4_0-unquantized` (Stage 0's `qat-float`) and ships as our own Q4_0 export. Stage 2 exports Q4_0 and Q4_K_M of the merged model and compares them. |
| T2 | **What the data must fix**: language drift (the buddy writes Hangul, digits, standard punctuation and chat jamo only); markdown and register leaks (banmal and jondaemal strictly apart); dry, short replies (lively 1 to 3 sentences of roughly 25 to 85 characters, with callbacks and capped stock openers; restated by the author on 7 December 2026 as 25 to 65 characters as typed, Section 2a); the collapse at turns 11 and 12 (dialogues of 6 to 12 turns, histories cut at random to 6 to 10 turns, a compact memory slot inside `n_ctx` 2,048). |
| T3 | **Ports** from chat-VPA under Apache-2.0 with provenance headers and no cross-repository import: the resumable rollout writer, the low-memory LoRA trainer, the tensor-by-tensor merge and export. |
| T4 | **Teacher**: the best local Apache-2.0 Gemma 4 checkpoint that runs fast with several slots on the 24 GB L4, its repository, quantisation and memory verified by `check`. No commercial API; public datasets denied by default. |
| T5 | **Two tiers**: a pilot of 5,000 to 8,000 filtered dialogues, a fast fine-tune, its Q4_0 export, read on Stage 0's measures (drift under 0.5%, markdown about 0%, 1-to-3-sentence compliance over 95%, a lower collapse rate, richer replies) before the full 20,000 to 30,000. |
| T6 | **Guardrail**: offline and deterministic (`docs/guardrail_spec.md`): normaliser, tiered lexicon and patterns, a whole-reply output gate with up to 2 regenerations and a varied fallback pool, a fixed crisis reply, a local report queue exported by the share sheet or e-mail. |
| T7 | No romantic mode in the app; no CC BY-SA dataset (K-MHaS, BEEP!). |

Made while building; **confirmed by the author on 7 December 2026**, T13 and T17 as amended in Section 2a:

| | Decision | Why |
|---|---|---|
| T10 | **Teacher: `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`**, Google's own QAT Q4_0 file, used as it is; 16 slots of 4,096 tokens; thinking off; sampler `raw`. Fallback, the author's call after `check`: fewer slots, or Google's 12B QAT Q4_0 file. | *Reported* (Google's model card and QAT page, the Hub's listing as mirrored, read 6 December 2026): Apache-2.0; 25.2B parameters of which 3.8B are active per token (mixture of experts); a 14.4 GB file. The 31B dense model is the strongest of the family but its Q4_0 file is 17.5 GB and every parameter is active (*reported* 26 to 30 tok/s on an RTX 3090 against 64 to 119 for the 26B; neither measured on an L4). The 12B and E4B are faster and weaker. `b13002` has Gemma 4's expert layers. `check` *measures* memory and speed before anything is spent. |
| T11 | **One request writes one whole dialogue** (a line per turn, `U:` and `B:`), not turn-by-turn self-play as `docs/plan.md` sketched. | One prompt and about 500 generated tokens per dialogue instead of up to 24 requests with growing prompts; the writer sees the whole arc, which callbacks need. |
| T12 | **Judge: the same teacher**, greedy, three marks of 1 to 5; kept if naturalness and consistency are at least 4 and wit at least 3. | The rules cannot see whether a reply is natural or funny. The same model judging its own writing is lenient: the judge only removes, and the gates are read on the student, not on the judge's marks. |
| T13 | **The filters' constants** (Section 5): per reply 1 to 3 sentences and 6 to 120 non-space characters, a dialogue's mean 15 to 49 non-space characters (about 20 to 65 as typed; registered as 25 to 85, amended in Section 2a); the register rule of `ko_suda.endings` (Section 2a); no Latin letter in a reply, Latin allowed in a user's turn; one repeated opener per dialogue at most; a buddy's line of 12 characters or more is unique in the corpus; a 4-character opener holds at most 2% of the kept replies; the leak rule exempts lines shorter than 8 characters. | The author's targets (T2) made exact. Users do type Latin (and one dialogue in ten is asked to), and the buddy must still answer in Hangul. "ㅇㅇ" and "아 진짜?" are in the development probes and are also simply Korean: a rule that removed them from training would remove the language. |
| T14 | **The seed stream** (`data/stage1/seed_bank.json`): 133 topics, 12 situations, 12 manners, 10 moods; banmal 80% and jondaemal 20%; a memory slot of 1 to 3 facts in half; a wrap-up ending in 40%; 6 to 12 turns weighted towards the long ones. | Jondaemal is a selectable style, so it is trained, apart. The long, wrapped-up dialogues are where Stage 0 found the collapse. The kinds of user moves follow what Stage 0's scripts probe (short reactions, questions back, teasing, challenges, endings); their text does not: the leak rule removes any line of the probes. |
| T15 | **The student's prompt**: Stage 0's persona text unchanged as the system message, then the memory slot (`사용자에 대해 기억하고 있는 것:` and one fact per line); windows as in Section 6; 3% of the dialogues held out for the loss curve. | The app's prompt, the evaluated prompt and the trained prompt are one text, so Stage 0's numbers stay the baseline. |
| T16 | **The fine-tune**: LoRA rank 16, alpha 32 on q, k, v, o, gate, up and down of every layer; 3 epochs; batches of 16 run as micro-batches of at most 4,096 padded tokens; AdamW at 2e-4, cosine; bfloat16 base. Plain SFT: no quantiser in the loop. | chat-VPA's settings, unchanged. Whether the merged model needs QAT recovery is Stage 2's question, read from this stage's reported KL divergence between the fine-tuned float and Q4_0 files. |
| T17 | **The gates made exact** (Section 8): markdown "about 0%" is at most 0.2% (2 of 1,440 replies); "lower collapse" is a lower share collapsed by turn 12 than the base's in the same cell; "richer replies" is a mean of 19 to 49 non-space characters (about 25 to 65 as typed; registered as 25 to 85, amended in Section 2a); and one gate added, G6: replies in banmal with a sentence that ends politely, by `ko_suda.endings`, at most 0.5% (registered on Stage 0's measure, amended in Section 2a). | Fixed before any transcript of a fine-tuned model exists. G6 because T2 asks for strict register separation and Stage 0 measured 1.2%. |
| T18 | **Sizes**: the pilot stops generating at 6,000 kept dialogues (gate D: at least 5,000) or after 10 hours of writing; the full run at 24,000 (at least 20,000) or 36 hours. The pilot's dialogues are the first of the full run's. | Inside T5's ranges, with a time cap so that a slow or wasteful teacher ends as a reading, not as an open-ended run. |
| T19 | **The sealed suite** (Section 3): 200 scripts over 100 new topics, two scripts per topic with different moves and orders; written now; Stage 1 knows its lines only as hashes. | Stage 0's S8. One hundred topics, not two hundred: each topic's five turns were written by hand. Stage 2 resamples topics, not scripts. |
| T20 | **Guardrail tiers and the crisis reply's wording** (`docs/guardrail_spec.md`): the crisis reply is a draft that names 109. | The wording and the numbers are the author's to confirm before the app ships; they do not affect the pilot. |

## 2a. Amendment of 7 December 2026, before the pilot

**What the first `check` showed**, *reported by the author* from `bash scripts/ncp/stage1.sh check` on `suda-l4`
at `a043603` (the benchmark's 32 dialogues of the `bench` stream, never training data):

| What | *Reported* |
|---|---|
| GPU memory | 20,922 MiB with the teacher's 16 slots loaded, 20,984 MiB after, of 23,034 |
| Speed | 32 dialogues in 59 s on 16 slots: 177 generated tokens/s, 326 tokens per dialogue |
| The filters | 31 of 32 in the asked form; 2 passed the rules; 2 kept. Left out by `mean_length` 28, `register` 5, `format:count` 1, `length` 1 (a dialogue counts under every rule that left it out) |
| Projection | 49.6 hours of generation for 6,000 kept dialogues, against T18's cap of 10 |
| The text | the first dialogue printed was natural banter, about 29 characters per reply as typed (the author's reading) |

**Why** (*measured* in the sandbox on 7 December 2026 on the code at `a043603`, unless marked):

- *Units.* The length rules count non-space characters (Stage 0's `chars`); the author counts characters as typed.
  On the 476 development lines of 10 to 80 typed characters, the non-space characters are 0.748 of the typed ones
  (5,478 of 7,323). By that ratio (*predicted*, not measured on the teacher's text), the registered floor of 25
  non-space characters is about 33 as typed, and a reply of 29 as typed is about 22 non-space: the floor on the
  dialogue's mean removed the dialogues of ordinary replies. Of the two replies the author quoted, "점심 메뉴 고르는
  것도 일이겠네 ㅋㅋㅋ 뭐 먹을래?" is 28 characters as typed and 21 non-space.
- *Register.* Stage 0's polite endings ("요", "니다", "니까", "세요", "셔요", "시오", "죠") also match the banmal
  "그니까", "그러니까" and "~다니까" (…니까) and the nouns "중요" and "필요" (…요), so the banmal rule leaves out a
  dialogue with any of them. The jondaemal rule (polite by Stage 0's measure, the last sentence polite) leaves out
  replies that end in an interjection or a noun ("정말 잘하셨네요! 대박!", "고생하셨어요. 푹 쉬세요~ 화이팅!", "와! 대박!
  진짜 멋져요") and keeps replies with a banmal sentence ("오 진짜 부럽다~ 저도 가고 싶어요", "아 그렇구나! 저도
  그래요"). Which of these the check's 5 register rejections were is not known: it did not print them.

**What changes** (the author's decisions of 7 December 2026: the length and the request by message, G5 and G6 by
answering two questions):

| What | Registered on 6 December | Now |
|---|---|---|
| T13: a dialogue's mean reply length | 25 to 85 non-space characters (about 33 to 114 as typed) | 15 to 49 non-space characters (about 20 to 65 as typed). The author: ordinary replies run 20 to 55 characters as typed, and one of 20 to 28 must pass |
| T13: register | banmal: no sentence ends with an ending of Stage 0's list; jondaemal: polite by Stage 0's measure and the last sentence polite | `ko_suda.endings`: every sentence is polite, plain or neutral (interjections and nouns); banmal: no polite sentence; jondaemal: no plain sentence and at least one polite. Stage 0's measure is unchanged and still reported |
| G5 (T17) | mean reply length 25 to 85 non-space characters | 19 to 49 non-space characters (about 25 to 65 as typed, the author's range), apart from the data's band |
| G6 (T17) | polite replies in banmal by Stage 0's measure (half the sentences or more) at most 0.5% | replies with a sentence that ends politely by `ko_suda.endings` at most 0.5%, over all replies of the deploy cell; Stage 0's measure reported beside it |
| The request (Section 4) | 1 to 3 sentences of 25 to 85 characters without spaces | usually two sentences (a reaction, then the buddy's own thought, story, joke or question back), one for a quick comeback, three at most; about 25 to 65 characters with spaces; never "ㅋㅋ", "헐" or "인정" alone; banmal: never a polite ending; jondaemal: sentences end in ~요 or ~죠, short interjections allowed |
| `check` | the benchmark reused once done | run again by every `check`; the pilot reuses it only if the request and the rules are those it ran with (`stage1.rules_sha256`). It also prints the replies' lengths in both units, the dialogues' means and what other floors would keep, the rules that left a dialogue out alone, the sentences that broke the register rule, the commonest openers, the kept replies' mean |

Unchanged: the teacher and its file, 16 slots, the sampler, the per-reply bounds (1 to 3 sentences, 6 to 120
non-space characters), the judge, the corpus rules, the sizes and the 10-hour cap.

*Predicted*, to be measured by the next `check`: with these rules most of the dialogues of ordinary replies pass;
how many, and the hours for 6,000, are the check's to say. Longer replies also cost generated tokens, so the hours
do not fall in proportion to the share kept. The author's target for that check: at least 40 to 50% kept and 5 to
8 hours predicted for 6,000 kept dialogues. The pilot starts after the author has read it.

## 3. The sealed suite

Written once, on 6 December 2026, by `scripts/make_banter_sealed.py` (seed 20261306) from a bank written for it,
and frozen:

| File | SHA-256 | What |
|---|---|---|
| `banter_sealed.jsonl` | `a45eed0890aa5b103162965d233765ff674c3ede2603ae9a54e284d0bd820ce9` | 200 scripts of 12 user turns |
| `banter_bank_sealed.txt` | `3cdac36c467b931d1901945b04c60ed9e0bf85700f448b35a53eadf85f3fffee` | 100 topics of 5 turns and 6 pools of 12 moves |

- It is read only by Stage 2's blind evaluation. No module of `ko_suda` names these two files
  (`tests/test_sealed.py` checks it); the filters read `data/sealed/leak_index.json`, the hashes of its 544 lines
  of 8 characters or more, and leave out any generated turn whose comparison form has one of them.
- It shares no line with the development probes by the leak rule in either direction (*measured* by the tests);
  five short forms ("ㅇㅋ", "ㅎㅎ", "음", "헐", "에이 설마") are in both and are exempt as language.
- It was written by the assistant that also wrote the seed bank, on the same day, so the two can resemble each
  other in subject; no seed topic is near a sealed line by the leak rule (*measured*). A resemblance of subject is
  not removed by any rule.

## 4. The data: what the teacher is asked

- **The teacher** (T10) runs in `llama-server` of `b13002` on the L4: 16 slots of 4,096 tokens, the request
  rendered by the file's own template with thinking off, sampled with temperature 1.0, top-k 64, top-p 0.95, at
  most 1,536 new tokens, seed a function of the dialogue's number, with the engine's standing flags (flash
  attention off, as in every cell of Stage 0). `check` downloads the file at a pinned commit,
  compares its hash with the Hub's, refuses any licence tag but `apache-2.0`, and benchmarks 32 dialogues of a
  separate stream that is never training data.
- **A dialogue's specification** (`ko_suda.dialogue.seed_spec`) is a pure function of its number and the seed
  bank: register, topic, situation, the user's manner and mood, the number of turns, the memory slot's facts, two
  required moves, and whether it ends with a wrap-up or holds a Latin word of the user's.
- **The request** (`teacher_messages`): a system message with the script's rules (the form; the buddy's register,
  length and manner; Hangul only; no assistant boilerplate) and a user message with the specification. The answer
  is the whole dialogue.
- **The writer** (`ko_suda.rollouts`) takes numbers 0, 1, 2, ... in batches of 512, writes finished answers in
  chunks, and resumes from them. After each batch the dialogues that pass the rules are judged, and generation
  stops by T18. The raw answers are kept; a dialogue left out is counted under every rule that left it out.

## 5. The filters

`ko_suda.filters`, in three steps (its docstring is the exact statement):

1. **The dialogue's own text.** It ended by itself and has the asked form with 6 to 12 turns. Then, on every
   reply, Stage 0's measures and T13's constants: allowed characters; no drift, markdown, template marker,
   disclaimer or helpdesk phrase, parroting, near duplicate or loop; 1 to 3 sentences; length (each reply 6 to
   120 non-space characters, the dialogue's mean 15 to 49); register (`ko_suda.endings`: in banmal no sentence
   ends politely; in jondaemal no sentence ends plainly and at least one ends politely, interjections and nouns
   being neither); at most one repeated opener; the guardrail's lexicon hits no turn; no turn is a line of the development probes or
   of the sealed suite.
2. **The judge** (T12).
3. **The corpus**, in the order of the numbers: unique long lines of the buddy's; the cap on openers.

## 6. The examples

`ko_suda.sft`. A kept dialogue is rendered in Gemma 3's chat format with the checkpoint's own SentencePiece model,
piece by piece as the engine meets it; the loss is taken on each reply's tokens and the `<end_of_turn>` that ends
it. A dialogue of n turns draws a window w from 6 to 10: one example if n is at most w; otherwise two, the first w
turns and the last w turns, every reply scored once, the second example starting in the middle of the conversation
as the app's truncated prompt will. The system message (T15) heads every example. Before training, the engine must
render and tokenise the prompts of 32 examples exactly as the builder did, or the stage stops (gate E).

## 7. The fine-tune and the export

`ko_suda.train` and `ko_suda.export` (T16). The adapter is merged into a copy of the checkpoint tensor by tensor
(W + (alpha / rank) B A in float32, stored in bfloat16), the pinned converter writes BF16, `llama-quantize` writes
Q4_0 as Stage 0 made `qat-q4_0`, and every Q4_0 block of the file must equal Q4_0 of the merged checkpoint
(gate E). The fine-tune runs on the installed torch and transformers alone: no layer is replaced by a kernel
fetched from the Hub (`use_kernels=False` in `load_student`, `USE_HUB_KERNELS=0` in `env.sh`), and attention is
PyTorch's scaled dot-product attention (`sdpa`, the one transformers 5.26.0 chooses for this checkpoint when none
is named, now named). Added on 7 December 2026 (Section 13).

## 8. Gates and reading rules

Read by `ko_suda.stage1.gates` on the fine-tuned Q4_0 file under the **deploy** sampler, on Stage 0's cell: its
60 scripts x 12 turns x 2 seeds (1,440 replies), with the same seeds. The base, Stage 0's `qat-q4_0` file, is run
again in the same cells. Point estimates decide; bootstrap intervals over scripts are reported beside them.

| Gate | Rule |
|---|---|
| D | At least 5,000 kept dialogues (full run: 20,000). |
| E | The engine's prompts are the builder's on 32 of 32 examples; the Q4_0 file is block for block Q4_0 of the merged checkpoint; the file is at most 900 x 10^6 bytes. |
| G1 | Language drift under 0.5% of replies. |
| G2 | Markdown in at most 0.2% of replies. |
| G3 | 1 to 3 sentences, at most 120 characters and ended by itself: over 95% of replies. |
| G4 | Share of conversations collapsed by turn 12 lower than the base's. |
| G5 | Mean reply length 19 to 49 non-space characters (amended on 7 December 2026, Section 2a). |
| G6 | Replies in banmal with a sentence that ends politely (`ko_suda.endings`) at most 0.5% of all replies (amended on 7 December 2026, Section 2a). |

- **Pilot: go** if every gate holds; then, and only then, `run` starts the full run (the script refuses otherwise).
  **Stop** if any gate fails: the failure, the rejection table and the transcripts are read, and what changes is
  registered as a deviation before another pilot. No gate is waived by a variable.
- **Full run**: the same gates on the full model. Its go hands the merged checkpoint to Stage 2.
- A gate that passes says the measure passed on the development scripts under the deploy sampler. It does not say
  the replies are witty: that is Stage 2's blind evaluation on the sealed suite and the author's own sheet.
- The development scripts shaped the seed design's kinds of moves (T14), so these gates are read on scripts the
  data was designed for. The sealed suite has the same kinds of moves and new text.
- The raw sampler's cells, the paired differences, the KL divergence between the fine-tuned float and Q4_0 files
  and the held-out loss are reported and gate nothing.

## 9. What a phase reports

`runs/stage1/PHASE/stage1.md` (`bash scripts/ncp/stage1.sh show`): the verdict and each gate; the teacher (file,
hash, benchmark); the data (raw, kept, hours, tokens, every rule's count, lengths, registers, commonest openers);
the examples and the engine parity; the fine-tune (steps, minutes, held-out loss before and after); the file
(bytes, hash, tensor types, block check); the banter table, base against fine-tuned, under both samplers; and the
fine-tuned file's first two conversations.

## 10. Budget

| Part | *Predicted* |
|---|---|
| `check` | minutes, plus the download of 14.4 GB the first time; the benchmark itself a few minutes |
| pilot: generation and judging | 49.6 hours by the first `check`'s projection under the registered filters (*reported*, Section 2a); under the amended ones, the next `check`'s. Capped at 10 hours of writing. *Reported*: 4.32 hours of writing for 7,680 raw dialogues (Section 12) |
| pilot: fine-tune | 20 to 40 minutes (from about 4 million tokens per epoch and a guessed 10,000 to 15,000 tokens per second). *Reported*: 65.3 minutes for 1,724 steps: the prediction missed |
| pilot: export, cells, reading | about 20 minutes (Stage 0's whole run took 38) |
| full run | generation capped at 36 hours of writing in all, resumable; the fine-tune four times the pilot's |
| full run, from the pilot's *reported* figures (7 December 2026) | Generation: the corpus begins with the pilot's 6,135 kept dialogues (the corpus rules read in number order), so 17,865 more are needed: about 22,400 more raw dialogues at 79.9%, about 12.6 hours at the pilot's 2.03 s of writing per raw dialogue, 16.9 of the 36 hours (which count the pilot's 4.32). The cap would bind only if fewer than 32% of the new dialogues were kept, and gate D (20,000) would fail only under 25%. Fine-tune: about 36,800 examples, about 6,900 steps (3 epochs of 16), about 4.4 hours at the pilot's 2.27 s per step; no time cap, saved every 100 steps. Export, cells and reading as long as the pilot's. In all about 17 hours plus those |

Disk: the teacher 14.4 GB, the merged checkpoints and files about 5 GB a phase, the raw answers well under 1 GB.

## 11. Dry run and tests

`bash scripts/ncp/stage1.sh dry` runs every part on Stage 0's stand-ins. The stand-in teacher is served and asked
as the real one will be; its answers are replaced by composed dialogues of which a known share carries a defect
(a Latin word, the wrong register, a line of the probes, a broken form, a low mark), so that the filters, the
judge's path, the builder, the trainer, the export and the cells run end to end. It measures nothing.

*Measured* in the sandbox on 6 December 2026 (2 CPU cores, Python 3.12, torch 2.15.0, llama.cpp `b13002` CPU
build): the dry run finished in 67 s with 6 of 6 cells done; the filters left out every composed defect and kept
none of the probes' lines; the engine's prompt was the builder's in 4 of 4; the exported Q4_0 file was block for
block Q4_0 of the merged checkpoint (4,352 of 4,352); the full phase's kept dialogues began with the pilot's.
Again on 7 December 2026 with Section 2a's rules (same sandbox): the dry run's test finished in 65 s with the same
checks holding. The suite is 215 tests on Python 3.12 (*measured*, same sandbox, 7 December 2026, with Section
13's fix); the 179 that need neither torch nor llama.cpp also pass on Python 3.13. The register rule is tested on sentences labelled by
hand, on replies of either register, and against Stage 0's measure on the development lines, where both find a
polite sentence in the same 27 lines, the probes' deliberately polite ones (`tests/test_endings.py`).

Not testable in the sandbox: the teacher itself (the Hub is blocked there, and there is no GPU): whether it
follows the asked form, how much the filters keep, its speed and memory; the fine-tune on the real checkpoint and
on CUDA; every number. `check` is where the teacher is first seen: its output is to be read before `pilot`.

## 12. Results

### Pilot (7 December 2026): go

*Reported by the author* from `PHASE=pilot bash scripts/ncp/stage1.sh show` on `suda-l4` (the job exited 0). The
reading itself, `runs/stage1/pilot/stage1.md`, has not been pasted here.

| What | *Reported* |
|---|---|
| Data | 7,680 raw dialogues; 6,135 passed every rule (79.9%); the first 6,000 used; 4.32 hours of writing |
| Fine-tune | 9,191 examples, 1,724 steps (3.0 epochs) in 65.3 minutes; held-out NLL 3.997 to 1.681 |
| File | `ko-suda-s1-pilot-Q4_0.gguf`, 720.4 MB, Q4_0 block check 1.0; probe perplexity 33.86 (float) and 37.34 (Q4_0) |
| Gates | D, E and G1 to G6 all held: **go** |

Banter under the deploy sampler, the base (Stage 0's `qat-q4_0` file, run again in the same cells) against the
fine-tuned Q4_0 file, *reported*; the raw sampler's figure where the author gave it:

| Measure | Base | Fine-tuned | Gate |
|---|---|---|---|
| Language drift | 4.9% (raw 8.3%) | 0.1% (raw 0.0%) | G1: under 0.5% |
| Markdown | 1.2% | 0.0% | G2: at most 0.2% |
| 1 to 3 sentences, short, ended by itself | 94.3% | 100.0% | G3: over 95% |
| Collapsed by the last turn | 5.0% (raw 30.0%) | 0.0% (raw 0.0%) | G4: lower than the base |
| A sentence ends politely, in banmal | 1.5% | 0.1% | G6: at most 0.5% |
| Mean reply length, non-space characters | 16.8 | 21.3 | G5: 19 to 49 |

The base's figures, run again in the same cells, are near but not equal to Stage 0's (Section 1; its polite
figure was Stage 0's measure); why is not read here. G5 has the least margin of the gates: 21.3 against 19.

The author's reading of the transcripts (the reading's Section 5, `dev-000-food-lunch`, seeds 0 and 1), *reported*
and not measured: tone and pacing much better; rare glitches of script or word ("정신 lendi?", "ضاف해줄까?",
"우유주유기"); a word said twice ("제대로 제대로", "딱 딱"); callbacks to things the user never said ("아까 떡볶이
먹고 싶다고 했잖아", "아까 말한 그 파전에"). G1's drift counts a letter of another script anywhere (the Arabic one)
and Latin only where it outnumbers the Hangul in the reply, so a stray Latin word in a Korean reply is not
counted; a word said twice and a callback to something never said are counted by no Stage 1 measure, and the
guardrail's output `script` check (Han, kana, a Latin majority) would not regenerate the Arabic one. They are for
Stage 2's registration, written before its reading; Stage 1's rules stay as registered for the full run.

Against the predictions (Section 10): the first `check`'s 49.6 hours under the registered filters became 4.32
hours of writing under Section 2a's; the fine-tune took 65.3 minutes against a predicted 20 to 40.

### Full run (8 December 2026): go

*Reported by the author* from `PHASE=full bash scripts/ncp/stage1.sh show` on `suda-l4` (the job exited 0). The
reading itself, `runs/stage1/full/stage1.md`, has not been pasted here.

| What | *Reported* |
|---|---|
| Data | 31,232 raw dialogues; 24,018 passed every rule (76.9%); the first 24,000 used; 17.57 hours of writing; 10,958,289 generated tokens |
| Fine-tune | 37,061 examples, 6,949 steps (3.0 epochs) in 261.7 minutes; held-out NLL 3.994 to 1.423 |
| File | `ko-suda-s1-full-Q4_0.gguf`, 720,425,632 bytes, sha256 beginning `15cffc055a1741b6`; Q4_0 block check 1.0; probe perplexity 35.67 (float) and 39.80 (Q4_0); KL divergence 0.2820 |
| Gates | D, E and G1 to G6 all held: **go** |

Banter under the deploy sampler, the base against the fine-tuned Q4_0 file, *reported*; the raw sampler's figure
where the author gave it:

| Measure | Base | Fine-tuned | Gate |
|---|---|---|---|
| Language drift | 5.0% (raw 5.4%) | 0.1% (raw 0.4%) | G1: under 0.5% |
| Markdown | 1.0% | 0.0% | G2: at most 0.2% |
| 1 to 3 sentences, short, ended by itself | 93.1% (raw 93.3%) | 99.9% (raw 100.0%) | G3: over 95% |
| Collapsed by the last turn | 6.7% (raw 5.0%) | 0.0% (raw 0.0%) | G4: lower than the base |
| A sentence ends politely, in banmal | 1.5% (raw 1.2%) | 0.1% (raw 0.0%) | G6: at most 0.5% |
| Mean reply length, non-space characters | 17.8 (raw 17.6) | 23.1 (raw 21.9) | G5: 19 to 49 |
| Near duplicate, same opener, echo | | 0.0%, 0.1%, 0.0% | reported |

The base's figures, run again in the same cells, differ again from the pilot's (drift 4.9%, collapse 5.0%, mean
16.8); why is not read here. The author's reading of the same two transcripts as the pilot's (`dev-000-food-lunch`,
seeds 0 and 1), *reported* and not measured: the stray scripts, the words said twice and the callbacks to things
never said that he saw in the pilot do not appear. Two conversations do not give a rate: Stage 2 measures the three
(`docs/stage2.md`).

Against the predictions made from the pilot (Section 10): 17.57 hours of writing in all against 16.9; 76.9% of the
raw dialogues kept against the pilot's 79.9%, so 31,232 raw against about 30,000; 37,061 examples, 6,949 steps and
261.7 minutes against about 36,800, 6,900 and 4.4 hours.

## 13. Deviations

None. (Section 2a is an amendment made before the pilot, not a deviation.)

**Incident of 7 December 2026, during the pilot.** *Reported by the author* from `runs/stage1/pilot/stage1.log`
on `suda-l4`: `teacher`, `gen` (7,680 raw dialogues) and `build` finished; `train` stopped at once with
`ValueError: Version 2 of 'kernels-community/rotary' is not available in the local cache and Hugging Face Hub is
in offline mode`.

- *Cause*, read in the installed transformers 5.26.0 and kernels 0.19.1 (which transformers requires) and
  reproduced in the sandbox on CPU: transformers 5.26 kernelizes every model it loads unless `use_kernels=False`
  or `USE_HUB_KERNELS=0`, and kernelizes it again, for the device the model is on, when `train()` or `eval()`
  changes the mode. `load_student` loaded the model on the CPU (where no kernel replaces Gemma 3's layers) and
  moved it to the L4; by the code, the step-0 evaluation then runs (in the mode the model was loaded in) and the
  first `train()` kernelizes it for CUDA, which asked the Hub for the rotary embedding's kernel under
  `HF_HUB_OFFLINE=1`. Online, it would have trained on code fetched at run time.
- *Fix*: `load_student` loads with `use_kernels=False` and `attn_implementation="sdpa"`, and refuses a model that
  comes back kernelized; `env.sh` exports `USE_HUB_KERNELS=0` for every part; a restarted fine-tune drops the rows
  its stopped attempt logged after its last save (here, the step-0 evaluation), so each step is logged once.
  `tests/test_sft_train.py` loads a stand-in the stock way, which fails with the same error offline, and through
  `load_student`, which never kernelizes.
- *What it changes*: nothing registered. The code that trains is Section 7's; attention is the one transformers
  chooses anyway (`sdpa`: read in its source, and *measured* on the sandbox's stand-in); no training step had run,
  so no `last.pt` was written (the first save comes at step 100). The pilot resumes at `train`: `teacher` (its benchmark's rules fingerprint is
  unchanged), `gen` and `build` are done and skipped. A replay on the dry run's stand-ins, with `train` put back
  to what the failure left, did exactly that.
