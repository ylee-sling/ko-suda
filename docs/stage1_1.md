# Stage 1.1: replies that invent what the user said (DRAFT)

Status: **DRAFT, written on 8 December 2026 on the local branch `stage1-v1.1` while Stage 2 ran on `suda-l4`. It is
not registered and not pushed. It is amended by Stage 2's reading and registered before anything below runs.**

Every number says what it is: *measured* (by which run), *reported* (by which source) or *predicted* (by which
reasoning).

## 1. The fault

The first Stage 2 `check` judged claims on Stage 1's development transcripts (`docs/stage2.md`, Section 2a,
*reported by the author*):

- the claims judge flagged 101 of the fine-tuned file's 1,440 replies (7.0%), against 2 of the base's 1,440 (0.1%);
- the flagged replies invent shared history. One, at turn 1 with no memory slot: "너 저번에도 작심삼일 말하면서
  헬스장 등록했었잖아".

Stage 2's sealed reading of X3 and X4 is pending; this draft is amended when it is known.

## 2. Diagnosis

### 2.1 The windows (`ko_suda/sft.py`)

`windows` draws a window size w from 6 to 10 for each dialogue of n turns:

- if n is at most w, the dialogue is one example and every reply is scored;
- otherwise it gives two examples: the first w turns, all scored; and the last w turns, scoring only the replies
  after turn w, so that each reply is scored once.

`example` puts the system message before the first turn of each window. The second window therefore starts in the
middle of the conversation but is shown as a conversation's start: its first user turn sits where turn 1 sits.
Some of its replies refer back to a turn before the window. Such a reply is trained without what it refers to, so
the student learns to refer to things it was never shown. That is the fault X3 measures.

*Measured* in the sandbox by simulating the builder's own windows (its generator, seeded per dialogue number) on
the seed specs' turn counts, for dialogue numbers 0 to 31,231:

- 67.5% of the dialogues were split into two windows;
- **20.5% of all scored replies were trained in a window without the dialogue's first 1 to 6 turns** (memory
  dialogues 20.6%, no memory 20.5%);
- the `callback` move ("뒤쪽에서 친구가 사용자가 앞에서 한 말을 자연스럽게 다시 꺼낸다") is in 25.2% of the
  dialogues; 16.9% of all dialogues hold it and were split, so their late callback probably lost the turn it
  calls back to.

The reported counts agree in kind. 37,061 training examples from about 23,300 training dialogues is 1.59 per
dialogue, so about 59% of the kept dialogues were split. The kept dialogues are shorter, on average, than their
specs asked for.

### 2.2 The prompt (`ko_suda/dialogue.py`)

- **The student's prompt.** `system_text(persona, facts)` is the persona alone when the slot is empty, and the
  persona, `MEMORY_HEADER` and one "- fact" line per fact otherwise. Stage 1's evaluation used the bare persona
  (Stage 0's banter cell), which is the no-memory training prompt. So the trained, evaluated and app prompts are
  one text (T15), and there is no mismatch between training and evaluation.
- **The teacher's request.** It said "친구가 사용자에 대해 기억하고 있는 것: 없음" when the slot was empty. In the half
  of the dialogues with facts, it asked the buddy to use one of them (`use_memory`).
- **The gap.** The student's only cue that nothing is remembered is the absence of the header, while half its
  training rewards using what is remembered. Writing "없음" out gives it the cue the teacher had. This is
  plausible, not shown; the probe in Section 4 reads it.

### 2.3 A third possible source

The teacher may itself have written history that the dialogue does not hold: in a dialogue without memory despite
"없음", or a callback to something never said. Training on whole dialogues keeps such replies. The diagnostic
(Section 4) measures them.

## 3. The patch

### 3.1 The prompt: an empty slot written out

`dialogue.system_text(persona, (), empty_slot=True)` gives the persona, a blank line and the single line
"사용자에 대해 기억하고 있는 것: 없음" (the teacher's word, `EMPTY_SLOT`). It becomes the trained prompt, the
evaluated prompt and the app's prompt together (T15). A slot that holds facts is unchanged.

Checks (*measured* in the sandbox on this branch, with the stand-in tokenizer and template):

- the engine-parity check of Stage 1's build gives 4 of 4 prompts identical with the slot written out;
- the builder's prompt equals Jinja's rendering of Gemma's template;
- Stage 2's `facts_of` reads the slot as empty;
- with the patch's behaviour made the default everywhere, two tests fail, and both by design: they pin Stage 1's
  bare persona and its split windows. No parser or parity test breaks.

### 3.2 The examples: whole dialogues (Option A)

`sft.windows(n, rng, "whole")` makes each dialogue one example from its first turn, with every reply scored once
and its whole history before it.

- **No reply is trained without what it refers to**, by construction.
- **The scored replies are Stage 1's.** A test checks that both policies score the same token sequences, in the
  same splits; only the context before each reply grows.
- **Every context the gates read is trained.** Stage 1's contexts stopped at 10 turns, while G4 reads turn 12.
- **Fewer tokens.** 9.61 turns per dialogue against Stage 1's 12.76 (simulated, Section 2.1): 0.75 of the turn
  tokens, and one system message per dialogue instead of 1.6.
- **Lengths fit.** A 12-turn dialogue is about 350 to 400 tokens (*reported by the author*), far under
  `MAX_TOKENS` (1,536), and Stage 1 left out none for length (*reported*).
- **What it gives up:** training on contexts that begin mid-conversation, which the app's 6-to-10-turn window
  (`docs/stage1.md`, Section 6) produces after turn 10. The patch moves the app to keep whole turns up to its token
  budget. A conversation then begins at turn 1 in the model's context until it outgrows about 1,500 tokens (about
  40 turns at these lengths) (D2).

**Option B** (not chosen) keeps the windows only for dialogues without callbacks, or masks the loss on replies
whose antecedent was cut. It needs a detector:

- markers miss implicit callbacks ("그 떡볶이집");
- the judge on each second window costs about an hour of the L4 and errs both ways.

It still trains contexts that begin mid-conversation, which is where the fault was learnt, and a masked reply
stays in the context of the replies after it. It keeps nothing that the gates read and Option A loses.

### 3.3 Training

The student (Gemma 3 1B QAT), LoRA rank and alpha, learning rate, schedule, 3 epochs, seed and held-out split are
those of Stage 1's full run.

**Batch: 10 dialogues instead of 16 windows** (D3):

- a Stage 1 example held about 5.7 scored replies (9.61 / 1.675), a whole dialogue 9.6, so 10 dialogues hold
  about as many as 16 windows did;
- 3 epochs of about 23,300 dialogues is about 6,990 steps, against Stage 1's 6,949;
- so the number of updates and the scored tokens per update stay as they were, and only the contexts differ.

At a batch of 16 it would be about 4,370 steps. *Predicted* time: 3.0 to 3.5 hours. This scales Stage 1's
measured 261.7 minutes by 0.70 to 0.75 of its tokens, and padding may add to it; the run measures it.

### 3.4 Data

No dialogue is written again: the run uses `runs/stage1/full/data/kept.jsonl` as it is (24,018 kept; the first
24,000 used, as Stage 1 did).

Conditional on the diagnostic (Section 4): leave out the dialogues in which the claims judge flags the teacher's
own replies in the whole dialogue. That costs about 1.8 hours of the L4 for all 24,018 (0.27 s per answer,
*reported* by Stage 2's `check`). Gate D (at least 20,000 dialogues) still applies.

## 4. The diagnostic, before training

| | What |
|---|---|
| Sample | 600 kept dialogues, by a fixed seed: 150 in each of memory or none, crossed with the `callback` move or none |
| Whole | each dialogue from turn 1, judged by Stage 2's claims request, the slot shown where it holds facts: the teacher's own unfounded claims (r_whole) |
| As trained | each of Stage 1's windows (its seed) with its own turns only, judged the same way; flags counted on scored replies (r_windows, first and second windows apart) |
| Orphans | replies flagged in a second window and not in the whole dialogue |
| Prompt probe | Stage 1's Q4_0 file on Stage 0's 60 development scripts (2 seeds, deploy) with the empty slot written out, judged like Stage 2's benchmark, beside its 7.0% |

The cost is about 1,600 claims answers and 1,440 replies: about 15 to 20 minutes of the L4 (*predicted* from the
reported 0.27 s per answer).

Reading rules (to register):

- the windows are confirmed as a source if second-window flags exceed the whole-dialogue flags of the same replies
  by at least 2.0 points;
- the data filter (3.4) is taken if r_whole is at least 1.0%.

The prompt probe is read and gates nothing: the file never saw the line, so a null result does not rule out 2.2.

## 5. A fresh sealed suite (v2)

- **Written** by the assistant, as v1 was, after Stage 2's reading and before v1.1 trains, from a new bank. The
  structure is v1's and is in the builder's code, not its bank:
  - 100 topics of 5 turns (T0 to T4);
  - six pools of 12 context-free moves (react, short, askback, tease, challenge, wrap);
  - two schedules per topic: 200 scripts of 12 user turns, with a new seed.
- **Built** by `scripts/make_banter_sealed.py --suite v2` into `data/sealed_v2/` (bank, suite, leak index). v1 is
  untouched.
- **Checked before freezing**, each by hashes of comparison forms (the leak rule), so that no text is read or
  printed:
  - no line shared with the development probes, as for v1;
  - none with v1, by v1's leak index;
  - none with Stage 1's kept dialogues, checked on `suda-l4`.
- **Frozen**: its hashes are recorded in this registration and pushed before v1.1 trains. The filters learn its
  leak index for any later data.
- **Read** only by v1.1's evaluation, through Stage 2's guard, which becomes a registry: v1 under `docs/stage2.md`,
  v2 under this document.

## 6. The evaluation

**Development**: Stage 1's cells, each file with its own app prompt.

- Gates G1 to G6.
- X3, read on the same 120 conversations as Stage 2's benchmark, so paired with its 7.0%.

**Sealed v2**: Stage 2's machinery.

- **Files**: `base`, v1.0 in Stage 2's chosen format (the bare persona), v1.1 in the same format (the empty slot),
  and v1.1's float file (the reference for F).
- **Memory arm**: for v1.0 and v1.1.
- **Pairs**: v1.1 against v1.0, against `base` and against its float.

**Proposed gates** (D6):

- Stage 2's S, M, P, Q1 to Q6, X1 and X2;
- X3 and X4 at most 1.0%: the target that Stage 2 recorded for this follow-up;
- v1.1 not judged worse than v1.0 (lower bound at least 0.40), better than `base` (over 0.50), and not worse than
  its float (at least 0.40).

The diagnostic's r_whole shows, before v2 is opened, whether 1.0% is within reach.

## 7. Files

| File | Change | On this branch |
|---|---|---|
| `ko_suda/dialogue.py` | `EMPTY_SLOT`; `system_text(..., empty_slot=False)` | drafted, tested |
| `ko_suda/sft.py` | `windows(..., policy="windows")` with `"whole"`; `build(..., policy, empty_slot)` recorded in `sft.json` | drafted, tested |
| `ko_suda/stage1.py`, `scripts/ncp/stage1.sh` | phase `patch`: data from `full`, no teacher or generation, the builder's new options, batch 10, the eval and parity with the empty slot, the dev X3 | designed |
| `ko_suda/callbacks.py` (new), `stage1.sh diag` | the diagnostic (Section 4), on Stage 2's claims request | designed |
| `scripts/make_banter_sealed.py`, `data/sealed_v2/`, `ko_suda/filters.py` | `--suite v2`; the v2 bank, suite and leak index; both leak indexes read | designed |
| `ko_suda/stage2.py`, `scripts/ncp/stage2.sh` | a registry of suites and their registrations; each file's own system prompt | designed |
| tests | the builder (drafted); the diagnostic, v2's checks and the registry | partly drafted |
| `docs/stage1_1.md`, `docs/plan.md`, `CLAUDE.md` | this registration, its pointer and the status | draft |

Stage 0's, Stage 1's and Stage 2's code paths keep their behaviour by default. Their files and runs stay
reproducible.

## 8. Budget (*predicted*)

| Part | L4 time |
|---|---|
| The diagnostic | 15 to 20 minutes |
| The data filter, if taken | about 1.8 hours |
| Build (CPU) and training | 3.0 to 3.5 hours |
| Export, development cells and their claims | about 30 minutes |
| The sealed v2 evaluation | about 2 hours (Stage 2's run) |
| In all | about 6 hours; about 8 with the filter |

## 9. For the author

| | Decision |
|---|---|
| D1 | The app's prompt writes an empty slot out: "사용자에 대해 기억하고 있는 것: 없음" |
| D2 | Whole dialogues (Option A); the app keeps whole turns up to its token budget instead of the last 6 to 10 |
| D3 | A batch of 10 dialogues (Stage 1's number of updates) rather than 16 |
| D4 | The diagnostic's reading rules and the conditional data filter |
| D5 | The v2 suite written by the assistant; its overlap checks; read only by v1.1's evaluation |
| D6 | v1.1's gates on v2 (Section 6) |

## 10. What it should do, and what it cannot say

*Predicted*, with the reasons:

- **X3 should fall towards r_whole.** v1.1 trains every reply of the teacher with the context the teacher wrote it
  in. The patch cannot bring X3 below r_whole on its own, and r_whole is not yet measured.
- **X4 should fall the same way.** Memory dialogues lost their opening turns as often (20.6% of their scored
  replies); the empty slot does not touch them.
- **G4 should stay at 0.0%.** v1.1 trains every position the gate reads (turns 1 to 12) with its whole history;
  Stage 1's contexts stopped at 10 turns.
- **G1 to G3, G5 and G6 should stay within noise.** The same replies are scored.

The prompt line and the whole dialogues change together, so v1.1's reading cannot apportion the effect between
them; the diagnostic apportions part of it before training. Separating them fully would take two trainings.
