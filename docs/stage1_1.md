# Stage 1.1: replies that invent what the user said

Status: **registered on 8 December 2026, after Stage 2's reading (`docs/stage2.md`, Section 12) and the author's
decisions D1 to D6 and the scope (Section 9), all of 8 December 2026. The diagnostic ran on `suda-l4` the same day;
its reading (Section 2a, as the author reported it) took the filter, and two amendments followed before the patch
trained: gate D's minimum is 17,500 dialogues, and D1 is withdrawn (the empty slot is not written out). The run
followed on 8 December 2026: the patch held Stage 1's gates, and its reading on v2 is a **stop** (X3, X4 and F
failed). The author concluded the fine-tuning experiments on 9 December 2026: v1.0's Q4_0 file stays the release
(Section 12).** The sealed suite v2 (Section 5) was opened once, by that run, and is spent.

Every number says what it is: *measured* (by which run), *reported* (by which source) or *predicted* (by which
reasoning).

## 1. The fault

Stage 1's fine-tuned model claims things about the user that the user never said, as if it remembered them.

- **Development** (Stage 2's `check`, `docs/stage2.md`, Section 2a, *reported by the author*): the claims judge
  flagged 101 of the fine-tuned file's 1,440 replies (7.0%) on Stage 1's development transcripts, against 2 of the
  base's 1,440 (0.1%). One, at turn 1 with no memory slot: "너 저번에도 작심삼일 말하면서 헬스장 등록했었잖아".
- **Sealed suite v1** (Stage 2's run, `docs/stage2.md`, Section 12, *reported by the author*):
  - X3, no memory slot: 7.4% of `q4_0`'s replies (353 of 4,800, in 223 of 400 conversations), 7.4% of the float
    file's, 7.6% of `q4_k_m`'s, against 0.3% of the base's;
  - X4, a memory slot of two facts: 5.3% of `q4_0`'s replies (128 of 2,400, in 85 of 200 conversations) and 5.5%
    of `q4_k_m`'s.

The float file claims as often as the 4-bit files, so the fault is the fine-tune's, not the quantisation's. Stage 2
passed X3 and X4 at 8.0%, amended for that run only; this follow-up's target is the registered 1.0% (D6).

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

The reported counts agree in kind: 37,061 training examples from about 23,300 training dialogues is 1.59 per
dialogue, so about 59% of the kept dialogues were split (`docs/stage1.md`, Section 12).

### 2.2 The prompt (`ko_suda/dialogue.py`)

- **The student's prompt.** `system_text(persona, facts)` is the persona alone when the slot is empty, and the
  persona, `MEMORY_HEADER` and one "- fact" line per fact otherwise. Stage 1's and Stage 2's evaluations used the
  bare persona, which is the no-memory training prompt, so training and evaluation agree.
- **The teacher's request.** It said "친구가 사용자에 대해 기억하고 있는 것: 없음" when the slot was empty. In the half
  of the dialogues with facts, it asked the buddy to use one of them (`use_memory`).
- **The gap.** The student's only cue that nothing is remembered is the absence of the header, while half its
  training rewards using what is remembered. Writing "없음" out gives it the cue the teacher had. This is
  plausible, not shown; the probe (Section 4) reads it.

### 2.3 A third possible source

The teacher may itself have written history that the dialogue does not hold: in a dialogue without memory despite
"없음", or a callback to something never said. Training on whole dialogues keeps such replies. The diagnostic
measures them (r_whole), and the filter (Section 3.4) removes them if they are frequent.

## 2a. The diagnostic's reading and the amendments (8 December 2026)

`bash scripts/ncp/stage1_1.sh diag` on `suda-l4`, read at 2026-12-08T14:19:23Z, about 10 minutes (*reported by the
author*; the reading rules are Section 4's):

| | Reading |
|---|---|
| Whole dialogues (the teacher's own claims), 600 sampled | **3.8%** [3.2, 4.4] of replies (204 of 5,387); `memory/callback` 2.8%, `memory/other` 1.7%, **`none/callback` 8.2%**, `none/other` 2.5% |
| Stage 1's second windows (346 dialogues) | 52 of 888 scored replies flagged in the window, 29 of the same in the whole dialogue; 27 in the window only, 4 in the whole only; **excess +2.6 points** [1.3, 3.9] |
| Prompt probe (v1.0 with the empty slot written out) | **9.6%** [8.1, 11.0] of replies, against 7.0% for the same file with Stage 0's persona (Stage 2's `check`, *reported*) |
| The filter's cost (*predicted* from the sample) | about **18,884** of the 24,000 kept dialogues left, under gate D's 20,000 |
| v2 against the kept dialogues | 2 of v2's 543 hashed lines, in 2 kept dialogues: left out of the patch's data |

By the registered rules, **the windows are confirmed as a source** (excess at least 2.0 points) and **the filter is
taken** (r_whole at least 1.0%). Both sources are real: the teacher writes unfounded claims in about 4% of its
replies, most where a callback is asked for and nothing is remembered, and Stage 1's windows added about 2.6 points
on the replies they cut.

Two amendments followed, before the patch trained, by the author on 8 December 2026:

- **Gate D: at least 17,500 dialogues for the patch** (was the full run's 20,000; the author's decision). The filter
  would leave too few for 20,000, and writing about 2,000 more dialogues is not worth its hours: the pilot's 6,000
  passed every gate. The full run's minimum is unchanged. The batch stays 10 dialogues: at about 18,880
  dialogues, 3 epochs are about 5,500 steps (*predicted*), against about 6,990 planned, with the same scored
  replies per update.
- **D1 is withdrawn** (the author asked for the safest call; this is it, recorded as the author's amendment). The
  patch trains, is read and ships with Stage 0's persona alone when nothing is remembered, as Stage 1 did; a slot
  that holds facts is unchanged. The reasons:
  - the one measurement of the line is against it: written into v1.0's prompt, the memory header raised its claims
    from 7.0% to 9.6% (the probe). The header reads as a cue to call back, and only training could undo that;
  - the two sources the diagnostic confirmed are both removed without it: the windows by whole dialogues, the
    teacher's own claims by the filter;
  - without it the patch changes the data only, so v1.1's reading speaks to the windows and the filter, unconfounded
    by a new prompt (Section 10), and the app's prompt for an empty memory is the one v1.0 shipped with;
  - what it gives up: the explicit cue the teacher had. Whether "없음" helps once trained is not measured here; the
    mechanism stays in the code (`dialogue.system_text(..., empty_slot=True)`, `Design.empty_slot`) for a later
    registration.

A side effect, *predicted*: the filter leaves out the `none/callback` stratum's dialogues about three times as
often as the others, so v1.1 sees fewer callbacks within a conversation. Stage 2's measures would show it only as
a change in the judge's preference; R reads that.

## 3. The patch

### 3.1 The prompt: an empty slot written out (D1, withdrawn: Section 2a)

*Withdrawn before the patch trained.* What follows is the registered design, kept for the record: the patch
trains with Stage 0's persona alone, as Stage 1 did.

`dialogue.system_text(persona, (), empty_slot=True)` gives the persona, a blank line and the single line
"사용자에 대해 기억하고 있는 것: 없음" (`MEMORY_HEADER` and the teacher's word, `EMPTY_SLOT`). It is the patch's
trained prompt, its evaluated prompt and the app's prompt. A slot that holds facts is unchanged.

Checks (*measured* in the sandbox):

- the engine-parity check of Stage 1's build gives 4 of 4 prompts identical with the slot written out (the dry run);
- the builder's prompt equals Jinja's rendering of Gemma's template;
- Stage 2's `facts_of` reads the slot as empty, so the claims judge sees no memory, as for the bare persona;
- with the patch's behaviour made the default everywhere, two tests fail, and both by design: they pin Stage 1's
  bare persona and its split windows. No parser or parity test breaks. The defaults stay Stage 1's.

### 3.2 The examples: whole dialogues (D2, Option A)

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
- **What it gives up:** training on contexts that begin mid-conversation. The app therefore keeps whole turns up
  to its token budget instead of the last 6 to 10 turns: a conversation begins at turn 1 in the model's context
  until it outgrows about 1,500 tokens (about 40 turns at these lengths).

**Option B** (not chosen) kept the windows only for dialogues without callbacks, or masked the loss on replies
whose antecedent was cut. It needs a detector that misses implicit callbacks ("그 떡볶이집") or costs the judge
on every second window, it still trains contexts that begin mid-conversation, and a masked reply stays in the
context of the replies after it.

### 3.3 Training (D3)

The student (Gemma 3 1B QAT), LoRA rank and alpha, learning rate, schedule, 3 epochs, seed, held-out split (30 per
1,000 dialogues) and export are those of Stage 1's full run. **The batch is 10 dialogues instead of 16 windows**:

- a Stage 1 example held about 5.7 scored replies (9.61 / 1.675), a whole dialogue 9.6, so 10 dialogues hold
  about as many as 16 windows did;
- 3 epochs of about 23,300 dialogues is about 6,990 steps, against Stage 1's 6,949 (with the filter taken, about
  18,880 dialogues and about 5,500 steps: Section 2a);
- so the number of updates and the scored tokens per update stay as they were, and only the contexts differ.

*Predicted* time: 3.0 to 3.5 hours (about 2.4 to 2.8 with the filter's data), from Stage 1's measured 261.7 minutes
scaled by 0.70 to 0.75 of its tokens;
padding may add to it. The run measures it.

### 3.4 Data

No dialogue is written: the teacher writes nothing in this stage. The patch's data are the full run's 24,000 kept
dialogues (`runs/stage1/full/data/kept.jsonl`), less:

1. any dialogue that holds a line of the sealed suite v2, by the leak rule (`ko_suda.filters`: comparison forms of
   at least 8 characters, by their hashes; Section 5). The diagnostic reports how many;
2. if the diagnostic's rule takes the filter (Section 4): every dialogue in which the claims judge, reading it whole
   from turn 1 with its memory slot, flags one of the teacher's own replies. That judges all 24,000 dialogues:
   about 1.8 hours of the L4 (0.27 s per answer, *reported* by Stage 2's `check`). An answer that does not parse
   leaves its dialogue in.

Gate D (at least 17,500 dialogues, amended from the full run's 20,000: Section 2a) applies, and is read before
training: under it the phase
stops and does not train (`stage1.py`, `_gen_from`).

## 4. The diagnostic, before training

`bash scripts/ncp/stage1_1.sh diag` (`ko_suda/callbacks.py`), with Stage 2's claims request and judge (Stage 1's
teacher):

| | What |
|---|---|
| Sample | 600 kept dialogues by a fixed seed (`ko-suda-stage1_1:diag`): 150 in each of memory or none, crossed with the `callback` move or not |
| Whole | each dialogue from turn 1, its memory slot shown where it holds facts: the teacher's own unfounded claims (r_whole), pooled over the sample and by stratum |
| As trained | each of Stage 1's two windows of a split dialogue (its builder's generator, seed 0) with its own turns only, judged the same way; flags counted on the window's scored replies |
| Orphans | replies flagged in a second window and not in the whole dialogue; the first windows measure the judge's own disagreement |
| Prompt probe | v1.0 (Stage 1's full Q4_0 file) on Stage 0's 60 development scripts (2 seeds, deploy) with the empty slot written out, beside Stage 2's benchmark of the same file with the bare persona (7.0%) |
| Filter's cost | what the filter would leave of the 24,000, *predicted* from the sample by stratum, beside gate D's 20,000 |
| v2 overlap | v2's leak index against every line of the kept dialogues, by hashes: the lines found and the dialogues that hold them |

*Predicted* cost: about 1,430 claims answers and 1,440 replies of the probe, about 15 to 20 minutes of the L4.

**Reading rules (registered):**

- the windows are confirmed as a source if the second windows' flags exceed the whole dialogues' flags on the same
  replies by at least **2.0 points** of the scored replies (pooled over the sampled split dialogues);
- **the filter is taken if r_whole is at least 1.0%** of the sampled replies (pooled).

The first rule gates nothing: the patch trains whole dialogues either way, and the rule says how much of the fault
the windows explain. The prompt probe is read and gates nothing: v1.0 never saw the line, so a null result does
not rule out Section 2.2. The author reads the diagnostic's output, and confirms the filter's decision, before
`run`.

## 5. The sealed suite v2 (D5)

- **Written** by the assistant on 8 December 2026, after Stage 2's reading and before the patch trains, from a new
  bank, with v1's structure (in the builder's code, not its bank): 100 topics of 5 turns (T0 to T4) in 11 groups,
  six pools of 12 context-free moves (react, short, askback, tease, challenge, wrap), two schedules per topic: 200
  scripts of 12 user turns, seed 20261208, ids `sealed2-NNN-TOPIC-a|b`.
- **Built** by `python scripts/make_banter_sealed.py --suite v2` into `data/sealed_v2/`. The builder writes a
  suite's files only if they do not exist, and `--check` checks both suites; v1 is untouched and built as it was.
- **Checked before freezing** (*measured* in the sandbox; the tests in `tests/test_sealed.py` keep them):
  - no line near a line of the development probes, both ways (the leak rule's similarity);
  - no hashed line in v1's leak index;
  - no hashed line is a line or a quoted string of any other text file of the repository (tests included);
  - three lines of the first draft were replaced before freezing: one near a development probe's line, one with
    the comparison form of a v1 line, one also in two tests' fixtures.
- **Against Stage 1's data**: the kept dialogues are on `suda-l4`. The diagnostic reports, by hashes, the lines of
  v2 they hold; the patch's data leave out the dialogues that hold one (Section 3.4).
- **Frozen**:

  | File | SHA-256 |
  |---|---|
  | `banter_bank_sealed.txt` | `9fd17103d612392195784b820e73b78aec2044f480a56c70d38f72e244ac3a44` |
  | `banter_sealed.jsonl` | `a0556b62a8713689cf5ad4cf5e998cea242994010737d4d0cefdc0c0840d6e98` |
  | `leak_index.json` | `7cbd617941375839ea887373b348e15518e3b63a944a9ffeb9eb9c5bbed690f3` |

  543 lines are hashed. `ko_suda.filters.LeakIndex.default` reads every suite's leak index, so any later data are
  filtered against v2 as well.
- **Read** only by Stage 2's runner (`ko_suda/stage2.py`, `sealed_scripts`, now a registry of suites: v1 under
  `docs/stage2.md`, v2 under this document) with the design `stage1_1`, in a run of this registration: a clean
  checkout whose HEAD is on `origin/main` and holds this document, the file's hash the frozen one. Each opening is
  recorded in `runs/stage1_1/sealed_access.jsonl`. The dry runs never open it.

## 6. The evaluation

### 6.1 Development: Stage 1's reading of the patch

`runs/stage1/patch/stage1.md`: Stage 1's gates (`docs/stage1.md`, Section 8) on the patch phase. D on its data, E
on its export, and G1 to G6 on its Q4_0 file read on Stage 0's development scripts with the prompt it was trained
with (Stage 0's persona, as the base: D1 withdrawn, Section 2a). **The reading on v2 starts only from this
reading's go.**

### 6.2 The sealed suite v2 (D6, and the scope of 8 December 2026)

Stage 2's machinery with the design `stage1_1` (`ko_suda/stage2.py`, `STAGE1_1`) under `runs/stage1_1`. `q4_k_m`
is not read (the author's scope decision): the format was chosen at Stage 2.

| File | What | Prompt |
|---|---|---|
| `base` | Stage 0's `qat-q4_0` file | Stage 0's persona |
| `v10` | Stage 1's full run at Q4_0: v1.0, the file Stage 2 chose (hash checked against Stage 1's export) | Stage 0's persona |
| `float` | the patch's float file: the reference for F, not a candidate | Stage 0's persona (D1 withdrawn) |
| `v11` | the patch's Q4_0 file: v1.1, the one candidate | Stage 0's persona (D1 withdrawn) |

- **Memory and speed** (S, M, P): `v11` in llama.cpp's three load modes on the CPU build, and its KL divergence
  from the float file.
- **Development cells**: `base`, `v10` and `v11` on Stage 0's development scripts (deploy and raw); the claims of
  `v10`'s and `v11`'s deploy cells are judged and reported beside Stage 2's 7.0%, gating nothing.
- **Sealed cells**: the four files on v2 under the deploy sampler (200 scripts × 12 turns × 2 seeds); the memory
  arm (v2 with a memory slot of 2 facts, 1 seed) for `v10` and `v11`.
- **The judge's pairs** (whole conversations, both orders): `v11` against `base`, against `float` and against `v10`;
  the claims of every sealed and memory cell.
- The author's blind sheet: `v10` against `v11` (30 conversations), under `runs/stage1_1/blind/`.

**Gates on `v11`** (registered; each read on its point estimate, B, F and R on the lower end of the 95% interval):

| Gate | Rule |
|---|---|
| S, M, P, Q1 to Q6, X1, X2 | Stage 2's, unchanged (`docs/stage2.md`, Section 7) |
| X3 | judged claims about the user that the user never made: **at most 1.0%** of replies |
| X4 | the same with a memory slot, or against it: **at most 1.0%** of replies |
| B | judged better than `base`: lower bound over 0.50 |
| F | not judged worse than `float`: lower bound at least 0.40 |
| R | not judged worse than `v10`: lower bound at least 0.40 |

**Verdict**: go if every gate of `v11` holds, and the app's file becomes `v11`, with v1.0's prompt and whole turns
kept up to its token budget; stop if one fails, and the app keeps v1.0; not read while
one is not read.

**What a go says**: v1.1 makes the unfounded claims at most a seventh as often as v1.0 did on v1 (7.4%), on scripts
it never saw, while it is still preferred to the base and not judged worse than v1.0 or its own float file. It
does not say which of the patch's changes did it (Section 10).

## 7. Files

| File | Change |
|---|---|
| `ko_suda/dialogue.py` | `EMPTY_SLOT`; `system_text(..., empty_slot=False)` |
| `ko_suda/sft.py` | `windows(..., policy="windows")` with `"whole"`; `build(..., policy, empty_slot)`, recorded in `sft.json` |
| `ko_suda/stage1.py` | the phase `patch` (`PHASES`, `DATA_FROM`): its data from `full` through `callbacks.patch_kept`, gate D (17,500) before training, whole dialogues, batch 10, the empty slot available but not used (Section 2a); each file evaluated with its own prompt; the report of a phase that writes no dialogue |
| `ko_suda/callbacks.py` (new) | the diagnostic, the filter and the patch's data |
| `scripts/make_banter_sealed.py`, `data/sealed_v2/` | suites v1 and v2; v2's bank, suite and leak index |
| `ko_suda/filters.py` | `LeakIndex.default` reads every suite's leak index |
| `ko_suda/stage2.py` | designs (`STAGE2`, as it ran; `STAGE1_1`) and a registry of suites; each file's own prompt; gate R; the one-candidate choice |
| `scripts/ncp/stage1_1.sh` (new) | `dry`, `diag`, `run`, `show`, `fg` |
| `tests/` | `test_callbacks.py` and `test_stage1_1.py` (new); the patch phase in `test_stage1.py`; the design in `test_stage2.py`; both suites in `test_sealed.py` |

Stage 0's, Stage 1's and Stage 2's code paths keep their behaviour by default, and their dry runs pass unchanged.
*Measured* in the sandbox on 8 December 2026: 366 tests pass with every dry run (Python 3.12, llama.cpp b13002's
CPU build), and 324 pass with 10 skipped under Python 3.13 without torch.
Two tests were rewritten, not weakened: Stage 2's guard test monkeypatches the suite registry instead of the
constant it replaced, and the test that only Stage 2's runner names the suite looks for the registry's one path.

## 8. Budget (*predicted*)

| Part | L4 time |
|---|---|
| The diagnostic | 15 to 20 minutes |
| The filter, if taken | about 1.8 hours |
| Build (CPU) and training | 3.0 to 3.5 hours |
| Export and Stage 1's development cells | about 30 minutes |
| The reading on v2 | about 2 hours (Stage 2's run with one file's memory and speed measured instead of three, and three pairs instead of five) |
| In all | about 6 hours; about 8 with the filter (taken: about 7.5, Section 2a) |

Disk: about 5 GB more under `runs/stage1/patch` (as Stage 1's full run, without its rollouts) and little under `runs/stage1_1`.

## 9. The author's decisions (8 December 2026)

| | Decision |
|---|---|
| D1 | The app's prompt writes the empty slot out: "사용자에 대해 기억하고 있는 것: 없음", in training, evaluation and the app. **Withdrawn** after the diagnostic, before training (Section 2a) |
| D2 | Whole dialogues (Option A); the app keeps whole turns up to its token budget (about 40 turns) |
| D3 | A batch of 10 dialogues (about 6,990 steps, 3 epochs), reusing the 24,000 kept dialogues with no regeneration |
| D4 | The diagnostic first, with its reading rules; the author reads its output and confirms the filter before training |
| D5 | A fresh suite v2 with v1's structure, hash-checked against the development probes, v1 and Stage 1's data, frozen before the patch trains |
| D6 | `v11`'s gates on v2: X3 and X4 at most 1.0%, with Stage 2's other gates and R |
| Scope | `q4_k_m` is not read: `v11` (Q4_0) only, against `base`, its float file and `v10` |
| Amendment (after the diagnostic) | Gate D for the patch: at least 17,500 dialogues; the batch stays 10. D1 withdrawn, the safest call delegated by the author (Section 2a) |

## 10. What it should do, and what it cannot say

*Predicted*, with the reasons:

- **X3 should fall towards r_whole.** v1.1 trains every reply of the teacher with the context the teacher wrote it
  in. The patch alone cannot bring X3 below r_whole, which the diagnostic measures before training; the filter
  lowers r_whole when it is taken.
- **X4 should fall the same way.** Memory dialogues lost their opening turns as often (20.6% of their scored
  replies), and the filter judged them with their slot shown.
- **G4 should stay at 0.0%.** v1.1 trains every position the gate reads (turns 1 to 12) with its whole history.
- **G1 to G3, G5, G6 and Stage 2's Q gates should stay within noise.** The same replies are scored.
- **R should hold**: the same replies, trained with more context.

With D1 withdrawn the patch changes the data only: whole dialogues and the filter change together, and v1.1's
reading cannot apportion the effect between them. The diagnostic apportions it before training (about 2.6 points
from the windows, about 3.8% of the teacher's replies filtered out).

## 11. Commands

```bash
cd ~/ko-suda && git pull --ff-only
bash scripts/ncp/stage1_1.sh dry     # optional: every part on stand-ins, CPU only, a few minutes
bash scripts/ncp/stage1_1.sh diag    # the diagnostic, in the foreground (about 15 to 20 minutes): paste it back
bash scripts/ncp/stage1_1.sh run     # after the author's confirmation: filter, patch and the reading on v2 in tmux
bash scripts/ncp/stage1_1.sh show    # the diagnostic, the patch's Stage 1 reading and the reading on v2
```

## 12. Results

The diagnostic: Section 2a.

### The run (8 December 2026): stop

*Reported by the author* from `bash scripts/ncp/stage1_1.sh show` on `suda-l4` (the job exited 0). The sealed
suite v2 was opened once, at `372262c00018` (2026-12-08T19:10:46Z), and is spent.

**The filter and the patch's data.** The claims judge read all 24,000 kept dialogues whole and flagged 5,523; with
the 2 that hold a line of v2, 5,525 were left out, and **18,475** dialogues (166,789 replies) were used: over the
amended gate D (17,500), and under the diagnostic's prediction of about 18,884.

**The patch** (Stage 1's reading of the phase `patch`: **go**, gates D, E and G1 to G6 all held):

| What | *Reported* |
|---|---|
| Examples | 17,939 for training and 536 held out: whole dialogues, Stage 0's persona when nothing is remembered |
| Training | 5,382 steps of 10 dialogues (3 epochs) in 145.8 minutes; held-out NLL 3.962 to 1.456 |
| File | `ko-suda-s1-patch-Q4_0.gguf`, 720,425,632 bytes, sha256 beginning `b2f73a495f0f4eb8`; probe perplexity 36.71 (float) and 39.78 (Q4_0), KL divergence 0.2895 |

Against the predictions (Section 3.3 and 2a): about 5,500 steps and 2.4 to 2.8 hours, against 5,382 steps and 2.43
hours.

**The reading on v2** (the design `stage1_1`): **stop**. `v11`'s memory and speed on the CPU build, 4 threads,
no-mmap: a peak of 885.8 MB and 32.8 tok/s [32.8, 32.9].

| Gate | `v11` | Rule | |
|---|---|---|---|
| S, M, P | | Stage 2's | pass |
| Q1 language drift | 0.0% | under 0.5% | pass |
| Q2 markdown | 0.0% | at most 0.2% | pass |
| Q3 1 to 3 sentences, short, ended | 100.0% | over 95% | pass |
| Q4 collapsed by the last turn | 0.0% | lower than `base`, or zero | pass |
| Q5 mean non-space characters | 22.0 | 19 to 49 | pass |
| Q6 a sentence ends politely | 0.1% | at most 0.5% | pass |
| X1 another script or a stray Latin word | 0.2% | at most 1.0% | pass |
| X2 a word said twice | 0.5% | at most 1.0% | pass |
| **X3** judged claims the user never made | **5.6%** [4.8, 6.5] | at most 1.0% | **fail** |
| **X4** the same with a memory slot | **6.4%** [5.2, 7.6] | at most 1.0% | **fail** |
| B against `base` | 85.6% [81.9, 88.9] | lower bound over 0.50 | pass |
| **F** against its float file | **41.2%** [37.4, 45.1] | lower bound at least 0.40 | **fail** |
| R against `v10` | 45.0% [40.9, 49.2] | lower bound at least 0.40 | pass |

X3 for the other files on v2: `v10` 7.2% [6.2, 8.2], the patch's float file 6.2% [5.4, 7.1], `base` 0.4%. X4 for
`v10`: 6.4% [5.3, 7.6]. The judge preferred `v10` to `v11`: 438 answers to 359, a share of 45.0% for `v11`.

**What it says.**

- **The two sources the diagnostic confirmed explain little of the fault.** The patch trained no reply without its
  context and left out every dialogue in which the judge flagged one of the teacher's replies, yet X3 fell only
  from 7.2% to 5.6% (`v10` to `v11`, on the same scripts) and X4 did not move. Most of the claims are something
  else: the fine-tune's register itself (a friend's teasing that presumes a shared past), or remarks the judge
  counts as claims although they assert nothing. The author's reading of the flagged replies is that many are
  playful teasing rather than invented facts; that share is *not measured*.
- **The patch cost quality.** The judge preferred v1.0 (55.0% against 45.0%, the interval below even), and `v11`
  fell short of its own float file (F). The patch changed two things, whole dialogues and 23% fewer of them,
  so the reading cannot say which cost it.
- **v1.0's fault is stable across suites**: X3 7.4% on v1 (Stage 2) and 7.2% on v2.
- **v1.0's quantisation held where v1.1's did not**: `q4_0` against its float file was 46.0% [42.8, 49.2] on v1;
  `v11` against its own, 41.2% [37.4, 45.1] on v2. On different suites, and not read further.

**The author's decision (9 December 2026).** The fine-tuning experiments end here. v1.0's Q4_0 file
(`ko-suda-s1-full-Q4_0.gguf`, 720,425,632 bytes, sha256 beginning `15cffc055a1741b6`), chosen by Stage 2, is the
release; no further patch is trained. Its known faults are disclosed with it: claims about the user that the
user never made in about 7% of replies (`release/model_card.md`).
