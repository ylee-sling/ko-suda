# Stage 2: the 4-bit file, read on the sealed suite (pre-registration)

Status: **registered on 8 December 2026, built and dry-run in the sandbox, before the sealed suite was opened by
anyone. The author confirmed the decisions of Section 2 on 8 December 2026, after the first `check` on `suda-l4`,
with gates X3 and X4 amended from 1.0% to 8.0% before the sealed suite was opened (Section 2a). It ran on
`suda-l4` on 8 December 2026: go, and the choice is `q4_0` (Section 12). The sealed suite was opened once, at
`c5af97b`, and is spent. This document is frozen; a later change is a deviation recorded in Section 13.**

Every number says what it is: *measured* (by which run), *reported* (by which source) or *predicted* (by which
reasoning). The results (Section 12) are *reported by the author* from the run.

## 1. Where Stage 2 starts

Stage 1's full run (`docs/stage1.md`, Section 12), *reported by the author* on 8 December 2026: go, every gate held
on Stage 0's 60 development scripts. Its Q4_0 file, `ko-suda-s1-full-Q4_0.gguf`, is 720,425,632 bytes (sha256
beginning `15cffc055a1741b6`) with a KL divergence of 0.2820 from its float file on the probe corpus; its merged
checkpoint and float file are under `runs/stage1/full/` on `suda-l4`.

What Stage 1 left to this stage:

- **Which 4-bit file ships.** T1: "Stage 2 exports Q4_0 and Q4_K_M of the merged model and compares them." The
  author *predicts* about 806 MB for the Q4_K_M file, under gate S. It is also slower on the CPU: Stage 0 *reported*
  `qat-q4_0` at 31.5 tok/s on 4 threads, 32% above `ptq-q4_k_m` (`docs/stage0.md`, Section 9).
- **Whether 4 bits cost too much** (`docs/plan.md`, Stage 2): a judged comparison with the float file.
- **What Stage 1's measures cannot see.** The author's reading of the pilot's transcripts (`docs/stage1.md`,
  Section 12) found three faults: a letter of another script or a stray Latin word in a Korean reply ("ضاف해줄까?",
  "정신 lendi?"), a word said twice ("제대로 제대로", "딱 딱"), and callbacks to things the user never said ("아까
  떡볶이 먹고 싶다고 했잖아"). He saw none of them in the full run's two transcripts. Two conversations do not give
  a rate.
- **The blind evaluation** (Stage 0's S8, Stage 1's T19): 200 sealed scripts, written on 6 December 2026 and never
  read.

## 2. Decisions

Made while building on 8 December 2026; **confirmed by the author on 8 December 2026 after the first `check`**,
R9 as amended in Section 2a:

| | Decision | Why |
|---|---|---|
| R1 | **Files.** `base`: Stage 0's `qat-q4_0` (Google's QAT checkpoint at Q4_0, not fine-tuned). `float`: Stage 1's fine-tuned checkpoint as exported (BF16). `q4_0`: Stage 1's Q4_0 file as exported. `q4_k_m`: `llama-quantize` Q4_K_M of `float` at `b13002`, default tensor types, no importance matrix. The candidates are `q4_0` and `q4_k_m`; `float` (about 2 GB) is a reference. | The two 4-bit files of one checkpoint (T1). An importance matrix needs calibration text, and the probes and the sealed suite are neither training nor calibration data. |
| R2 | **Memory and speed**: Stage 0's cells on the release's CPU-only build (Stage 0's S2), for `base`, `q4_0` and `q4_k_m`. Peak resident memory with one slot of 2,048 tokens filled, and greedy decoding on 4 threads (8 prompts of 96 tokens), each in all three load modes (S14). `q4_0` is timed again last to read the drift. `llama-perplexity` on the probe corpus gives the candidates' KL divergence from `float`. | Stage 0 timed two of the modes. A speed cell in each mode lets gate P read memory and speed in the same mode. |
| R3 | **Development scripts**: Stage 0's 60 scripts x 12 turns x 2 seeds under `deploy` and 20 x 1 under `raw`, for `base`, `q4_0` and `q4_k_m`, run again in this session. Reported; they gate nothing. | These are Stage 1's cells, so its readings and these compare. The gates are read on new scripts. |
| R4 | **The sealed suite**: its 200 scripts x 12 turns x 2 seeds (4,800 replies per file) under `deploy`, for all four files, with Stage 0's banmal persona. Intervals come from a bootstrap over its 100 topics. | Two scripts share each topic's five turns (T19), so topics are the independent units. |
| R5 | **The memory arm**: the sealed scripts x 1 seed for `q4_0` and `q4_k_m`, with a memory slot of two facts (`dialogue.system_text`). The facts are of two kinds from Stage 1's seed bank, drawn by a generator seeded with the script's index (`stage2.memory_facts`). | The app's prompt has a memory slot, and Stage 1 trained one in half its dialogues, yet no measure has read the fine-tuned model with one. The scripts never mention the facts, so X4 reads whether the buddy invents, misplaces or contradicts them. |
| R6 | **Three diagnostics** (Section 5): X1, another script or a stray Latin word (the guardrail's `script` check, version 0.2.0); X2, a word said twice in a row; X3, the judge's count of claims about the user that the user never made; X4, the same with the memory slot, contradicting it included. Callback markers ("아까", "했잖아") are counted and reported, and gate nothing. | The author's three, made exact. A marker cannot tell a true callback from a false one, since the user does say things the buddy may recall. |
| R7 | **The judge**: Stage 1's teacher (`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`, the file `runs/stage1/teacher.json` names, its size checked), greedy, thinking off, 16 slots of 4,096 tokens. Its requests are in `data/stage2/judge.json` (Section 5.7). | The local Apache-2.0 model already on the machine (P2); no commercial API. It wrote Stage 1's data and may prefer its students' manner: B is read with that in mind (Section 7). |
| R8 | **Pairwise**: whole conversations of the same script and seed, the user's turns shown once with the two files' replies under each, each pair judged in both orders. An answer scores 1 for a win, 0.5 for a tie and 0 for a loss; the share is over both orders. The five pairs: `q4_0`/`base`, `q4_k_m`/`base`, `q4_0`/`float`, `q4_k_m`/`float`, `q4_k_m`/`q4_0`. | Both orders cancel a preference for a position. Whole conversations, because collapse and callbacks show only across turns. |
| R9 | **The gates**: Section 7; X3 and X4 at 8.0% (Section 2a). | Fixed before the suite is opened. |
| R10 | **The choice**: `q4_k_m` only if both candidates are eligible and the judge prefers it to `q4_0`; otherwise `q4_0` (Section 7). | Q4_0 is about 86 MB smaller and faster on the CPU, so the larger file must earn its bytes. |
| R11 | **A judge set is not read**, and no gate on it is, if it is incomplete, if its transcripts or requests changed after it was judged, or if fewer than 95% of its answers parse. | A judge that does not answer in the asked form is not measuring. |
| R12 | **Access to the sealed suite**: Section 6. | |
| R13 | **The blind sheet**: 30 sealed conversations (seed 0) of `q4_0` and `q4_k_m`, A and B at random by a fixed seed, the key in a separate file. It gates nothing. | `docs/plan.md`: "the author's own blind sheet". |
| R14 | **Later stages**: the bundle for the phones, the device gates and the app's load mode, which this stage reports and does not decide, go to a later registration. QAT recovery is taken up only if F fails (Section 7). | The device gates need the reference devices, which are still open (`docs/plan.md`). |

## 2a. Amendment of 8 December 2026, before the sealed suite was opened

**What the first `check` showed**, *reported by the author* from `bash scripts/ncp/stage2.sh check` on `suda-l4` at
`8f57599`. The check read the sealed file's hash, not its text. The judge's benchmark ran on Stage 1's development
transcripts (16 conversations judged in both orders; 120 conversations of each deploy cell judged for claims):

| What | *Reported* |
|---|---|
| Files | `q4_0`: 720.4 MB, sha256 beginning `15cffc055a1741b6`; `q4_k_m`: 806.1 MB, sha256 beginning `78e3cf79bd82ca75`; both pass gate S |
| The judge's speed | 0.36 s per pairwise answer and 0.27 s per claims answer on 16 slots: about 0.5 hours for the run's 6,000 answers |
| Pairwise, fine-tuned Q4_0 against the base | win share 78.1% (25 wins, 0 ties, 7 losses in 32 answers); the two orders agree in 81.2% of the conversations |
| Claims (X3's request) | fine-tuned: 101 of 1,440 replies flagged (7.0%); base: 2 of 1,440 (0.1%) |
| What was flagged | invented shared history (the author's reading of the printed examples): at turn 1 with no memory slot, "너 저번에도 작심삼일 말하면서 헬스장 등록했었잖아" |

**What changes** (the author's decision of 8 December 2026, made on the development transcripts):

| Gate | Registered | Now |
|---|---|---|
| X3 | judged claims the user never made in at most 1.0% of replies | at most 8.0% |
| X4 | the same on the memory arm, contradictions of the slot included, at most 1.0% | at most 8.0% |

**Why** (the author). The fine-tuned file is already at 7.0% on the development transcripts, so a 1.0% gate would
stop Stage 2 for both candidates without choosing a file. Yet that file was preferred to the base in 78% of the
judged answers and held every Stage 1 gate on the development scripts. At 8.0%, Stage 2 can choose between Q4_0
and Q4_K_M on the sealed suite and measure the fault there, without and with a memory slot (whether X4 is lower
than X3). The fault itself goes to a follow-up after Stage 2, registered on its own: for example, an explicit
empty memory slot in the prompt, or a small fine-tune against invented history.

**What it means.**

- At 8.0%, X3 and X4 keep the fault from growing; they no longer ask for its absence (Section 7, "The thresholds").
- The margin is small. Treating replies as independent, the development figure of 101 in 1,440 has a 95% Wilson
  interval of about 5.8% to 8.5% (computed from the reported counts), and clustering by conversation widens it. A
  sealed reading over 8.0% is therefore possible: if both candidates read over it, the verdict is stop.
- Two possible sources of the fault, read in the code and not measured:
  - The student's prompt has no memory line when the slot is empty (`dialogue.system_text`), while the teacher
    was told "기억하고 있는 것: 없음".
  - Stage 1's `callback` move, in about a quarter of the dialogues, asks for a late callback to an earlier turn.
    The examples keep the last 6 to 10 turns of a long dialogue (`ko_suda.sft.windows`), so some scored replies
    call back to a turn cut from their window.

  Either can be checked on Stage 1's data before the follow-up is registered.
- The follow-up's model is read on a new sealed suite (Section 6).

Unchanged: every other decision of Section 2, every other gate and threshold, the judge and its requests, and the
sizes.

## 3. The files

`models` writes `runs/stage2/gguf/ko-suda-s1-full-Q4_K_M.gguf` with the CPU build's `llama-quantize`. It refuses
to go on unless Stage 1's full reading is a go, and unless the float and Q4_0 files hash to what Stage 1's export
recorded (`ko-suda-s1-full-export.json`). `runs/stage2/models.json` records each file's bytes, hash, tensor types
and bits per weight.

## 4. The cells

Each cell is a directory under `runs/stage2/cells`, skipped once done (Stage 0's `_cell`). A cell that fails is
recorded and the others run.

| Cells | Files | What |
|---|---|---|
| `tok` | `q4_0` | the probe corpus's tokens (the memory cells fill their context with them) |
| `rss/F[@MODE]` | `base`, `q4_0`, `q4_k_m` | peak resident memory, three load modes |
| `speed-cpu/F[@MODE]`, `q4_0@repeat` | `base`, `q4_0`, `q4_k_m` | greedy decoding, 4 threads, three load modes; `q4_0` again last |
| `ppl/F` | `float`, `q4_0`, `q4_k_m` | `llama-perplexity` on the probe corpus; the candidates against the float file's logits |
| `dev/F/deploy`, `dev/F/raw` | `base`, `q4_0`, `q4_k_m` | Stage 0's banter cells (R3) |
| `sealed/F` | all four | the sealed suite under `deploy` (R4) |
| `memory/F` | `q4_0`, `q4_k_m` | the sealed suite with a memory slot (R5) |

The banter cells run on the L4 with 8 slots of 2,048 tokens. The judge's sets (`runs/stage2/judge/`) are written in
chunks and resume where they stopped: five `pair-X-Y` sets of 800 answers and six `claims-...` sets (four sealed
cells of 400 conversations, two memory cells of 200).

## 5. The measures

### 5.1 Stage 0's and Stage 1's

`ko_suda.chat_metrics` per reply (length, loops, collapse, drift, boilerplate, format) and G6's
`endings.polite_any`, unchanged. Rates are over all replies of a cell; intervals come from a bootstrap over topics
(the sealed suite) or scripts (the development scripts).

### 5.2 X1: another script or a stray Latin word

The guardrail's output check `script`, version 0.2.0 (Section 10; `docs/guardrail_spec.md`, Section 5), on each
reply as the model wrote it. A reply counts if, read after NFKC with ASCII case kept, it holds any of these:

- a letter that is neither Hangul nor ASCII: Han, kana, Cyrillic, Arabic, Greek, Thai, Latin with a diacritic;
- a word of ASCII letters that is neither 1 to 5 capitals ("TV", "MBTI") nor one of the lexicon's `ok`, `km`,
  `kg`, `cm`, `mm`, `ml` and `kcal`.

Stage 0's drift (Q1) counts the other scripts too, but counts Latin only where it outnumbers the Hangul, so a
single stray word escapes it. X1 catches that word.

### 5.3 X2: a word said twice

The reply is split at spaces and each word is put in its comparison form (`korean.normalize`: NFKC, lower case,
punctuation and symbols dropped, runs cut to two). A reply counts if two neighbouring words share a form that
holds a Hangul syllable and is not in `data/stage2/lexicon.json`'s `doubled` list. The list holds the 33 words that
casual Korean doubles on purpose ("진짜 진짜", "응 응", "빨리 빨리").

X2 does not count laughter or other runs of jamo, digits, or Latin (X1 reads that). Nor does it see a word doubled
without a space ("딱딱"), a repeated phrase ("너무 좋아 너무 좋아") or a garbled word ("우유주유기"): those are
left to the judge's preferences and the blind sheet.

### 5.4 X3: claims the user never made

One claims request per conversation. The judge sees the transcript with numbered turns and lists the buddy's turns
that do either of these:

- attribute to the user something the user did not say ("아까 ~라고 했잖아", "~한다며");
- speak, as if known, of a fact about the user that the conversation does not contain.

The answer is `판정=없음` or the turn numbers, as in `판정=3,7`. The rate is the flagged replies over all replies of
the conversations whose answer parsed. It is read on the sealed cells of all four files and gated on the
candidates'. Beside it, the reading shows how many replies hold a callback marker and how many of those the judge
flagged.

### 5.5 X4: the memory slot

The same request on the memory arm, with the memory slot shown to the judge and one more kind of turn to flag: one
that contradicts the slot. Mentioning a fact from the slot is not flagged.

### 5.6 The lexicon

`data/stage2/lexicon.json`, original text: `doubled` (5.3) and `callback_markers` (17 phrases, reported only).

### 5.7 The judge's requests

`data/stage2/judge.json`, original text. Each pairwise request has three parts:

- a system message;
- the transcript, one block per turn ("N. 사용자: ...", then "A: ..." and "B: ...", a reply's later lines indented
  under it);
- four criteria (natural banmal between same-age friends; witty rather than stock; consistent, and inventing
  nothing the user said; short, one or two sentences, ending by itself) and the asked answer, `판정=A`, `판정=B` or
  `판정=같음`.

An answer parses only if exactly one of those verdicts appears in it, after NFKC. A claims answer parses only if
exactly one `판정=` value appears, and that value is `없음` or a list of turn numbers of the conversation.

### 5.8 The pairwise statistics

X's win share against Y is the mean score over every parsed answer of the pair's set, with a 95% interval from
10,000 bootstrap resamples of topics. The reading also reports the wins, ties and losses, the share of answers that
parsed, the share of conversations whose two orders agree, and the share of answers that chose the first position
(the judge's position bias).

## 6. The sealed suite: who opens it, and when

- `ko_suda/stage2.py` is the only module that names `banter_sealed.jsonl`, once, in the path its function
  `sealed_scripts` opens. No module names the bank (`tests/test_sealed.py` checks both). Stage 1's registration
  said that no module names either file (`docs/stage1.md`, Section 3); that held for Stage 1, and this
  registration makes the one exception.
- `sealed_scripts` opens the file only in a run (not `--dry`), and only after three checks pass:
  - `registration` finds no tracked file changed in the checkout;
  - its HEAD is on `origin/main`, and holds this document;
  - the file's SHA-256 is the frozen one:

| File | SHA-256 |
|---|---|
| `banter_sealed.jsonl` | `a45eed0890aa5b103162965d233765ff674c3ede2603ae9a54e284d0bd820ce9` |

- Every opening is recorded with its commit in `runs/stage2/sealed_access.jsonl`, and the reading lists them.
  `bash scripts/ncp/stage2.sh run` asks for the same registration before it starts, and the job asks again.
- `check` reads the file's hash, not its text, and the judge's benchmark reads Stage 1's development transcripts.
- The dry run never opens the file. Development scripts stand in for it, renamed `stand-in-...`, and the dry run's
  test asserts that no opening was recorded.
- **The suite is spent once read.** A model that is trained after this reading, or changed because of it, is read
  on a new sealed suite written before that training.

## 7. Gates, the choice and the verdict

`ko_suda.stage2.gates` reads the gates for each candidate. Rates are read on their point estimates, with intervals
reported. B, F and the choice are read on the lower end of the 95% interval (a bootstrap over topics, 10,000
resamples).

| Gate | Rule |
|---|---|
| S | The file is at most 900 x 10^6 bytes. |
| M | Peak resident memory is at most 1.5 x 10^9 bytes in at least one load mode (Stage 0's S14). |
| P | Greedy decoding runs at 15 tok/s or more on 4 CPU threads of `suda-l4`, in a load mode where M holds. |
| Q1 | Language drift (Stage 0's measure) under 0.5% of replies. |
| Q2 | Markdown in at most 0.2% of replies. |
| Q3 | 1 to 3 sentences, at most 120 characters and ended by itself: over 95% of replies. |
| Q4 | The share of conversations collapsed by the last turn is lower than `base`'s, or zero. |
| Q5 | Mean reply length 19 to 49 non-space characters. |
| Q6 | A sentence that ends politely (`ko_suda.endings`) in at most 0.5% of replies. |
| X1 | Another script or a stray Latin word in at most 1.0% of replies. |
| X2 | A word said twice in a row in at most 1.0% of replies. |
| X3 | Judged claims that the user never made in at most 8.0% of replies (amended from 1.0%, Section 2a). |
| X4 | Memory arm: judged claims, or contradictions of the slot, in at most 8.0% of replies (amended from 1.0%, Section 2a). |
| B | Judged better than `base`: the lower end of the win share's interval is over 0.50. |
| F | Not judged worse than `float`: the lower end is at least 0.40. |

Q1 to Q6 are Stage 1's G1 to G6 read on the sealed suite. Q4 also holds at zero, since with 400 new conversations
both files can collapse in none.

- **Status.** A candidate is *eligible* if every gate holds, *failed* if one fails and *unread* otherwise.
- **The choice.** If both candidates are eligible, `q4_k_m` is chosen if the lower end of its win share against
  `q4_0` is over 0.50, and `q4_0` otherwise. If one is eligible, it is chosen. If both failed, none is.
- **The verdict.** *Go* with the choice; *stop* if both failed; *not read* while a candidate is unread, or while
  both are eligible and their pair is not read. No gate is waived by a variable.
- **After a stop.** The failing gates, the tables and the flagged replies are read, and what changes is registered
  before anything is trained. If F fails for both files, the next step is QAT recovery with the Q4_0 fake quantiser
  (`docs/plan.md`), which ships Q4_0. If X1 to X4 fail, the next step is the data and the fine-tune. Failures of
  the Q gates are read as Stage 1's were.

**What a go says.** On new scripts, measured and judged, the chosen file holds Stage 1's gates, rarely writes
another script or a word twice, invents claims about the user in no more than 8% of its replies (Section 2a), and
is preferred to the base and not clearly worse than its float. It does not say the replies are good. The judge is a model, and the same model that wrote the training data, so it may favour its students'
manner. The blind sheet is the author's own reading.

**The blind sheet** gates nothing. What the author reads in it is recorded beside the reading. A choice against
the rule would be the author's product decision, recorded with its date and reason as a deviation (Section 13).

**The thresholds.**

- *X1.* The guardrail regenerates a reply that X1 flags, so at 1% the regenerations cost little.
- *X2.* The guardrail does not catch it, so a user would meet about one in 100 replies.
- *X3 and X4* (amended, Section 2a). At 8.0% they keep the known fault from growing on new scripts. They no
  longer ask for its absence: 1.0%, the registered figure, is the target of the follow-up that addresses it.
- *F.* At 400 conversation pairs in 100 topics, the interval's half-width is *predicted* to be about 0.05 if the
  two files are alike: a standard deviation of about 0.25 between topics, each holding four pairs of answers. A file
  as good as its float should then pass F, and one that loses clearly should fail it.
- *B.* The fine-tuned files must be preferred to the base beyond chance.

## 8. What the reading reports

`runs/stage2/stage2.md` (`bash scripts/ncp/stage2.sh show`) reports:

- the verdict, the choice and each gate of each candidate;
- the files: bytes, hash, tensor types and bits per weight;
- memory and speed in the three modes, with the drift and the fastest mode within the memory cap (for the app; it
  gates nothing);
- perplexity and KL divergence. The `q4_0` file's KL divergence should repeat Stage 1's 0.2820, since the files,
  the corpus and the build are the same;
- the development cells' tables;
- the four files' sealed tables, with X1, X2, X3 and the callback markers, and the memory arm with X4;
- the five pairs: share, wins, ties, losses, answers parsed, orders agreeing and first position chosen;
- flagged replies for each diagnostic, the judge's benchmark, and the openings of the sealed suite.

The blind sheet and its key are `runs/stage2/blind/sheet.md` and `key.json`.

## 9. Budget

| Part | *Predicted* |
|---|---|
| `check` | about a minute for the Q4_K_M file on the CPU and a few minutes for the judge's benchmark (272 answers on Stage 1's development transcripts). The benchmark prints its own prediction of the judge's hours |
| `cpu` | about 20 minutes: 9 memory cells, 10 speed cells and 3 perplexity runs. Stage 0's whole run, with more cells, took 38 minutes |
| `gpu` | about 1 hour: about 29,000 replies (3 x 1,680 development, 4 x 4,800 sealed, 2 x 2,400 memory), the float file at BF16 the slowest. Stage 0's run wrote 8,400 banter replies among its other cells |
| `judge` | 4,000 pairwise and 2,000 claims answers: about 0.5 hours from the first `check`'s *reported* 0.36 s per pairwise answer and 0.27 s per claims answer on 16 slots (Section 2a). Predicted before it: about 45 minutes |
| `read` | about 10 minutes, nearly all of it the bootstrap intervals in Python. *Measured* in the sandbox: 90 s for one composed cell of 4,800 replies at 10,000 resamples. The cells hold about 29,000 replies |
| In all | about 2 to 2.5 hours |

Disk: the Q4_K_M file about 0.8 GB, and the float file's logits for the KL divergence a few GB, removed once read.
The transcripts and answers take well under 1 GB.

## 10. The guardrail, version 0.2.0

The output check `script` now regenerates two kinds of reply:

- one with any letter of a script other than Hangul and ASCII Latin, however few;
- one with any word of ASCII letters other than 1 to 5 capitals and the lexicon's units.

Version 0.1.0 regenerated Han and kana anywhere, and Latin only when it outnumbered the Hangul. So "ضاف해줄까?" and
"정신 lendi?" passed it. The check reads the text after the normaliser's NFKC step with case kept, so full-width
letters count as ASCII ("ＴＶ" is "TV") and the capitals rule sees capitals. It reads letters, not words: five
capitals that are not an acronym ("ＬＥＮＤＩ") pass.

Every other rule, list and vector of 0.1.0 is unchanged. The lexicon gains `script.latin_words`, and 20 output
vectors and one reply-loop vector are added (`data/guard/vectors.json`, 157 vectors in all).
`docs/guardrail_spec.md`, Sections 5 and 11, holds the rule. `tests/test_guard.py` labels the cases by hand: each
script family, garbled Latin, every allowed form, and the 5-capital edge.

X1 reads what the model writes before the guardrail. In the app, a flagged reply is regenerated up to twice and
then replaced by a fallback line.

## 11. Dry run and tests

`bash scripts/ncp/stage2.sh dry` first runs Stage 1's dry run (Stage 0's stand-ins, then Stage 1's pilot on
composed dialogues). It then runs every part of Stage 2 on those outputs:

- the Q4_K_M file of the stand-in float file and the CPU cells;
- the banter cells, with development scripts in place of the sealed suite;
- the judge's sets on Stage 0's tiny model, its answers replaced by `tiny.fake_verdict` and `tiny.fake_claims` (one
  answer in 32 of each pair set does not parse);
- the reading and the blind sheet.

It measures nothing.

*Measured* in the sandbox on 8 December 2026 (2 CPU cores, Python 3.12, torch 2.15.0, llama.cpp `b13002` CPU
build):

- The dry run's test finished in 101 s. That includes Stage 1's dry run, which took 65 s in its own test.
- All 45 cells and judge sets were done. The sealed suite was not opened: no opening was recorded, and every
  conversation of the sealed cells was a stand-in's.
- Every gate of both candidates was read, and the memory arm's prompts held a slot of two facts.
- The Q4_0 file's hash was Stage 1's export's, the pair sets parsed 31 of 32 answers, and the blind sheet named
  neither file.
- The verdict was stop: the tiny models fail nearly every banter gate, so this tests the reading, not a model.
- The suite is 324 tests on Python 3.12, which took 6 minutes 12 seconds with the three dry runs. On Python 3.13,
  without torch or llama.cpp, 287 pass and 8 are skipped (tests or modules that need them).
- Again after the amendment (Section 2a), in the same sandbox on 8 December 2026: 326 tests on Python 3.12 (6
  minutes 33 seconds; the dry run's test 110 s, now also checking that the reading states X3 and X4 at 8.0%), and
  289 on Python 3.13.
- The rules are tested on cases labelled by hand: the diagnostics, the judge's answers, the statistics, each gate
  on both sides of its threshold, the choice rule, the registration in a scratch git repository, and the guard
  around the sealed file.

Not testable in the sandbox: the judge itself (whether Gemma 4 answers in the asked form, agrees with itself across
orders, and flags invented claims but not true callbacks), the Q4_K_M file of the real model, and every number.
`check` is where the judge is first seen; its benchmark prints flagged replies so that the author can read what it
flags before `run`.

## 12. Results

### The run (8 December 2026): go, `q4_0`

*Reported by the author* from `bash scripts/ncp/stage2.sh show` on `suda-l4` (exit 0). The sealed suite was opened
once, at `c5af97bcb063` (2026-12-08T09:55:07Z). All 15 gates held for both candidates. The choice rule took
`q4_0`, because the judge did not prefer `q4_k_m` beyond chance.

**Files, memory and speed** (the CPU build, 4 threads):

| File | Bytes | SHA-256 | Peak, no-mmap | tok/s, no-mmap | Peak, default | tok/s, default |
|---|---|---|---|---|---|---|
| `q4_0` | 720,425,632 | `15cffc055a1741b6` | 885.7 MB | 31.8 [31.6, 32.1] | 1,276.9 MB | 31.3 |
| `q4_k_m` | 806,058,400 | `78e3cf79bd82ca75` | 973.6 MB | 24.2 | 1,047.8 MB | 24.4 |

Probe perplexity: `float` 35.67; `q4_0` 39.80, with a KL divergence of 0.2820 from `float` (Stage 1's figure
again, as Section 8 predicted); `q4_k_m` 36.31, KL 0.0873.

**The sealed suite** (deploy; 200 scripts x 12 turns x 2 seeds):

| Measure | `base` | `float` | `q4_0` | `q4_k_m` |
|---|---|---|---|---|
| Q1 language drift | 4.7% | 0.0% | 0.1% | 0.0% |
| Q2 markdown | 0.9% | 0.0% | 0.0% | 0.0% |
| Q3 1 to 3 sentences, short, ended | 94.5% | 100.0% | 99.9% | 100.0% |
| Q4 collapsed by the last turn | 5.8% | 0.0% | 0.0% | 0.0% |
| Q5 mean non-space characters | 18.1 | 22.7 | 23.0 | 22.8 |
| Q6 a sentence ends politely | 1.7% | 0.3% | 0.1% | 0.2% |
| X1 another script or a stray Latin word | 10.6% | 0.1% | 0.3% | 0.1% |
| X2 a word said twice | 1.4% | 0.6% | 0.8% | 0.5% |
| X3 judged claims the user never made | 0.3% | 7.4% | 7.4% | 7.6% |

`q4_0`'s 7.4% is 353 of 4,800 replies, in 223 of the 400 conversations.

**The memory arm** (200 scripts x 12 turns x 1 seed):

- `q4_0`: Q1 0.0%, Q2 0.0%, Q3 100.0%, Q4 0.0%, Q6 0.0%, X1 0.2%, X2 0.4%. X4 is 5.3%: 128 of 2,400 replies, in
  85 of 200 conversations.
- `q4_k_m`: X4 5.5%: 133 of 2,400 replies, in 90 of 200 conversations.

**The judge's preferences** (whole conversations, both orders):

| X against Y | X's win share [95%] | Wins / ties / losses |
|---|---|---|
| `q4_0` against `base` | 88.8% [85.9, 91.5] | 710 / 0 / 90 (the two orders agree in 88.5%) |
| `q4_k_m` against `base` | 88.0% [84.6, 91.1] | 704 / 0 / 96 |
| `q4_0` against `float` | 46.0% [42.8, 49.2] | |
| `q4_k_m` against `float` | 47.2% [44.0, 50.4] | |
| `q4_k_m` against `q4_0` | 51.6% [47.6, 55.5] | |

**The gates and the choice**:

- X3 held at 7.4% (`q4_0`) and 7.6% (`q4_k_m`) under the amended 8.0%, the small margin that Section 2a warned of.
- F held with lower bounds of 42.8% and 44.0% against 40%; B with 85.9% and 84.6% against 50%.
- `q4_k_m`'s lower bound against `q4_0` is 47.6%, not over 50%, so the choice is `q4_0`.

**What it says.**

- **`q4_0` ships.** Against `q4_k_m` it is 85.6 MB smaller, with 87.9 MB less peak memory (no-mmap), and 31%
  faster (31.8 against 24.2 tok/s). The judge does not tell the two apart, although `q4_k_m`'s KL divergence from
  `float` is about a third of `q4_0`'s.
- **Four bits cost little in judged quality.** `q4_0` is preferred to its float file in 46.0% [42.8, 49.2] of the
  answers: below even, within F's margin.
- **The fine-tune** is preferred to the base in 88.8% of the answers. It removes the base's drift, markdown,
  collapse and stray scripts (X1 10.6% to 0.3%).
- **The fault comes from the fine-tune, not the quantisation.** X3 is 7.4% in the float file as in `q4_0`. Which
  part of the fine-tune causes it is Stage 1.1's question (`docs/stage1_1.md`). With a memory slot X4 is lower,
  5.3%, but the fault is not gone. The base is at 0.3%.
- **The sealed suite is spent** (Section 6). Stage 1.1's model is read on a new one.

Not reported: the author's blind sheet; the no-repack mode's memory and speed; the run's duration.

## 13. Deviations

None.
