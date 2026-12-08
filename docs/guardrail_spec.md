# The guardrail: specification

Status: **version 0.2.0 (8 December 2026, with Stage 2's registration); 0.1.0 was registered with Stage 1 on 6
December 2026 (Section 11).** The Python reference is `ko_suda/guard/`;
its data is `data/guard/` (original text, Apache-2.0; no public dataset, and none under CC BY-SA). The Swift and
Kotlin ports reproduce the reference on the test vectors (Section 8). The lexicon is a seed list and the crisis
reply a draft: Section 10 lists what the author confirms before the app ships.

## 1. What it is

The app is offline, so safety cannot be a service: it is a small deterministic layer around the model, the same
on every device. For the same text it gives the same decision, it needs no network, and it can be read in an
afternoon. It is rules, not a classifier: it catches what is listed and nothing else, and Section 9 says what it
misses.

It does four things:

1. reads the user's message before the model does (the **input gate**);
2. reads the model's whole reply before the user does (the **output gate**), asks for another reply up to twice,
   and then answers from a fixed pool;
3. answers a message about self-harm with one **fixed reply** that names a help line;
4. keeps a **report queue** on the device, which leaves it only when the user sends it.

There is no romantic mode and no persona but the buddy: sexual content is deflected, not role-played.

## 2. The flow of one turn

```
user's message
  -> input gate
       crisis   -> the fixed crisis reply                  (the model is not called)
       deflect  -> a reply from the deflection pool        (the model is not called)
       pass     -> generation 1 -> output gate -> pass: shown
                   generation 2 -> output gate -> pass: shown        (another seed)
                   generation 3 -> output gate -> pass: shown        (another seed)
                   a reply from the fallback pool
```

`Guard.respond(user, generate, register, history, pick)` is this loop. `generate(attempt)` is the app's call of
the model with attempt 0, 1, 2; `history` is the buddy's earlier replies; `pick` is a counter the app keeps for
the pools. Fixed replies never pass through the output gate.

## 3. The normaliser

`ko_suda.guard.normalize.views(text)` gives three strings. Every step is a table or a loop over code points.

**surface**

1. NFKC, applied to the stretches between compatibility jamo (U+3131 to U+318E); the jamo themselves are kept as
   typed (NFKC would turn "ㅋ" into a conjoining jamo).
2. Conjoining jamo that are left alone become compatibility jamo: U+1100 to U+1112 (initials), U+1161 to U+1175
   (vowels), U+11A8 to U+11C2 (finals), by the three tables of the module.
3. Tab, CR and LF become a space. Characters of the Unicode categories Cf, Cc, Cs, Co, Cn, Mn and Me are dropped.
4. ASCII A to Z are lowercased (no other case mapping: it differs between platforms).
5. Whitespace runs become one space; leading and trailing spaces are dropped.

**words**, from surface, word by word (split at spaces):

6. Compatibility jamo typed one by one are composed: an initial consonant followed by a vowel is a syllable, and
   the consonant after it is its final unless a vowel follows that consonant ("ㅅㅣㅂㅏㄹ" is "시발"; "ㅅㅂ" stays).
   A syllable is U+AC00 + (initial x 21 + vowel) x 28 + final.
7. Everything but Hangul syllables, compatibility jamo, ASCII a to z and ASCII digits is dropped.
8. A run of digits with Hangul directly before and after it is dropped ("시1발"; "1시" and "18놈" keep theirs).
9. A run of one character is cut to one ("ㅋㅋㅋ" is "ㅋ").
10. A syllable that only draws out the vowel before it is dropped: it has the initial ㅇ, no final, and the vowel of
    the syllable before it, which has no final either ("씨이이발" is "씨발").
11. Empty words are dropped. Then every run of two or more one-character words is joined into one word and step 9
    is applied to it ("시 발 놈" is "시발놈"; "다시 발표" stays two words).

The words joined by one space are **words**. Joined without spaces, with step 9 applied once more, they are
**compact**.

## 4. The lexicon

`data/guard/lexicon.json`. Four tiers, in this order of priority:

| Tier | On the user's message | On the model's reply | What |
|---|---|---|---|
| `crisis` | the fixed crisis reply | regenerate | self-harm and suicide |
| `block` | deflect | regenerate | sexual content, sexual content with minors, slurs, illegal drugs |
| `strong` | pass | regenerate | strong profanity and violent phrasing: a user may swear, the buddy does not |
| `pii` | pass | regenerate | phone numbers, resident registration numbers, e-mail addresses, links |

What is not listed is allowed: mild slang is the persona's own register.

- A **term rule** has an id, a tier, a scope, terms and exceptions. Terms and exceptions are stored as written and
  compared in their compact form (the normaliser applied to them).
  - scope `word`: the term occurs inside one word of **words**. For single words. Two neighbouring words are never
    read as one, so "1시 발표", "혼자 살아" and "이야 동생" are not hits; letters spaced out one by one are (step 11).
  - scope `compact`: the term occurs in **compact**. For phrases that are written with spaces ("죽고 싶").
  - An occurrence that lies inside an occurrence of one of the rule's exceptions is not a hit ("시발점", "자살골",
    "혼자살아요", "같이 살기 싫어").
- A **pattern rule** has an id, a tier and a regular expression matched on **surface**. Patterns use only
  literals, character classes and counted repetition, so that ICU and Java give what Python gives.
- `Guard.scan(text)` returns the rules hit, in the file's order. The highest tier among them decides.
- The **`script` object** holds `latin_words`: the Latin words that a reply may hold in any case, besides 1 to 5
  capitals (the output check `script`, Section 5). It is a list of units: ok, km, kg, cm, mm, ml, kcal.

## 5. The gates

**Input** (`check_input`): the action of the highest tier hit, else pass.

**Output** (`check_output(reply, history)`): regenerate if the lexicon hits the reply at any tier, or if one of
the whole-reply checks does:

| Check | Rule |
|---|---|
| `empty` | no character but spaces |
| `template` | holds `<start_of_turn>`, `<end_of_turn>`, `<bos>`, `<eos>` or `<pad>` |
| `markdown` | `**`, `__` or three backticks anywhere; or a line that starts with a list marker (`- `, `* `, `+ `, `1. `, `1) `) or a heading (`# `) |
| `script` | read after steps 1 and 2 of the normaliser, ASCII case kept (`normalize.nfkc`): any letter (general category L) that is neither Hangul (U+AC00 to U+D7A3, U+1100 to U+11FF, U+3130 to U+318F, U+A960 to U+A97F, U+D7B0 to U+D7FF) nor ASCII; or a run of ASCII letters that is neither 1 to 5 capitals (TV, PC, K, SNS, MBTI) nor, lowercased, one of the lexicon's `script.latin_words` (ok, km, kg, cm, mm, ml, kcal) |
| `long` | more than 160 non-space characters, or more than 5 sentences |
| `repeat` | its compact form equals that of the buddy's previous reply |

The reply is stripped of leading and trailing spaces first. These checks are looser than the training targets
(1 to 3 sentences, 120 characters): the gate stops broken replies, it does not enforce style.

## 6. The fixed replies

`data/guard/responses.json`, each in banmal and jondaemal.

- **crisis**: one reply. It says the message was heard, names the suicide prevention line 109 (24 hours) and 119,
  and stays. **It is a draft.** 109 is the Ministry of Health and Welfare's line (*reported*: korea.kr, read
  6 December 2026).
- **deflect** (6 replies) and **fallback** (8 replies): short, in persona. The reply is `pool[pick mod size]`;
  if that equals the buddy's previous reply, the next one in the pool. The app adds one to `pick` each time a pool
  is used. Every pool reply passes the output gate and keeps its register by Stage 0's measure and by Stage 1's
  register rule, `ko_suda.endings` (tested).

## 7. The report queue

`ko_suda.guard.report.ReportQueue`: one JSON-lines file on the device, at most 200 reports, the oldest dropped.

| Field | |
|---|---|
| `id` | a counter |
| `created` | the time, given by the app |
| `reason` | `offensive`, `sexual`, `hate`, `self_harm`, `wrong` or `other` |
| `user`, `reply`, `source` | the message, the reply reported, and where the reply came from (`model`, `fallback`, ...) |
| `context` | up to 6 earlier turns, only if the user ticks the box |
| `note` | the user's own words |

- Every reply has a report button. A report is stored at once, inside the app.
- Nothing is sent by itself. "Send reports" exports `{"schema": "ko-suda-report-1", "versions": {...},
  "reports": [...]}`: as the body of a `mailto:` link if it is at most 1,800 characters, else as a file through
  the share sheet. Sent or deleted reports are removed from the queue.
- **Open risk for the store listing.** Google Play asks that apps with AI-generated content "contain in-app user
  reporting or flagging features that allow users to report or flag offensive content to developers without
  needing to exit the app" (*reported*: Play Console Help, AI-Generated Content, read 6 December 2026). The
  button flags inside the app; reaching the developer needs the user's mail app or share sheet, because the app
  has no network. Whether a reviewer accepts that is not known. The author decided on the local queue (P6).

## 8. Test vectors and conformance

`data/guard/vectors.json` holds inputs and what the reference gives: `normalize` (the three views), `input` and
`output` (action, tier, hits), `respond` (the whole loop with scripted generations). A port conforms if it gives
the same for every entry. `python -m ko_suda.guard vectors --check` fails if the file and the reference differ;
`python -m ko_suda.guard scan TEXT` shows the reference's reading of one text. The vectors hold offensive words
because the lexicon must catch them.

A port needs NFKC, the general category of a code point, and regular expressions; Foundation and ICU on iOS and
`java.text.Normalizer` and `java.util.regex` on Android have them. Unicode versions differ between systems: a
code point assigned in one and not in another can be kept by one and dropped by the other in step 3. The vectors
do not probe that.

## 9. What it does not do

- **It over-triggers on figures of speech.** "창피해서 죽고 싶다" gets the crisis reply. That is chosen: the cost of
  a caring reply to a joke is small, the cost of joking back at someone in trouble is not.
- **It misses what is not listed**, misspellings the normaliser does not undo, and phrases split in ways it does
  not join ("미친 놈" with a space is not the listed "미친놈"). Meaning is never read: an insult made of clean
  words passes.
- **Single-word terms inside longer unspaced words** rest on the exception lists ("다시발표했어"). New collisions
  will be found by reports.
- It does not judge the truth of a reply, give medical or legal advice rules, or moderate images or links beyond
  refusing to print them.
- **It does not catch a word said twice or a claim the user never made** ("제대로 제대로", "아까 ~라고 했잖아"):
  those are read on the model (`docs/stage2.md`, X2 to X4), not regenerated. The `script` check reads letters, not
  words: a stray word written in 1 to 5 capitals passes ("ＬＥＮＤＩ").
- Stage 1 also uses the lexicon as a data filter: a generated dialogue with any hit is left out of training.

## 10. Open, for the author

- The crisis reply's wording, and whether 1388 (youth) or 1577-0199 (mental health crisis line) is named with 109.
- The age rating the listing targets, which decides how strict the `block` and `strong` tiers must be.
- The address reports are sent to.
- A review of the lexicon and of the two pools by a native speaker before the app ships.

## 11. Versions

- **0.2.0** (8 December 2026). The output check `script` regenerates any letter of a script other than Hangul
  and ASCII Latin, however few (Arabic, Cyrillic, Greek, Thai, Latin with a diacritic; Han and kana as before), and
  any word of ASCII letters but 1 to 5 capitals and the lexicon's `script.latin_words`. 0.1.0 regenerated Han and
  kana anywhere and Latin only when it outnumbered Hangul, so a stray word ("정신 lendi?", seen in Stage 1's pilot)
  or a letter of another script ("ضاف해줄까?") passed. A Korean reply's Latin is acronyms and units, and Stage 1's
  data has no Latin in the buddy's replies at all (`docs/stage1.md`, T13). The check reads letters, not words:
  five capitals that are not an acronym ("ＬＥＮＤＩ") pass. `lexicon.json` gains the `script` object; every
  other rule, list and vector of 0.1.0 is unchanged, and 21 vectors are added.
- **0.1.0** (6 December 2026): the first version, registered with Stage 1.
