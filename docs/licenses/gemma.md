# Licence audit: Gemma 3 (the student's weights)

Gemma 3 is released under the **Gemma Terms of Use**, not under Apache-2.0 (Gemma 4 is; it is used here only as
the teacher and judge). The author accepted these terms for ko-suda on 6 December 2026. This file is a working
checklist written by the assistant, not legal advice: the terms themselves govern.

What follows is *reported* from `ai.google.dev/gemma/terms` ("Last modified: April 1, 2026"; a stored copy
retrieved 27 October 2026 was read on 6 December 2026). Stage 0 archives the page as served on the day of the
run, with its hash, next to the model cards at their pinned commits (`RUN/license/`, gate L); if its "Last
modified" date is later than 1 April 2026, this checklist is read again against it.

## Does it cover what ko-suda does

| Question | Reading |
|---|---|
| Is Gemma 3 under these terms | Yes: the Appendix lists Gemma 3. Gemma 4 has its own licence. |
| May a fine-tuned, quantised copy be shipped in a free app | Yes, as a "Model Derivative" that is "Distributed", under the conditions of Section 3.1 below. |
| Who owns the outputs | Google claims no rights in outputs; the app and its users are responsible for them (Section 3.3). |
| Does training on the teacher's outputs bind the student | Not through these terms: the teacher is Gemma 4. A model trained on Gemma 3's own outputs to behave like it would be a Model Derivative (Section 1.1(e)). |

## What the app must carry (Section 3.1)

- [ ] The use restrictions of Section 3.2 (the Prohibited Use Policy, and applicable law) as an enforceable
      provision of the app's own terms of use, and a notice to users that they apply.
- [ ] A copy of the Gemma Terms of Use for every recipient (a licences screen, and the file in the bundle).
- [ ] A notice that the model files were modified (fine-tuned and quantised by SLING AI).
- [ ] A "Notice" text file with the sentence the terms prescribe, naming the terms' address
      (`NOTICE` in this repository carries it for the day weights are distributed).

## What to keep in mind

- Section 3.2 lets Google restrict, remotely or otherwise, usage it reasonably believes violates the terms. An
  offline app gives it no remote path; the clause still stands.
- Google may terminate for breach; on termination every copy of Gemma and of its derivatives is deleted and
  distribution stops (Section 4.5).
- Governing law: California; courts of Santa Clara County (Section 4.6).
- No right to Google's trademarks: the app does not present itself as a Google product.
- The Prohibited Use Policy is archived by Stage 0 with the terms; the app's guardrail and its terms of use are
  where it is met.

## Pinned sources (filled by Stage 0's run)

| | Repository | Commit | Model card sha256 |
|---|---|---|---|
| float | google/gemma-3-1b-it | -- | -- |
| QAT, unquantised | google/gemma-3-1b-it-qat-q4_0-unquantized | -- | -- |
| QAT, GGUF | google/gemma-3-1b-it-qat-q4_0-gguf | -- | -- |

| Page | sha256 | Last modified | Retrieved |
|---|---|---|---|
| ai.google.dev/gemma/terms | -- | -- | -- |
| ai.google.dev/gemma/prohibited_use_policy | -- | -- | -- |
