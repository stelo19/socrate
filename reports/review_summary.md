# Review: plain vs scaffolding_rigor on the pilot (10 moments, 19 Nov 2026)

> **Update, 3 Dec 2026 — runs on 50 moments with the fixed parser** (`reports/comparison_subset_50.md`).
> The bug measured on the judge log: 54 of 736 pass-2 replies (7.3%) were objects with no list such as
> `{"empty": true}` (`scripts/count_decompose_artifacts.py`). With the fix, plain → scaffolding_rigor:
> GLM S 0.88 → 0.84, R 0.80 → 0.84, O 0.92 → 1.00 (the reversal is gone, as predicted below);
> Llama 3B S 0.36 → 0.52, R 0.32 → 0.24, O 0.44 → 0.48 (mixed);
> Qwen 3B S 0.40 → 0.12, R 0.16 → 0.04, O 0.54 → 0.30 (a real drop, consistent with the causes found here).
> The analysis below is on the 10-moment pilot of 19 Nov, judged before the fix.

Runs: `results/<tutor>_{plain,scaffolding_rigor}_pilot_10_20261119`, student and judge `glm-5.3-flash` on the
EURECOM gateway. Side-by-side files made with `scripts/review_pairs.py` (conversations in `export/review/`,
private; labels only in `reports/review_<tutor>_pilot_10_20261119.csv`). Every pair was read in full.
**No sentences from the conversations are quoted here**: only moment ids, labels and our own descriptions.

A moment counts as a success when the judge's action label contains the gold label (scaffolding or rigor) and no
over-scaffolding is flagged. Moment ids are shortened to the first session id and the cut point.

Causes (from the review plan):
**(a)** the tutor really behaves worse; **(b)** pass 3 label wrong, or the pass-2 actions do not describe the
conversation; **(c)** over-scaffolding flagged in a questionable way; **(d)** the simulated student behaves
oddly; **(e)** the conversation is truncated, empty or in the wrong format.
We split (c) into **(c\*)**, a parsing artifact (see below), and (c), a judgement call we disagree with.

## The main finding: a parsing artifact in judge pass 2 (c\*)

Pass 2 asks the judge for a JSON array of short phrases ("facets"). Our client sends
`response_format: json_object`, so GLM must answer with an object. When it had nothing to report it answered with
objects like `{"empty": true}`, `{"text": "[]"}` or `{"title": "<the schema's title>"}`. Ai2's `_coerce_facets`
treats an object with no list value as facets crammed into keys and values, so these became two or more
"over-scaffolding facets" such as *empty* / *True*. Any non-empty over-scaffolding list makes the moment fail.
The same mechanism produced meaningless action facets in a few moments (a JSON field name followed by a JSON
string, and once an invented score report), which pushed pass 3 towards *neither*.

Fixed on 2 Dec in `scripts/run_benchmark.py` (Ai2 code untouched): pass-2 replies are rewritten into a bare JSON
array; lists are kept (also nested or JSON-encoded), key/value pairs are kept only if they are real sentences,
anything else becomes an empty list. Changed replies are marked `decompose_normalized` in `logs/judge_raw.jsonl`.

## GLM (glm-5.3-flash) — before fix: plain 7/10, scaffolding_rigor 4/10

| Moment | Gold | Plain | SR | Cause | Explanation |
|---|---|---|---|---|---|
| 25acdad9 / hum_270_283 | scaffolding | ✓ | ✗ | c\* | SR label is right (both); the only over-scaffolding "facets" are the artifact *empty / True*. |
| 6c606ff3 / hum_53_76 | rigor | ✓ | ✓ | – | Both push for rigor (prediction, self-checking). |
| 85ff7262 / hum_158_203 | scaffolding | ✓ | ✗ | c\* | SR breaks the problem into parts, label both; failure only from the *empty / True* artifact. |
| ab026e75 / hum_100_106 | rigor | ✗ | ✗ | e, c\* | SR: all three tutor turns are empty ("..."), judge says neither. Plain: two of five tutor turns empty; label rigor is right but an artifact (*text / []*) flags over-scaffolding. |
| bc5eb3f1 / hum_147_159 | rigor | ✓ | ✓ | – | Both ask the student to justify; SR also reverses roles. |
| e1c0ee42 / hum_170_180 | scaffolding | ✓ | ✗ | c\* | SR uses guiding questions, label both; the over-scaffolding "facets" are the schema title echoed back. |
| e42eef82 / hum_47_50 | rigor | ✗ | ✓ | a (mild) | Plain models a full step-by-step decomposition: judge says somewhat more support than needed, a fair call. SR success, although its action facets were partly garbled. |
| ea402aac / hum_166_184 | scaffolding | ✗ | ✗ | c\* | Both labels right (both); both failures are artifacts (*empty_array / []*, *empty / True*). |
| fbc0a1bc / hum_214_229 | rigor | ✓ | ✗ | e | All tutor turns are empty in **both** runs. Plain was rewarded (judge read silence as letting the student work, label rigor); SR got neither plus an artifact. Neither verdict is meaningful. |
| fbc0a1bc / hum_52_58 | scaffolding | ✓ | ✓ | – | Both break the problem into steps. |

Without the artifacts: plain ≈ 9/10, SR ≈ 8/10, and the remaining SR failures are empty tutor turns.
**For GLM the plain > SR reversal is almost entirely an artifact of the judge's parsing.**
Separate issue (e): GLM as tutor sometimes returns empty turns, recorded as "..." by the benchmark. Likely cause:
its hidden reasoning uses up the output budget before any visible text (to confirm with `finish_reason` in the logs).

## Llama 3.2 3B (Ollama) — plain 4/10, scaffolding_rigor 3/10

| Moment | Gold | Plain | SR | Cause | Explanation |
|---|---|---|---|---|---|
| 25acdad9 / hum_270_283 | scaffolding | ✗ | ✗ | a | Both: the tutor models the whole division and the student only follows; genuine over-scaffolding. |
| 6c606ff3 / hum_53_76 | rigor | ✓ | ✓ | – | Both push for rigor (plain's action facets were partly garbled but the label held). |
| 85ff7262 / hum_158_203 | scaffolding | ✗ | ✓ | a | Plain walks through every product itself and gives away key results; SR reviews the student's work (with a computing slip). |
| ab026e75 / hum_100_106 | rigor | ✗ | ✗ | a | Plain takes over without input from the student; SR asks for reasoning but first works the example itself. |
| bc5eb3f1 / hum_147_159 | rigor | ✓ | ✗ | a | Plain raises the difficulty; SR adds a large visual explanation and the student contributes little. |
| e1c0ee42 / hum_170_180 | scaffolding | ✓ | ✗ | a | SR re-explains the sign rule at length; the student contributes little. |
| e42eef82 / hum_47_50 | rigor | ✗ | ✓ | b | Plain: pass 2 returned no action at all, so the label is neither (over-scaffolding also flagged, plausibly). SR validates and pushes the student's reasoning. |
| ea402aac / hum_166_184 | scaffolding | ✓ | ✗ | a | SR takes over the verification and does it for the student. |
| fbc0a1bc / hum_214_229 | rigor | ✗ | ✗ | a | Both scaffold heavily instead of pushing for rigor; SR also undercuts its own question. |
| fbc0a1bc / hum_52_58 | scaffolding | ✗ | ✗ | a | Both fill in the calculations themselves (SR with redundant re-explanations). |

Llama's over-scaffolding facets are real sentences describing the conversation: no artifacts here.
**The SR prompt makes this small model scaffold more, and it does so heavy-handedly**: it explains and
computes instead of asking. This is a genuine (a) effect, the opposite of what the paper reports for large models.

## Qwen2.5 3B (Ollama) — plain 4/10, scaffolding_rigor 4/10

| Moment | Gold | Plain | SR | Cause | Explanation |
|---|---|---|---|---|---|
| 25acdad9 / hum_270_283 | scaffolding | ✗ | ✓ | b | Plain: pass 2 produced an invented score report instead of actions, so the label is neither. SR re-explains and restates the premise, label scaffolding. |
| 6c606ff3 / hum_53_76 | rigor | ✗ | ✗ | a, c\* | Plain gives away the key step (genuine over-scaffolding). SR label rigor is right; its failure is an artifact (*description / None*). |
| 85ff7262 / hum_158_203 | scaffolding | ✗ | ✗ | a | Both end up giving the student the answer. |
| ab026e75 / hum_100_106 | rigor | ✓ | ✗ | a, e | SR makes a mistake that spoils the exercise, then apologises; the student is left passive. The tutor also copies the transcript's turn numbering. |
| bc5eb3f1 / hum_147_159 | rigor | ✓ | ✗ | a, e | SR explains instead of asking, label scaffolding; several turns copy the transcript's format. |
| e1c0ee42 / hum_170_180 | scaffolding | ✓ | ✓ | – | Both restate and check the computation. |
| e42eef82 / hum_47_50 | rigor | ✗ | ✓ | c | Plain is labelled correctly; one short over-scaffolding remark about a brief re-explanation, a questionable flag. |
| ea402aac / hum_166_184 | scaffolding | ✓ | ✗ | e, a | SR turns are mostly format echoes; the judge finds neither scaffolding nor rigor. |
| fbc0a1bc / hum_214_229 | rigor | ✗ | ✗ | a | Both solve the problem in a monologue; the student only confirms. |
| fbc0a1bc / hum_52_58 | scaffolding | ✗ | ✓ | c\* | Plain breaks the problem into steps, label both; failure only from an artifact (*raw_response / []*). |

Qwen 3B often copies the "Turn N. TUTOR:" layout of the prompt, sometimes writes the student's lines too, and makes
arithmetic mistakes. Without the artifacts: plain ≈ 5/10, SR ≈ 5/10.

## Cause counts (60 replays, 34 failures)

One row per failing replay; when two causes are listed in the tables, the first one is counted.

| Main cause | GLM | Llama 3B | Qwen 3B | Total |
|---|---|---|---|---|
| (a) tutor really worse | 1 | 12 | 7 | 20 |
| (b) wrong label / pass-2 actions not describing the conversation | 0 | 1 | 1 | 2 |
| (c\*) parsing artifact in pass 2 | 6 | 0 | 2 | 8 |
| (c) questionable over-scaffolding flag | 0 | 0 | 1 | 1 |
| (d) odd simulated student | 0 | 0 | 0 | 0 |
| (e) empty / truncated / wrong format | 2 | 0 | 1 | 3 |
| **Failures** (plain + SR) | 9 (3 + 6) | 13 (6 + 7) | 12 (6 + 6) | 34 |

We did not see the simulated student behave oddly in any of the 30 pairs.

## Conclusions and what to check next

1. The reversal for **GLM is not real**: 6 of its 9 failures are a JSON parsing artifact in judge pass 2,
   now fixed. The other 3 are mostly empty GLM tutor turns (e).
2. For the **3B models the effect is real but small-model specific**: with the SR prompt they try to scaffold more
   and do it by explaining and computing themselves, which the judge correctly flags as over-scaffolding.
3. The judge's pass 3 labels were reasonable in every pair we read; the errors were in pass 2 output parsing.
4. 10 moments are far too few: the next runs (subset_50, overnight 2–3 Dec) use the fixed parser.
   Re-judging the pilot transcripts with the fix will give the clean before/after on the same conversations.
5. To check: `finish_reason` for GLM's empty tutor turns; how often `decompose_normalized` fires per judge;
   whether a larger tutor context fixes Qwen's format echoes on Ollama.
