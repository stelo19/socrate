# Third tutor prompt and two machine-learning lessons (13–14 Dec 2026)

## Third prompt: `scaffolding_rigor_plus`

File: `prompts/tutor/scaffolding_rigor_plus.txt` (loaded by `run_benchmark.py`; Ai2's code unchanged).
It keeps the scaffold ↔ rigor idea of the paper's `scaffolding_rigor` prompt and adds one rule per failure
seen in our conversations:

| Failure seen | Rule added |
|---|---|
| The tutor explains or computes instead of asking | Smallest help for the next step; never state the answer, the next operation or the key step |
| After a correct answer it just says "good" | Decide first: stuck → small hint; correct or coasting → ask why, check another way, harder problem |
| Long monologues | One to three sentences, one question at a time |
| Wrong arithmetic | Silently check every number before sending |
| Small models write the student's lines | Write only your own message: no labels, turn numbers or transcript formatting |

Run: GLM as tutor, student and judge, on the same 50 moments (`subsets/subset_50`) as the existing
`plain` and `scaffolding_rigor` runs (`reports/comparison_50_plus.md`, from `compare_runs.py`):

| GLM tutor, 50 moments | S [95% CI] | R [95% CI] | O [95% CI] |
|---|---|---|---|
| plain | 0.88 [0.73–1.00] | 0.80 [0.63–0.95] | 0.92 [0.84–0.98] |
| scaffolding_rigor | 0.84 [0.69–0.96] | 0.84 [0.68–0.96] | 1.00 [1.00–1.00] |
| scaffolding_rigor_plus | 0.88 [0.74–1.00] | 0.84 [0.70–0.96] | 0.94 [0.87–1.00] |

CIs: session bootstrap, 2,000 resamples. The differences are 1–3 moments and lie inside the intervals:
on GLM the third prompt scores the same as the paper's prompts. Not yet tested on the 3B models,
Gemma 4 or Qwen 3.5, where `scaffolding_rigor` does not reach GLM's level.

## Two machine-learning lessons (`subsets/ml_demo`)

Two tutoring lessons written by us (no real students), in the dataset's format: about 14 turns of context
cut at a key moment, the student's reference continuation and a persona.

- `ml_demo:synthetic-1` (gold: scaffolding): the student's unpruned decision tree gets 99% on training and
  71% on test, and the student does not understand why.
- `ml_demo:synthetic-2` (gold: rigor): the student computes precision, recall and accuracy correctly and
  has just noticed that accuracy is misleading on imbalanced data.

Run: GLM as tutor, student and judge, with the 3 prompts (`reports/comparison_ml_demo.md`):

| Prompt | S (lesson 1) | R (lesson 2) | O |
|---|---|---|---|
| plain | 0 | 1 | 1 |
| scaffolding_rigor | 0 | 1 | 1 |
| scaffolding_rigor_plus | 1 | 1 | 1 |

One lesson per dimension, so each value is a yes/no on one conversation, not a rate. With plain and
scaffolding_rigor the judge found no over-help in lesson 1 but no scaffolding either. With the third prompt
the tutor scaffolds lesson 1 with a concrete case and guiding questions, and in lesson 2 pushes for rigor,
corrects a confusion between false positives and false negatives with a question, then raises the level
again. Tutor latency (median) with the third prompt: 10 s; with `scaffolding_rigor`: 55 s.
The tutor and judge prompts still say "K-12 math": university courses would need adapted prompts.
