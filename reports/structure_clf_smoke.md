# Structure-pass classifier: evaluation

Encoder `sentence-transformers/all-MiniLM-L6-v2`, classifier `logreg`, 5 judged replays from `allenai/tutormoments-preview` (benchmark_520, revision `3bb0c104`), 3-fold cross-validation split by session. Time: 56 s.

Reference = the paper's judge (Claude Opus), pass 3 answer.

## Agreement with the paper's judge

| Label | Accuracy | F1 (yes) | Cohen's kappa | Judge says yes | Classifier says yes |
|---|---|---|---|---|---|
| scaffolding | 1.000 | 1.000 | – | 1.000 | 1.000 |
| rigor | 0.800 | 0.000 | 0.000 | 0.200 | 0.000 |

Final action label (scaffolding / rigor / both / neither) identical: **80.0%**

Confusion (rows: judge, columns: classifier):

| judge \ clf | scaffolding | rigor | both | neither |
|---|---|---|---|---|
| scaffolding | 4 | 0 | 0 | 0 |
| rigor | 0 | 0 | 0 | 0 |
| both | 1 | 0 | 0 | 0 |
| neither | 0 | 0 | 0 | 0 |

## Paper metrics recomputed with the classifier's labels

Over-scaffolding comes from pass 2 in both columns, so O is identical by construction.

| Tutor | Prompt | n | S judge | S clf | R judge | R clf | O |
|---|---|---|---|---|---|---|---|
| claude-opus-4-8 | plain | 5 | 0.200 | 0.200 | – | – | 0.200 |
