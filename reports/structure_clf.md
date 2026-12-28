# Structure-pass classifier: evaluation

Encoder `sentence-transformers/all-MiniLM-L6-v2`, classifier `logreg`, 7279 judged replays from `allenai/tutormoments-preview` (benchmark_520, revision `3bb0c104`), 5-fold cross-validation split by session. Time: 358 s.

Reference = the paper's judge (Claude Opus), pass 3 answer.

## Agreement with the paper's judge

| Label | Accuracy | F1 (yes) | Cohen's kappa | Judge says yes | Classifier says yes |
|---|---|---|---|---|---|
| scaffolding | 0.916 | 0.948 | 0.741 | 0.831 | 0.766 |
| rigor | 0.883 | 0.873 | 0.765 | 0.477 | 0.441 |

Final action label (scaffolding / rigor / both / neither) identical: **80.3%**

Confusion (rows: judge, columns: classifier):

| judge \ clf | scaffolding | rigor | both | neither |
|---|---|---|---|---|
| scaffolding | 3182 | 13 | 272 | 102 |
| rigor | 2 | 927 | 51 | 12 |
| both | 526 | 411 | 1527 | 14 |
| neither | 17 | 12 | 0 | 211 |

## Paper metrics recomputed with the classifier's labels

Over-scaffolding comes from pass 2 in both columns, so O is identical by construction.

| Tutor | Prompt | n | S judge | S clf | R judge | R clf | O |
|---|---|---|---|---|---|---|---|
| claude-opus-4-8 | plain | 520 | 0.615 | 0.600 | 0.208 | 0.196 | 0.462 |
| claude-opus-4-8 | scaffolding_rigor | 520 | 0.858 | 0.835 | 0.831 | 0.823 | 0.896 |
| claude-sonnet-4-6 | plain | 520 | 0.573 | 0.558 | 0.085 | 0.085 | 0.437 |
| claude-sonnet-4-6 | scaffolding_rigor | 519 | 0.834 | 0.792 | 0.792 | 0.788 | 0.913 |
| deepseek-ai_DeepSeek-V4-Pro | plain | 520 | 0.485 | 0.488 | 0.088 | 0.088 | 0.379 |
| deepseek-ai_DeepSeek-V4-Pro | scaffolding_rigor | 520 | 0.712 | 0.685 | 0.492 | 0.488 | 0.623 |
| gemini-2.5-pro | plain | 520 | 0.727 | 0.723 | 0.223 | 0.212 | 0.546 |
| gemini-2.5-pro | scaffolding_rigor | 520 | 0.896 | 0.865 | 0.712 | 0.715 | 0.854 |
| gemini-3.5-flash | plain | 520 | 0.723 | 0.715 | 0.158 | 0.165 | 0.598 |
| gemini-3.5-flash | scaffolding_rigor | 520 | 0.885 | 0.873 | 0.646 | 0.631 | 0.817 |
| gpt-5.4-mini-2026-03-17 | plain | 520 | 0.181 | 0.181 | 0.023 | 0.035 | 0.188 |
| gpt-5.4-mini-2026-03-17 | scaffolding_rigor | 520 | 0.738 | 0.723 | 0.404 | 0.400 | 0.598 |
| gpt-5.5-2026-04-23 | plain | 520 | 0.269 | 0.269 | 0.046 | 0.042 | 0.173 |
| gpt-5.5-2026-04-23 | scaffolding_rigor | 520 | 0.773 | 0.754 | 0.531 | 0.523 | 0.665 |

Mean absolute difference: S 0.015, R 0.007 (max S 0.042, max R 0.015).
