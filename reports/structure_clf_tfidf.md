# Structure-pass classifier: evaluation

Encoder `tfidf`, classifier `logreg`, 7279 judged replays from `allenai/tutormoments-preview` (benchmark_520, revision `3bb0c104`), 5-fold cross-validation split by session. Time: 60 s.

Reference = the paper's judge (Claude Opus), pass 3 answer.

## Agreement with the paper's judge

| Label | Accuracy | F1 (yes) | Cohen's kappa | Judge says yes | Classifier says yes |
|---|---|---|---|---|---|
| scaffolding | 0.939 | 0.962 | 0.803 | 0.831 | 0.788 |
| rigor | 0.927 | 0.920 | 0.852 | 0.477 | 0.435 |

Final action label (scaffolding / rigor / both / neither) identical: **86.7%**

Confusion (rows: judge, columns: classifier):

| judge \ clf | scaffolding | rigor | both | neither |
|---|---|---|---|---|
| scaffolding | 3384 | 2 | 113 | 70 |
| rigor | 2 | 932 | 52 | 6 |
| both | 404 | 298 | 1770 | 6 |
| neither | 14 | 1 | 0 | 225 |

## Paper metrics recomputed with the classifier's labels

Over-scaffolding comes from pass 2 in both columns, so O is identical by construction.

| Tutor | Prompt | n | S judge | S clf | R judge | R clf | O |
|---|---|---|---|---|---|---|---|
| claude-opus-4-8 | plain | 520 | 0.615 | 0.612 | 0.208 | 0.204 | 0.462 |
| claude-opus-4-8 | scaffolding_rigor | 520 | 0.858 | 0.846 | 0.831 | 0.831 | 0.896 |
| claude-sonnet-4-6 | plain | 520 | 0.573 | 0.565 | 0.085 | 0.081 | 0.437 |
| claude-sonnet-4-6 | scaffolding_rigor | 519 | 0.834 | 0.822 | 0.792 | 0.785 | 0.913 |
| deepseek-ai_DeepSeek-V4-Pro | plain | 520 | 0.485 | 0.488 | 0.088 | 0.081 | 0.379 |
| deepseek-ai_DeepSeek-V4-Pro | scaffolding_rigor | 520 | 0.712 | 0.696 | 0.492 | 0.485 | 0.623 |
| gemini-2.5-pro | plain | 520 | 0.727 | 0.727 | 0.223 | 0.215 | 0.546 |
| gemini-2.5-pro | scaffolding_rigor | 520 | 0.896 | 0.888 | 0.712 | 0.712 | 0.854 |
| gemini-3.5-flash | plain | 520 | 0.723 | 0.727 | 0.158 | 0.146 | 0.598 |
| gemini-3.5-flash | scaffolding_rigor | 520 | 0.885 | 0.881 | 0.646 | 0.642 | 0.817 |
| gpt-5.4-mini-2026-03-17 | plain | 520 | 0.181 | 0.185 | 0.023 | 0.023 | 0.188 |
| gpt-5.4-mini-2026-03-17 | scaffolding_rigor | 520 | 0.738 | 0.727 | 0.404 | 0.396 | 0.598 |
| gpt-5.5-2026-04-23 | plain | 520 | 0.269 | 0.269 | 0.046 | 0.042 | 0.173 |
| gpt-5.5-2026-04-23 | scaffolding_rigor | 520 | 0.773 | 0.765 | 0.531 | 0.531 | 0.665 |

Mean absolute difference: S 0.007, R 0.005 (max S 0.015, max R 0.012).
