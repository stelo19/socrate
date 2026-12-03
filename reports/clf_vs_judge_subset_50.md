# Pass-3 classifier vs LLM judge on our runs

Classifier `models/structure_clf_tfidf`; runs `*subset_50*`; gold labels from `subsets/subset_50`.
Same pass-2 facets for both: only the pass-3 decision differs. O is identical by construction.

Same action label: **213/274** (77.7%)

| Tutor | Prompt | n | with facets | same label | S judge | S clf | R judge | R clf |
|---|---|---|---|---|---|---|---|---|
| glm | plain | 50 | 47 | 36 | 0.88 | 0.88 | 0.80 | 0.72 |
| llama3.2-3b-ollama | plain | 50 | 50 | 38 | 0.36 | 0.36 | 0.32 | 0.32 |
| qwen2.5-3b-ollama | plain | 50 | 44 | 39 | 0.40 | 0.40 | 0.16 | 0.16 |
| glm | scaffolding_rigor | 50 | 43 | 33 | 0.84 | 0.80 | 0.84 | 0.76 |
| llama3.2-3b-ollama | scaffolding_rigor | 50 | 45 | 31 | 0.52 | 0.52 | 0.24 | 0.20 |
| qwen2.5-3b-ollama | scaffolding_rigor | 50 | 45 | 36 | 0.12 | 0.12 | 0.04 | 0.04 |

Confusion (rows: judge, columns: classifier):

| judge \ clf | scaffolding | rigor | both | neither |
|---|---|---|---|---|
| scaffolding | 119 | 0 | 3 | 2 |
| rigor | 0 | 19 | 4 | 0 |
| both | 35 | 8 | 60 | 0 |
| neither | 9 | 0 | 0 | 15 |
