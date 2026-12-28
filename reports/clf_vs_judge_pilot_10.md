# Pass-3 classifier vs LLM judge on our runs

Classifier `models/structure_clf_tfidf`; runs `*pilot_10*`; gold labels from `subsets/pilot_10`.
Same pass-2 facets for both: only the pass-3 decision differs. O is identical by construction.

Same action label: **43/59** (72.9%)

| Tutor | Prompt | n | with facets | same label | S judge | S clf | R judge | R clf |
|---|---|---|---|---|---|---|---|---|
| glm | plain | 10 | 10 | 5 | 0.80 | 0.80 | 0.60 | 0.60 |
| llama3.2-3b-ollama | plain | 10 | 9 | 7 | 0.40 | 0.40 | 0.40 | 0.40 |
| qwen2.5-3b-ollama | plain | 10 | 10 | 5 | 0.40 | 0.60 | 0.40 | 0.20 |
| glm | scaffolding_rigor | 10 | 10 | 8 | 0.20 | 0.20 | 0.60 | 0.60 |
| llama3.2-3b-ollama | scaffolding_rigor | 10 | 10 | 9 | 0.20 | 0.20 | 0.40 | 0.40 |
| qwen2.5-3b-ollama | scaffolding_rigor | 10 | 10 | 9 | 0.60 | 0.60 | 0.20 | 0.20 |

Confusion (rows: judge, columns: classifier):

| judge \ clf | scaffolding | rigor | both | neither |
|---|---|---|---|---|
| scaffolding | 17 | 0 | 0 | 0 |
| rigor | 1 | 6 | 2 | 0 |
| both | 8 | 3 | 17 | 0 |
| neither | 1 | 0 | 1 | 3 |
