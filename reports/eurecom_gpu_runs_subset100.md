# Gemma 4 and Qwen 3.5 on the EURECOM GPUs (subset_100, 4 Dec 2026)

Runs by Pasquale Lisena: tutor `gemma-4-31b-it` and `Qwen3.5-27B` (transformers), student and judge
`glm-5.3-flash` (gateway), 100 moments (50 scaffolding + 50 rigor), `plain` and `scaffolding_rigor`.
Qwen `plain`: 96 moments (4 failed: disk full).

These runs were judged **without the pass-2 parsing fix**: 8–11% of moments per run have
over-scaffolding "facets" that are JSON keys or values ("empty", "True", "[]", "summary"…).
"Official" = the runs' summary.json. "Cleaned" = the same labels with those artifact facets removed
(`scripts/rescore_gpu_runs.py`; gold labels recovered and checked against every summary.json).

| Tutor · prompt | S official | R official | O official | S cleaned [95% CI] | R cleaned [95% CI] | O cleaned [95% CI] |
|---|---|---|---|---|---|---|
| Gemma 4 31B · plain | 0.76 | 0.56 | 0.80 | 0.82 [0.70–0.92] | 0.66 [0.51–0.78] | 0.91 [0.86–0.96] |
| Gemma 4 31B · scaffolding_rigor | 0.74 | 0.82 | 0.89 | 0.88 [0.77–0.96] | 0.86 [0.74–0.96] | 0.98 [0.95–1.00] |
| Qwen 3.5 27B · plain | 0.49 | 0.23 | 0.46 | 0.61 [0.48–0.74] | 0.28 [0.16–0.40] | 0.56 [0.47–0.66] |
| Qwen 3.5 27B · scaffolding_rigor | 0.74 | 0.66 | 0.72 | 0.86 [0.72–0.98] | 0.72 [0.60–0.85] | 0.83 [0.76–0.90] |

CIs: session bootstrap, 2,000 resamples, on the cleaned numbers. Action labels (pass 3) are unchanged;
artifacts in the action facets may still push a few labels to "neither", so cleaned S/R are a lower bound.

Reading: with both large open models, `scaffolding_rigor` improves the metrics, as in the paper.
Gemma: R +0.20 to +0.26, O up, S stable. Qwen 3.5: S, R and O all clearly higher (R 0.28 → 0.72).
Consistent with our 50-moment runs: GLM no worse with `scaffolding_rigor`, the 3B models not helped.

Tokens per replay (mean over the 4 runs): tutor 22.2k in / 0.14–0.34k out · student (GLM) 29.3k in /
0.07–0.16k out · judge (GLM) 4.1k in / 4.1–5.6k out (hidden reasoning included) · taxonomy 0.24k in / 0.1k out.
