# Cost of a full run with GPT-6 (estimate from measured tokens, 13 Dec 2026)

Question (Raphaël Troncy): what would it cost to complete the replication with an OpenAI model
(GPT-6 Astra, Sol or Luna) as tutor or as judge?

Method: only measured data. For each of the 4 GPU runs (`reports/eurecom_gpu_runs_subset100.md`) we take
the tokens per conversation from `summary.json` ("tokens": tutor, scorer = judge, taxonomy) and price a full
run (520 moments × 2 prompts = 1,040 conversations) as if GPT-6 read and wrote as many tokens per
conversation as that run did. The range is the lowest and highest of the 4 runs.
Script: `scripts/estimate_gpt6_cost.py`; editable sheet: `docs/gpt6_cost_estimate.xlsx`.

Prices (USD per 1M tokens, standard tier, [OpenAI pricing](https://developers.openai.com/api/docs/pricing),
read 13 Dec 2026): Astra $8 in / $40 out · Sol $2 / $10 · Luna $0.10 / $0.50. Batch API: half price.

| Run (tutor · prompt) | Tutor read / wrote per conv. | Judge + taxonomy read / wrote per conv. |
|---|---|---|
| Gemma 4 · plain | 21,811 / 149 | 4,263 / 4,128 |
| Gemma 4 · scaffolding_rigor | 22,453 / 137 | 4,232 / 4,190 |
| Qwen 3.5 · plain (96 conv.) | 21,998 / 320 | 4,504 / 5,650 |
| Qwen 3.5 · scaffolding_rigor | 22,594 / 336 | 4,512 / 4,497 |

| GPT-6 used as | Astra | Sol | Luna |
|---|---|---|---|
| Tutor (student and judge stay GLM) | $188–202 | $47–50 | $2–3 |
| Judge + taxonomy | $207–273 | $52–68 | $3 |
| Judge + taxonomy, Batch API | $104–136 | $26–34 | $1–2 |

Notes:
- The judge was GLM-5.3-flash in all 4 runs; its "wrote" includes GLM's hidden reasoning.
- The tutor is priced at full price: it cannot use the Batch API (each turn waits for the student).
  OpenAI's cached-input discount could lower it; not counted.
- These hold if GPT-6 uses as many tokens as the models measured. A pilot on 20 moments × 2 prompts
  (same method: under $11 with Astra, under $3 with Sol) would measure GPT-6's own tokens.
