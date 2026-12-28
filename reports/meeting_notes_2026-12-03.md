# Meeting notes — 3 Dec 2026 (Stefano Longo, Daniele Priola, Pasquale Lisena)

Slides: "Socrate – update 3/12" (14 slides). One line: the plain > scaffolding_rigor reversal of the pilot was a
parsing bug in judge pass 2; with it fixed, GLM agrees with the paper, the 3B models do not, and pass 3 can be a
classifier.

## 1. Requests from 18–19 Nov
All requests assigned to us are done (details: README, PR #1). Pasquale's: Qwen 3.6 and Gemma 4 on all 520 moments,
full fine-tuning on GPU.

## 2. The judge bug (pass 2)
- We ask pass 2 for a `json_object`; when there was nothing to report GLM answered `{"empty": true}` and similar.
  Ai2's `_coerce_facets` turned keys and values into facets ("empty", "True") → fake over-scaffolding → the moment
  fails S/R even with the right label.
- Measured on `logs/judge_raw.jsonl` (`scripts/count_decompose_artifacts.py`): **54 of 736 pass-2 replies (7.3%)**;
  the other 682 were objects holding a list (harmless).
- Fixed in `scripts/run_benchmark.py` (Ai2 code untouched). Worth reporting to Ai2.

## 3. Results on 50 moments (25 scaffolding + 25 rigor), judge with the fix
`reports/comparison_subset_50.md` (95% session-bootstrap intervals). plain → scaffolding_rigor:

| Tutor | S | R | O |
|---|---|---|---|
| GLM | 0.88 → 0.84 | 0.80 → 0.84 | 0.92 → 1.00 |
| Llama 3.2 3B | 0.36 → 0.52 | 0.32 → 0.24 | 0.44 → 0.48 |
| Qwen2.5 3B | 0.40 → 0.12 | 0.16 → 0.04 | 0.54 → 0.30 |

- GLM: the reversal is gone (R and O up, S −0.04 inside its interval [0.69–0.96]) → agrees with the paper.
- Llama: mixed (more scaffolding, less rigor); intervals overlap.
- Qwen: real drop (S [0.19–0.61] → [0.00–0.24]). From the conversations: the long prompt makes 3B models explain and
  compute instead of asking; Qwen copies the transcript format and once looped until Ollama stopped it.

## 4. Pass-3 classifier
- On the paper's 7,279 replays: TF-IDF + logreg best, 86.7% same label, |ΔS|, |ΔR| ≤ 0.015 on Table 8
  (`reports/structure_clf_comparison.md`).
- On our runs (GLM as judge, same facets, `reports/clf_vs_judge_subset_50.md`): 78% same label; S almost identical,
  R up to −0.08 (GLM "both" → classifier "scaffolding"). Conclusions unchanged. Proposal: retrain adding ~360
  GLM-judged replays.
- Fine-tuning: the 5-instance smoke test found a bug with the new `sentence-transformers` (fixed); the full run
  (`--finetune-epochs 3`) needs a GPU.

## 5. Limits
Metrics score the move, not correctness (wrong math can pass); silence can look like rigor when the simulated student
solves alone; once the judge blamed the model for the human tutor's turn before the cut; GLM is tutor, student and
judge (possible self-preference bias).

## 6. For Pasquale (README §4b, §7)
Branch of PR #1 until merged; own gateway key; `vllm serve` Qwen 3.6 (port 8002) and Gemma 4 (port 8003); 2,080 replays
≈ 80M gateway tokens; the qwen3.6 / gemma4 config entries are untested live (check served names).

## 7. Questions / decisions
Merge PR #1? · Who runs Qwen 3.6 / Gemma 4 (EURECOM GPUs, or us on Colab Pro on a few moments)? · Retrain the
classifier on GLM labels? · A second judge on a subset? · When to move to EURECOM data, ChatGPT key needed?
