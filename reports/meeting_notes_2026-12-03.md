# Meeting notes — 3 Dec 2026 (Stefano Longo, Daniele Priola, Pasquale Lisena)

## 1. Classifier for the judge's pass 3 ([`structure_clf_comparison.md`](structure_clf_comparison.md))
- Trained on the 7,279 replays judged by the paper's judge; 5-fold CV split by session; CPU only, no API calls.
- **Best: TF-IDF + logistic regression** (60 s): accuracy 0.94 / 0.93 and κ 0.80 / 0.85 on scaffolding / rigor,
  same action label as the judge in 86.7% of replays. Sentence-BERT (MiniLM) + logreg / SVM / MLP: 80–82%.
- Table 8 recomputed with its labels: S and R move by 0.007 / 0.005 on average, at most 0.015.
  → Pass 3 can be replaced for benchmark-level numbers (not for labelling single conversations).
- Not done: Sentence-BERT fine-tuning (needs a GPU). Still to check: classifier vs GLM pass 3 on our own runs.

## 2. Why scaffolding_rigor looked worse than plain ([`review_summary.md`](review_summary.md))
- 30 pairs read (3 tutors × 10 moments), 34 failing replays. Main causes: tutor really worse 20,
  **parsing artifact in judge pass 2: 8**, empty/badly formatted conversation 3, wrong pass-2 actions 2,
  questionable flag 1, odd student 0.
- **Bug found and fixed:** forced to answer pass 2 with a JSON object, GLM wrote things like `{"empty": true}`;
  Ai2's parser turned the keys/values into over-scaffolding facets → false failures. Fixed in
  `run_benchmark.py` (Ai2 code untouched). For GLM this explains the reversal: ≈ 9/10 plain vs 8/10 SR once removed.
- Llama 3.2 3B and Qwen2.5 3B: the effect is real. With the SR prompt they scaffold more but by explaining and
  computing themselves → genuine over-scaffolding. Qwen also copies the transcript format and makes math errors.
- GLM as tutor sometimes returns empty turns ("..."): probably reasoning using up the output budget. To check.

## 3. Runs
- Overnight 2–3 Dec, with the fixed parser: GLM, Llama 3.2 3B, Qwen2.5 3B × plain / SR × 50 moments
  (`subsets/subset_50`), plus the pilot transcripts re-judged with the fix (before/after on the same replays).
- Gateway: only `glm-5.3-flash` is served for our key; Qwen 3.6 and Gemma 4 need the EURECOM GPUs.

## 4. What Pasquale needs for Qwen 3.6 / Gemma 4 on all 520 moments (README §4b)
- Clone with `--recursive`, `pip install -r requirements.txt` + `pip install -e ./tutormoments` + `pip install vllm`.
- `.env` with **his own** `EURECOM_API_KEY` / `EURECOM_BASE_URL` (student and judge = GLM on the gateway) and `HF_TOKEN`.
- `vllm serve Qwen/Qwen3.6-27B --port 8002` and `vllm serve google/gemma-4-31B-it --port 8003`
  (≈ 60–70 GB each in 16-bit: 2 GPUs with tensor parallel, or FP8; other names/URLs via `.env`).
- `make_subset.py --n 520 --out subsets/full_520`, then `run_benchmark.py run --tutors qwen3.6 gemma4 ...`
  (resumable), then `compare_runs.py`.
- Size: 2,080 replays ≈ 80M gateway tokens. Start with one tutor and `--modes plain` to measure speed.
  Optional: `STRUCTURE_CLASSIFIER=models/structure_clf_tfidf` to skip the LLM for pass 3.

## 5. Next steps
1. Compare subset_50 results (`compare_runs.py --data_path subsets/subset_50`) and the re-judged pilot.
2. Check classifier vs GLM pass 3 on our runs; if they agree, use it by default.
3. Investigate GLM's empty tutor turns (`finish_reason` in the logs).
4. Qwen 3.6 / Gemma 4 on the 520 moments (Pasquale, EURECOM GPUs).
5. Later: run on EURECOM's own tutoring data.
