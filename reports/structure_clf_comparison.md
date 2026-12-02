# Pass-3 classifier: comparison of variants

The judge's pass 3 ("structure") reads the list of tutor actions written by pass 2 and answers
`{"scaffolding": yes/no, "rigor": yes/no}`. `scripts/structure_classifier.py` learns this answer from the
7,279 replays judged by the paper's judge (Claude Opus) in `allenai/tutormoments-preview` (benchmark_520,
revision `3bb0c104`). Evaluation: 5-fold cross-validation, split by session (no session in both train and test).
No API calls. CPU only (no NVIDIA GPU, so the fine-tuned variant was not trained).

Reference = the paper's judge. S and R are recomputed for the 14 tutor × prompt cells of Table 8 with the
classifier's labels instead of the judge's. O does not change: over-scaffolding comes from pass 2.

| Variant | Acc. scaffolding | κ scaffolding | Acc. rigor | κ rigor | Same action label | mean \|ΔS\| | mean \|ΔR\| | max \|ΔS\| / \|ΔR\| | Time |
|---|---|---|---|---|---|---|---|---|---|
| MiniLM + logistic regression | 0.916 | 0.741 | 0.883 | 0.765 | 80.3% | 0.015 | 0.007 | 0.042 / 0.015 | 358 s |
| MiniLM + linear SVM | 0.918 | 0.747 | 0.886 | 0.770 | 80.7% | 0.015 | 0.006 | 0.035 / 0.015 | 329 s |
| MiniLM + MLP | 0.926 | 0.746 | 0.885 | 0.769 | 81.5% | 0.007 | 0.007 | 0.019 / 0.019 | 578 s |
| **TF-IDF + logistic regression** | **0.939** | **0.803** | **0.927** | **0.852** | **86.7%** | **0.007** | **0.005** | **0.015 / 0.012** | **60 s** |
| MiniLM fine-tuned (3 epochs) | – | – | – | – | – | – | – | – | needs GPU |

Base rates: the judge says "scaffolding: yes" in 83.1% of replays and "rigor: yes" in 47.7%.
Main confusion for every variant: replays the judge labels **both** are often predicted as only scaffolding
or only rigor (the classifier says "yes" slightly less often than the judge on both heads).

Per-variant details (confusion matrices, Table 8 recomputed per cell): `reports/structure_clf.md`,
`structure_clf_svm.md`, `structure_clf_mlp.md`, `structure_clf_tfidf.md` (`structure_clf_smoke.md` is the
5-instance smoke test; its numbers are meaningless).

## Conclusions

1. **TF-IDF + logistic regression is the best variant**: highest agreement on both labels (κ 0.80 / 0.85, 86.7%
   identical action labels), smallest change in the paper's metrics, and 6× faster than the Sentence-BERT ones.
   Pass-2 facets are short, formulaic sentences ("The tutor pushes for rigor…"), so word features are enough.
2. **It is good enough to replace pass 3 for benchmark-level numbers**: S and R move by less than 0.015 in every
   cell of Table 8 (mean 0.007 / 0.005), well inside the bootstrap intervals. Per replay it disagrees with the
   judge about 1 time in 8, so it should not be used to label single conversations.
3. Caveat: the classifier imitates the paper's judge (Claude Opus) reading Opus-written facets. In our runs the
   facets come from GLM; a check on our own runs (judge pass 3 vs classifier on the same GLM facets) is the next
   step before switching it on by default. Usage: `STRUCTURE_CLASSIFIER=models/structure_clf_tfidf`.
