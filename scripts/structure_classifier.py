"""A trained classifier that replaces the judge's last LLM pass ("structure").

Why
  The judge makes 4 LLM calls per moment. The last one (pass 3, "structure",
  prompt classify_action.md) only reads the list of atomic tutor actions produced by
  pass 2 and answers {"scaffolding": yes/no, "rigor": yes/no}. That is a plain
  text-classification task, so a small model trained once can do it with no LLM call.

Training data (no API calls, no cost)
  Ai2's benchmark_520 release contains 7,280 judged replays. For each one the paper's
  judge (Claude Opus) wrote the action list (`action_decomposed`) and its pass-3 answer
  (`action_label`: scaffolding / rigor / both / neither). We learn to reproduce that
  answer: input = action list, output = two yes/no labels.

Model
  Sentence-BERT (default sentence-transformers/all-MiniLM-L6-v2) turns the action list
  into a vector; a small classifier (logistic regression, linear SVM or MLP) predicts the
  two labels. Optionally (--finetune-epochs N) the Sentence-BERT weights are fine-tuned
  end to end with a 2-output head (needs a GPU, e.g. Colab).

Evaluation
  5-fold cross-validation split by tutoring SESSION (no session in both train and test),
  so every replay gets an out-of-fold prediction. We report:
    - agreement with the paper's judge on each label and on the final action_label;
    - the paper's Table 8 (S, R, O per tutor x prompt) recomputed with our labels instead
      of the judge's, next to the original values: if they match, the classifier can
      replace pass 3 without changing the benchmark's conclusions.
  The over-scaffolding signal (O, and the "clean" condition in S and R) still comes from
  pass 2, so it is unchanged here.

Usage (repo root, venv active; on Colab see notebooks/structure_classifier_colab.ipynb)
    pip install sentence-transformers scikit-learn
    # smoke test: does the code run? (5 replays, seconds)
    python scripts/structure_classifier.py train --limit 5 --out models/structure_clf_smoke
    # full training + evaluation (all 7,280 replays)
    python scripts/structure_classifier.py train --clf logreg --out models/structure_clf
    # compare classifiers
    python scripts/structure_classifier.py train --clf svm --out models/structure_clf_svm
    python scripts/structure_classifier.py train --clf mlp --out models/structure_clf_mlp
    # fine-tune Sentence-BERT itself (GPU)
    python scripts/structure_classifier.py train --finetune-epochs 3 --out models/structure_clf_ft
    # use it in a benchmark run instead of the LLM's pass 3
    STRUCTURE_CLASSIFIER=models/structure_clf python scripts/run_benchmark.py run ...

Offline test without Hugging Face: --encoder tfidf (TF-IDF features, also a baseline)
and --data-file (a local JSONL with the same fields as benchmark_520).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np

REPO = "allenai/tutormoments-preview"
REVISION = "3bb0c104d65e29facffca7ba864ef10fa22d0e78"  # same pin as the rest of the project
DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
LABELS = ("scaffolding", "rigor", "both", "neither")
YES_NO_TO_LABEL = {("yes", "no"): "scaffolding", ("no", "yes"): "rigor",
                   ("yes", "yes"): "both", ("no", "no"): "neither"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def facets_to_text(facets: list[str]) -> str:
    """The action list as the judge sees it in classify_action.md: one bullet per action."""
    return "\n".join(f"- {f}" for f in facets)


def load_rows(data_file: str | None, revision: str) -> list[dict]:
    """benchmark_520 rows, from Hugging Face (pinned) or from a local JSONL."""
    if data_file:
        with open(data_file, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    from datasets import load_dataset
    return list(load_dataset(REPO, "benchmark_520", revision=revision)["train"])


def load_gold(gold_file: str | None, revision: str) -> dict[str, str]:
    """Teachers' label per moment (scaffolding / rigor), keyed by scenario id."""
    if gold_file:
        with open(gold_file, encoding="utf-8") as fh:
            return {json.loads(l)["id"].split(":", 1)[-1]: json.loads(l)["dimension"]
                    for l in fh if l.strip()}
    from datasets import load_dataset
    moments = load_dataset(REPO, "moments", revision=revision)["train"]
    return {m["id"].split(":", 1)[-1]: m["dimension"] for m in moments}


def build_examples(rows: list[dict]) -> list[dict]:
    """One example per judged replay with a usable pass-3 answer."""
    out, skipped = [], Counter()
    for row in rows:
        anns = (row.get("annotation") or {}).get("annotations") or []
        if not anns:
            skipped["no annotation"] += 1
            continue
        ann = anns[0]
        facets = [f for f in (ann.get("action_decomposed") or []) if str(f).strip()]
        label = ann.get("action_label")
        if not facets:
            skipped["no action facets"] += 1
            continue
        if label not in LABELS:
            skipped[f"label {label!r}"] += 1
            continue
        out.append({
            "text": facets_to_text(facets),
            "facets": facets,
            "label": label,
            "y": [int(label in ("scaffolding", "both")), int(label in ("rigor", "both"))],
            "session": str(row.get("conv_id", "")).rsplit("_", 1)[-1],
            "cell": f"{row.get('tutor_model')}|{row.get('prompt_mode')}",
            "scenario": str(row.get("scenario_id", "")).split(":", 1)[-1],
            "overscaffold": list(ann.get("overscaffold_decomposed") or []),
        })
    print(f"examples: {len(out)}  skipped: {dict(skipped)}")
    print(f"labels: {dict(Counter(e['label'] for e in out))}")
    return out


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

class Encoder:
    """Text -> vector. 'tfidf' needs no download (offline tests, baseline)."""

    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.tfidf = None

    def fit(self, texts):
        if self.name == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=50000)
            self.tfidf.fit(texts)
        return self

    def _st(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.name)
        return self.model

    def _embed(self, texts):
        """Sentence-BERT vectors, cached: cross-validation re-uses them (fast on CPU too)."""
        if not hasattr(self, "_cache"):
            self._cache = {}
        todo = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if todo:
            vecs = self._st().encode(todo, batch_size=128, show_progress_bar=len(todo) > 1000,
                                     normalize_embeddings=True)
            self._cache.update(zip(todo, vecs))
        return np.array([self._cache[t] for t in texts])

    def encode(self, examples: list[dict]) -> np.ndarray:
        texts = [e["text"] for e in examples]
        if self.name == "tfidf":
            return self.tfidf.transform(texts)
        # two views: the whole list, and the mean of its actions
        whole = self._embed(texts)
        flat, owner = [], []
        for i, e in enumerate(examples):
            for f in e["facets"]:
                flat.append(f)
                owner.append(i)
        parts = self._embed(flat)
        mean = np.zeros_like(whole)
        counts = np.zeros(len(examples))
        for vec, i in zip(parts, owner):
            mean[i] += vec
            counts[i] += 1
        mean /= np.maximum(counts, 1)[:, None]
        return np.hstack([whole, mean])


def make_clf(kind: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import LinearSVC
    if kind == "logreg":
        return LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced")
    if kind == "svm":
        return LinearSVC(C=0.5, class_weight="balanced")
    if kind == "mlp":
        return MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, early_stopping=True, random_state=0)
    raise ValueError(f"unknown classifier {kind!r}")


class StructureClassifier:
    """Two independent yes/no heads (scaffolding, rigor), as in classify_action.md."""

    def __init__(self, encoder: str, clf: str):
        self.encoder_name = encoder
        self.clf_kind = clf
        self.encoder = Encoder(encoder)
        self.heads = []

    def fit(self, examples):
        from sklearn.dummy import DummyClassifier
        self.encoder.fit([e["text"] for e in examples])
        X = self.encoder.encode(examples)
        Y = np.array([e["y"] for e in examples])
        self.heads = []
        for k in range(2):
            y = Y[:, k]
            # tiny smoke-test samples may contain one class only
            head = make_clf(self.clf_kind) if len(set(y)) > 1 else DummyClassifier(strategy="most_frequent")
            head.fit(X, y)
            self.heads.append(head)
        return self

    def predict_yes_no(self, examples) -> np.ndarray:
        X = self.encoder.encode(examples)
        return np.stack([h.predict(X) for h in self.heads], axis=1).astype(int)

    def predict_labels(self, facet_lists: list[list[str]]) -> list[str]:
        ex = [{"text": facets_to_text(f), "facets": f} for f in facet_lists]
        yn = self.predict_yes_no(ex)
        return [YES_NO_TO_LABEL[("yes" if a else "no", "yes" if b else "no")] for a, b in yn]

    def save(self, folder: Path, meta: dict):
        folder.mkdir(parents=True, exist_ok=True)
        enc = self.encoder
        st_model, cache = enc.model, getattr(enc, "_cache", None)
        enc.model = None  # weights are re-downloaded from Hugging Face when loaded
        if cache is not None:
            del enc._cache
        joblib.dump(self, folder / "classifier.joblib")
        enc.model = st_model
        if cache is not None:
            enc._cache = cache
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_classifier(folder: str | Path):
    """Load a saved classifier (frozen-encoder or fine-tuned)."""
    folder = Path(folder)
    if (folder / "finetuned" / "head.pt").exists():
        return FineTunedClassifier.load(folder)
    return joblib.load(folder / "classifier.joblib")


# ---------------------------------------------------------------------------
# Optional: fine-tune Sentence-BERT end to end (GPU recommended)
# ---------------------------------------------------------------------------

def embedding_dim(model) -> int:
    """Sentence-embedding size; the method was renamed in newer sentence-transformers."""
    fn = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    return fn()


class FineTunedClassifier:
    """Sentence-BERT + linear 2-output head, trained together with BCE loss."""

    def __init__(self, encoder: str, epochs: int, lr: float = 2e-5, batch_size: int = 32):
        self.encoder_name, self.epochs, self.lr, self.batch_size = encoder, epochs, lr, batch_size
        self.model = None
        self.head = None

    def fit(self, examples):
        import torch
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(self.encoder_name, device=device)
        dim = embedding_dim(self.model)
        self.head = torch.nn.Linear(dim, 2).to(device)
        params = list(self.model.parameters()) + list(self.head.parameters())
        opt = torch.optim.AdamW(params, lr=self.lr)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        data = [(e["text"], e["y"]) for e in examples]
        self.model.train()
        for epoch in range(self.epochs):
            random.Random(epoch).shuffle(data)
            total = 0.0
            for i in range(0, len(data), self.batch_size):
                batch = data[i:i + self.batch_size]
                feats = self.model.tokenize([t for t, _ in batch])
                # newer sentence-transformers also put non-tensor entries in the batch dict
                feats = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in feats.items()}
                emb = self.model(feats)["sentence_embedding"]
                logits = self.head(emb)
                target = torch.tensor([y for _, y in batch], dtype=torch.float, device=device)
                loss = loss_fn(logits, target)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            print(f"  epoch {epoch + 1}/{self.epochs}  loss {total / len(data):.4f}")
        self.model.eval()
        return self

    def predict_yes_no(self, examples) -> np.ndarray:
        import torch
        with torch.no_grad():
            emb = self.model.encode([e["text"] for e in examples], batch_size=64, convert_to_tensor=True)
            logits = self.head(emb.to(next(self.head.parameters()).device))
        return (logits > 0).int().cpu().numpy()

    def predict_labels(self, facet_lists):
        ex = [{"text": facets_to_text(f), "facets": f} for f in facet_lists]
        yn = self.predict_yes_no(ex)
        return [YES_NO_TO_LABEL[("yes" if a else "no", "yes" if b else "no")] for a, b in yn]

    def save(self, folder: Path, meta: dict):
        import torch
        (folder / "finetuned").mkdir(parents=True, exist_ok=True)
        self.model.save(str(folder / "finetuned" / "encoder"))
        torch.save(self.head.state_dict(), folder / "finetuned" / "head.pt")
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path):
        import torch
        from sentence_transformers import SentenceTransformer
        obj = cls(str(folder / "finetuned" / "encoder"), epochs=0)
        obj.model = SentenceTransformer(str(folder / "finetuned" / "encoder"))
        obj.head = torch.nn.Linear(embedding_dim(obj.model), 2)
        obj.head.load_state_dict(torch.load(folder / "finetuned" / "head.pt", map_location="cpu"))
        obj.head.to(obj.model.device)
        return obj


_SHARED_ENCODERS = {}


def new_model(args):
    if args.finetune_epochs:
        return FineTunedClassifier(args.encoder, args.finetune_epochs)
    model = StructureClassifier(args.encoder, args.clf)
    if args.encoder != "tfidf":  # one Sentence-BERT + cache for all folds
        model.encoder = _SHARED_ENCODERS.setdefault(args.encoder, Encoder(args.encoder))
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def session_folds(examples, k: int, seed: int = 0):
    sessions = sorted({e["session"] for e in examples})
    random.Random(seed).shuffle(sessions)
    k = max(2, min(k, len(sessions)))
    fold_of = {s: i % k for i, s in enumerate(sessions)}
    return [[i for i, e in enumerate(examples) if fold_of[e["session"]] == f] for f in range(k)], k


def agreement_report(examples, pred_yn) -> dict:
    from sklearn.metrics import cohen_kappa_score, f1_score
    Y = np.array([e["y"] for e in examples])
    rep = {}
    for k, name in enumerate(("scaffolding", "rigor")):
        y, p = Y[:, k], pred_yn[:, k]
        rep[name] = {
            "accuracy": float((y == p).mean()),
            "f1_yes": float(f1_score(y, p, zero_division=0)),
            "f1_macro": float(f1_score(y, p, average="macro", zero_division=0)),
            "kappa": float(cohen_kappa_score(y, p)) if len(set(y)) > 1 or len(set(p)) > 1 else None,
            "judge_yes_rate": float(y.mean()), "clf_yes_rate": float(p.mean()),
        }
    gold = [e["label"] for e in examples]
    pred = [YES_NO_TO_LABEL[("yes" if a else "no", "yes" if b else "no")] for a, b in pred_yn]
    rep["action_label_accuracy"] = float(np.mean([g == p for g, p in zip(gold, pred)]))
    rep["action_label_f1_macro"] = float(f1_score(gold, pred, average="macro", zero_division=0))
    confusion = defaultdict(Counter)
    for g, p in zip(gold, pred):
        confusion[g][p] += 1
    rep["confusion"] = {g: dict(c) for g, c in confusion.items()}
    return rep


def metric_table(examples, pred_labels, gold_dim) -> list[dict]:
    """Paper metrics per tutor x prompt cell, with the judge's labels vs ours."""
    try:
        from tutormoments.report import aggregate
    except ImportError:
        aggregate = None
    from types import SimpleNamespace

    def srov(items):
        if aggregate is not None:
            agg = aggregate([SimpleNamespace(dimension=d) for d, _, _ in items],
                            [SimpleNamespace(action_label=l, overscaffold_decomposed=o) for _, l, o in items])
            s, r = agg["scaffold_calibrated"]["score"], agg["rigor_calibrated"]["score"]
            rate = agg["overscaffold"]["rate"]
            return s, r, (None if rate is None else 1 - rate)
        # same rule as tutormoments.report.aggregate, for environments without the package
        def rate(dim, ok):
            sel = [(l, o) for d, l, o in items if d == dim]
            return (sum(1 for l, o in sel if l in ok and not o) / len(sel)) if sel else None
        o = 1 - sum(1 for _, _, ov in items if ov) / len(items) if items else None
        return rate("scaffolding", ("scaffolding", "both")), rate("rigor", ("rigor", "both")), o

    by_cell = defaultdict(lambda: {"judge": [], "clf": []})
    for e, p in zip(examples, pred_labels):
        dim = gold_dim.get(e["scenario"])
        if dim not in ("scaffolding", "rigor"):
            continue
        by_cell[e["cell"]]["judge"].append((dim, e["label"], e["overscaffold"]))
        by_cell[e["cell"]]["clf"].append((dim, p, e["overscaffold"]))
    rows = []
    for cell in sorted(by_cell):
        j, c = srov(by_cell[cell]["judge"]), srov(by_cell[cell]["clf"])
        tutor, prompt = cell.split("|", 1)
        rows.append({"tutor": tutor, "prompt": prompt, "n": len(by_cell[cell]["judge"]),
                     "S_judge": j[0], "S_clf": c[0], "R_judge": j[1], "R_clf": c[1],
                     "O_judge": j[2], "O_clf": c[2]})
    return rows


def write_report(path: Path, args, rep, table, n, seconds):
    def f(x):
        return "–" if x is None else f"{x:.3f}"
    lines = [
        "# Structure-pass classifier: evaluation",
        "",
        f"Encoder `{args.encoder}`, classifier `{'fine-tuned' if args.finetune_epochs else args.clf}`, "
        f"{n} judged replays from `{REPO}` (benchmark_520, revision `{REVISION[:8]}`), "
        f"{args.folds}-fold cross-validation split by session. Time: {seconds:.0f} s.",
        "",
        "Reference = the paper's judge (Claude Opus), pass 3 answer.",
        "",
        "## Agreement with the paper's judge",
        "",
        "| Label | Accuracy | F1 (yes) | Macro-F1 | Cohen's kappa | Judge says yes | Classifier says yes |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ("scaffolding", "rigor"):
        r = rep[name]
        lines.append(f"| {name} | {f(r['accuracy'])} | {f(r['f1_yes'])} | {f(r['f1_macro'])} | {f(r['kappa'])} | "
                     f"{f(r['judge_yes_rate'])} | {f(r['clf_yes_rate'])} |")
    lines += ["", f"Final action label (scaffolding / rigor / both / neither) identical: "
              f"**{rep['action_label_accuracy']:.1%}** (macro-F1 over the 4 labels: "
              f"{rep['action_label_f1_macro']:.3f})", "",
              "Confusion (rows: judge, columns: classifier):", "",
              "| judge \\ clf | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
    for g in LABELS:
        row = rep["confusion"].get(g, {})
        lines.append(f"| {g} | " + " | ".join(str(row.get(p, 0)) for p in LABELS) + " |")
    if table:
        lines += ["", "## Paper metrics recomputed with the classifier's labels",
                  "", "Over-scaffolding comes from pass 2 in both columns, so O is identical by construction.",
                  "", "| Tutor | Prompt | n | S judge | S clf | R judge | R clf | O |", "|---|---|---|---|---|---|---|---|"]
        for t in table:
            lines.append(f"| {t['tutor']} | {t['prompt']} | {t['n']} | {f(t['S_judge'])} | {f(t['S_clf'])} | "
                         f"{f(t['R_judge'])} | {f(t['R_clf'])} | {f(t['O_judge'])} |")
        ds = [abs(t["S_judge"] - t["S_clf"]) for t in table if t["S_judge"] is not None and t["S_clf"] is not None]
        dr = [abs(t["R_judge"] - t["R_clf"]) for t in table if t["R_judge"] is not None and t["R_clf"] is not None]
        if ds and dr:
            lines += ["", f"Mean absolute difference: S {np.mean(ds):.3f}, R {np.mean(dr):.3f} "
                      f"(max S {max(ds):.3f}, max R {max(dr):.3f})."]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_train(args):
    t0 = time.time()
    rows = load_rows(args.data_file, args.revision)
    if args.limit:
        rows = rows[: args.limit]
    examples = build_examples(rows)
    if not examples:
        sys.exit("no usable examples")

    pred_yn = np.zeros((len(examples), 2), dtype=int)
    folds, k = session_folds(examples, args.folds)
    args.folds = k
    for f, test_idx in enumerate(folds):
        test_set = set(test_idx)
        train = [e for i, e in enumerate(examples) if i not in test_set]
        test = [examples[i] for i in test_idx]
        if not train or not test:
            continue
        print(f"fold {f + 1}/{k}: train {len(train)}, test {len(test)}")
        model = new_model(args).fit(train)
        pred_yn[test_idx] = model.predict_yes_no(test)

    rep = agreement_report(examples, pred_yn)
    pred_labels = [YES_NO_TO_LABEL[("yes" if a else "no", "yes" if b else "no")] for a, b in pred_yn]
    try:
        gold = load_gold(args.gold_file, args.revision)
        table = metric_table(examples, pred_labels, gold)
    except Exception as exc:  # noqa: BLE001 -- the report is still useful without it
        print(f"(metric table skipped: {exc})")
        table = []

    print("training the final model on all examples ...")
    final = new_model(args).fit(examples)
    out = Path(args.out)
    meta = {"encoder": args.encoder, "classifier": "finetuned" if args.finetune_epochs else args.clf,
            "finetune_epochs": args.finetune_epochs, "n_examples": len(examples),
            "dataset": REPO, "revision": args.revision, "limit": args.limit,
            "agreement": {k: rep[k] for k in ("scaffolding", "rigor", "action_label_accuracy")}}
    final.save(out, meta)
    report = Path(args.report or f"reports/{out.name}.md")
    write_report(report, args, rep, table, len(examples), time.time() - t0)
    print(json.dumps(meta["agreement"], indent=2))
    print(f"model saved to {out}/, report written to {report}")


def cmd_predict(args):
    clf = load_classifier(args.model)
    facets = [l.strip().lstrip("-").strip() for l in sys.stdin if l.strip()]
    print(clf.predict_labels([facets])[0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train, cross-validate and save")
    t.add_argument("--encoder", default=DEFAULT_ENCODER, help="sentence-transformers model, or 'tfidf'")
    t.add_argument("--clf", default="logreg", choices=["logreg", "svm", "mlp"])
    t.add_argument("--finetune-epochs", type=int, default=0, help=">0: fine-tune Sentence-BERT (GPU)")
    t.add_argument("--folds", type=int, default=5)
    t.add_argument("--limit", type=int, default=0, help="use only the first N replays (smoke test)")
    t.add_argument("--out", default="models/structure_clf")
    t.add_argument("--report", default=None, help="markdown report path (default reports/<out name>.md)")
    t.add_argument("--revision", default=REVISION)
    t.add_argument("--data-file", default=None, help="local JSONL of benchmark_520 rows (offline)")
    t.add_argument("--gold-file", default=None, help="local JSONL of moments rows (offline)")
    t.set_defaults(func=cmd_train)
    pr = sub.add_parser("predict", help="read one action list from stdin, print the label")
    pr.add_argument("--model", default="models/structure_clf")
    pr.set_defaults(func=cmd_predict)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    # run through the importable module, so saved models refer to
    # structure_classifier.StructureClassifier (loadable from run_benchmark.py)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import structure_classifier
    structure_classifier.main()
