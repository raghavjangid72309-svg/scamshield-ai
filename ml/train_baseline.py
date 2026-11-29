"""Baseline: TF-IDF (word + character n-grams) and logistic regression.

Character n-grams matter here: Hinglish has no fixed spelling ("paise", "paisa", "pese"),
and Devanagari words get split into useful sub-word pieces without a special tokenizer.

Run:  python ml/train_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluate import full_report

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"


def build(c: float) -> Pipeline:
    features = FeatureUnion([
        # Default token_pattern drops Devanagari vowel signs (matras) and splits Hindi words,
        # so include the whole Devanagari block explicitly.
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True,
                                 token_pattern=r"[\w\u0900-\u097F]{2,}")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                 sublinear_tf=True, lowercase=True, max_features=60000)),
    ])
    clf = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
    return Pipeline([("features", features), ("clf", clf)])


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    test = pd.read_csv(DATA / "test.csv")
    challenge = pd.read_csv(DATA / "challenge.csv")

    # Pick C on the validation set only.
    best = None
    for c in [0.5, 1, 2, 5, 10, 20]:
        model = build(c).fit(train["text_norm"], train["label"])
        f1 = f1_score(val["label"], model.predict(val["text_norm"]))
        print(f"C={c:<4} val F1={f1:.3f}")
        if best is None or f1 > best[1]:
            best = (c, f1)
    print(f"best C={best[0]}")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "baseline_training.json").write_text(json.dumps(
        {"model": "tfidf-logreg", "C": best[0], "best_val_f1": round(best[1], 4)}, indent=2))

    model = build(best[0]).fit(pd.concat([train, val])["text_norm"], pd.concat([train, val])["label"])
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "baseline_tfidf_lr.joblib")

    full_report("baseline", test, model.predict_proba(test["text_norm"])[:, 1],
                challenge, model.predict_proba(challenge["text_norm"])[:, 1])


if __name__ == "__main__":
    main()
