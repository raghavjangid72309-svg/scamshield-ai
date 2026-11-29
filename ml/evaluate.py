"""Shared evaluation: the same metrics, slices, plots and failure lists for every model."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

REPORTS = Path(__file__).resolve().parent / "reports"


def scores(y_true, prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 3),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 3),
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 3),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if len(set(y_true)) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y_true, prob)), 3)
        out["pr_auc"] = round(float(average_precision_score(y_true, prob)), 3)
    return out


def plot_confusion(cm: dict, title: str, path: Path) -> None:
    m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2), dpi=160)
    ax.imshow(m, cmap="Greys")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=13,
                    color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks([0, 1], ["safe", "scam"])
    ax.set_yticks([0, 1], ["safe", "scam"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def full_report(name: str, test: pd.DataFrame, test_prob, challenge: pd.DataFrame,
                challenge_prob, threshold: float = 0.5) -> dict:
    """Score overall, per source, per language and on the challenge set; save plots and errors."""
    REPORTS.mkdir(exist_ok=True)
    test = test.assign(prob=np.asarray(test_prob))
    challenge = challenge.assign(prob=np.asarray(challenge_prob))

    report = {"model": name, "threshold": threshold,
              "test": scores(test["label"], test["prob"], threshold), "by_source": {},
              "by_language": {}, "challenge": scores(challenge["label"], challenge["prob"], threshold),
              "challenge_by_language": {}}
    for src, part in test.groupby("source"):
        report["by_source"][src] = scores(part["label"], part["prob"], threshold)
    for lang, part in test[test["source"] == "indian_synth"].groupby("language"):
        report["by_language"][lang] = scores(part["label"], part["prob"], threshold)
    for lang, part in challenge.groupby("language"):
        report["challenge_by_language"][lang] = scores(part["label"], part["prob"], threshold)

    plot_confusion(report["test"]["confusion"], f"{name}: test set (n={len(test)})",
                   REPORTS / f"confusion_{name}_test.png")
    plot_confusion(report["challenge"]["confusion"], f"{name}: challenge set (n={len(challenge)})",
                   REPORTS / f"confusion_{name}_challenge.png")

    # Failure cases: every wrong prediction, most confident mistakes first.
    errors = []
    for split, frame in [("test", test), ("challenge", challenge)]:
        wrong = frame[(frame["prob"] >= threshold).astype(int) != frame["label"]].copy()
        wrong["confidence_wrong"] = (wrong["prob"] - 0.5).abs()
        wrong["split"] = split
        errors.append(wrong.sort_values("confidence_wrong", ascending=False))
    pd.concat(errors)[["split", "source", "language", "label", "prob", "text"]].to_csv(
        REPORTS / f"errors_{name}.csv", index=False)

    (REPORTS / f"metrics_{name}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    t, c = report["test"], report["challenge"]
    print(f"[{name}] test  P={t['precision']} R={t['recall']} F1={t['f1']} FPR={t['false_positive_rate']}")
    print(f"[{name}] chall P={c['precision']} R={c['recall']} F1={c['f1']} FPR={c['false_positive_rate']}")
    return report
