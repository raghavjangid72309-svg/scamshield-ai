"""Print the README results tables from ml/reports/*.json, so no number is typed by hand.

Run:  python ml/results_table.py
"""

import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parent / "reports"
NAMES = {"baseline": "TF-IDF + logistic regression", "distilbert": "DistilBERT-multilingual (fine-tuned)",
         "muril": "MuRIL (fine-tuned)"}
LANG = {"en": "English", "hi": "Hindi", "hinglish": "Hinglish", "bn_en": "Bengali-English",
        "mr_en": "Marathi-English", "ta_en": "Tamil-English", "te_en": "Telugu-English"}


def load(name):
    m = REPORTS / f"metrics_{name}.json"
    t = REPORTS / f"{name}_training.json"
    if not m.exists():
        return None
    out = json.loads(m.read_text())
    out["val_f1"] = json.loads(t.read_text())["best_val_f1"] if t.exists() else None
    return out


def main():
    models = {k: load(k) for k in NAMES}
    models = {k: v for k, v in models.items() if v}

    print("| Model | Val F1 | Test precision | Test recall | Test F1 | Test FPR | Challenge precision | Challenge recall | Challenge F1 | Challenge FPR |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for k, r in models.items():
        t, c = r["test"], r["challenge"]
        print(f"| {NAMES[k]} | {r['val_f1']:.3f} | {t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | "
              f"{t['false_positive_rate']:.3f} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} | "
              f"{c['false_positive_rate']:.3f} |")

    print("\nTest F1 by source and language")
    langs = sorted({lang for r in models.values() for lang in r["by_language"]})
    print("| Model | UCI (English SMS) | " + " | ".join(f"Indian: {LANG[l]}" for l in langs) + " |")
    print("|---|---|" + "---|" * len(langs))
    for k, r in models.items():
        cells = [f"{r['by_source']['uci']['f1']:.2f}"]
        for l in langs:
            s = r["by_language"].get(l)
            cells.append(f"{s['f1']:.2f} (n={s['n']})" if s else "–")
        print(f"| {NAMES[k]} | " + " | ".join(cells) + " |")

    print("\nFalse-positive rate on the Indian synthetic test slice (genuine messages flagged)")
    for k, r in models.items():
        s = r["by_source"]["indian_synth"]
        print(f"- {NAMES[k]}: {s['false_positive_rate']:.3f} ({s['confusion']['fp']} of {s['confusion']['fp'] + s['confusion']['tn']})")

    print("\nChallenge set by language: scams caught / false alarms")
    for k, r in models.items():
        parts = [f"{LANG[l]} {s['confusion']['tp']}/{s['confusion']['tp'] + s['confusion']['fn']} caught, "
                 f"{s['confusion']['fp']} false alarm(s)" for l, s in r["challenge_by_language"].items()]
        print(f"- {NAMES[k]}: " + "; ".join(parts))


if __name__ == "__main__":
    main()
