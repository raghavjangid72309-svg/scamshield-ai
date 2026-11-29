"""Build the train / validation / test splits for ScamShield.

Sources
-------
1. UCI SMS Spam Collection (5,574 real English SMS, 2011). `spam` -> scam, `ham` -> safe.
2. Indian Scam SMS (synthetic, audited), CC BY 4.0: 1,580 LLM-written messages in Indian
   English, Hindi, Hinglish and four code-mixed styles, with genuine look-alikes.
3. ml/data/challenge.csv: a small hand-written challenge set. Evaluation only, never trained on.

Every message is normalised the same way at train and inference time (see `normalise`):
URLs, phone numbers, e-mail addresses and long digit runs become placeholder tokens.
This removes a shortcut in the synthetic data, where scam rows use invented domains and
safe rows use real ones, so the model has to learn from the wording instead.

Run:  python ml/prepare_data.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from textnorm import normalise

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
SEED = 42

def load_uci() -> pd.DataFrame:
    df = pd.read_csv(RAW / "uci" / "SMSSpamCollection", sep="\t", header=None,
                     names=["raw_label", "text"], quoting=3)
    df["label"] = (df["raw_label"] == "spam").astype(int)
    df["language"] = "en"
    df["source"] = "uci"
    df["scam_type"] = df["label"].map({1: "spam", 0: "none"})
    return df[["text", "label", "language", "source", "scam_type"]]


def load_indian() -> pd.DataFrame:
    df = pd.read_parquet(RAW / "indian.parquet")
    df["label"] = (df["label"] == "scam").astype(int)
    df["source"] = "indian_synth"
    return df[["text", "label", "language", "source", "scam_type"]]


def load_challenge() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "challenge.csv")
    df["source"] = "challenge"
    df["scam_type"] = df.get("scam_type", "unknown")
    return df[["text", "label", "language", "source", "scam_type"]]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.concat([load_uci(), load_indian()], ignore_index=True)
    df["text_norm"] = df["text"].map(normalise)

    # The UCI set has ~400 exact repeats. Drop duplicates *after* normalising so that the same
    # message cannot sit in both train and test.
    before = len(df)
    df = df.drop_duplicates(subset="text_norm").reset_index(drop=True)
    print(f"dropped {before - len(df)} duplicate messages, {len(df)} left")

    strata = df["source"] + "_" + df["language"] + "_" + df["label"].astype(str)
    train, rest = train_test_split(df, test_size=0.30, random_state=SEED, stratify=strata)
    rest_strata = rest["source"] + "_" + rest["language"] + "_" + rest["label"].astype(str)
    val, test = train_test_split(rest, test_size=0.50, random_state=SEED, stratify=rest_strata)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:5s} {len(part):5d} rows  scam share {part['label'].mean():.2f}")

    challenge = load_challenge()
    challenge["text_norm"] = challenge["text"].map(normalise)
    challenge.to_csv(OUT / "challenge.csv", index=False)
    print(f"challenge {len(challenge)} rows  scam share {challenge['label'].mean():.2f}")


if __name__ == "__main__":
    main()
