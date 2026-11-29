"""Fine-tune distilbert-base-multilingual-cased as a scam / safe classifier.

Multilingual DistilBERT was pre-trained on Wikipedia in 104 languages, Hindi included, so it
can read Devanagari and pick up meaning in Romanised Hinglish better than n-gram counts can.

Plain PyTorch loop (no Trainer) so every step is visible. Runs on Apple Silicon (MPS),
CUDA or CPU. About 10 minutes on an M-series MacBook.

Run:  python ml/train_transformer.py
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from evaluate import full_report

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
# Pick the pre-trained model on the command line: python ml/train_transformer.py [distilbert|muril]
BASES = {
    "distilbert": "distilbert-base-multilingual-cased",
    "muril": "google/muril-base-cased",  # pre-trained on 17 Indian languages incl. transliterated text
}
KEY = sys.argv[1] if len(sys.argv) > 1 else "distilbert"
BASE = BASES[KEY]
OUT = ROOT / "models" / f"scamshield-{KEY}"
MAX_LEN = 128
BATCH = 16
EPOCHS = 4
LR = 3e-5
SEED = 42


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def batches(tok, texts, labels=None, shuffle=False):
    idx = list(range(len(texts)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), BATCH):
        part = idx[i:i + BATCH]
        enc = tok([texts[j] for j in part], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor([labels[j] for j in part])
        yield enc


@torch.no_grad()
def predict(model, tok, texts, dev) -> np.ndarray:
    model.eval()
    probs = []
    for enc in batches(tok, list(texts)):
        enc = {k: v.to(dev) for k, v in enc.items()}
        probs.append(torch.softmax(model(**enc).logits, -1)[:, 1].float().cpu().numpy())
    return np.concatenate(probs)


def main() -> None:
    seed_all(SEED)
    dev = device()
    print(f"device: {dev}")
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    test = pd.read_csv(DATA / "test.csv")
    challenge = pd.read_csv(DATA / "challenge.csv")

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.add_tokens(["<URL>", "<PHONE>", "<EMAIL>", "<NUM>"])
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=2, id2label={0: "safe", 1: "scam"}, label2id={"safe": 0, "scam": 1})
    model.resize_token_embeddings(len(tok))
    model.to(dev)

    # Scams are ~21% of the data: weight the loss so the minority class counts as much.
    pos = train["label"].mean()
    weights = torch.tensor([0.5 / (1 - pos), 0.5 / pos], dtype=torch.float32, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    texts, labels = train["text_norm"].tolist(), train["label"].tolist()
    steps = EPOCHS * ((len(texts) + BATCH - 1) // BATCH)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    best_f1, history = -1.0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, total = time.time(), 0.0
        for step, enc in enumerate(batches(tok, texts, labels, shuffle=True), 1):
            enc = {k: v.to(dev) for k, v in enc.items()}
            y = enc.pop("labels")
            loss = loss_fn(model(**enc).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += loss.item()
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step} loss {total / step:.4f}", flush=True)
        val_prob = predict(model, tok, val["text_norm"], dev)
        val_f1 = f1_score(val["label"], (val_prob >= 0.5).astype(int))
        history.append({"epoch": epoch, "train_loss": round(total / step, 4), "val_f1": round(val_f1, 4),
                        "seconds": round(time.time() - start)})
        print(f"epoch {epoch}: train loss {total / step:.4f}  val F1 {val_f1:.4f}  ({time.time() - start:.0f}s)",
              flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            OUT.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(OUT)
            tok.save_pretrained(OUT)
            print(f"  saved (best so far)")

    model = AutoModelForSequenceClassification.from_pretrained(OUT).to(dev)
    tok = AutoTokenizer.from_pretrained(OUT)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / f"{KEY}_training.json").write_text(json.dumps(
        {"base_model": BASE, "max_len": MAX_LEN, "batch": BATCH, "epochs": EPOCHS, "lr": LR,
         "device": str(dev), "best_val_f1": round(best_f1, 4), "history": history}, indent=2))
    full_report(KEY, test, predict(model, tok, test["text_norm"], dev),
                challenge, predict(model, tok, challenge["text_norm"], dev))


if __name__ == "__main__":
    main()
