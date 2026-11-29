"""ScamShield inference API.

POST /predict  -> scam probability from the fine-tuned transformer (primary) and the TF-IDF
                  baseline, plus the n-grams that pushed the baseline's score up or down.
GET  /health   -> which models are loaded.
GET  /model-card -> evaluation metrics produced by the training scripts.

Run from the repo root:  .venv/bin/uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ML_DIR = Path(__file__).resolve().parent.parent / "ml"
sys.path.insert(0, str(ML_DIR))
from textnorm import normalise  # noqa: E402

MODELS = Path(os.getenv("SCAMSHIELD_MODELS", ML_DIR / "models"))
REPORTS = ML_DIR / "reports"
TRANSFORMERS = {"muril": "muril-indian", "distilbert": "distilbert-multilingual"}
BASELINE_PATH = MODELS / "baseline_tfidf_lr.joblib"
THRESHOLD = 0.5
MAX_CHARS = 2000

@asynccontextmanager
async def lifespan(_: FastAPI):
    baseline()  # load both models once at start-up so the first request is fast
    transformer()
    yield


app = FastAPI(title="ScamShield API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    # Render's Blueprint passes the short service name ("scamshield-web-ta0t"); complete it to
    # https://<name>.onrender.com. Full origins are used as given. Comma-separated.
    allow_origins=[o if o.startswith("http") else f"https://{o if '.' in o else o + '.onrender.com'}" for o in
                   os.getenv("SCAMSHIELD_ORIGINS",
                             "http://localhost:3100,http://127.0.0.1:3100,http://localhost:3000").split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["content-type"],
)


class PredictIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_CHARS)


class Signal(BaseModel):
    phrase: str
    weight: float


class ModelScore(BaseModel):
    name: str
    scam_probability: float
    label: str


class PredictOut(BaseModel):
    label: str
    scam_probability: float
    verdict: str
    model: str
    scores: list[ModelScore]
    scam_signals: list[Signal]
    safe_signals: list[Signal]
    normalised_text: str
    latency_ms: float


@lru_cache(maxsize=1)
def baseline():
    return joblib.load(BASELINE_PATH) if BASELINE_PATH.exists() else None


def val_f1(key: str) -> float:
    f = REPORTS / f"{key}_training.json"
    return json.loads(f.read_text()).get("best_val_f1", 0.0) if f.exists() else -1.0


def transformer_key() -> str | None:
    """Serve the fine-tuned transformer with the best validation F1, or the one named in
    SCAMSHIELD_TRANSFORMER. Chosen on validation data only, never on test or challenge sets."""
    forced = os.getenv("SCAMSHIELD_TRANSFORMER")
    # A model counts only once training has finished and written its validation record.
    available = [k for k in TRANSFORMERS
                 if (MODELS / f"scamshield-{k}").exists() and (REPORTS / f"{k}_training.json").exists()]
    if forced:
        return forced if forced in available else None
    return max(available, key=val_f1) if available else None


@lru_cache(maxsize=1)
def transformer():
    key = transformer_key()
    if key is None:
        return None
    path = MODELS / f"scamshield-{key}"
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    return key, tok, model


def transformer_prob(text: str) -> tuple[str, float] | None:
    loaded = transformer()
    if loaded is None:
        return None
    import torch

    key, tok, model = loaded
    with torch.no_grad():
        enc = tok(text, truncation=True, max_length=128, return_tensors="pt")
        return TRANSFORMERS[key], float(torch.softmax(model(**enc).logits, -1)[0, 1])


# Function words carry weight in the model but explain nothing to a reader, so they are not shown.
STOPWORDS = set("""a an the and or but if of to in on at by for from with is are was were be been am it this that
these those you your yours we our us i me my he she they them his her its as so do does did not no yes will can
just now then than there here hai hain ka ke ki ko se me mein par pe aur ya bhi to toh ho hi na kya ye yeh woh
koi kar karo kare karein raha rahe hu hoon tha thi diya liya gaya aap aapka aapke aapki tum tera mera
का के की को से में पर और या भी है हैं हो तो ने यह वह था थी आप आपके आपका आपकी आपको हमें हम लिए
has have had""".split())


def baseline_explain(text: str, k: int = 6) -> tuple[float, list[Signal], list[Signal]]:
    """Score with the linear model and list the word n-grams that contributed most.

    For a linear model, contribution = tf-idf value x learned coefficient, so these are the
    model's own reasons, not hand-written keyword rules.
    """
    pipe = baseline()
    prob = float(pipe.predict_proba([text])[0, 1])
    union = pipe.named_steps["features"]
    coef = pipe.named_steps["clf"].coef_[0]
    word_vec = union.transformer_list[0][1]
    x = word_vec.transform([text]).tocoo()
    names = word_vec.get_feature_names_out()
    contrib = [(names[j], float(v * coef[j])) for j, v in zip(x.col, x.data)]
    # Placeholder tokens such as "url" are model features too but useless to highlight.
    placeholders = {"url", "phone", "num", "email"}
    contrib = [(p, w) for p, w in contrib
               if not placeholders & set(p.split()) and not set(p.split()) <= STOPWORDS]
    pos = sorted([c for c in contrib if c[1] > 0], key=lambda c: -c[1])[:k]
    neg = sorted([c for c in contrib if c[1] < 0], key=lambda c: c[1])[:k]
    return (prob, [Signal(phrase=p, weight=round(w, 3)) for p, w in pos],
            [Signal(phrase=p, weight=round(w, 3)) for p, w in neg])


def verdict(p: float) -> str:
    if p >= 0.85:
        return "Very likely a scam"
    if p >= THRESHOLD:
        return "Looks like a scam"
    if p >= 0.25:
        return "Some warning signs"
    return "Looks safe"


@app.get("/health")
def health() -> dict:
    loaded = transformer()
    return {"status": "ok", "baseline": baseline() is not None,
            "transformer": TRANSFORMERS[loaded[0]] if loaded else None,
            "validation_f1": {k: val_f1(k) for k in ["baseline", *TRANSFORMERS]}}


@app.get("/model-card")
def model_card() -> dict:
    out = {}
    for name in ["baseline", *TRANSFORMERS]:
        f = REPORTS / f"metrics_{name}.json"
        if f.exists():
            out[name] = json.loads(f.read_text())
    return out


@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn) -> PredictOut:
    if baseline() is None:
        raise HTTPException(503, "Model files missing. Run ml/train_baseline.py first.")
    start = time.perf_counter()
    text = normalise(body.text)
    base_p, scam_sig, safe_sig = baseline_explain(text)
    scores = [ModelScore(name="tfidf-logreg", scam_probability=round(base_p, 4),
                         label="scam" if base_p >= THRESHOLD else "safe")]
    tr = transformer_prob(text)
    if tr is not None:
        name, tr_p = tr
        tr_score = ModelScore(name=name, scam_probability=round(tr_p, 4),
                              label="scam" if tr_p >= THRESHOLD else "safe")
        # The primary verdict comes from whichever model did better on the validation set.
        if val_f1(transformer_key()) >= val_f1("baseline"):
            scores.insert(0, tr_score)
        else:
            scores.append(tr_score)
    primary = scores[0]
    return PredictOut(
        label=primary.label,
        scam_probability=primary.scam_probability,
        verdict=verdict(primary.scam_probability),
        model=primary.name,
        scores=scores,
        scam_signals=scam_sig,
        safe_signals=safe_sig,
        normalised_text=text,
        latency_ms=round((time.perf_counter() - start) * 1000, 1),
    )
