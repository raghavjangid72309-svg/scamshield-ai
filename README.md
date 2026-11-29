# ScamShield

Paste an SMS or WhatsApp message in English, Hindi or Hinglish and ScamShield tells you how likely it is to be a scam, and which words made it look that way.

The classifier is not an API call to someone else's model. I trained it: a TF-IDF + logistic regression baseline and two fine-tuned transformers (multilingual DistilBERT and MuRIL), evaluated on a held-out test set and on a separate hand-written challenge set of scam types that are not in the training data.

![ScamShield checking a Hinglish electricity-bill scam](docs/screenshot.jpg)

## The problem

India's national cyber crime helpline (1930) exists because payment scams by SMS and WhatsApp are everywhere: fake KYC expiry, "your electricity will be cut tonight", courier customs fees, part-time "like and earn" jobs, OTP requests from a "bank officer". They are written in English, Hindi and, very often, Hinglish (Hindi typed in Latin letters), which most public spam filters were never trained on. The people most likely to fall for them, parents and grandparents, are also the least likely to recognise the tricks.

ScamShield is a second opinion you can ask before you pay, share a code or tap a link.

## How it works

```
message ──► normalise ──► TF-IDF + logistic regression ──► probability + the words that drove it
             (hide links,     (word + character n-grams)
              phones, long    
              numbers)    └─► fine-tuned transformer ────► probability
                                                            │
FastAPI /predict ◄──────────────────────────────────────────┘ ──► Next.js front end
```

1. **Normalise.** URLs, e-mail addresses, phone numbers and runs of 4+ digits become `<URL>`, `<EMAIL>`, `<PHONE>`, `<NUM>`. The same function ([ml/textnorm.py](ml/textnorm.py)) runs at training and at serving time.
2. **Baseline.** TF-IDF over word 1–2-grams and character 2–5-grams, then class-weighted logistic regression. Character n-grams cope with Hinglish having no fixed spelling (*paise / paisa / pese*). The word tokenizer includes the whole Devanagari block, since scikit-learn's default pattern splits Hindi words at vowel signs.
3. **Transformers.** `distilbert-base-multilingual-cased` and `google/muril-base-cased` fine-tuned for 4 epochs (AdamW, lr 3e-5, batch 16, max 128 tokens, class-weighted loss) on an Apple M-series GPU. The epoch with the best validation F1 is kept.
4. **Model choice.** The API's main verdict comes from whichever model has the best **validation** F1. Test and challenge results were not used to choose anything.
5. **Explanations.** For a linear model, *tf-idf value × coefficient* is exactly how much each n-gram moved the score, so the highlighted words are the model's own reasons, not keyword rules. Function words are hidden from the display.
6. **Serving.** FastAPI loads both models once; a check takes tens of milliseconds on a laptop CPU.

## Data

| Source | Messages | Languages | Labels | Licence |
|---|---|---|---|---|
| [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | 5,574 real SMS (2011, mostly UK/Singapore) | English | `spam` → scam, `ham` → safe | CC BY 4.0 |
| [Indian Scam SMS (synthetic, audited)](https://huggingface.co/datasets/Ridham115/indian-scam-sms-synthetic-audited) | 1,580 LLM-written messages | Indian English, Hindi, Hinglish, Bengali/Marathi/Tamil/Telugu–English | scam / safe, with genuine look-alikes (real-looking bank alerts, bills, job mails) | CC BY 4.0 |
| [ml/data/challenge.csv](ml/data/challenge.csv) | 60 hand-written messages | English, Hindi, Hinglish | 30 scam / 30 safe | this repo |

- **Duplicates:** 429 exact duplicates (after normalising) were dropped *before* splitting, so the same text can't appear in train and test.
- **Split:** 70 / 15 / 15, stratified by source × language × label. Train 4,707, validation 1,009, test 1,009.
- **Challenge set:** written for this project and **never trained on**. Half are scam types absent from both datasets (digital arrest, Telegram task jobs, wrong-UPI-transfer refunds, "Hi Mom, new number", fake OLX army buyers, QR-code "receive money"). The other half are genuine messages that look risky: real OTP alerts, bank debit SMS, a friend asking to borrow ₹200 over UPI.
- **Why mask links?** In the synthetic set, scam rows use invented domains and safe rows use real ones. Left in, a model could learn "real brand domain = safe", which is exactly what look-alike phishing domains exploit.

## Results

| Model | Val F1 | Test precision | Test recall | Test F1 | Test FPR | Challenge precision | Challenge recall | Challenge F1 | Challenge FPR |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.939 | 0.940 | 0.958 | 0.949 | 0.016 | 0.957 | 0.733 | 0.830 | 0.033 |
| DistilBERT-multilingual (fine-tuned) | 0.921 | 0.944 | 0.944 | 0.944 | 0.015 | 0.826 | 0.633 | 0.717 | 0.133 |
| MuRIL (fine-tuned) | 0.910 | 0.934 | 0.930 | 0.932 | 0.018 | 0.833 | 0.667 | 0.741 | 0.133 |

FPR = false-positive rate, the share of genuine messages wrongly flagged. Test set: 1,009 held-out messages (772 UCI, 237 Indian). Challenge set: 60 hand-written messages.

Test F1 by source and language (Indian slices are small, so treat them as rough):

| Model | UCI (English SMS) | Indian: Bengali-English | Indian: English | Indian: Hindi | Indian: Hinglish | Indian: Marathi-English | Indian: Tamil-English | Indian: Telugu-English |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.96 | 1.00 (n=20) | 0.91 (n=39) | 0.92 (n=25) | 0.92 (n=96) | 0.95 (n=20) | 1.00 (n=18) | 1.00 (n=19) |
| DistilBERT-multilingual (fine-tuned) | 0.95 | 1.00 (n=20) | 0.95 (n=39) | 0.75 (n=25) | 0.95 (n=96) | 1.00 (n=20) | 1.00 (n=18) | 0.89 (n=19) |
| MuRIL (fine-tuned) | 0.97 | 1.00 (n=20) | 0.95 (n=39) | 0.86 (n=25) | 0.88 (n=96) | 0.86 (n=20) | 1.00 (n=18) | 0.80 (n=19) |

Confusion matrices and every misclassified message are in [ml/reports/](ml/reports/) (`confusion_*.png`, `errors_*.csv`).

### What the numbers say

- **The fine-tuned transformers did not beat the baseline.** On held-out test data all three land at F1 0.93–0.95, and the simple TF-IDF model has the best validation score, so it gives the app's verdict. With about 4,700 short training messages and strong word-level cues, a linear model on character n-grams is hard to beat. The transformers are shown alongside as a second opinion.
- **Each model wins somewhere different.** DistilBERT flags far fewer genuine Indian messages (5.9% vs 10.2% for the baseline) and is best on Hinglish test messages (F1 0.95). The baseline is best on Hindi and on the challenge set. MuRIL, despite being pre-trained on Indian languages, was the weakest overall, though I stopped it after 3 of 4 epochs (best validation F1 0.910 at epoch 2), so it is somewhat under-trained.
- **New kinds of scam are the real weakness.** On the hand-written challenge set the best recall is 0.73: models trained on KYC, lottery, courier and bill scams miss "Hi Mom, new number", wrong-transfer refunds, digital arrest and OTP-sharing tricks they've never seen. That gap between 0.95 on test and 0.83 on the challenge set is the most honest number in this README.
- **When the models disagree, the app says so** and tells the user to verify, instead of trusting the more confident one.

### Failure cases

From the baseline (the served model). Every error is listed in `ml/reports/errors_*.csv`.

| Message (shortened) | Truth | Scam probability | Why it probably failed |
|---|---|---|---|
| "Hi Mom, this is my new number, my phone fell in water. Can you send 12000 urgently for college fees?" | scam | 0.10 | Family tone, no bank, link or prize: a scam type absent from training |
| "I mistakenly sent you Rs 3,500 on PhonePe. Kindly approve the collect request…" | scam | 0.24 | Polite wording; the trick (a *collect* request) is in the mechanics, not the words |
| "आपके खाते में संदिग्ध लेनदेन हुआ है… OTP हमें बताएं।" | scam | 0.28 | Only ~170 Hindi training rows; DistilBERT scores it 0.77, so they disagree |
| "This is Mumbai Cyber Crime. A parcel in your name with 5 passports and MDMA was seized…" | scam | 0.38 | "Digital arrest" scams use fear of police, not payment words |
| "Beta, fees ke liye paise bhej diye hain tere account me." | safe | 0.52 | Money + account + transfer words, but a parent telling their child they sent fees |
| "Aapka SBI debit alert: INR 5,430 withdrawn… OTP: 374681. If not you, call 1800…" | safe | 0.81 | Genuine bank alerts share vocabulary (OTP, account, call) with OTP scams |

## Limitations

- **The Indian data is synthetic.** Every Hindi and Hinglish training message was written by an LLM, and the dataset's own card says not to use it to estimate real-world accuracy. Real scams are messier. Expect lower numbers on real messages.
- **The challenge set is small and I wrote it.** 60 messages is enough to show failure modes, not to give a precise number: one message is 3.3 points of recall.
- **The English data is old.** UCI SMS spam is 2011 UK marketing spam ("FREE ringtone, txt WIN to 87121"), not modern Indian payment fraud.
- **It only reads words.** Links are masked, so it can't tell `sbi.co.in` from `sbi-kyc-update.top`. A link checker would be a separate, complementary tool.
- **Regional code-mixed styles** (Bengali, Marathi, Tamil, Telugu with English) have about 120 training rows each, and no native speaker has checked them.
- **Not a security product.** A low score is not permission to share an OTP or UPI PIN.

## Run it locally

Requirements: Python 3.11+ (tested on 3.12), Node 20+, about 2 GB of disk for the transformer weights.

```bash
# 1. Python environment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Data and training (baseline: ~1 min; each transformer: ~5–15 min on an M-series Mac)
./ml/download_data.sh
.venv/bin/python ml/prepare_data.py
.venv/bin/python ml/train_baseline.py
.venv/bin/python ml/train_transformer.py distilbert
.venv/bin/python ml/train_transformer.py muril
.venv/bin/python ml/results_table.py        # prints the tables above

# 3. API on http://localhost:8000
.venv/bin/uvicorn api.main:app --port 8000

# 4. Web app on http://localhost:3100
cd web && npm install && npm run sync-metrics && npm run dev
```

The web app reads the API address from `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`). The API allows browser requests from the origins in `SCAMSHIELD_ORIGINS`.

### Deploying (Render)

[render.yaml](render.yaml) is a Render Blueprint with two free services:

- **scamshield-api**: Python web service, `uvicorn api.main:app`, installed from the slim [api/requirements.txt](api/requirements.txt) (no torch). Render's free instance has 512 MB of RAM, so the deployed API serves the TF-IDF model, which is also the model with the best validation F1. It uses about 200 MB. The fine-tuned transformers need 1–2 GB and run locally.
- **scamshield-web**: static site built with `next build` (static export) from `web/`.

Each service learns the other's address from the Blueprint (`NEXT_PUBLIC_API_URL`, `SCAMSHIELD_ORIGINS`). In Render: **New → Blueprint**, pick this repo, then **Apply**. The free API sleeps after 15 minutes idle, so the first check after a pause takes about 30 seconds.

### API

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"text": "Aapka bijli connection aaj raat kaat diya jayega. Turant call karein 9812345670."}'
```

Returns the verdict, the scam probability from each model, the phrases that pushed the score up or down, and the normalised text. `GET /health` lists the loaded models and their validation F1; `GET /model-card` returns the full evaluation.

### Tests

```bash
.venv/bin/pytest api ml -q                       # API behaviour, input limits, text normalisation
cd web && npx tsc --noEmit && npx eslint app components lib
```

## Accessibility

- Body text is Atkinson Hyperlegible, designed for low-vision readers. Hindi uses Noto Sans Devanagari.
- The probability is a `role="meter"` with a text value. Errors are announced through a live region. Highlights are explained in a legend and never rely on color alone (scam words get a marker fill, ordinary words an underline).
- Visible keyboard focus everywhere, a skip link, Ctrl/Cmd + Enter to check, light and dark themes, and `prefers-reduced-motion` turns the typing and highlighter animations off.

## Project layout

```
ml/      data prep, training, evaluation, reports
api/     FastAPI server and tests
web/     Next.js front end
```

## Credits

- UCI SMS Spam Collection: Tiago A. Almeida and José María Gómez Hidalgo.
- Indian Scam SMS (synthetic, audited): Ridham115 on Hugging Face. Rows were generated with Google Gemini and `gpt-oss-120b`, whose providers' terms also apply.
- MuRIL: Google Research. Multilingual DistilBERT: Hugging Face.

If you've been scammed, call **1930** or report at [cybercrime.gov.in](https://cybercrime.gov.in) as soon as possible.

Built by Raghav Jangid.
