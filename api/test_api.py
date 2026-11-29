"""API tests. Run from the repo root:  .venv/bin/pytest api -q"""

from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["baseline"] is True


def test_obvious_scam_is_flagged():
    r = client.post("/predict", json={"text": "Your KYC has expired. Account will be blocked today. "
                                              "Update now at sbi-kyc-update.top and share the OTP."})
    body = r.json()
    assert r.status_code == 200
    assert body["label"] == "scam"
    assert body["scam_probability"] > 0.5
    assert body["scam_signals"], "expected at least one scam signal"


def test_everyday_message_is_safe():
    r = client.post("/predict", json={"text": "Mummy aaj dinner pe kya bana rahi ho? Mai 8 baje tak ghar aa jaunga."})
    assert r.json()["label"] == "safe"


def test_links_and_numbers_are_masked():
    r = client.post("/predict", json={"text": "Call 98765 43210 or open https://example.com now"})
    norm = r.json()["normalised_text"]
    assert "<PHONE>" in norm and "<URL>" in norm and "98765" not in norm


def test_rejects_empty_and_oversized_text():
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert client.post("/predict", json={"text": "a" * 2001}).status_code == 422


def test_model_card_has_metrics():
    card = client.get("/model-card").json()
    assert "baseline" in card and "precision" in card["baseline"]["test"]
