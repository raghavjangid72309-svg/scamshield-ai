"""Run from the repo root:  .venv/bin/pytest ml -q"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textnorm import normalise  # noqa: E402


def test_masks_links_in_all_forms():
    for link in ["https://sbi.co.in/kyc", "www.example.com", "sbi-kyc-update.top", "bit.ly/abc123", "uidai.gov.in"]:
        assert normalise(f"open {link} now") == "open <URL> now", link


def test_masks_indian_phone_numbers():
    assert normalise("call 98765 43210") == "call <PHONE>"
    assert normalise("call +91-9876543210 today") == "call <PHONE> today"


def test_masks_email_and_long_numbers_but_keeps_amounts():
    assert normalise("mail help@bank.in") == "mail <EMAIL>"
    assert normalise("OTP 482913") == "OTP <NUM>"
    assert normalise("pay Rs 499") == "pay Rs 499"


def test_keeps_devanagari_untouched():
    text = "आपका खाता बंद हो जाएगा"
    assert normalise(text) == text
