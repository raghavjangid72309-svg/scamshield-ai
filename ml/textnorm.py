"""Text normalisation shared by training and the API. Keep the two in sync by importing this."""

import re

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+(\.[\w-]+)*\.(com|in|net|org|co|xyz|info|top|live|online|site|link|ly|me|io|gov\.in|co\.in)(/\S*)?\b)", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
PHONE_RE = re.compile(r"(\+?\d[\d\s-]{8,}\d)")
NUM_RE = re.compile(r"\b\d{4,}\b")


def normalise(text: str) -> str:
    """Mask links, e-mails, phone numbers and long numbers; collapse whitespace."""
    text = str(text)
    text = EMAIL_RE.sub(" <EMAIL> ", text)
    text = URL_RE.sub(" <URL> ", text)
    text = PHONE_RE.sub(" <PHONE> ", text)
    text = NUM_RE.sub(" <NUM> ", text)
    return re.sub(r"\s+", " ", text).strip()
