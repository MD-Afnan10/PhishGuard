"""
Shared inference-time text normalization utilities matching build_processed_datasets.py.

Used so that both offline evaluation and the interactive prototype normalize raw pasted
messages identically into:
  - `safe_text(msg)`: PII-redacted, URL-defanged text (for safe display & rule-based cues)
  - `model_text(safe_msg)`: anti-shortcut text with uniform <URL>/<URL_SHORT>/<PHONE> tokens
"""

from __future__ import annotations

import re
import unicodedata

MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
URL_LIVE_RE = re.compile(
    r"(?i)(?:https?://[^\s<>\"'\)\]]+|(?<!\w)www\.[^\s<>\"'\)\]]+|(?<![A-Za-z0-9.\[\]])[a-z0-9-]+\.(?:com|net|org|ly|co|bd|xyz|info|uk|us|me|io|li|do|to|top|site|online|ac)(?:/[^\s<>\"'\)\]]*)?)"
)
URL_DEFANGED_RE = re.compile(
    r"(?i)(?:hxxps?://[^\s<>\"'\)\]]+|(?<![A-Za-z0-9])[a-z0-9-]+(?:\[\.\][a-z0-9-]+)+(?:/[^\s<>\"'\)\]]*)?)"
)
SHORTENER_DOMAINS = (
    "bit.ly", "bit[.]ly", "bit.do", "bit[.]do", "cutt.ly", "cutt[.]ly",
    "tinyurl", "t.co", "t[.]co", "goo.gl", "mygp.li", "mygp[.]li",
    "rb.gy", "is.gd", "ow.ly", "shorturl", "tiny.cc", "wa.me", "wa[.]me", "t.me", "t[.]me",
)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"(?:\+?88)?01[0-9]{1}[-\s]?[0-9X]{8}"
    r"|(?:\+?88)?01000[-\s]?[0-9X]{6}"
    r"|\+?1[-\s]?555[-\s]?01[0-9X]{2}"
    r"|(?:08|07|09)[0-9]{1}[0-9X]{7,9}"
    r"|\+?[0-9]{10,13}"
    r"|[০-৯]{5}[-\s]?[০-৯X]{6}"
    r"|(?:০১)[০-৯]{9}"
    r")(?!\w)"
)
LONG_NUM_ID_RE = re.compile(r"(?<!\w)(?:[0-9]{12,19}|[০-৯]{12,19})(?!\w)")


def nfc_clean(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text))
    t = re.sub(r"[\r\n\t]+", " ", t)
    t = "".join(ch for ch in t if unicodedata.category(ch)[0] != "C" or ch in ("\u200c", "\u200d"))
    return re.sub(r"\s+", " ", t).strip()


def _defang_match(match: re.Match) -> str:
    u = match.group(0)
    u = re.sub(r"(?i)^https://", "hxxps://", u)
    u = re.sub(r"(?i)^http://", "hxxp://", u)
    if "://" in u:
        scheme, rest = u.split("://", 1)
        if "/" in rest:
            host, path = rest.split("/", 1)
            return f"{scheme}://{host.replace('.', '[.]')}/{path}"
        return f"{scheme}://{rest.replace('.', '[.]')}"
    if "/" in u:
        host, path = u.split("/", 1)
        return f"{host.replace('.', '[.]')}/{path}"
    return u.replace(".", "[.]")


def safe_text(text: str) -> str:
    t = nfc_clean(text)
    t = MD_LINK_RE.sub(
        lambda m: m.group(2) if re.match(r"(?i)^https?://", m.group(1).strip()) else f"{m.group(1)} {m.group(2)}",
        t,
    )
    t = EMAIL_RE.sub("<EMAIL>", t)
    t = URL_LIVE_RE.sub(_defang_match, t)
    t = re.sub(r"(?i)https://", "hxxps://", t)
    t = re.sub(r"(?i)http://", "hxxp://", t)
    t = PHONE_RE.sub("<PHONE>", t)
    t = LONG_NUM_ID_RE.sub("<NUM_ID>", t)
    return re.sub(r"\s+", " ", t).strip()


def model_text(text_or_safe: str) -> str:
    t = safe_text(text_or_safe)

    def _url_token(m: re.Match) -> str:
        u = m.group(0).lower()
        if any(sd in u for sd in SHORTENER_DOMAINS):
            return "<URL_SHORT>"
        return "<URL>"

    t = URL_DEFANGED_RE.sub(_url_token, t)
    t = URL_LIVE_RE.sub(_url_token, t)
    t = PHONE_RE.sub("<PHONE>", t)
    return re.sub(r"\s+", " ", t).strip()
