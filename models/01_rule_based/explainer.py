"""
Multilingual Suspicious-Cue Explainer & Rule-Based Heuristic Baseline (Model 01).

Covers Bangla (Unicode), Banglish (Latin), Code-Mixed, and English messages.
Returns:
  - `score`: float in [0.0, 1.0] (rule-based suspicion score)
  - `cues`: list of structured cue dicts (cue_id, title, severity, weight, matched_terms, explanation)
  - `benign_signals`: list of benign safety indicators (e.g., "Never share your OTP/PIN")
  - `summary`: plain-language explanation suitable for end-users in the PhishGuard UI
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.text_normalize import SHORTENER_DOMAINS, URL_DEFANGED_RE, URL_LIVE_RE, safe_text

# --- Benign Safety-Warning Patterns (reduces false positives on real OTP/bank alerts) ---
BENIGN_SAFETY_RE = re.compile(
    r"(?i)(?:"
    r"never\s+share\s+(?:this|your)?\s*(?:code|otp|pin|password)"
    r"|do\s+not\s+share\s+(?:this|your)?\s*(?:code|otp|pin|password)"
    r"|don'?t\s+share\s+(?:this|your)?\s*(?:code|otp|pin|password)"
    r"|if\s+this\s+was\s+you[,\s]+(?:please\s+)?ignore"
    r"|staff\s+(?:will\s+)?never\s+ask"
    r"|কখনো(?:ই)?\s+(?:কারো\s+সাথে\s+)?(?:আপনার\s+)?(?:পিন|ওটিপি|কোড|পাসওয়ার্ড).{0,25}(?:শেয়ার\s+করবেন\s+না|দিবেন\s+না|দেবেন\s+না|বলবেন\s+না)"
    r"|(?:পিন|ওটিপি|কোড).{0,25}(?:শেয়ার\s+করবেন\s+না|কাউকে\s+দিবেন\s+না|কাউকে\s+দেবেন\s+না)"
    r"|কর্মী\s+কখনোই.{0,25}(?:পিন|ওটিপি).{0,15}চায়\s+না"
    r"|(?:kono\s+karonei|kokhono(?:i)?)\s+(?:apnar\s+)?(?:pin|otp|code|password).{0,25}(?:share\s+korben\s+na|diben\s+na|bolben\s+na|kauke\s+diben\s+na)"
    r"|(?:pin|otp|code)\s+(?:kauke|karo\s+sathe)\s+(?:diben\s+na|share\s+korben\s+na)"
    r"|ignore\s+this\s+message\s+if\s+you"
    r")"
)

# --- Multilingual Suspicious Cue Definitions ---
URL_SUSPICIOUS_KEYWORDS = (
    "verify", "kyc", "login", "secure", "update", "confirm", "claim", "reward",
    "prize", "alert", "block", "suspend", "unlock", "refund", "tax", "customs",
    "wallet", "bank", "pay", "portal", "help", "check", "id", "bonus", "aid",
)

OTP_MENTION_RE = re.compile(
    r"(?i)(?:\b(?:otp|pin|passcode|password|cvv|security\s+code|verification\s+code)\b|ওটিপি|পিন(?:\s+কোড|\s+নম্বর)?|পাসওয়ার্ড|গোপন\s+কোড)"
)
OTP_ACTION_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:send|share|enter|provide|reply|submit|give|confirm|verify|tell|text|type|input|upload|forward)\b"
    r"|\b(?:din|pathan|pathao|bolun|likhun|joma\s+din|share\s+korun|verify\s+korun|confirm\s+korun|submit\s+korun)\b"
    r"|দিন|পাঠান|জমা\s+দিন|বলুন|লিখুন|প্রদান\s+করুন|শেয়ার\s+করুন|যাচাই\s+করুন|আপলোড\s+করুন|দিতে\s+হবে"
    r")"
)

URGENCY_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:urgent|immediately|right\s+now|asap|final\s+notice|last\s+chance|action\s+required|act\s+now"
    r"|expires?\s+(?:today|tonight|soon|in\s+\d+)|within\s+\d+\s*(?:min|minute|minutes|hr|hrs|hour|hours)"
    r"|will\s+be\s+(?:suspended|blocked|frozen|closed|locked|deactivated|terminated|cancelled)"
    r"|permanently\s+(?:blocked|suspended|closed|locked)|avoid\s+(?:suspension|blocking|freezing|penalty|legal\s+action))\b"
    r"|জরুরি|এখনই|তাৎক্ষণিক|দ্রুত|অবিলম্বে|স্থায়ীভাবে\s+বন্ধ|বন্ধ\s+হয়ে\s+যাবে|সাময়িকভাবে\s+বন্ধ|ব্লক\s+হয়ে\s+যাবে|বাতিল\s+হয়ে\s+যাবে"
    r"|শেষ\s+সুযোগ|আজ\s+রাতেই|আগামী\s+[০-৯0-9]+\s*(?:মিনিট|ঘণ্টা)|হালনাগাদ\s+না\s+করলে|যাচাই\s+না\s+করলে|আইনি\s+ব্যবস্থা|ফ্রিজ\s+হয়ে\s+যাবে"
    r"|\b(?:ekhoni|akhoni|taratari|joruri|druto|shighroi|bondho\s+hoye\s+jabe|block\s+hoye\s+jabe"
    r"|suspend\s+hoye\s+jabe|batil\s+hoye\s+jabe|shesh\s+shujog|ghontar\s+moddhe|miniter\s+moddhe"
    r"|na\s+korle|halnagad\s+na\s+korle|verify\s+na\s+korle|aini\s+bebostha)\b"
    r")"
)

IMPERSONATION_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:kyc|unusual\s+(?:activity|login|transaction)|suspicious\s+(?:activity|login|transaction)"
    r"|unrecognized\s+(?:login|device)|security\s+(?:alert|notice|department|team)|fraud\s+department"
    r"|account\s+(?:verification|update|suspended|locked|restricted|hold)|customs\s+(?:clearance|hold|duty)"
    r"|tax\s+refund|income\s+tax|govt\.?\s+(?:subsidy|grant|allowance)|central\s+bank|helpline|customer\s+care)\b"
    r"|কেওয়াইসি|অস্বাভাবিক\s+লেনদেন|অচেনা\s+ডিভাইস|নিরাপত্তা\s+সতর্কতা|অ্যাকাউন্ট\s+যাচাই|তথ্য\s+হালনাগাদ"
    r"|কাস্টমস|আয়কর|কর\s+বিভাগ|সরকারি\s+(?:অনুদান|ভর্তুকি|সহায়তা)|জাতীয়\s+লটারি|হেল্পলাইন|কাস্টমার\s+কেয়ার"
    r"|\b(?:ojana\s+login|oshabhabik|security\s+alert|account\s+verify|kyc\s+update|kyc\s+halnagad"
    r"|sorkari\s+(?:anudan|bhortuki|shahajjo)|customs\s+charge|customer\s+care)\b"
    r")"
)

REWARD_LURE_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:congratulations|you\s+(?:have\s+)?won|you(?:'ve)?\s+been\s+(?:selected|chosen|awarded)"
    r"|lucky\s+(?:winner|draw)|lottery|jackpot|cash\s+prize|free\s+(?:prize|gift|iphone|laptop|voucher|dinner|entry|ringtone)"
    r"|claim\s+(?:your|now|prize|reward|bonus|cashback|gift)|earn\s+(?:daily|weekly|monthly|\d+)"
    r"|work\s+from\s+home|guaranteed\s+(?:income|loan)|100%\s+home\s+loan|winner\s+of)\b"
    r"|অভিনন্দন|জিতেছেন|লটারি|পুরস্কার\s+দাবি|পুরস্কার\s+জিতে|বোনাস\s+জিতে|ঘরে\s+বসে\s+আয়|প্রতিদিন\s+[০-৯0-9]+.*আয়"
    r"|মাসে\s+[০-৯0-9,]+.*আয়|সুবর্ণ\s+সুযোগ|মনোনীত\s+হয়েছেন|নগদ\s+(?:অর্থ|প্রণোদনা|পুরস্কার)"
    r"|\b(?:obhinondon|jitechen|lottery|puroshkar|claim\s+korun|jite\s+nin|ghore\s+boshe\s+ay"
    r"|protidin\s+\d+.*(?:taka|tk|ay|income)|mase\s+\d+.*(?:taka|tk|ay)|home\s+loan|mononito\s+hoyechen)\b"
    r")"
)

PAYMENT_FEE_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:processing\s+fee|registration\s+fee|delivery\s+(?:fee|charge)|customs\s+(?:fee|charge|duty)"
    r"|training\s+fee|clearance\s+fee|advance\s+fee|service\s+charge\s+to\s+claim|pay\s+(?:a\s+small\s+)?fee"
    r"|send\s+(?:me\s+)?(?:\d+|money|tk|taka|bdt|\$|£)|transfer\s+(?:\d+|money|immediately))\b"
    r"|প্রশিক্ষণ\s+ফি|রেজিস্ট্রেশন\s+ফি|ডেলিভারি\s+চার্জ|কাস্টমস\s+(?:ফি|চার্জ|শুল্ক)|প্রসেসিং\s+ফি|আবেদন\s+ফি"
    r"|টাকা\s+পাঠিয়ে|টাকা\s+পাঠাও|টাকা\s+পাঠান|চার্জ\s+(?:দিন|পরিশোধ\s+করুন)|ফি\s+(?:পাঠান|জমা\s+দিন|পরিশোধ)"
    r"|\b(?:processing\s+fee|registration\s+fee|delivery\s+charge|customs\s+fee|charge\s+din|fee\s+pathan"
    r"|taka\s+pathao|taka\s+pathan|tk\s+pathao|charge\s+porishodh)\b"
    r")"
)

PERSONAL_INFO_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:nid(?:\s+number|\s+front|\s+copy)?|national\s+id|passport\s+photo|bank\s+(?:account\s+)?details"
    r"|card\s+(?:number|details|info)|date\s+of\s+birth|ssn|social\s+security|credentials|account\s+details"
    r"|login\s+details|full\s+name\s+and\s+address)\b"
    r"|জাতীয়\s+পরিচয়পত্র|এনআইডি(?:\s+নম্বর|\s+কপি|\s+ছবি)?|কার্ডের\s+তথ্য|কার্ড\s+নম্বর|ব্যাংক\s+হিসাব(?:ের\s+তথ্য)?"
    r"|ব্যক্তিগত\s+তথ্য|পাসপোর্ট\s+ছবি|লগইন\s+তথ্য"
    r"|\b(?:nid\s+number|nid\s+copy|card\s+er\s+tothyo|bank\s+account\s+number|byaktigoto\s+tothyo|tothyo\s+din)\b"
    r")"
)

CALLBACK_ACTION_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:call\s+(?:now|us|immediately|this\s+number|back)?|whatsapp|text\s+\w+\s+to|reply\s+(?:with|yes|now)|contact\s+us\s+at)\b"
    r"|কল\s+করুন|ফোন\s+করুন|যোগাযোগ\s+করুন|হোয়াটসঅ্যাপ|রিপ্লাই\s+করুন|মেসেজ\s+করুন"
    r"|\b(?:call\s+korun|phone\s+korun|jogajog\s+korun|reply\s+korun|whatsapp\s+korun|sms\s+korun)\b"
    r")"
)


def _unique_matches(pattern: re.Pattern, text: str, limit: int = 3) -> list[str]:
    seen: list[str] = []
    for m in pattern.finditer(text):
        val = m.group(0).strip()
        if val and val.lower() not in {s.lower() for s in seen}:
            seen.append(val)
            if len(seen) >= limit:
                break
    return seen


def analyze_message(raw_message: str) -> dict[str, Any]:
    """
    Analyze a single SMS message (raw or pre-defanged) and return:
      - `safe_text`: PII-redacted, URL-defanged display text
      - `rule_score`: calibrated heuristic score in [0.0, 1.0]
      - `cues`: list of suspicious cues with plain-language explanations
      - `benign_signals`: list of protective/benign indicators found
      - `explanation_summary`: concise user-facing explanation text
    """
    st = safe_text(raw_message)
    cues: list[dict[str, Any]] = []
    benign_signals: list[dict[str, Any]] = []
    score = 0.0

    # Check benign safety reminder first
    benign_hits = _unique_matches(BENIGN_SAFETY_RE, st)
    has_benign_reminder = len(benign_hits) > 0
    if has_benign_reminder:
        benign_signals.append({
            "signal_id": "safety_reminder",
            "title": "Legitimate security reminder",
            "matched_terms": benign_hits,
            "explanation": "Explicitly warns you NOT to share your OTP/PIN or lets you ignore the notice if expected.",
        })

    # 1. Suspicious links / URLs
    urls = _unique_matches(URL_DEFANGED_RE, st) + _unique_matches(URL_LIVE_RE, st)
    urls = list(dict.fromkeys(urls))
    if urls:
        u_lower = " ".join(urls).lower()
        is_short = any(sd in u_lower for sd in SHORTENER_DOMAINS)
        has_susp_kw = any(kw in u_lower for kw in URL_SUSPICIOUS_KEYWORDS)
        if is_short:
            w = 0.28
            sev = "high"
            expl = "Contains a shortened or chat redirect link (e.g., bit.ly, cutt.ly, wa.me, t.me) that hides the true destination."
        elif has_susp_kw:
            w = 0.30
            sev = "high"
            expl = "Contains an external link with sensitive action wording (such as verify, kyc, login, claim, or alert)."
        else:
            w = 0.16
            sev = "medium"
            expl = "Contains an external link. Verify the sender independently before visiting any URL from an SMS."
        score += w
        cues.append({
            "cue_id": "suspicious_link",
            "title": "Suspicious or external link",
            "severity": sev,
            "weight": w,
            "matched_terms": urls[:2],
            "explanation": expl,
        })

    # 2. OTP / PIN / Password request (strictly distinguished from benign "never share" notices)
    otp_hits = _unique_matches(OTP_MENTION_RE, st)
    otp_act_hits = _unique_matches(OTP_ACTION_RE, st)
    if otp_hits and not has_benign_reminder:
        if otp_act_hits or urls or "<PHONE>" in st:
            w = 0.40
            sev = "high"
            expl = "Asks you to share, send, or enter a sensitive credential (OTP, PIN, password, or CVV). Legitimate services never ask for these."
            score += w
            cues.append({
                "cue_id": "otp_pin_request",
                "title": "OTP / PIN / password request",
                "severity": sev,
                "weight": w,
                "matched_terms": (otp_hits + otp_act_hits)[:3],
                "explanation": expl,
            })
        else:
            # Mentions OTP/PIN without an action verb (mild signal)
            w = 0.10
            score += w
            cues.append({
                "cue_id": "otp_pin_mention",
                "title": "Mentions OTP/PIN credentials",
                "severity": "low",
                "weight": w,
                "matched_terms": otp_hits[:2],
                "explanation": "References an OTP, PIN, or password; make sure you actually requested this action.",
            })

    # 3. Urgency / account suspension threat
    urg_hits = _unique_matches(URGENCY_RE, st)
    if urg_hits:
        w = 0.24
        score += w
        cues.append({
            "cue_id": "urgency",
            "title": "Urgency or account-block threat",
            "severity": "high",
            "weight": w,
            "matched_terms": urg_hits,
            "explanation": "Uses urgent deadlines or threatens account suspension/penalties to pressure you into acting quickly.",
        })

    # 4. Authority / financial / KYC impersonation
    imp_hits = _unique_matches(IMPERSONATION_RE, st)
    if imp_hits:
        w = 0.18
        score += w
        cues.append({
            "cue_id": "impersonation",
            "title": "Financial, KYC, or official impersonation cue",
            "severity": "medium",
            "weight": w,
            "matched_terms": imp_hits,
            "explanation": "Uses official-sounding account verification, KYC, tax, customs, or security-alert language often used in impersonation scams.",
        })

    # 5. Reward / lottery / easy-money lure
    rew_hits = _unique_matches(REWARD_LURE_RE, st)
    if rew_hits:
        w = 0.28
        score += w
        cues.append({
            "cue_id": "reward_lure",
            "title": "Prize, lottery, or easy-money lure",
            "severity": "high",
            "weight": w,
            "matched_terms": rew_hits,
            "explanation": "Promises unexpected winnings, cashbacks, guaranteed loans, or unusually high remote income.",
        })

    # 6. Payment / advance-fee / urgent money transfer request
    pay_hits = _unique_matches(PAYMENT_FEE_RE, st)
    if pay_hits:
        w = 0.28
        score += w
        cues.append({
            "cue_id": "payment_fee_request",
            "title": "Fee or money transfer request",
            "severity": "high",
            "weight": w,
            "matched_terms": pay_hits,
            "explanation": "Requests an upfront fee (delivery, processing, registration, customs) or an urgent money transfer.",
        })

    # 7. Sensitive personal / identity information request
    pii_hits = _unique_matches(PERSONAL_INFO_RE, st)
    if pii_hits:
        w = 0.28
        score += w
        cues.append({
            "cue_id": "personal_info_request",
            "title": "Sensitive personal or identity info request",
            "severity": "high",
            "weight": w,
            "matched_terms": pii_hits,
            "explanation": "Requests identity documents, NID, card details, or bank account credentials over SMS.",
        })

    # 8. Callback / contact lure paired with a phone number
    cb_hits = _unique_matches(CALLBACK_ACTION_RE, st)
    has_phone_token = "<PHONE>" in st or bool(re.search(r"\b\d{4,6}\b", st))
    if cb_hits and has_phone_token:
        w = 0.16
        score += w
        cues.append({
            "cue_id": "callback_number",
            "title": "Prompt to call, text, or message a number",
            "severity": "medium",
            "weight": w,
            "matched_terms": cb_hits,
            "explanation": "Directs you to call, WhatsApp, or reply to a phone number/shortcode embedded in the message.",
        })

    # Apply benign safety reminder discount (protects genuine OTP / bank security notices)
    if has_benign_reminder:
        score = max(0.0, score - 0.30)

    # Cap to [0, 1]
    score = round(min(1.0, max(0.0, score)), 4)

    # Build concise plain-language summary
    if cues:
        top_titles = [c["title"] for c in sorted(cues, key=lambda x: x["weight"], reverse=True)[:3]]
        summary = f"Detected {len(cues)} suspicious cue(s): " + "; ".join(top_titles) + "."
        if benign_signals:
            summary += " Note: Message also includes a legitimate-style 'do not share OTP/PIN' safety reminder."
    elif benign_signals:
        summary = "No suspicious cues detected; includes a standard security reminder not to share credentials."
    else:
        summary = "No common phishing or scam cues were detected in the message text."

    return {
        "safe_text": st,
        "rule_score": score,
        "cues": cues,
        "benign_signals": benign_signals,
        "explanation_summary": summary,
    }


def score_texts(texts: list[str]) -> list[float]:
    return [analyze_message(t)["rule_score"] for t in texts]
