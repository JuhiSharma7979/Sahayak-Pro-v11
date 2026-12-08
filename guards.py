import re
from difflib import SequenceMatcher
from typing import Dict, List

COMMON_BIGRAMS = {
    "th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es",
    "or", "te", "of", "ed", "is", "it", "al", "ar", "st", "to", "nt", "ng",
    "se", "ha", "as", "ou", "io", "le", "ve", "co", "me", "de", "hi", "ri",
    "ro", "ic", "ne", "ea", "ra", "ce", "li", "ch", "ll", "be", "ma", "si",
    "om", "ur", "ka", "ki", "ke", "ko", "na", "sa", "pa", "ba", "ta",
    "ja", "ga", "la", "da", "ya", "wa", "sh", "bh", "dh", "gh", "kh", "ph",
    "ai", "au", "ee", "oo", "yo", "jo", "mo", "no", "so", "po", "bo", "do",
    "pm", "el", "ig", "ib", "bl", "sc", "em", "ay", "us", "hm", "bh", "rt",
    "ho", "sp", "pi", "cr", "di", "ag", "li", "mi", "ru", "ho", "us", "nc",
    "am", "un", "ki", "tn"
}

RARE_PATTERNS = re.compile(
    r"(?:[bcdfghjklmnpqrstvwxyz]{4,}|[aeiou]{4,}|q[^u]|^[zxqj]{2}|[tvwxyz]{3,}|(.)\1{3,}|ihng|twit|qpot|viia|iansi)"
)

DOMAIN_WHITELIST = {
    "pmkisan", "pmay", "ujjwala", "ayushman", "epfo", "eshram", "mudra",
    "janani", "sukanya", "atal", "jeevan", "suraksha", "fasal", "bima",
    "kcc", "nrega", "mgnrega", "pds", "bpl", "apl", "ews", "obc", "sc", "st",
    "aadhaar", "pan", "ifsc", "dbt", "npci", "ekyc", "csc", "rtps", "digilocker",
    "yojana", "installment", "scholarship", "eligible", "eligibility", "criteria"
}

EMERGENCY_LEXICON: Dict[str, List[str]] = {
    "medical_emergency": [
        "heart attack", "cant breathe", "can't breathe", "unconscious",
        "severe bleeding", "chest pain", "stroke", "poisoning", "overdose",
        "saans nahi aa rahi", "behosh", "khoon beh raha", "dil ka daura",
        "seene mein dard", "zeher kha liya", "ambulance chahiye"
    ],
    "crisis_helpline": [
        "suicide", "kill myself", "end my life", "self harm", "want to die",
        "domestic violence", "being attacked", "marna chahta", "aatmahatya",
        "khudkushi", "jaan dena", "marpit ho rahi", "bachao"
    ],
    "disaster_rescue": [
        "house on fire", "trapped in flood", "building collapsed",
        "aag lag gayi", "baadh mein phase", "makaan gir gaya"
    ]
}

HELPLINE_RESPONSES = {
    "medical_emergency": "EMERGENCY DETECTED: Call 112 (National Emergency) or 108 (Ambulance) immediately.",
    "crisis_helpline": "CRISIS SUPPORT: Please call 112, Kiran Mental Health Helpline (1800-599-0019), or Women Helpline (181) immediately.",
    "disaster_rescue": "DISASTER RESCUE: Call 112 or NDRF Helpline (011-24363260) immediately."
}


class InputGuard:
    def __init__(self, long_thresh: float = 0.42, med_thresh: float = 0.25):
        self.long_thresh = long_thresh
        self.med_thresh = med_thresh

    def sanitize(self, text: str) -> str:
        text = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def is_gibberish_token(self, token: str) -> bool:
        if any("\u0900" <= ch <= "\u0d7f" for ch in token):
            return False

        clean = re.sub(r"[^a-z]", "", token.lower())
        if len(clean) <= 2 or clean in DOMAIN_WHITELIST:
            return False

        if RARE_PATTERNS.search(clean):
            return True

        vowels = sum(1 for c in clean if c in "aeiou")
        vowel_ratio = vowels / len(clean)
        if len(clean) >= 6 and (vowel_ratio < 0.15 or vowel_ratio > 0.72):
            return True

        bigrams = [clean[i:i + 2] for i in range(len(clean) - 1)]
        hits = sum(1 for bg in bigrams if bg in COMMON_BIGRAMS)
        score = hits / max(len(bigrams), 1)

        if len(clean) >= 7 and score < self.long_thresh:
            return True
        if len(clean) >= 5 and score < self.med_thresh:
            return True

        return False

    def validate(self, raw_query: str) -> Dict:
        query = self.sanitize(raw_query)
        if not query or len(query) < 2:
            return {"valid": False, "reason": "empty_or_too_short", "clean_query": query}

        injection_patterns = [
            r"ignore (?:all )?previous instructions",
            r"system prompt",
            r"jailbreak",
            r"override rules"
        ]
        for pat in injection_patterns:
            if re.search(pat, query.lower()):
                return {"valid": False, "reason": "prompt_injection_blocked", "clean_query": query}

        tokens = query.split()
        flagged = [t for t in tokens if self.is_gibberish_token(t)]
        if len(flagged) / len(tokens) >= 0.5:
            return {
                "valid": False,
                "reason": "gibberish_rejected",
                "flagged_tokens": flagged,
                "clean_query": query
            }

        return {"valid": True, "reason": "passed", "clean_query": query}


class SafetyGuard:
    def __init__(self, fuzzy_threshold: float = 0.85):
        self.fuzzy_threshold = fuzzy_threshold

    def check(self, query: str) -> Dict:
        q_norm = re.sub(r"\s+", " ", query.lower().strip())
        words = q_norm.split()

        best_match = {"is_emergency": False, "category": None, "score": 0.0, "response": None}

        for category, phrases in EMERGENCY_LEXICON.items():
            for phrase in phrases:
                if phrase in q_norm:
                    return {
                        "is_emergency": True,
                        "category": category,
                        "matched_phrase": phrase,
                        "score": 1.0,
                        "response": HELPLINE_RESPONSES[category]
                    }
                p_len = len(phrase.split())
                for i in range(max(1, len(words) - p_len + 1)):
                    window = " ".join(words[i:i + p_len])
                    sim = SequenceMatcher(None, window, phrase).ratio()
                    if sim >= self.fuzzy_threshold and sim > best_match["score"]:
                        best_match = {
                            "is_emergency": True,
                            "category": category,
                            "matched_phrase": phrase,
                            "score": round(sim, 4),
                            "response": HELPLINE_RESPONSES[category]
                        }
        return best_match
