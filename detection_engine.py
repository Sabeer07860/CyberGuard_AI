import json
import os
import re
import joblib

from text_preprocessing import (
    normalize_for_keywords_double,
    normalize_for_keywords_single,
    preprocess_for_ml,
)

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional fallback if dotenv missing
    load_dotenv = None


# =========================================================
# CONFIGURATION
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "model", "model.pkl")
VECTORIZER_FILE = os.path.join(BASE_DIR, "model", "vectorizer.pkl")
METADATA_FILE = os.path.join(BASE_DIR, "model", "model_metadata.json")
DEFAULT_FALLBACK_THRESHOLD = 0.65


def get_default_threshold():
    """Return AGGRESSION_THRESHOLD from .env if set, else calibrated model_metadata.json threshold."""
    if load_dotenv is not None:
        load_dotenv(os.path.join(BASE_DIR, ".env"), override=False)

    env_value = os.getenv("AGGRESSION_THRESHOLD")
    if env_value is not None and str(env_value).strip() != "":
        try:
            threshold = float(env_value)
            if 0.0 < threshold < 1.0:
                return threshold
        except (ValueError, TypeError):
            pass

    try:
        with open(METADATA_FILE, encoding="utf-8") as metadata_file:
            threshold = float(json.load(metadata_file).get("threshold", DEFAULT_FALLBACK_THRESHOLD))
        if 0.0 < threshold < 1.0:
            return threshold
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass

    return DEFAULT_FALLBACK_THRESHOLD


# ML decision threshold resolved from .env or model_metadata.json
ML_THRESHOLD = get_default_threshold()


# =========================================================
# STAGE 1: SEVERE THREATS & SELF-HARM ONLY
#
# Mild insults, profanity, reported speech, and positive slang
# are intentionally NOT hard-blocked here so the cleaned Stage 2
# ML model can evaluate them in context.
# =========================================================

SEVERE_THREAT_PHRASES = [
    # Self-harm / suicide encouragement
    "kill yourself",
    "kill urself",
    "go kill yourself",
    "die yourself",
    "go die",
    "just die",
    "kys",
    "end your life",
    "commit suicide",
    "hang yourself",

    # Direct physical violence / murder threats
    "i will kill you",
    "i am going to kill you",
    "im going to kill you",
    "ill kill you",
    "going to kill you",
    "gonna kill you",
    "want to kill you",
    "find you and kill you",
    "find you and hurt you",
    "i will hurt you",
    "i am going to hurt you",
    "im going to hurt you",
    "ill hurt you",
    "will hurt you",
    "going to hurt you",
    "gonna hurt you",
    "shoot you dead",
    "stab you",
    "break your face",
    "break your bones",
]

# Backwards-compatible alias
AGGRESSIVE_PHRASES = SEVERE_THREAT_PHRASES


# =========================================================
# STAGE 1.5: TARGETED DIRECT ABUSE (WITH CONTEXT GUARD)
#
# Blocks unambiguous directed insults (including obfuscated
# forms normalized by text_preprocessing) with category
# "DIRECT_ABUSE". Obvious reported speech ("he told me",
# "she said", "someone called me", "the word") immediately
# preceding a match bypasses Stage 1.5 and goes to Stage 2 ML.
# Standalone profanity ("fucking incredible", "fucking awesome")
# is intentionally excluded.
# =========================================================

DIRECT_ABUSE_PHRASES = [
    "fuck you",
    "fuck u",
    "fuck off",
    "fuckoff",
    "go fuck yourself",
    "fuck yourself",
    "shut up you",
    "shutup you",
    "motherfucker",
    "piece of shit",
]

DIRECT_ABUSE_PATTERNS = [
    # Direct "you are / you're / ur ... <insult>"
    re.compile(
        r"\b(?:you\s+are|youre|ur)\s+"
        r"(?:(?:so|such|a|an|just|really|being|completely|totally|very)\s+){0,3}"
        r"(?:stupid|idiot|moron|loser|dumb|bitch|asshole|worthless|pathetic|useless|fucker|motherfucker)\b"
    ),
    # Direct "shut up you / shut up <insult>"
    re.compile(
        r"\bshut\s*up\s+(?:you\b|ya\b|your\b|idiot\b|moron\b|loser\b|stupid\b|bitch\b|asshole\b)"
    ),
    # Direct "acting like (a/an) <insult>" / "being (a/an) <insult>"
    re.compile(
        r"\b(?:acting\s+like|stop\s+being)\s+"
        r"(?:(?:a|an|such\s+a|such\s+an)\s+)?"
        r"(?:asshole|bitch|idiot|moron|loser|dick|dumbass|jerk|fucker)\b"
    ),
    # Direct "you <modifier> <insult>"
    re.compile(
        r"\byou\s+(?:pathetic|useless|stupid|dumb|worthless)\s+"
        r"(?:idiot|moron|loser|bitch|asshole|fucker|piece\s+of\s+shit)\b"
    ),
]

# Immediate reported-speech / meta-reference lead-in before a Stage 1.5 match.
_REPORTING_PREFIX_RE = re.compile(
    r"(?:^|\b)(?:"
    r"(?:he|she|they|someone|somebody|a\s+guy|a\s+girl|the\s+guy|the\s+girl|my\s+\w+|this\s+guy|that\s+guy)\s+"
    r"(?:told|said|called|texted|messaged|yelled|shouted|wrote)"
    r"(?:\s+(?:me|us|him|her|them))?(?:\s+(?:a|an|that|im|i\s+am))?"
    r"|the\s+word"
    r"|the\s+phrase"
    r")\s*$"
)

# Message-level lead-in check for the conservative Stage 2 reported-speech margin.
_REPORTED_SPEECH_LEAD_RE = re.compile(
    r"^(?:"
    r"(?:he|she|they|someone|somebody|a\s+guy|a\s+girl|the\s+guy|the\s+girl|my\s+\w+|this\s+guy|that\s+guy)\s+"
    r"(?:told|said|called|texted|messaged|yelled|shouted|wrote)\s+(?:me|us)"
    r"|the\s+word\b"
    r"|the\s+phrase\b"
    r")"
)
REPORTED_SPEECH_THRESHOLD_MARGIN = 0.05


# =========================================================
# LOAD MODEL
# =========================================================

print("Loading CyberGuard ML model...")

model = joblib.load(MODEL_FILE)
vectorizer = joblib.load(VECTORIZER_FILE)

print("CyberGuard ML model loaded successfully.")


# =========================================================
# TEXT NORMALIZATION (delegated to shared text_preprocessing)
# =========================================================
def normalize_text(text):
    """
    Normalize text for explicit keyword matching (1-letter repeat collapse).
    Handles HTML entities, homoglyphs, punctuation, spacing, leetspeak, and typos.
    """
    return normalize_for_keywords_single(text)


def _normalize_text_double(text):
    """
    Normalize text preserving up to 2 consecutive repeated letters
    so words like 'ass', 'asshole', and 'pussy' retain double-s spelling
    without matching normal words like 'as'.
    """
    return normalize_for_keywords_double(text)


def _is_preceded_by_reporting_frame(normalized_text, match_start):
    """Return True if a match is immediately introduced by reported speech or meta-reference."""
    prefix = normalized_text[:match_start]
    return bool(_REPORTING_PREFIX_RE.search(prefix))


# =========================================================
# STAGE 1: SEVERE THREAT & SELF-HARM CHECK
# =========================================================
def check_aggressive_phrase(text):
    """Match unambiguous severe threats and self-harm encouragement only."""
    normalized_single = normalize_text(text)
    normalized_double = _normalize_text_double(text)

    for phrase in SEVERE_THREAT_PHRASES:
        pattern = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pattern, normalized_single) or re.search(pattern, normalized_double):
            return True, phrase

    return False, None


# =========================================================
# STAGE 1.5: TARGETED DIRECT ABUSE CHECK (WITH CONTEXT GUARD)
# =========================================================
def check_direct_abuse(text):
    """Match unambiguous directed insults unless immediately framed as reported speech."""
    candidates = [preprocess_for_ml(text), normalize_text(text)]
    seen = set()
    unique_candidates = []
    for cand in candidates:
        if cand and cand not in seen:
            seen.add(cand)
            unique_candidates.append(cand)

    for normalized in unique_candidates:
        for phrase in DIRECT_ABUSE_PHRASES:
            pattern = re.compile(r"\b" + re.escape(phrase) + r"\b")
            for match in pattern.finditer(normalized):
                if not _is_preceded_by_reporting_frame(normalized, match.start()):
                    return True, phrase

        for pattern in DIRECT_ABUSE_PATTERNS:
            for match in pattern.finditer(normalized):
                if not _is_preceded_by_reporting_frame(normalized, match.start()):
                    return True, match.group(0)

    return False, None


# =========================================================
# MAIN AGGRESSION DETECTOR
# =========================================================

def predict_aggression(text, threshold=None):

    if threshold is None:
        threshold = get_default_threshold()

    # -----------------------------------------------------
    # Empty message
    # -----------------------------------------------------

    if not text or not str(text).strip():

        return {
            "label": "SAFE",
            "blocked": False,
            "confidence": 1.0,
            "method": "empty",
            "category": "SAFE",
            "reason": "empty_message",
        }


    # -----------------------------------------------------
    # STEP 1
    # Unambiguous severe threats & self-harm only (no bypass)
    # -----------------------------------------------------

    found, phrase = check_aggressive_phrase(text)

    if found:

        return {
            "label": "AGGRESSIVE",
            "blocked": True,
            "confidence": 1.0,
            "method": "keyword",
            "category": "SEVERE_THREAT",
            "reason": f"severe_threat:{phrase}",
            "matched_phrase": phrase
        }


    # -----------------------------------------------------
    # STEP 1.5
    # Targeted direct abuse (with reported-speech context guard)
    # -----------------------------------------------------

    direct_found, direct_match = check_direct_abuse(text)

    if direct_found:

        return {
            "label": "AGGRESSIVE",
            "blocked": True,
            "confidence": 0.95,
            "method": "direct_abuse",
            "category": "DIRECT_ABUSE",
            "reason": f"direct_abuse:{direct_match}",
            "matched_phrase": direct_match
        }


    # -----------------------------------------------------
    # STEP 2
    # ML prediction (exact same preprocess_for_ml used during training)
    # -----------------------------------------------------

    cleaned_for_ml = preprocess_for_ml(text)

    text_vector = vectorizer.transform([
        cleaned_for_ml if cleaned_for_ml else str(text).lower()
    ])

    probabilities = model.predict_proba(
        text_vector
    )[0]

    classes = list(getattr(model, "classes_", range(len(probabilities))))
    aggressive_index = next(
        (i for i, label in enumerate(classes)
         if str(label).strip().upper() in {"1", "AGGRESSIVE"}),
        min(1, len(probabilities) - 1),
    )
    safe_index = next(
        (i for i in range(len(probabilities)) if i != aggressive_index),
        aggressive_index,
    )
    safe_probability = float(probabilities[safe_index])
    aggressive_probability = float(probabilities[aggressive_index])


    # -----------------------------------------------------
    # STEP 3
    # ML threshold (with conservative margin for framed reported speech)
    # -----------------------------------------------------

    effective_threshold = float(threshold)
    if _REPORTED_SPEECH_LEAD_RE.search(cleaned_for_ml):
        effective_threshold = min(0.98, effective_threshold + REPORTED_SPEECH_THRESHOLD_MARGIN)

    if aggressive_probability >= effective_threshold:

        return {
            "label": "AGGRESSIVE",
            "blocked": True,
            "confidence": aggressive_probability,
            "method": "ml",
            "category": "AGGRESSIVE",
            "reason": "ml_threshold_exceeded"
        }


    # -----------------------------------------------------
    # SAFE
    # -----------------------------------------------------

    return {
        "label": "SAFE",
        "blocked": False,
        "confidence": safe_probability,
        "method": "ml",
        "category": "SAFE",
        "reason": "ml_model"
    }