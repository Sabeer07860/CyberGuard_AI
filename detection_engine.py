import json
import os
import re
import joblib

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
# EXPLICIT AGGRESSIVE PHRASES
# =========================================================

AGGRESSIVE_PHRASES = [

    # Direct personal insults
    "you are an idiot",
    "you're an idiot",

    "you are stupid",
    "you're stupid",

    "you are a loser",
    "you're a loser",

    "you are a bitch",
    "you're a bitch",

    "you are an asshole",
    "you're an asshole",

    # Direct abusive phrases
    "fuck you",
    "fuck off",
    "shut up",
    "hate you",
    "go away",

    # Threatening / self-harm directed abuse
    "kill yourself",
    "die yourself",
    "go die",
    "just die",
    "kys",
    "worthless",
    "pathetic loser",
    "nobody wants you here",
    "waste of oxygen",
    "wasting everyones oxygen",
    "find you and hurt you",
    "will hurt you",
    "going to hurt you",
    "i will kill you",
    "going to kill you",

    # Joined forms
    "fuckoff",
    "shutup",

    # Direct abusive words
    "fucker",
    "motherfucker",
    "asshole",
]


# =========================================================
# LOAD MODEL
# =========================================================

print("Loading CyberGuard ML model...")

model = joblib.load(MODEL_FILE)
vectorizer = joblib.load(VECTORIZER_FILE)

print("CyberGuard ML model loaded successfully.")


# Common obfuscated variants / typos mapped on whole-word boundaries
OBFUSCATED_WORD_VARIANTS = {
    "stopid": "stupid",
    "stuped": "stupid",
    "stpid": "stupid",
    "stupd": "stupid",
    "idiet": "idiot",
    "ideot": "idiot",
    "idot": "idiot",
    "dummb": "dumb",
    "losr": "loser",
    "btch": "bitch",
    "biatch": "bitch",
    "bich": "bitch",
    "ashole": "asshole",
    "asshol": "asshole",
    "fuk": "fuck",
    "fck": "fuck",
    "fvck": "fuck",
    "phuck": "fuck",
    "fcuk": "fuck",
    "fuker": "fucker",
    "fcker": "fucker",
    "mothafucka": "motherfucker",
    "motherfuker": "motherfucker",
    "fuckyou": "fuck you",
    "pusy": "pussy",
    "cnt": "cunt",
    "dik": "dick",
    "dck": "dick",
}

_VARIANT_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in OBFUSCATED_WORD_VARIANTS) + r")\b"
)
_SPACED_LETTERS_PATTERN = re.compile(r"\b([a-z](?:\s+[a-z]){2,})\b")


# =========================================================
# TEXT NORMALIZATION
# =========================================================
def _base_normalize(text):
    """Apply shared lowercasing, leetspeak, word-boundary-safe punctuation cleanup, and spacing."""
    text = str(text).lower()

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Remove standalone @mentions while keeping @ss / @sshole leetspeak intact
    text = re.sub(
        r"(?<!\w)@(?!ss(?:holes?)?\b)\w+",
        " ",
        text
    )

    # Common character substitutions (leetspeak)
    text = text.replace("@", "a")
    text = text.replace("$", "s")
    text = text.replace("!", "i")
    text = text.replace("1", "i")
    text = text.replace("3", "e")
    text = text.replace("0", "o")
    text = re.sub(r"(?<=[a-z])4|4(?=[a-z])", "a", text)
    text = re.sub(r"(?<=[a-z])5|5(?=[a-z])", "s", text)
    text = re.sub(r"(?<=[a-z])7|7(?=[a-z])", "t", text)

    # Preserve intentional double+ spaces as word separators (e.g., "y o u   i d i o t")
    text = re.sub(r"\s{2,}", " | ", text)

    # Split by whitespace FIRST so "s.t.u.p.i.d" and "i*d*i*o*t" stay separate words
    cleaned_words = []
    for word in text.split():
        if word == "|":
            cleaned_words.append("|")
            continue
        clean_w = re.sub(r"[^a-z0-9]", "", word)
        if clean_w:
            cleaned_words.append(clean_w)
    text = " ".join(cleaned_words)

    # Collapse space-separated obfuscation runs of 3+ single letters (e.g., "i d i o t" -> "idiot")
    text = _SPACED_LETTERS_PATTERN.sub(
        lambda m: m.group(1).replace(" ", ""),
        text
    )

    # Restore word separators
    text = text.replace("|", " ")

    # Normalize common intentional word joining
    text = re.sub(
        r"\bshut+up\b",
        "shut up",
        text
    )

    text = re.sub(
        r"\bfuck+off\b",
        "fuck off",
        text
    )

    # Handle common spelling variation
    text = re.sub(
        r"\bfc+uk\b",
        "fuck",
        text
    )

    # Normalize whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def _apply_variant_map(text):
    """Map whole-word obfuscated variants/typos to canonical abusive words."""
    return _VARIANT_PATTERN.sub(
        lambda m: OBFUSCATED_WORD_VARIANTS[m.group(1)],
        text
    )


def normalize_text(text):
    """
    Normalize text before explicit phrase matching and ML inference.
    Handles punctuation, spacing, leetspeak, repeated letters, and common typos.
    """
    text = _base_normalize(text)

    # Collapse repeated consecutive letters down to 1 character:
    # dummmmb -> dumb, stuuupid -> stupid, shuuut -> shut
    text = re.sub(
        r"([a-z])\1+",
        r"\1",
        text
    )

    return _apply_variant_map(text)


def _normalize_text_double(text):
    """
    Normalize text preserving up to 2 consecutive repeated letters
    so words like 'ass', 'asshole', and 'pussy' retain double-s spelling
    without matching normal words like 'as'.
    """
    text = _base_normalize(text)
    text = re.sub(
        r"([a-z])\1{2,}",
        r"\1\1",
        text
    )
    return _apply_variant_map(text)


# =========================================================
# EXPLICIT PHRASE DETECTION
# =========================================================
def check_aggressive_phrase(text):

    normalized_single = normalize_text(text)
    normalized_double = _normalize_text_double(text)

    # -----------------------------------------------------
    # Exact standalone abusive words (including context-sensitive 'die')
    # -----------------------------------------------------
    standalone_only_words = {"die"}
    if (
        normalized_single in standalone_only_words
        or normalized_double in standalone_only_words
    ):
        return True, normalized_single

    # -----------------------------------------------------
    # Core abusive words matched on whole-word boundaries
    # -----------------------------------------------------
    core_abusive_words = (
        "stupid",
        "idiot",
        "loser",
        "dumb",
        "moron",
        "bitch",
        "asshole",
        "fucker",
        "motherfucker",
        "fuck",
        "dick",
        "pussy",
        "cunt",
        "milf",
    )

    for word in core_abusive_words:
        pattern = r"\b" + re.escape(word) + r"\b"
        if re.search(pattern, normalized_single) or re.search(pattern, normalized_double):
            return True, word

    # Check 'ass' only on the 2-letter-collapsed form so 'as' is never flagged
    # and word boundaries prevent matching 'assignment' or 'class'.
    if re.search(r"\bass\b", normalized_double):
        return True, "ass"

    # -----------------------------------------------------
    # Explicit phrases
    # -----------------------------------------------------
    for phrase in AGGRESSIVE_PHRASES:
        pattern = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pattern, normalized_single) or re.search(pattern, normalized_double):
            return True, phrase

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
            "method": "empty"
        }


    # -----------------------------------------------------
    # STEP 1
    # Explicit phrase detection
    # -----------------------------------------------------

    found, phrase = check_aggressive_phrase(text)

    if found:

        return {
            "label": "AGGRESSIVE",
            "blocked": True,
            "confidence": 1.0,
            "method": "keyword",
            "matched_phrase": phrase
        }


    # -----------------------------------------------------
    # STEP 2
    # ML prediction (using normalized text for obfuscation robustness)
    # -----------------------------------------------------

    cleaned_for_ml = normalize_text(text)

    text_vector = vectorizer.transform([
        cleaned_for_ml if cleaned_for_ml else str(text)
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
    # ML threshold
    # -----------------------------------------------------

    if aggressive_probability >= float(threshold):

        return {
            "label": "AGGRESSIVE",
            "blocked": True,
            "confidence": aggressive_probability,
            "method": "ml"
        }


    # -----------------------------------------------------
    # SAFE
    # -----------------------------------------------------

    return {
        "label": "SAFE",
        "blocked": False,
        "confidence": safe_probability,
        "method": "ml"
    }