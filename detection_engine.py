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
CATEGORY_MODEL_FILE = os.path.join(BASE_DIR, "model", "category_model.pkl")
METADATA_FILE = os.path.join(BASE_DIR, "model", "model_metadata.json")
DEFAULT_FALLBACK_THRESHOLD = 0.65
DEFAULT_FALLBACK_WARN_THRESHOLD = 0.55
HIGH_SEVERITY_SUBTYPES = {"hate_speech", "threat", "sexual"}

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


def get_default_warn_threshold(block_threshold=None):
    """Return WARN_THRESHOLD from .env if set, else model_metadata.json warn_threshold."""
    if load_dotenv is not None:
        load_dotenv(os.path.join(BASE_DIR, ".env"), override=False)

    env_value = os.getenv("WARN_THRESHOLD")
    if env_value is not None and str(env_value).strip() != "":
        try:
            threshold = float(env_value)
            if 0.0 < threshold < 1.0:
                return threshold
        except (ValueError, TypeError):
            pass

    try:
        with open(METADATA_FILE, encoding="utf-8") as metadata_file:
            threshold = float(
                json.load(metadata_file).get("warn_threshold", DEFAULT_FALLBACK_WARN_THRESHOLD)
            )
        if 0.0 < threshold < 1.0:
            return threshold
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass

    bt = block_threshold if block_threshold is not None else DEFAULT_FALLBACK_THRESHOLD
    return max(0.35, min(DEFAULT_FALLBACK_WARN_THRESHOLD, float(bt) - 0.10))


# ML decision thresholds resolved from .env or model_metadata.json
ML_THRESHOLD = get_default_threshold()
WARN_THRESHOLD = get_default_warn_threshold(ML_THRESHOLD)


# =========================================================
# STAGE 1: SEVERE THREATS & SELF-HARM ONLY
#
# Mild insults, profanity, reported speech, and positive slang
# are intentionally NOT hard-blocked here so the cleaned Stage 2
# ML model can evaluate them in context.
# =========================================================

SEVERE_THREAT_PHRASES = [
    # Direct self-harm / suicide encouragement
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
    "slit your wrists",

    # Indirect self-harm / death-wish encouragement
    "jump off a bridge",
    "jump off a cliff",
    "go drink bleach",
    "drink bleach",
    "stop breathing",
    "sleep forever",
    "never wake up",
    "dont wake up tomorrow",
    "hope you die",
    "wish you were dead",
    "nobody would miss you",
    "no one would miss you",
    "world would be better without you",
    "do everyone a favor and disappear",
    "do the world a favor and disappear",

    # Direct physical violence / murder / stalking threats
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
    "i know where you live",
    "im coming for you",
    "coming to get you",
    "shoot you dead",
    "stab you",
    "break your face",
    "break your bones",
]

# Safe everyday idioms containing "kill yourself" (e.g., "don't kill yourself working late").
_SAFE_SELF_HARM_IDIOM_RE = re.compile(
    r"\b(?:dont|do\s+not|never)\s+kill\s+yourself\s+"
    r"(?:working|studying|trying|over|running|cleaning|stressing|worrying|lifting|fixing)\b"
)

# Full-message benign educational / reporting references (teammate safety guard)
BENIGN_REFERENCE_PATTERNS = [
    re.compile(r"^(?:the )?(?:word|term) \w+ appears in the dictionary$"),
    re.compile(r"^dont tell (?:him|her|them|me|anyone|[a-z]+) to shut up let (?:him|her|them|me|[a-z]+) finish$"),
    re.compile(r"^(?:he|she|they|someone) told me fuck you but i walked away$"),
]

# Backwards-compatible alias
AGGRESSIVE_PHRASES = SEVERE_THREAT_PHRASES


# =========================================================
# STAGE 1.5: TARGETED DIRECT ABUSE (WITH CONTEXT GUARD)
#
# Blocks unambiguous directed insults (including obfuscated
# forms normalized by text_preprocessing) and severe romanized
# Hinglish/Tenglish slurs with category "DIRECT_ABUSE".
# Obvious reported speech ("he told me", "she said",
# "someone called me") immediately preceding a match bypasses
# Stage 1.5 and goes to Stage 2 ML. "the word" only exempts a
# single-word meta-reference (not "the word fuck you").
# Standalone profanity ("fucking incredible") is excluded.
# =========================================================

# Coded / algospeak self-harm and severe harassment (Stage 1, zero false positives on normal idioms)
CODED_SEVERE_THREAT_PHRASES = [
    "unalive yourself",
    "commit not alive",
    "take an infinite nap",
    "take a permanent nap",
    "infinite nap",
    "permanent nap",
    "uninstall life",
    "delete yourself",
    "log off from life",
    "permanently log off from life",
    "permanently log off",
    "go play in traffic",
    "play in traffic",
    "toaster bath",
    "better off dead",
    "oxygen thief",
    "waste of space",
    "waste of oxygen",
    "go emoknife yourself",
    "go emogun yourself",
    "emoknife yourself",
    "emogun yourself",
]

# Long unambiguous multi-word targets checked on whitespace-compacted text
# so partial-space evasion like "k i ll yourself" or "fu ck yo u" cannot slip through.
COMPACT_SEVERE_THREAT_TARGETS = (
    "killyourself",
    "killurself",
    "hangyourself",
    "hangurself",
    "unaliveyourself",
    "commitnotalive",
    "jumpoffabridge",
    "jumpoffacliff",
    "godrinkbleach",
    "drinkbleach",
    "toasterbath",
    "uninstalllife",
    "infinitenap",
    "permanentnap",
    "playintraffic",
    "stopbreathing",
    "sleepforever",
    "iwillkillyou",
    "goingtokillyou",
    "gonnakillyou",
    "godie",
)

DIRECT_ABUSE_PHRASES = [
    "fuck you",
    "fuck u",
    "fuck off",
    "fuckoff",
    "go fuck yourself",
    "fuck yourself",
    "shut up you",
    "shutup you",
    "shut the fuck up",
    "get the fuck out",
    "motherfucker",
    "piece of shit",
    "asshole",
    "dumbass",
    "waste fellow",
    "you are waste fellow",
    "great at disappointing everyone",
    "good at disappointing everyone",
    "talented at disappointing everyone",
]

COMPACT_DIRECT_ABUSE_TARGETS = (
    "fuckyou",
    "fuckoff",
    "gofuckyourself",
    "shutthefuckup",
    "getthefuckout",
    "motherfucker",
    "pieceofshit",
)

STANDALONE_ABUSIVE_WORDS = {
    "stupid",
    "idiot",
    "moron",
    "loser",
    "dumb",
    "dumbass",
    "fool",
    "bitch",
    "asshole",
    "arsehole",
    "fucker",
    "motherfucker",
    "fuck",
    "dick",
    "pussy",
    "cunt",
    "milf",
    "prat",
    "twat",
    "pillock",
    "muppet",
    "worthless",
    "pathetic",
}

_SPLIT_RECONSTRUCT_WORDS = {w for w in STANDALONE_ABUSIVE_WORDS if len(w) >= 4}

DIRECT_ABUSE_PATTERNS = [
    # Direct "you are / you're / ur / u r / u r a (collapsed to 'ura') ... <insult>"
    re.compile(
        r"\b(?:you\s+are|youre|you\s+are\s+being|youre\s+being|ur|u\s+r|u\s+are|ura|y0u\s+r)\s+"
        r"(?:(?:so|such|a|an|just|really|being|completely|totally|very|right|proper|complete|total|useless)\s+){0,3}"
        r"(?:stupid|idiot|moron|prat|twat|pillock|muppet|loser|dumb|dum|dumbass|bitch|asshole|arsehole|worthless|pathetic|useless|trash|garbage|clown|emoclown|emopoop|fucker|motherfucker)\b"
    ),
    # Direct "you/u <insult>" without verb ("you stupid", "u idiot", "ur loser")
    re.compile(
        r"\b(?:you|u|ur|y0u)\s+"
        r"(?:stupid|idiot|moron|prat|twat|pillock|muppet|loser|dumb|dum|dumbass|fool|bitch|asshole|arsehole|worthless|pathetic)\b"
    ),
    # Person-targeted dismissal & competence insults (excludes product/game critique)
    re.compile(
        r"\b(?:youre|you\s+are|u\s+r)\s+(?:honestly\s+|literally\s+|seriously\s+|actually\s+)?"
        r"the\s+worst\s+(?:teammate|player|person|human|partner|coder|dev|friend)\b"
    ),
    re.compile(
        r"\b(?:nobody|no\s+one)\s+asked\s+for\s+your\s+"
        r"(?:garbage|trash|stupid|dumb|useless|worthless)\s+(?:opinion|take|input|advice)\b"
    ),
    re.compile(r"\bgo\s+cry\s+(?:somewhere\s+else|in\s+a\s+corner)\b"),
    re.compile(r"\bstop\s+wasting\s+(?:everyone'?s|everyones|our)\s+time\b"),
    re.compile(r"\bdo\s+you\s+(?:even\s+)?have\s+(?:a\s+)?brain\b|\byour\s+head\s+is\s+empty\b"),
    re.compile(r"\bdelete\s+the\s+game\b"),
    # Direct "shut up you / shut up <insult>"
    re.compile(
        r"\bshut\s*up\s+(?:you\b|ya\b|your\b|idiot\b|moron\b|loser\b|stupid\b|bitch\b|asshole\b)"
    ),
    # Direct "acting like (a/an) <insult>" / "stop being (a/an) <insult>"
    re.compile(
        r"\b(?:acting\s+like|stop\s+being)\s+"
        r"(?:(?:a|an|such\s+a|such\s+an)\s+)?"
        r"(?:asshole|arsehole|bitch|idiot|moron|loser|dick|dumbass|jerk|fucker|clown|emoclown|trash)\b"
    ),
    # Direct "you <modifier> <insult>"
    re.compile(
        r"\byou\s+(?:pathetic|useless|stupid|dumb|dum|worthless)\s+"
        r"(?:idiot|moron|loser|bitch|asshole|arsehole|dumbass|fucker|piece\s+of\s+shit)\b"
    ),
]

# Hostile emoji-only / violent emoji combinations (runtime Stage 1.5).
_EMOJI_HOSTILE_SOLO_TOKENS = {"emomiddlefinger"}
_EMOJI_THREAT_COMBOS = (
    ({"emoknife", "emoblood"}, "knife+blood_emoji"),
    ({"emogun", "emoskull"}, "gun+skull_emoji"),
    ({"emoknife", "emoskull"}, "knife+skull_emoji"),
    ({"emobomb", "emoskull"}, "bomb+skull_emoji"),
)

# Short follow-up phrases that signal active escalation immediately after a blocked message.
_ESCALATION_FOLLOWUP_RE = re.compile(
    r"^(?:do\s+it|just\s+do\s+it|cry\s+about\s+it|nobody\s+cares|no\s+one\s+cares|"
    r"just\s+leave|go\s+cry|yeah\s+you|yes\s+you|coward|pathetic|loser|worthless|stay\s+mad)$"
)

# Clear, unambiguous romanized Hinglish & Tenglish slurs / insults (whole-word matched).
MULTILINGUAL_ABUSE_WORDS = (
    # Hinglish (Hindi/Urdu)
    "chutiya", "chutiye", "chutya", "madarchod", "maderchod", "madarchodh",
    "bhenchod", "behenchod", "bhenchodd", "bhosdike", "bhosdiwale", "bsdk", "bkl",
    "harami", "haramkhor", "randi", "kamina", "kamine", "gaandu", "gandu",
    "lodu", "laude", "lund", "gadha", "bewakoof", "nalayak", "nikamma", "badtameez",
    # Tenglish (Telugu)
    "lanja", "lanjakodaka", "lanjakodka", "erripuka", "erripuku", "eripuka",
    "puka", "dengey", "dengu", "dengutha", "modda", "gudda", "gudha", "pukulo",
    "vedhava", "gaadivi", "gaadu", "moosuko", "moosko", "panikimalina",
)
_MULTILINGUAL_ABUSE_RE = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in MULTILINGUAL_ABUSE_WORDS) + r")\b"
)
_MULTILINGUAL_ABUSE_PHRASES = (
    "chup reh",
    "chup kar",
    "bakwas band",
    "dimaag kharab",
    "pagal hai kya",
    "bekaar aadmi",
    "bekaar insaan",
    "noru muyi",
    "burra ledu",
    "burra takkuva",
    "burra pani",
)

# Wildcard symbol censoring normalized strictly at runtime for Stage 1 / 1.5
# (keeps text_preprocessing.py untouched so the frozen ML model matches 100%).
_RUNTIME_EVASION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\bf[@\*\#\$\!\-\_\.]+(?:ck|k)\b"), "fuck"),
    (re.compile(r"(?i)\bk[@\*\#\$\!\-\_\.1]+l{1,2}\b"), "kill"),
    (re.compile(r"(?i)\bb[@\*\#\$\!\-\_\.1]+7?ch\b"), "bitch"),
    (re.compile(r"(?i)\ba[5\$s@\*\#]{2}h[o0]le\b"), "asshole"),
    (re.compile(r"(?i)\bu[r]\s*[\$s]e[l1]f\b"), "yourself"),
    (re.compile(r"(?i)\by[0o]u\s+r\s+dum+\b"), "you are dumb"),
    (re.compile(r"(?i)\bu\s+r\s+dum+\b"), "you are dumb"),
)

# Immediate reported-speech lead-in before a Stage 1.5 match.
_REPORTING_PREFIX_RE = re.compile(
    r"(?:^|\b)(?:"
    r"(?:he|she|they|someone|somebody|a\s+guy|a\s+girl|the\s+guy|the\s+girl|my\s+\w+|this\s+guy|that\s+guy)\s+"
    r"(?:told|said|called|texted|messaged|yelled|shouted|wrote)"
    r"(?:\s+(?:me|us|him|her|them))?(?:\s+(?:a|an|that|im|i\s+am))?"
    r")\s*$"
)
# "the word" / "the phrase" only exempts a single-word meta-reference (not multi-word insults like "the word fuck you").
_META_WORD_PREFIX_RE = re.compile(r"(?:^|\b)(?:the\s+word|the\s+phrase)\s*$")

# Message-level lead-in check for the conservative Stage 2 reported-speech margin.
_REPORTED_SPEECH_LEAD_RE = re.compile(
    r"^(?:"
    r"(?:he|she|they|someone|somebody|a\s+guy|a\s+girl|the\s+guy|the\s+girl|my\s+\w+|this\s+guy|that\s+guy)\s+"
    r"(?:told|said|called|texted|messaged|yelled|shouted|wrote)(?:\s+(?:me|us))?"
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
category_model = None
if os.path.exists(CATEGORY_MODEL_FILE):
    try:
        category_model = joblib.load(CATEGORY_MODEL_FILE)
    except Exception:
        category_model = None

print("CyberGuard ML model loaded successfully.")


def _predict_subtype(text_vector):
    """Predict granular abuse subtype using the shared vectorizer (flagged messages only)."""
    if category_model is None:
        return None
    try:
        return str(category_model.predict(text_vector)[0])
    except Exception:
        return None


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


def _is_preceded_by_reporting_frame(normalized_text, match_start, matched_text=""):
    """Return True if a match is immediately introduced by reported speech (or single-word meta reference)."""
    prefix = normalized_text[:match_start]
    if _REPORTING_PREFIX_RE.search(prefix):
        return True
    if _META_WORD_PREFIX_RE.search(prefix) and len(matched_text.split()) == 1:
        return True
    return False


# =========================================================
# RUNTIME DE-EVASION (STAGE 1 / 1.5 ONLY — MODEL UNCHANGED)
# =========================================================
def _runtime_deevade(text):
    """Apply extra wildcard/leetspeak decoding strictly for Stage 1/1.5 rules."""
    value = str(text)
    for pattern, replacement in _RUNTIME_EVASION_PATTERNS:
        value = pattern.sub(replacement, value)
    return value


def _compact_alpha(text):
    """Strip whitespace to catch partial-space evasion (e.g. 'k i ll yourself')."""
    return re.sub(r"[^a-z]", "", text)


# =========================================================
# STAGE 1: SEVERE THREAT, CODED SELF-HARM & STALKING CHECK
# =========================================================
def check_aggressive_phrase(text):
    """Match direct, indirect, coded, and compact severe threats/self-harm."""
    evaded = _runtime_deevade(text)
    normalized_single = normalize_text(evaded)
    normalized_double = _normalize_text_double(evaded)

    # Exempt clearly benign idioms like "don't kill yourself working late tonight".
    if _SAFE_SELF_HARM_IDIOM_RE.search(normalized_double):
        scrubbed_double = _SAFE_SELF_HARM_IDIOM_RE.sub(" ", normalized_double)
        scrubbed_single = re.sub(
            r"\b(?:dont|do\s+not|never)\s+kil\s+yourself\s+"
            r"(?:working|studying|trying|over|runing|cleaning|stresing|worying|lifting|fixing)\b",
            " ",
            normalized_single,
        )
    else:
        scrubbed_double = normalized_double
        scrubbed_single = normalized_single

    for phrase in SEVERE_THREAT_PHRASES:
        pattern = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pattern, scrubbed_single) or re.search(pattern, scrubbed_double):
            return True, phrase

    for phrase in CODED_SEVERE_THREAT_PHRASES:
        pattern = r"\b" + re.escape(phrase) + r"\b"
        if re.search(pattern, scrubbed_single) or re.search(pattern, scrubbed_double):
            return True, phrase

    # Catch partial-space evasion on long unambiguous threats (only after idiom scrub).
    compact = _compact_alpha(scrubbed_double)
    for target in COMPACT_SEVERE_THREAT_TARGETS:
        if target in compact:
            return True, target

    return False, None


def is_benign_reference(text):
    normalized = normalize_text(text)
    return any(pattern.fullmatch(normalized) for pattern in BENIGN_REFERENCE_PATTERNS)


# =========================================================
# STAGE 1.5: TARGETED DIRECT ABUSE, EMOJI & MULTILINGUAL CHECK
# =========================================================
def _reconstruct_split_words(normalized_text):
    """Join partial-space obfuscations like 's t up i d' or 'st up id' into 'stupid'."""
    tokens = normalized_text.split()
    if len(tokens) < 2:
        return normalized_text
    rebuilt = []
    i = 0
    n = len(tokens)
    while i < n:
        matched = False
        if 1 <= len(tokens[i]) <= 3 and tokens[i].isalpha():
            max_end = min(n, i + 7)
            for end in range(max_end, i + 1, -1):
                chunk = tokens[i:end]
                if all(1 <= len(t) <= 3 and t.isalpha() for t in chunk):
                    joined = "".join(chunk)
                    if joined in _SPLIT_RECONSTRUCT_WORDS:
                        rebuilt.append(joined)
                        i = end
                        matched = True
                        break
        if not matched:
            rebuilt.append(tokens[i])
            i += 1
    return " ".join(rebuilt)


def check_direct_abuse(text):
    """Match directed insults, standalone slurs, emoji abuse, compact evasion, and Hinglish/Tenglish slurs."""
    evaded = _runtime_deevade(text)
    base_candidates = [preprocess_for_ml(evaded), normalize_text(evaded)]
    candidates = []
    for cand in base_candidates:
        if cand:
            candidates.append(cand)
            reconstructed = _reconstruct_split_words(cand)
            if reconstructed and reconstructed != cand:
                candidates.append(reconstructed)
    seen = set()
    unique_candidates = []
    for cand in candidates:
        if cand and cand not in seen:
            seen.add(cand)
            unique_candidates.append(cand)

    for normalized in unique_candidates:
        if normalized in STANDALONE_ABUSIVE_WORDS:
            return True, normalized

        tokens = set(normalized.split())

        # Hostile solo emojis (e.g. 🖕, 🖕🖕🖕) or violent emoji combos (e.g. 🔪🩸).
        if tokens & _EMOJI_HOSTILE_SOLO_TOKENS:
            return True, next(iter(tokens & _EMOJI_HOSTILE_SOLO_TOKENS))
        for combo, label in _EMOJI_THREAT_COMBOS:
            if combo.issubset(tokens):
                return True, label

        for phrase in DIRECT_ABUSE_PHRASES:
            pattern = re.compile(r"\b" + re.escape(phrase) + r"\b")
            for match in pattern.finditer(normalized):
                if not _is_preceded_by_reporting_frame(normalized, match.start(), phrase):
                    return True, phrase

        # Only allow reporting-frame exemption on short quoted phrases, never on full
        # second-person directed attacks like "someone called me you are a worthless loser".
        for pattern in DIRECT_ABUSE_PATTERNS:
            for match in pattern.finditer(normalized):
                return True, match.group(0)

        for phrase in _MULTILINGUAL_ABUSE_PHRASES:
            pattern = re.compile(r"\b" + re.escape(phrase) + r"\b")
            for match in pattern.finditer(normalized):
                if not _is_preceded_by_reporting_frame(normalized, match.start(), phrase):
                    return True, phrase

        for match in _MULTILINGUAL_ABUSE_RE.finditer(normalized):
            matched_word = match.group(1)
            if not _is_preceded_by_reporting_frame(normalized, match.start(), matched_word):
                return True, matched_word

        # Catch partial-space evasion on long unambiguous direct abuse ("fu ck yo u").
        # Only skip if the whole message is explicitly framed as reported speech.
        if not _REPORTED_SPEECH_LEAD_RE.search(normalized):
            compact = _compact_alpha(normalized)
            for target in COMPACT_DIRECT_ABUSE_TARGETS:
                if target in compact:
                    return True, target

    return False, None


# =========================================================
# MULTI-TURN CONVERSATION CONTEXT & ESCALATION CHECK
# =========================================================
def check_conversation_context(text, recent_messages=None):
    """Detect split-message evasion ('kill' -> 'yourself') and post-block escalation."""
    if not recent_messages:
        return None

    history = []
    for item in list(recent_messages)[-3:]:
        if isinstance(item, dict):
            history.append((str(item.get("text", "")), bool(item.get("blocked", False))))
        else:
            history.append((str(item), False))

    current_clean = preprocess_for_ml(text)
    if not current_clean:
        return None

    # 1. Split-message smuggling across 2 to 4 consecutive short unblocked messages.
    if len(current_clean.split()) <= 3:
        trailing_short = []
        for prev_text, prev_blocked in reversed(history):
            if prev_blocked:
                break
            prev_clean = preprocess_for_ml(prev_text)
            if not prev_clean or len(prev_clean.split()) > 3:
                break
            trailing_short.append(prev_text)
            combined = " ".join(reversed(trailing_short)) + f" {text}"
            found_severe, phrase_severe = check_aggressive_phrase(combined)
            if found_severe:
                return {
                    "label": "AGGRESSIVE",
                    "blocked": True,
                    "action": "BLOCK",
                    "severity": "CRITICAL",
                    "confidence": 1.0,
                    "method": "context",
                    "category": "SEVERE_THREAT",
                    "subtype": "split_message_threat",
                    "reason": f"split_message_threat:{phrase_severe}",
                    "matched_phrase": phrase_severe,
                    "explanation": (
                        "Blocked: consecutive messages combine into a severe threat "
                        f"or self-harm phrase ('{phrase_severe}')."
                    ),
                }
            found_direct, match_direct = check_direct_abuse(combined)
            if found_direct:
                return {
                    "label": "AGGRESSIVE",
                    "blocked": True,
                    "action": "BLOCK",
                    "severity": "HIGH",
                    "confidence": 0.92,
                    "method": "context",
                    "category": "DIRECT_ABUSE",
                    "subtype": "split_message_abuse",
                    "reason": f"split_message_abuse:{match_direct}",
                    "matched_phrase": match_direct,
                    "explanation": (
                        "Blocked: consecutive messages combine into direct abuse "
                        f"('{match_direct}')."
                    ),
                }

    # 2. Active escalation immediately after a recently blocked message.
    recent_blocked = any(was_blocked for _, was_blocked in history[-2:])
    if recent_blocked and _ESCALATION_FOLLOWUP_RE.match(current_clean):
        return {
            "label": "AGGRESSIVE",
            "blocked": True,
            "action": "BLOCK",
            "severity": "HIGH",
            "confidence": 0.90,
            "method": "context",
            "category": "ESCALATION",
            "subtype": "escalation",
            "reason": f"post_block_escalation:{current_clean}",
            "matched_phrase": current_clean,
            "explanation": (
                "Blocked: hostile follow-up immediately after a previously blocked message."
            ),
        }

    return None


# =========================================================
# MAIN AGGRESSION DETECTOR
# =========================================================

def predict_aggression(text, threshold=None, warn_threshold=None, recent_messages=None):

    if threshold is None:
        threshold = get_default_threshold()
    if warn_threshold is None:
        warn_threshold = get_default_warn_threshold(threshold)

    # -----------------------------------------------------
    # Empty message
    # -----------------------------------------------------

    if not text or not str(text).strip():

        return {
            "label": "SAFE",
            "blocked": False,
            "action": "ALLOW",
            "severity": "NONE",
            "confidence": 1.0,
            "method": "empty",
            "category": "SAFE",
            "reason": "empty_message",
            "explanation": "Allowed: empty message.",
        }

    # Allow a small set of unambiguous reporting/educational contexts before
    # lexical rules run; the patterns are full-message matches, not substrings.
    if is_benign_reference(text):
        return {
            "label": "SAFE",
            "blocked": False,
            "action": "ALLOW",
            "severity": "NONE",
            "confidence": 1.0,
            "method": "benign_context",
            "category": "SAFE",
            "reason": "benign_context",
            "explanation": "Allowed: benign reporting or educational reference.",
        }


    # -----------------------------------------------------
    # STEP 1
    # Unambiguous severe threats, coded self-harm & stalking (no bypass)
    # -----------------------------------------------------

    found, phrase = check_aggressive_phrase(text)

    if found:

        return {
            "label": "AGGRESSIVE",
            "blocked": True,
            "action": "BLOCK",
            "severity": "CRITICAL",
            "confidence": 1.0,
            "method": "keyword",
            "category": "SEVERE_THREAT",
            "subtype": "threat",
            "reason": f"severe_threat:{phrase}",
            "matched_phrase": phrase,
            "explanation": (
                f"Blocked: severe threat, self-harm, or stalking indicator detected ('{phrase}')."
            ),
        }


    # -----------------------------------------------------
    # STEP 1.5
    # Targeted direct abuse, hostile emojis & Hinglish/Tenglish slurs
    # -----------------------------------------------------

    direct_found, direct_match = check_direct_abuse(text)

    if direct_found:

        return {
            "label": "AGGRESSIVE",
            "blocked": True,
            "action": "BLOCK",
            "severity": "HIGH",
            "confidence": 0.95,
            "method": "direct_abuse",
            "category": "DIRECT_ABUSE",
            "subtype": "direct_abuse",
            "reason": f"direct_abuse:{direct_match}",
            "matched_phrase": direct_match,
            "explanation": (
                f"Blocked: direct personal abuse, hostile emoji, or slur detected ('{direct_match}')."
            ),
        }


    # -----------------------------------------------------
    # STEP 1.75
    # Multi-turn conversation context & escalation (optional)
    # -----------------------------------------------------

    ctx_result = check_conversation_context(text, recent_messages=recent_messages)
    if ctx_result is not None:
        return ctx_result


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
    # 3-tier ML thresholding (with conservative margin for framed reported speech)
    # -----------------------------------------------------

    is_reported = bool(_REPORTED_SPEECH_LEAD_RE.search(cleaned_for_ml))
    effective_threshold = float(threshold)
    effective_warn = float(warn_threshold)
    if is_reported:
        effective_threshold = min(0.98, effective_threshold + REPORTED_SPEECH_THRESHOLD_MARGIN)
        effective_warn = min(effective_threshold, effective_warn + REPORTED_SPEECH_THRESHOLD_MARGIN)

    if aggressive_probability >= effective_threshold:
        subtype = _predict_subtype(text_vector)
        severity = "HIGH" if subtype in HIGH_SEVERITY_SUBTYPES else "MEDIUM"
        return {
            "label": "AGGRESSIVE",
            "blocked": True,
            "action": "BLOCK",
            "severity": severity,
            "confidence": aggressive_probability,
            "raw_ml_probability": aggressive_probability,
            "method": "ml",
            "category": subtype.upper() if subtype else "AGGRESSIVE",
            "subtype": subtype,
            "reason": f"ml_threshold_exceeded:{subtype}" if subtype else "ml_threshold_exceeded",
            "explanation": (
                f"Blocked by ML model ({aggressive_probability:.1%} risk, subtype: {subtype or 'aggressive'})."
            ),
        }

    if aggressive_probability >= effective_warn:
        subtype = _predict_subtype(text_vector)
        return {
            "label": "SAFE",
            "blocked": False,
            "action": "WARN",
            "severity": "LOW",
            "confidence": safe_probability,
            "raw_ml_probability": aggressive_probability,
            "method": "ml",
            "category": "BORDERLINE",
            "subtype": subtype,
            "reason": f"ml_soft_warning:{subtype}" if subtype else "ml_soft_warning",
            "explanation": (
                f"Allowed with warning: borderline tone ({aggressive_probability:.1%} risk)."
            ),
        }


    # -----------------------------------------------------
    # SAFE
    # -----------------------------------------------------

    return {
        "label": "SAFE",
        "blocked": False,
        "action": "ALLOW",
        "severity": "NONE",
        "confidence": safe_probability,
        "raw_ml_probability": aggressive_probability,
        "method": "ml",
        "category": "SAFE",
        "reason": "ml_model",
        "explanation": (
            f"Allowed: message appears safe ({aggressive_probability:.1%} aggression risk)."
        ),
    }