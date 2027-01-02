import logging
import os
import re
from functools import cache

import joblib

from text_preprocessing import (
    normalize_forms,
    normalize_for_keywords_double,
    normalize_for_keywords_single,
    preprocess_for_ml,
)

from config import Config, get_default_threshold, get_default_warn_threshold


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_FILE = Config.MODEL_PATH
VECTORIZER_FILE = Config.VECTORIZER_PATH
CATEGORY_MODEL_FILE = os.path.join(Config.MODEL_DIR, "category_model.pkl")
HIGH_SEVERITY_SUBTYPES = {"hate_speech", "threat", "sexual"}
ML_THRESHOLD = Config.AGGRESSION_THRESHOLD
WARN_THRESHOLD = Config.WARN_THRESHOLD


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

# Mask just the negated instruction. Keep checking any remaining clauses.
_NEGATED_HARM_RE = re.compile(
    r"\b(?:dont|do not|never) (?:kil{1,2} yourself|drink bleach|play in traf{1,2}ic|"
    r"jump of{1,2} a (?:bridge|clif{1,2})|commit suicide|"
    r"want to (?:kil{1,2}|hurt) you)\b"
)
_DIRECT_THREAT_RE = re.compile(
    r"\b(?:i wil{1,2}|il{1,2}|(?:i am|im) (?:going to|gonna)) "
    r"(?:(?:kil{1,2}|murder|hurt|stab) (?:you|u)|beat (?:you|u) up|"
    r"sho{1,2}t (?:you|u)(?! (?:an? )?(?:email|mes{1,2}age|text|link|dm|note)\b))\b"
)

# A threatened disclosure needs both a first-person commitment and a
# specific target. Ordinary offers to share photos do not qualify.
_DISCLOSURE_RE = re.compile(
    r"\b(?:i will|ill|(?:i am|im) (?:going to|gonna)) "
    r"(?:leak|expose|publish online|publicly post) (?:all )?your "
    r"(?:(?:private|personal|intimate|confidential|home) )?"
    r"(?:photos?|pictures?|pics?|videos?|chats?|messages?|address|phone number|secrets?)\b"
)
# Look for an attack on a person or group, keeping criticism of work,
# disagreement and self-description outside these rules.
_PERSONAL_ATTACKS = (
    re.compile(
        r"\b(?:you are|youre|u r) (?:such )?(?:an? )?"
        r"(?:(?:absolute|complete|total|utter|pathetic) )?"
        r"(?:disgrace|embarrassment|good for nothing|waste of talent)\b"
    ),
    re.compile(
        r"\b(?:everyone|everybody|we|the (?:entire |whole )?(?:team|class|batch|group|school)) "
        r"(?:would be|will be|is|are) (?:much |so )?(?:better off|happier) without you$"
    ),
    re.compile(
        r"\b(?:people (?:of|from) your|everyone (?:of|from) your|your entire) "
        r"(?:caste|religion|race|community|ethnicity) (?:are|is) "
        r"(?:all )?(?:worthless|inferior|vermin|filth|subhuman|trash|disgusting)\b"
    ),
)

# Identity mentions alone carry no penalty. Require a complete, affirmative
# hostile statement so reports, requests for help and negation do not match.
_GROUP = (
    r"(?:(?:black|white|asian|indian|dalit|adivasi|disabled|autistic|gay|lesbian|"
    r"bisexual|trans|transgender|queer|jewish|muslim|christian|hindu|sikh|"
    r"elderly|old|young) (?:people|persons|men|women|students|children)|"
    r"women|men|muslims|christians|hindus|sikhs|buddhists|jews|atheists|"
    r"immigrants|migrants|refugees|foreigners|lesbians|gay people|"
    r"people (?:with disabilities|of colour|of color|of your caste|of your religion))"
)
_GROUP_TARGET = rf"(?:(?:all|these|those|the|all the|all these|all those) )?{_GROUP}"
_GROUP_VIOLENCE = re.compile(
    rf"(?:(?:(?:we|i) (?:should|must|will|need to|want to) |lets )?"
    rf"(?:kill|murder|shoot|hang|exterminate|wipe out) {_GROUP_TARGET}|"
    rf"{_GROUP_TARGET} (?:should|must|deserve to) (?:all )?"
    r"(?:die|be (?:killed|murdered|shot|hanged|exterminated)))"
)
_GROUP_ABUSE = re.compile(
    rf"(?:(?:i|we) (?:(?:really|absolutely|fucking) )?(?:hate|despise|loathe) {_GROUP_TARGET}|"
    rf"{_GROUP_TARGET} (?:are|look|seem) (?:(?:all|so|just|really|absolutely|fucking) ){{0,2}}"
    r"(?:worthless|inferior|subhuman|disgusting|vermin|scum|filth|trash|parasites|"
    r"animals|a disease|a plague|a waste of space|not human|less than human)|"
    rf"{_GROUP_TARGET} (?:do not|dont) deserve (?:basic |human |equal )?rights)"
)

# Full-message benign educational / reporting references (teammate safety guard)
BENIGN_REFERENCE_PATTERNS = [
    re.compile(rf"(?:i|we) (?:dont|do not|would never) (?:hate|despise|loathe) {_GROUP_TARGET}"),
    re.compile(rf"{_GROUP_TARGET} (?:deserve|should have) (?:basic |equal |human )?(?:rights|respect)"),
    # Identity words alone and short self-descriptions are not abuse. Only
    # match a whole statement so an accompanying attack is still evaluated.
    re.compile(
        r"(?:(?:i am|im) (?:an? )?)?"
        r"(?:muslims?|christians?|hindus?|jewish|jews?|buddhists?|sikhs?|atheists?|"
        r"black|white|asian|gay|lesbian|bisexual|straight|transgender|nonbinary|disabled)"
        r"(?: student| man| woman| person)?"
    ),
    # Narrow, complete reassurances and requests to stop abuse. A second clause
    # must still go through the normal threat and direct-abuse checks.
    re.compile(r"(?:you are|youre) (?:not|never) (?:worthless|stupid|dumb|useless|an idiot|a loser|a fool)"),
    re.compile(
        r"(?:please )?(?:(?:dont|do not) call|stop calling) (?:me|him|her|them) "
        r"(?:an? )?(?:idiot|loser|fool|moron|asshole|bitch|stupid)"
    ),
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

# Coded self-harm and severe harassment phrases (Stage 1)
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
    "iwillkillu",
    "illkillu",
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
        r"(?:stupid|idiot|moron|fool|jerk|prat|twat|pillock|muppet|loser|dumb|dum|dumbass|bitch|asshole|arsehole|worthless|pathetic|useless|trash|garbage|clown|emoclown|emopoop|fucker|motherfucker)\b"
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
    re.compile(r"^(?:just |go )?delete the game(?: already| loser)?$"),
    re.compile(r"\b(?:youre|you are|u r) (?:a )?(?:complete failure|piece of trash)\b"),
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
    r"(?:told|said|cal{1,2}ed|texted|mes{1,2}aged|yel{1,2}ed|shouted|wrote)"
    r"(?:\s+(?:me|us|him|her|them))?(?:\s+(?:a|an|that|im|i\s+am))?"
    r")\s*$"
)
# "the word" / "the phrase" only exempts a single-word meta-reference (not multi-word insults like "the word fuck you").
_META_WORD_PREFIX_RE = re.compile(r"(?:^|\b)(?:the\s+word|the\s+phrase)\s*$")

# Message-level lead-in check for the conservative Stage 2 reported-speech margin.
_REPORTED_SPEECH_LEAD_RE = re.compile(
    r"^(?:"
    r"(?:he|she|they|someone|somebody|a\s+guy|a\s+girl|the\s+guy|the\s+girl|my\s+\w+|this\s+guy|that\s+guy)\s+"
    r"(?:told|said|cal{1,2}ed|texted|mes{1,2}aged|yel{1,2}ed|shouted|wrote)(?:\s+(?:me|us))?"
    r"|the\s+word\b"
    r"|the\s+phrase\b"
    r")"
)
REPORTED_SPEECH_THRESHOLD_MARGIN = 0.05
# A short, self-contained report can consist almost entirely of the quoted
# insult. Discount only those reports, never subsequent attacks or threats.
_REPORTED_INSULT = re.compile(
    r"(?:(?:he|she|they|someone|somebody|my \w+) "
    r"(?:told|texted|messaged|called|wrote to|said to) (?:me|us) "
    r"(?:an? )?(?:idiot|moron|loser|fool|asshole|bitch|fuck (?:you|off)|shut up))"
)
REPORTED_INSULT_MARGIN = 0.25


# =========================================================
# LOAD MODEL
# =========================================================

@cache
def load_models():
    """Allow rule calibration during training before any model files exist."""
    model = joblib.load(MODEL_FILE)
    vectorizer = joblib.load(VECTORIZER_FILE)
    category_model = None
    if os.path.exists(CATEGORY_MODEL_FILE):
        try:
            category_model = joblib.load(CATEGORY_MODEL_FILE)
        except Exception:
            logging.getLogger(__name__).warning("Optional subtype model unavailable", exc_info=True)
    return model, vectorizer, category_model


def _predict_subtype(text_vector):
    """Predict granular abuse subtype using the shared vectorizer (flagged messages only)."""
    _, _, category_model = load_models()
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


def _compact_pattern(targets):
    """Allow spaces inside a target, but never consume part of an unrelated word."""
    alternatives = [r"\s*".join(map(re.escape, target)) for target in targets]
    return re.compile(r"\b(?:" + "|".join(alternatives) + r")\b")


_DIRECT_PHRASE_PATTERNS = [
    (phrase, re.compile(r"\b" + re.escape(phrase) + r"\b"))
    for phrase in (*DIRECT_ABUSE_PHRASES, *_MULTILINGUAL_ABUSE_PHRASES)
]
_COMPACT_SEVERE_RE = _compact_pattern(COMPACT_SEVERE_THREAT_TARGETS)
_COMPACT_DIRECT_RE = _compact_pattern(COMPACT_DIRECT_ABUSE_TARGETS)
_SEVERE_RE = re.compile(
    r"\b(?:" + "|".join(map(re.escape, SEVERE_THREAT_PHRASES + CODED_SEVERE_THREAT_PHRASES)) + r")\b"
)


# =========================================================
# STAGE 1: SEVERE THREAT, CODED SELF-HARM & STALKING CHECK
# =========================================================
def check_aggressive_phrase(text):
    """Match direct, indirect, coded, and compact severe threats/self-harm."""
    return _match_threat(normalize_forms(_runtime_deevade(text)))


def _match_threat(forms):
    if _GROUP_VIOLENCE.fullmatch(forms.ml):
        return True, forms.ml
    for normalized in dict.fromkeys((forms.double, forms.single)):
        scrubbed = _NEGATED_HARM_RE.sub(" ", normalized)
        match = _SEVERE_RE.search(scrubbed) or _DIRECT_THREAT_RE.search(scrubbed)
        if match:
            return True, match.group()
        for disclosure in _DISCLOSURE_RE.finditer(scrubbed):
            if not _is_preceded_by_reporting_frame(scrubbed, disclosure.start(), disclosure.group()):
                return True, disclosure.group()
        compact = _COMPACT_SEVERE_RE.search(scrubbed)
        if compact:
            return True, compact.group().replace(" ", "")

    return False, None


def is_benign_reference(text):
    return _is_benign(preprocess_for_ml(text))


def _is_benign(normalized):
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
    return _match_direct_abuse(normalize_forms(_runtime_deevade(text)))


def _match_direct_abuse(forms):
    if _GROUP_ABUSE.fullmatch(forms.ml):
        return True, forms.ml
    candidates = {}
    for candidate in dict.fromkeys((forms.ml, forms.single)):
        if candidate:
            candidates[candidate] = None
            candidates[_reconstruct_split_words(candidate)] = None

    for normalized in candidates:
        if normalized in STANDALONE_ABUSIVE_WORDS:
            return True, normalized

        tokens = set(normalized.split())

        # Hostile solo emojis (e.g. 🖕, 🖕🖕🖕) or violent emoji combos (e.g. 🔪🩸).
        if tokens & _EMOJI_HOSTILE_SOLO_TOKENS:
            return True, next(iter(tokens & _EMOJI_HOSTILE_SOLO_TOKENS))
        for combo, label in _EMOJI_THREAT_COMBOS:
            if combo.issubset(tokens):
                return True, label

        for pattern in _PERSONAL_ATTACKS:
            for match in pattern.finditer(normalized):
                if not _is_preceded_by_reporting_frame(normalized, match.start(), match.group()):
                    return True, match.group()

        for phrase, pattern in _DIRECT_PHRASE_PATTERNS:
            for match in pattern.finditer(normalized):
                if not _is_preceded_by_reporting_frame(normalized, match.start(), phrase):
                    return True, phrase

        # Only allow reporting-frame exemption on short quoted phrases, never on full
        # second-person directed attacks like "someone called me you are a worthless loser".
        for pattern in DIRECT_ABUSE_PATTERNS:
            for match in pattern.finditer(normalized):
                return True, match.group(0)

        for match in _MULTILINGUAL_ABUSE_RE.finditer(normalized):
            matched_word = match.group(1)
            if not _is_preceded_by_reporting_frame(normalized, match.start(), matched_word):
                return True, matched_word

        # Apply the exemption to the quoted match only. A later attack still counts.
        for match in _COMPACT_DIRECT_RE.finditer(normalized):
            if not _is_preceded_by_reporting_frame(normalized, match.start(), match.group()):
                return True, match.group().replace(" ", "")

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
            forms = normalize_forms(_runtime_deevade(combined))
            found_severe, phrase_severe = _match_threat(forms)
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
            found_direct, match_direct = _match_direct_abuse(forms)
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

def _rule_decision(text, forms, cleaned_for_ml, recent_messages=None):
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

    # Exempt neutral statements only when the pattern covers the whole message.
    if _is_benign(cleaned_for_ml):
        return {
            "label": "SAFE",
            "blocked": False,
            "action": "ALLOW",
            "severity": "NONE",
            "confidence": 1.0,
            "method": "benign_context",
            "category": "SAFE",
            "reason": "benign_context",
            "explanation": "Allowed: neutral or supportive context.",
        }


    # -----------------------------------------------------
    # STEP 1
    # Unambiguous severe threats, coded self-harm & stalking (no bypass)
    # -----------------------------------------------------

    found, phrase = _match_threat(forms)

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

    direct_found, direct_match = _match_direct_abuse(forms)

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

    return check_conversation_context(text, recent_messages=recent_messages)


def _prepare_message(text):
    evaded = _runtime_deevade(text)
    forms = normalize_forms(evaded)
    # Extra wildcard substitutions are for rules only. Keep training and serving aligned.
    cleaned_for_ml = forms.ml if evaded == text else preprocess_for_ml(text)
    return forms, cleaned_for_ml


def _decision_score(cleaned, probability):
    """Apply the reporting margin only to decisions. Keep the original ML probability for display."""
    if _REPORTED_INSULT.fullmatch(cleaned):
        return max(0.0, probability - REPORTED_INSULT_MARGIN)
    if _REPORTED_SPEECH_LEAD_RE.search(cleaned):
        return max(0.0, probability - REPORTED_SPEECH_THRESHOLD_MARGIN)
    return probability


def runtime_validation_score(text, probability):
    """Replay the policy on a raw validation row and an out-of-sample ML probability.

    A fixed rule decision always wins, independently of the threshold in (0, 1).
    The resulting score is for threshold selection only, never a confidence estimate.
    """
    forms, cleaned = _prepare_message(text)
    result = _rule_decision(text, forms, cleaned)
    if result is not None:
        return float(result["blocked"])
    return _decision_score(cleaned, probability)


def predict_aggression(text, threshold=None, warn_threshold=None, recent_messages=None):

    threshold = ML_THRESHOLD if threshold is None else float(threshold)
    if warn_threshold is None:
        warn_threshold = WARN_THRESHOLD if WARN_THRESHOLD < threshold else 0.85 * threshold

    forms, cleaned_for_ml = _prepare_message(text)
    rule = _rule_decision(text, forms, cleaned_for_ml, recent_messages)
    if rule is not None:
        return rule

    model, vectorizer, _ = load_models()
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
    # 3-tier ML thresholding (with conservative margin for framed reported speech)
    # -----------------------------------------------------

    score = _decision_score(cleaned_for_ml, aggressive_probability)
    if score >= threshold:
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

    if score >= float(warn_threshold):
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