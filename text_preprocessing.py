"""Shared text normalization and preprocessing for CyberGuard AI.

Using one module across dataset preparation, model training, evaluation, and
live inference eliminates train/serve preprocessing skew while preserving
obfuscation robustness (leetspeak, homoglyphs, spaced letters, stretching).
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import NamedTuple


# Common obfuscated variants / typos mapped on whole-word boundaries.
OBFUSCATED_WORD_VARIANTS: dict[str, str] = {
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

# Common Cyrillic / Greek look-alike homoglyphs mapped to ASCII equivalents.
_HOMOGLYPH_TRANSLATION = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic a
        "\u0435": "e",  # Cyrillic e
        "\u043e": "o",  # Cyrillic o
        "\u0440": "p",  # Cyrillic p
        "\u0441": "c",  # Cyrillic c
        "\u0445": "x",  # Cyrillic x
        "\u0443": "y",  # Cyrillic y
        "\u0456": "i",  # Cyrillic i
        "\u0455": "s",  # Cyrillic s
        "\u0458": "j",  # Cyrillic j
        "\u043a": "k",  # Cyrillic k
        "\u043c": "m",  # Cyrillic m
        "\u0442": "t",  # Cyrillic t
        "\u03b1": "a",  # Greek alpha
        "\u03b5": "e",  # Greek epsilon
        "\u03bf": "o",  # Greek omicron
        "\u03c1": "p",  # Greek rho
        "\u03ba": "k",  # Greek kappa
        "\u03b9": "i",  # Greek iota
    }
)

# High-signal abusive/threat/sentiment emojis mapped to standalone ASCII tokens
# so real-time emoji abuse isn't silently dropped during punctuation cleanup.
_EMOJI_MAP: dict[str, str] = {
    "\U0001f595": " emomiddlefinger ",  # 🖕
    "\U0001f52a": " emoknife ",         # 🔪
    "\U0001f52b": " emogun ",           # 🔫
    "\U0001f4a3": " emobomb ",          # 💣
    "\u2620": " emoskullcross ",        # ☠
    "\U0001f480": " emoskull ",         # 💀
    "\U0001f921": " emoclown ",         # 🤡
    "\U0001f92e": " emovomit ",         # 🤮
    "\U0001f4a9": " emopoop ",          # 💩
    "\U0001f92c": " emoswearing ",      # 🤬
    "\U0001f621": " emoenraged ",       # 😡
    "\U0001f44a": " emofist ",          # 👊
    "\U0001fa78": " emoblood ",         # 🩸
    "\U0001f60a": " emosmile ",         # 😊
    "\u2764": " emoheart ",             # ❤
    "\U0001f44d": " emothumbsup ",      # 👍
    "\U0001f64f": " emopray ",          # 🙏
}
_EMOJI_TRANSLATION = str.maketrans(_EMOJI_MAP)

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u00ad\ufe0f]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_RETWEET_PREFIX_RE = re.compile(r"(?i)(?:^|\s)rt\s+(?=@)")
_MENTION_RE = re.compile(r"(?<!\w)@(?!ss(?:holes?)?\b)\w+")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]")
_SPACED_LETTERS_RE = re.compile(r"(?<!\S)([a-z013457@$!](?:\s+[a-z013457@$!]){2,})(?=\s|$)")
_COLLAPSE_TO_ONE_RE = re.compile(r"([a-z])\1+")
_COLLAPSE_TO_TWO_RE = re.compile(r"([a-z])\1{2,}")
_UNNATURAL_DOUBLE_RE = re.compile(r"([ahijkquvwxy])\1+")
_CENSORED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bf[\*\#\.\-\_]+(?:ck|k)\b"), "fuck"),
    (re.compile(r"\bk[\*\#\.\-\_]+l{1,2}\b"), "kill"),
    (re.compile(r"\bb[\*\#\.\-\_]+tch\b"), "bitch"),
    (re.compile(r"\ba[\*\#\.\-\_]{1,3}hole\b"), "asshole"),
    (re.compile(r"\bsh[\*\#\.\-\_]+t\b"), "shit"),
    (re.compile(r"\bc[\*\#\.\-\_]+nt\b"), "cunt"),
    (re.compile(r"\bp[\*\#\.\-\_]+ssy\b"), "pussy"),
    (re.compile(r"\bd[\*\#\.\-\_]+ck\b"), "dick"),
    (re.compile(r"\bm[\*\#\.\-\_]+ron\b"), "moron"),
)
_SHUTUP_RE = re.compile(r"\bshut+up\b")
_FUCKOFF_RE = re.compile(r"\bfuck+off\b")
_KILLYOURSELF_RE = re.compile(r"\bkill(?:your|ur)self\b")
_HANGYOURSELF_RE = re.compile(r"\bhang(?:your|ur)self\b")
_GODIE_RE = re.compile(r"\bgodie\b")
_URSELF_RE = re.compile(r"\burself\b")
_STFU_RE = re.compile(r"\bstfu\b")
_GTFO_RE = re.compile(r"\bgtfo\b")
_FCUK_RE = re.compile(r"\bfc+uk\b")
_WHITESPACE_RE = re.compile(r"\s+")
_VARIANT_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in OBFUSCATED_WORD_VARIANTS) + r")\b"
)

# Letter-adjacent leetspeak substitutions so normal numbers ("4 PM", "100%")
# and sentence-ending exclamation marks ("great job!") are not corrupted.
_LEET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"@(?=[a-z$])|(?<=[a-z])@"), "a"),
    (re.compile(r"\$(?=[a-z$])|(?<=[a-z$])\$"), "s"),
    (re.compile(r"(?<=[a-z])!(?=[a-z])|!(?=[a-z]{2})"), "i"),
    (re.compile(r"(?<=[a-z])1|1(?=[a-z])"), "i"),
    (re.compile(r"(?<=[a-z])3|3(?=[a-z])"), "e"),
    (re.compile(r"(?<=[a-z])0|0(?=[a-z])"), "o"),
    (re.compile(r"(?<=[a-z])4|4(?=[a-z])"), "a"),
    (re.compile(r"(?<=[a-z])5|5(?=[a-z])"), "s"),
    (re.compile(r"(?<=[a-z])7|7(?=[a-z])"), "t"),
)


def apply_variant_map(text: str) -> str:
    """Map whole-word obfuscated variants/typos to canonical forms."""
    return _VARIANT_RE.sub(lambda m: OBFUSCATED_WORD_VARIANTS[m.group(1)], text)


def base_normalize(text: str) -> str:
    """Shared cleanup: HTML unescape, NFKC, emojis, homoglyphs, URLs/@mentions, leetspeak, spacing.

    Preserves stopwords, negations, and normal double-letter spelling.
    """
    value = html.unescape(str(text))
    value = _ZERO_WIDTH_RE.sub("", value)
    value = value.translate(_EMOJI_TRANSLATION)
    value = unicodedata.normalize("NFKC", value).lower()
    # Strip combining diacritics so fück/k̇i̇l̇l normalize cleanly to ASCII.
    value = "".join(
        ch for ch in unicodedata.normalize("NFD", value)
        if unicodedata.category(ch) != "Mn"
    )
    value = value.translate(_HOMOGLYPH_TRANSLATION)

    # Remove Twitter retweet prefixes ("RT @user") and URLs.
    value = _RETWEET_PREFIX_RE.sub(" ", value)
    value = _URL_RE.sub(" ", value)

    # Remove standalone @mentions while keeping @ss / @sshole leetspeak intact.
    value = _MENTION_RE.sub(" ", value)

    # Decode asterisk/symbol-censored abusive words BEFORE stripping punctuation.
    for pattern, replacement in _CENSORED_PATTERNS:
        value = pattern.sub(replacement, value)

    # Preserve intentional double+ spaces as word boundaries ("y o u   i d i o t").
    value = _MULTI_SPACE_RE.sub(" | ", value)

    # Collapse space-separated obfuscation runs of 3+ single chars (e.g., "s t 0 p 1 d" -> "st0p1d")
    # BEFORE letter-adjacent leetspeak normalization so embedded digits decode cleanly.
    value = _SPACED_LETTERS_RE.sub(lambda m: m.group(1).replace(" ", ""), value)

    # Apply word-internal / letter-adjacent leetspeak normalization.
    # Run twice to handle adjacent obfuscations like "@$$hole" or "st0p1d".
    for _ in range(2):
        for pattern, replacement in _LEET_PATTERNS:
            value = pattern.sub(replacement, value)

    # Split by whitespace first so "s.t.u.p.i.d" and "i*d*i*o*t" stay separate words.
    cleaned_words: list[str] = []
    for word in value.split():
        if word == "|":
            cleaned_words.append("|")
            continue
        clean_w = _NON_ALNUM_RE.sub("", word)
        if clean_w:
            cleaned_words.append(clean_w)
    value = " ".join(cleaned_words)

    # Second pass in case punctuation removal exposed spaced single letters (e.g. "i. d. i. o. t").
    value = _SPACED_LETTERS_RE.sub(lambda m: m.group(1).replace(" ", ""), value)

    # Re-apply letter-adjacent leetspeak after punctuation stripping so dot-separated
    # forms like "s.t.0.p.1.d" -> "st0p1d" -> "stopid" decode cleanly.
    for _ in range(2):
        for pattern, replacement in _LEET_PATTERNS:
            value = pattern.sub(replacement, value)

    # Restore preserved word separators.
    value = value.replace("|", " ")

    # Normalize common intentional word joining, abbreviations, and spelling variations.
    value = _SHUTUP_RE.sub("shut up", value)
    value = _FUCKOFF_RE.sub("fuck off", value)
    value = _KILLYOURSELF_RE.sub("kill yourself", value)
    value = _HANGYOURSELF_RE.sub("hang yourself", value)
    value = _GODIE_RE.sub("go die", value)
    value = _URSELF_RE.sub("yourself", value)
    value = _STFU_RE.sub("shut the fuck up", value)
    value = _GTFO_RE.sub("get the fuck out", value)
    value = _FCUK_RE.sub("fuck", value)

    return _WHITESPACE_RE.sub(" ", value).strip()


def preprocess_for_ml(text: str) -> str:
    """Canonical preprocessing used identically for ML training, evaluation, and inference.

    Keeps stopwords/negations and preserves valid double letters ("good", "kill",
    "class", "ass", "well", "fool", "boss"), while collapsing stretched unnatural
    doubles (e.g., "stuuuupid" -> "stuupid" -> "stupid").
    """
    return _ml_form(base_normalize(text))


def _ml_form(base: str) -> str:
    value = _COLLAPSE_TO_TWO_RE.sub(r"\1\1", base)
    return apply_variant_map(_UNNATURAL_DOUBLE_RE.sub(r"\1", value))


def _single_form(base: str) -> str:
    return apply_variant_map(_COLLAPSE_TO_ONE_RE.sub(r"\1", base))


def _double_form(base: str) -> str:
    return apply_variant_map(_COLLAPSE_TO_TWO_RE.sub(r"\1\1", base))


def normalize_for_keywords_single(text: str) -> str:
    return _single_form(base_normalize(text))


def normalize_for_keywords_double(text: str) -> str:
    return _double_form(base_normalize(text))


class TextForms(NamedTuple):
    ml: str
    single: str
    double: str


def normalize_forms(text: str) -> TextForms:
    """Share the expensive Unicode and token cleanup within a single message."""
    base = base_normalize(text)
    return TextForms(_ml_form(base), _single_form(base), _double_form(base))


def dedup_key(text: str) -> str:
    """Normalized key used for duplicate & conflicting-label removal before splitting."""
    return preprocess_for_ml(text)
