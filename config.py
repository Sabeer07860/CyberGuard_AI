"""
CyberGuard AI - Application Configuration
Loads settings from environment variables via python-dotenv.
"""

import json
import os
from dotenv import load_dotenv

load_dotenv()

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _threshold(env_key, metadata_key, fallback, upper=1.0):
    """Ignore blank, nonnumeric and out-of-range overrides, including NaN."""
    try:
        value = float(os.getenv(env_key, ""))
        if 0 < value < upper:
            return value
    except ValueError:
        pass
    try:
        with open(os.path.join(_BASE_DIR, "model", "model_metadata.json"), encoding="utf-8") as source:
            metadata = json.load(source)
    except (OSError, ValueError):
        return fallback
    if isinstance(metadata, dict):
        for key in ("runtime_" + metadata_key, metadata_key):
            try:
                value = float(metadata.get(key))
                if 0 < value < upper:
                    return value
            except (ValueError, TypeError):
                continue
    return fallback


def get_default_threshold():
    return _threshold("AGGRESSION_THRESHOLD", "threshold", 0.65)


def get_default_warn_threshold(block_threshold=None):
    block = get_default_threshold() if block_threshold is None else block_threshold
    return _threshold("WARN_THRESHOLD", "warn_threshold", min(0.55, block * 0.85), upper=block)


class Config:
    """Central configuration loaded from environment variables."""

    SECRET_KEY = os.getenv("SECRET_KEY")

    # MySQL / XAMPP
    MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_DB = os.getenv("MYSQL_DB", "cyber_aggression_copy")
    MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))

    # ML detection
    AGGRESSION_THRESHOLD = get_default_threshold()
    WARN_THRESHOLD = get_default_warn_threshold(AGGRESSION_THRESHOLD)

    # Bind to the LAN by default for the phone browser workflow; set HOST=127.0.0.1
    # when the app should only be reachable from this computer.
    HOST = os.getenv("HOST", "0.0.0.0")
    DEBUG = os.getenv("DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}
    _cors_origins = os.getenv("CORS_ALLOWED_ORIGINS", "").strip()
    CORS_ALLOWED_ORIGINS = [origin.strip() for origin in _cors_origins.split(",") if origin.strip()] or None
    SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "false").strip().lower() in {
        "1", "true", "yes", "on"
    }

    # Session
    SESSION_EXPIRY_HOURS = int(os.getenv("SESSION_EXPIRY_HOURS", "24"))
    PERMANENT_SESSION_LIFETIME = 3600 * SESSION_EXPIRY_HOURS

    # File paths
    BASE_DIR = _BASE_DIR
    MODEL_DIR = os.path.join(BASE_DIR, "model")
    MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
    VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")
    METADATA_PATH = os.path.join(MODEL_DIR, "model_metadata.json")
    LOG_DIR = os.path.join(BASE_DIR, "logs")

    # Chat limits
    MAX_MESSAGE_LENGTH = 2000
    MESSAGES_PER_PAGE = 50
    # Four blocked messages means the user has offended more than three times.
    ABUSIVE_USER_FLAG_THRESHOLD = 4

    # Violation risk thresholds
    RISK_THRESHOLDS = {
        "LOW": 1,
        "MEDIUM": 3,
        "HIGH": 6,
        "CRITICAL": 10,
    }
