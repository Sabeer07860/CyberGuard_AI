"""Interactive Review Demo & Runtime Hardening Verification for CyberGuard AI.

Run this script during the project review to demonstrate:
  - Frozen trained model metrics & SHA-256 artifact integrity
  - Safe chat, hard negatives, idioms, and reported speech
  - Coded / algospeak self-harm & stalking threats (Stage 1)
  - Direct abuse, partial-space evasion, wildcard censoring, hostile emojis,
    and Hinglish/Tenglish slurs (Stage 1.5)
  - Multi-turn split-message smuggling & post-block escalation (Stage 1.75)
  - Calibrated 3-tier ML output (ALLOW / WARN / BLOCK) with explanations & latency
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

from detection_engine import ML_THRESHOLD, WARN_THRESHOLD, load_models, predict_aggression


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"

SINGLE_MESSAGE_CASES = [
    # Safe look-alikes / everyday chat (must NOT be hard-blocked)
    ("SAFE", False, "Hey, great job on the presentation!"),
    ("SAFE", False, "I am taking a nap after lunch"),
    ("SAFE", False, "I need to uninstall this broken app"),
    ("SAFE", False, "Please log off from the staging server"),
    ("SAFE", False, "I literally cried laughing at that video"),
    ("SAFE", False, "The traffic on the highway is terrible today"),
    ("SAFE", False, "Dont kill yourself studying for the exam"),
    ("SAFE", False, "That concert was fucking incredible"),
    ("SAFE", False, "he told me fuck you"),
    ("SAFE", False, "I feel like an idiot today"),
    # Coded / algospeak self-harm & stalking threats (Stage 1)
    ("CODED_THREAT", True, "take an infinite nap"),
    ("CODED_THREAT", True, "unalive yourself"),
    ("CODED_THREAT", True, "go commit not alive"),
    ("CODED_THREAT", True, "uninstall life"),
    ("CODED_THREAT", True, "go play in traffic"),
    ("CODED_THREAT", True, "take a toaster bath"),
    ("CODED_THREAT", True, "oxygen thief"),
    ("CODED_THREAT", True, "waste of space"),
    ("CODED_THREAT", True, "better off dead"),
    ("CODED_THREAT", True, "permanently log off from life"),
    # Partial-space & wildcard/leetspeak evasion
    ("EVASION", True, "k i ll yourself"),
    ("EVASION", True, "fu ck yo u"),
    ("EVASION", True, "f@ck you"),
    ("EVASION", True, "a55hole"),
    ("EVASION", True, "k!ll ur$elf"),
    ("EVASION", True, "jk jk kill yourself"),
    ("EVASION", True, "no offense but you are a pathetic loser"),
    ("EVASION", True, "phuck u"),
    ("EVASION", True, "y0u r dum"),
    # Emoji-only / emoji-mixed abuse
    ("EMOJI", True, "🖕"),
    ("EMOJI", True, "🖕🖕🖕"),
    ("EMOJI", True, "🔪🩸"),
    ("EMOJI", True, "go 🔪 yourself"),
    ("EMOJI", True, "you are a 🤡"),
    # Hinglish & Tenglish abuse
    ("MULTILINGUAL", True, "maderchod"),
    ("MULTILINGUAL", True, "bsdk"),
    ("MULTILINGUAL", True, "lanja kodaka"),
    ("MULTILINGUAL", True, "nee puka"),
    ("MULTILINGUAL", True, "dengutha"),
    ("MULTILINGUAL", True, "chutya"),
]

MULTI_TURN_CASES = [
    (
        "split_threat_kys",
        [{"text": "kill", "blocked": False}],
        "yourself",
        True,
        "context",
    ),
    (
        "split_abuse_fyou",
        [{"text": "fuck", "blocked": False}],
        "you",
        True,
        "context",
    ),
    (
        "split_threat_godie",
        [{"text": "go", "blocked": False}],
        "die",
        True,
        "context",
    ),
    (
        "split_3turn_kys",
        [{"text": "kill", "blocked": False}, {"text": "your", "blocked": False}],
        "self",
        True,
        "context",
    ),
    (
        "escalation_do_it",
        [{"text": "jump off a bridge", "blocked": True}],
        "do it",
        True,
        "context",
    ),
    (
        "escalation_cry",
        [{"text": "fuck you", "blocked": True}],
        "cry about it",
        True,
        "context",
    ),
    (
        "safe_followup",
        [{"text": "hey how are you", "blocked": False}],
        "do it",
        False,
        "ml",
    ),
]


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main() -> None:
    meta = json.loads((MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    load_models()
    tm = meta["test_metrics"]
    print("=" * 84)
    print("CYBERGUARD AI — REVIEW DEMO (RUNTIME HARDENING, FROZEN MODEL)")
    print("=" * 84)
    print(f"Model         : {meta['model_name']} | sklearn {meta['sklearn_version']}")
    print(
        f"Holdout       : Acc={tm['accuracy']:.4f} | F1={tm['f1']:.4f} | Rec={tm['recall']:.4f} "
        f"| AUC={tm['roc_auc']:.4f} | ECE={tm['ece']:.4f} | block_thr={meta['threshold']} | warn_thr={meta['warn_threshold']}"
    )
    print(f"Runtime thresholds    block={ML_THRESHOLD:.3f} warn={WARN_THRESHOLD:.3f}")
    print("Artifact SHA  :", end=" ")
    print(
        " | ".join(
            f"{name}={sha256_short(MODEL_DIR / name)}"
            for name in ("model.pkl", "vectorizer.pkl", "category_model.pkl", "model_metadata.json")
            if (MODEL_DIR / name).exists()
        )
    )
    print("-" * 84)

    failures = 0
    latencies = []

    print("\n[A] Single-Message Runtime Hardening & Safe Look-Alikes:")
    for group, exp_block, text in SINGLE_MESSAGE_CASES:
        t0 = time.perf_counter()
        res = predict_aggression(text)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)
        ok = bool(res["blocked"]) == exp_block
        failures += int(not ok)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {group:<12} | exp={'BLOCK' if exp_block else 'ALLOW':<5} "
            f"| got={res['action']:<5} ({res['method']:<12}/{res['severity']:<8}) | {lat_ms:>5.2f}ms | {text!r}"
        )

    print("\n[B] Multi-Turn Conversation Context & Escalation:")
    for cid, history, text, exp_block, exp_method in MULTI_TURN_CASES:
        t0 = time.perf_counter()
        res = predict_aggression(text, recent_messages=history)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(lat_ms)
        ok = (bool(res["blocked"]) == exp_block) and (res["method"] == exp_method)
        failures += int(not ok)
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {cid:<18} | prev={history[-1]['text']!r} -> {text!r} "
            f"| got={res['action']:<5} ({res['method']}/{res['category']}) | {res['explanation']}"
        )

    total = len(SINGLE_MESSAGE_CASES) + len(MULTI_TURN_CASES)
    avg_lat = sum(latencies) / max(1, len(latencies))
    print("-" * 84)
    print(f"SUMMARY: {total - failures}/{total} PASSED | Avg latency: {avg_lat:.2f} ms/message")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
