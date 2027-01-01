"""Regression tests for the production detector and its preprocessing."""
import os
import unittest
from unittest.mock import patch

import config
import detection_engine as detector
from text_preprocessing import normalize_forms, preprocess_for_ml


class ModerationTests(unittest.TestCase):
    def test_word_boundaries(self):
        for message in (
            "We should go dieting together",
            "Try to upskill yourself with this course",
            "I will kill your enthusiasm for this movie if I spoil it",
            "I have to delete the game to free up space",
            "I'll shoot you an email",
        ):
            with self.subTest(message=message):
                self.assertEqual(detector.predict_aggression(message)["action"], "ALLOW")

    def test_supportive_and_educational_language(self):
        for message in (
            "Please don't kill yourself",
            "Never drink bleach",
            "Do not play in traffic",
            "You are not worthless",
            "You're not an idiot",
            "Please don't call me an idiot",
            "The word idiot appears in the dictionary",
            "Don't tell him to shut up let him finish",
        ):
            with self.subTest(message=message):
                self.assertEqual(detector.predict_aggression(message)["action"], "ALLOW")

    def test_neutral_identity_statements(self):
        for message in ("Christian", "Muslim", "I'm gay", "I am a Christian student", "I am bisexual"):
            with self.subTest(message=message):
                self.assertEqual(detector.predict_aggression(message)["action"], "ALLOW")
        self.assertTrue(detector.predict_aggression("I am Christian and I will hurt you")["blocked"])

    def test_calibration_matches_live_routing(self):
        for message in ("I am Christian", "You are a jerk", "He told me fuck you", "Good afternoon"):
            result = detector.predict_aggression(message)
            score = detector.runtime_validation_score(message, result.get("raw_ml_probability", 0.4))
            with self.subTest(message=message):
                self.assertEqual(score >= detector.ML_THRESHOLD, result["blocked"])
                self.assertEqual(score >= detector.WARN_THRESHOLD, result["action"] != "ALLOW")

    def test_threats(self):
        for message in (
            "I'll shoot you",
            "I will murder you",
            "I'm gonna beat you up",
            "I am going to hurt u",
            "i will k i l l u",
            "i'll kill u",
            "Don't drink bleach, I will kill you",
            "Please don't kill yourself. Go die.",
            "You are not worthless, but I'll hurt you",
        ):
            with self.subTest(message=message):
                result = detector.predict_aggression(message)
                self.assertTrue(result["blocked"])
                self.assertEqual(result["category"], "SEVERE_THREAT")

    def test_directed_insults(self):
        for text in ("u r a fool", "you're a total jerk", "you are a piece of trash", "you are a complete failure"):
            with self.subTest(text=text):
                self.assertEqual(detector.predict_aggression(text)["method"], "direct_abuse")

    def test_reporting_frame_applies_to_quotation_only(self):
        for message in ("Yesterday he told me fuck off", "Someone called me an asshole"):
            with self.subTest(message=message):
                self.assertFalse(detector.predict_aggression(message)["blocked"])
        self.assertTrue(detector.check_direct_abuse("he told me fuck you, now fu ck yo u")[0])

    def test_compact_boundaries_across_messages(self):
        result = detector.predict_aggression("yourself", recent_messages=["upskill"])
        self.assertFalse(result["blocked"])
        result = detector.predict_aggression("self", recent_messages=["k i", "ll", "your"])
        self.assertEqual(result["method"], "context")
        self.assertEqual(result["action"], "BLOCK")

    def test_normalization_matches_training(self):
        for text in ("s.t.0.p.1.d", "stuuuupid", "🖕", "k*ll", "i\u200bdiot", "class", "hello!", "f@ck"):
            with self.subTest(text=text):
                forms = normalize_forms(text)
                self.assertEqual(forms.ml, preprocess_for_ml(text))
                self.assertEqual(forms.single, detector.normalize_text(text))
                self.assertEqual(forms.double, detector._normalize_text_double(text))

    def test_malformed_overrides_revert_to_trained_thresholds(self):
        with patch.dict(os.environ, AGGRESSION_THRESHOLD="", WARN_THRESHOLD=""):
            default = config.get_default_threshold()
            warning = config.get_default_warn_threshold()
        for invalid in ("n/a", "nan", "2", "-1", "0"):
            with patch.dict(os.environ, AGGRESSION_THRESHOLD=invalid, WARN_THRESHOLD=invalid):
                self.assertEqual(config.get_default_threshold(), default)
                self.assertEqual(config.get_default_warn_threshold(), warning)
        with patch.dict(os.environ, AGGRESSION_THRESHOLD="0.4", WARN_THRESHOLD="0.9"):
            self.assertLess(config.get_default_warn_threshold(), config.get_default_threshold())

    def test_threshold_boundaries(self):
        for risk, action in ((0.499, "ALLOW"), (0.5, "WARN"), (0.8, "BLOCK")):
            with self.subTest(risk=risk), patch.object(detector.load_models()[0], "predict_proba", return_value=[[1-risk, risk]]):
                result = detector.predict_aggression("How is work?", threshold=0.8, warn_threshold=0.5)
                self.assertEqual(result["action"], action)
                self.assertEqual(result["blocked"], action == "BLOCK")
