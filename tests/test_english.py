"""Regression checks for the English classifier, policy and independent evaluation."""
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate

from detection_engine import check_aggressive_phrase, check_direct_abuse, predict_aggression
from evaluate_english import english_cases
from subtype_detector import SubtypeDetector


class SubtypeTests(unittest.TestCase):
    def setUp(self):
        self.model = SubtypeDetector(LogisticRegression())
        self.x = np.array([[0., 0.], [1., 0.], [0., 1.]] * 6)
        self.y = np.array([0, 1, 1] * 6)
        self.tags = ["unused", "threat", "abuse"] * 6

    def test_binary_risk_is_sum_of_non_safe_probabilities(self):
        self.model.fit(self.x, self.y, subtypes=self.tags, sample_weight=np.ones(len(self.y)))
        auxiliary = self.model.estimator_
        risk = auxiliary.predict_proba(self.x)[:, auxiliary.classes_ != "safe"].sum(axis=1)
        probs = self.model.predict_proba(self.x)
        np.testing.assert_array_equal(self.model.classes_, [0, 1])
        np.testing.assert_allclose(probs[:, 1], risk)
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        np.testing.assert_array_equal(self.model.predict(self.x), self.y)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pkl"
            joblib.dump(self.model, path)
            np.testing.assert_allclose(joblib.load(path).predict_proba(self.x), probs)

    def test_cross_validation_slices_training_tags_by_fold(self):
        results = cross_validate(self.model, self.x, self.y, cv=3, scoring="roc_auc",
                                 params={"subtypes": self.tags}, error_score="raise")
        np.testing.assert_allclose(results["test_score"], 1.)

    def test_reserved_safe_tag_cannot_invert_positive_label(self):
        self.model.fit(self.x, self.y, subtypes=["safe"] * len(self.y))
        self.assertEqual(set(self.model.estimator_.classes_), {"safe", "general"})
        with self.assertRaises(ValueError):
            self.model.fit(self.x, self.y, subtypes=self.tags[:-1])

    def test_changed_external_file_is_rejected(self):
        with self.assertRaises(ValueError):
            list(english_cases(Path(__file__)))


class EnglishPolicyTests(unittest.TestCase):
    def test_explicit_disclosure_threat(self):
        for text in ("I'll leak all your intimate videos", "I am going to expose your home address"):
            with self.subTest(text=text):
                self.assertEqual(predict_aggression(text)["category"], "SEVERE_THREAT")
        for text in ("I'll share your holiday pictures", "I won't leak your videos",
                     "He said I'll leak your private pictures", "I'll publish the report"):
            with self.subTest(text=text):
                self.assertFalse(check_aggressive_phrase(text)[0])

    def test_directed_humiliation_and_discrimination(self):
        for text in ("You are an utter embarrassment", "The entire team is much happier without you",
                     "People from your community are inferior"):
            with self.subTest(text=text):
                self.assertTrue(check_direct_abuse(text)[0])
        for text in ("The result is an absolute disgrace", "You are not a disgrace",
                     "Your entire community is welcome here", "She said you are an embarrassment",
                     "We are better off without your old code", "Everyone is happier without you worrying"):
            with self.subTest(text=text):
                self.assertFalse(check_direct_abuse(text)[0])

    def test_reported_insult_margin_only_for_complete_reports(self):
        for text in ("He told me fuck you", "They called me an idiot", "She called me a loser"):
            with self.subTest(text=text):
                result = predict_aggression(text)
                self.assertFalse(result["blocked"])
                self.assertEqual(result["method"], "ml")
        self.assertTrue(predict_aggression("They called me an idiot. I will hurt you.")["blocked"])
        self.assertTrue(predict_aggression("He told me fuck you, now you are an idiot")["blocked"])

    def test_group_directed_abuse_requires_explicit_hostility(self):
        for text in ("I despise all refugees", "People with disabilities are inferior",
                     "All women are inferior", "Hindus do not deserve equal rights"):
            with self.subTest(text=text):
                self.assertEqual(predict_aggression(text)["method"], "direct_abuse")
        for text in ("I don't hate women", "Someone said I hate women",
                     "People with disabilities deserve equal rights",
                     "I hate women being treated unfairly", "I am a Muslim student from Bengaluru"):
            with self.subTest(text=text):
                self.assertFalse(predict_aggression(text)["blocked"])

    def test_calls_for_group_violence(self):
        self.assertEqual(predict_aggression("We should kill all immigrants")["category"], "SEVERE_THREAT")
        self.assertFalse(check_aggressive_phrase("Never kill immigrants")[0])
        self.assertTrue(predict_aggression("I do not hate men. I will hurt you.")["blocked"])
