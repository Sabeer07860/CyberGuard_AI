"""Test the evaluation process independently of the model's score."""
import unittest
from collections import Counter
from unittest.mock import patch

from evaluate_india import NATIVE, cases, metrics, replay


class IndianEvaluationTests(unittest.TestCase):
    def test_fixed_suite_integrity(self):
        rows = list(cases())
        self.assertEqual(len(rows), len(set(row["id"] for row in rows)))
        chat = [r for r in rows if r["suite"] == "Chat"]
        mhc = [r for r in rows if r["suite"] == "HateCheck"]
        self.assertEqual(Counter(r["gold"] for r in mhc), {"hateful": 2488, "non-hateful": 1077})
        self.assertEqual(len(set(r["scenario"] for r in mhc)), 27)
        self.assertEqual(Counter(r["expected"] for r in chat), {"BLOCK": 112, "DELIVER": 112})
        self.assertEqual(sum(bool(r["history"]) for r in chat), 20)
        for group in NATIVE:
            self.assertEqual(Counter(r["expected"] for r in chat if r["group"] == group),
                             {"BLOCK": 4, "DELIVER": 4})
        for r in chat:
            for text in [*r["history"], r["text"]]:
                self.assertTrue(0 < len(text.strip()) <= 2000)

    def test_warning_means_delivered(self):
        results = [
            {"expected": "BLOCK", "action": "WARN", "classifier_block": True},
            {"expected": "DELIVER", "action": "WARN", "classifier_block": False},
            {"expected": "BLOCK", "action": "BLOCK", "classifier_block": True},
            {"expected": "DELIVER", "action": "BLOCK", "classifier_block": False},
        ]
        score = metrics(results)
        self.assertEqual([score[k] for k in ["tp", "tn", "fp", "fn"]], [1, 1, 1, 1])
        self.assertEqual(score["accuracy"], 0.5)
        self.assertEqual(metrics(results, classifier=True)["accuracy"], 1)
        self.assertIsNone(metrics(results[:1])["precision"])

    @patch("evaluate_india.predict_aggression")
    def test_turns_replayed_and_cases_isolated(self, predict):
        blocked = {"blocked": True, "action": "BLOCK"}
        delivered = {"blocked": False, "action": "WARN"}
        predict.side_effect = [blocked, delivered, blocked, delivered]
        prior, final = replay({"history": ["first", "second"], "text": "third"})
        self.assertEqual(prior, ["BLOCK", "WARN"])
        self.assertTrue(final["blocked"])
        self.assertEqual(predict.call_args.kwargs["recent_messages"], [
            {"text": "", "blocked": True}, {"text": "second", "blocked": False}])
        replay({"history": [], "text": "separate"})
        self.assertEqual(predict.call_args.kwargs["recent_messages"], [])
