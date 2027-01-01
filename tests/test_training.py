"""Small tests for calibration, held-out text handling, and the binary feature path."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from train_model import calibrate_runtime, load_data_frame, make_vectorizer


class TrainingTests(unittest.TestCase):
    def test_cleaning_preserves_raw_text_and_drops_cross_label_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.csv"
            path.write_text("text,label\nHello!,0\nhello,0\nYou idiot!,1\nambiguous,1\nAMBIGUOUS,0\n")
            frame = load_data_frame(path)
        self.assertEqual(frame["text"].tolist(), ["Hello!", "You idiot!"])
        self.assertEqual(frame["_key"].tolist(), ["hello", "you idiot"])

    def test_binary_word_weight_is_independent_of_repetition(self):
        vectorizer = make_vectorizer((1, 1), min_df=1, max_df=1.0, binary_words=True)
        features = vectorizer.fit_transform(["one two", "one one one two"])
        index = vectorizer.transformer_list[0][1].vocabulary_["one"]
        np.testing.assert_allclose(features[:, index].toarray().ravel(), [0.25, 0.25])

    def test_calibration_counts_rule_decisions(self):
        texts = ["I will hurt you", "I am Christian", "Good morning", "Please leave"]
        labels = np.array([1, 0, 0, 1])
        result = calibrate_runtime(texts, labels, [0.01, 0.99, 0.1, 0.9], 0.04, 0.10)
        self.assertEqual(result["runtime_validation_metrics"]["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertLess(result["runtime_warn_threshold"], result["runtime_threshold"])
