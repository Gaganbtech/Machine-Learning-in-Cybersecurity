"""
tests.unit.test_dataset_builder
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Unit tests for ml.preprocessing.dataset_builder.DatasetBuilder.
Validates zero data leakage across splits, class balance, and tool formatting.
"""

import unittest
from ml.preprocessing.dataset_builder import DatasetBuilder


class TestDatasetBuilder(unittest.TestCase):

    def setUp(self):
        # Use a small test count for rapid test suite execution
        self.builder = DatasetBuilder(seed=1337)

    def test_dataset_generation_and_balance(self):
        samples = self.builder.build_dataset(samples_per_class=20)
        self.assertGreaterEqual(len(samples), 60)

        labels = {s["label"] for s in samples}
        self.assertEqual(labels, set(self.builder.CLASSES))

        input_types = {s["input_type"] for s in samples}
        self.assertIn("prompt", input_types)
        self.assertIn("tool", input_types)

    def test_zero_leakage_group_split(self):
        samples = self.builder.build_dataset(samples_per_class=30)
        train, val, test = self.builder.split_group_leakage_free(
            samples, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15
        )

        train_groups = {s["template_group"] for s in train}
        val_groups = {s["template_group"] for s in val}
        test_groups = {s["template_group"] for s in test}

        # Assert zero intersection between groups across splits
        self.assertEqual(len(train_groups & val_groups), 0, "Leakage between train and val")
        self.assertEqual(len(train_groups & test_groups), 0, "Leakage between train and test")
        self.assertEqual(len(val_groups & test_groups), 0, "Leakage between val and test")

        # Assert no duplicate text strings across splits
        train_texts = {s["text"] for s in train}
        val_texts = {s["text"] for s in val}
        test_texts = {s["text"] for s in test}

        self.assertEqual(len(train_texts & val_texts), 0, "Duplicate texts between train and val")
        self.assertEqual(len(train_texts & test_texts), 0, "Duplicate texts between train and test")
        self.assertEqual(len(val_texts & test_texts), 0, "Duplicate texts between val and test")


if __name__ == "__main__":
    unittest.main()
