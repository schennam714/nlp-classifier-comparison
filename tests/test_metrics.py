import unittest

from src.metrics import compute_metrics


class MetricsTests(unittest.TestCase):
    def test_perfect_predictions(self):
        metrics = compute_metrics([0, 1, 2, 3], [0, 1, 2, 3])
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        for class_metrics in metrics["per_class"].values():
            self.assertAlmostEqual(class_metrics["precision"], 1.0)
            self.assertAlmostEqual(class_metrics["recall"], 1.0)
            self.assertAlmostEqual(class_metrics["f1"], 1.0)

    def test_macro_f1_includes_missing_predictions(self):
        metrics = compute_metrics([0, 1, 2, 3], [0, 0, 0, 0])
        self.assertAlmostEqual(metrics["accuracy"], 0.25)
        self.assertLess(metrics["macro_f1"], 0.25)
        self.assertEqual(metrics["confusion_matrix"][0][0], 1)
        self.assertEqual(metrics["confusion_matrix"][1][0], 1)
        self.assertEqual(metrics["confusion_matrix"][2][0], 1)
        self.assertEqual(metrics["confusion_matrix"][3][0], 1)


if __name__ == "__main__":
    unittest.main()

