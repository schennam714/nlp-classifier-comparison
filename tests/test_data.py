import unittest

import pandas as pd

from src.data import stratified_take


class DataSplitTests(unittest.TestCase):
    def _toy_frame(self):
        rows = []
        for label in range(4):
            for i in range(10):
                rows.append(
                    {
                        "source_split": "toy",
                        "source_index": label * 10 + i,
                        "text": f"example {label}-{i}",
                        "label": label,
                        "label_name": str(label),
                    }
                )
        return pd.DataFrame(rows)

    def test_stratified_take_is_balanced(self):
        sample = stratified_take(self._toy_frame(), per_class=3, seed=371)
        self.assertEqual(len(sample), 12)
        self.assertEqual(sample["label"].value_counts().sort_index().tolist(), [3, 3, 3, 3])

    def test_stratified_take_is_deterministic(self):
        first = stratified_take(self._toy_frame(), per_class=4, seed=371)
        second = stratified_take(self._toy_frame(), per_class=4, seed=371)
        self.assertEqual(first["source_index"].tolist(), second["source_index"].tolist())

    def test_offset_avoids_overlap(self):
        first = stratified_take(self._toy_frame(), per_class=4, seed=371, offset=0)
        second = stratified_take(self._toy_frame(), per_class=4, seed=371, offset=4)
        self.assertTrue(set(first["source_index"]).isdisjoint(set(second["source_index"])))


if __name__ == "__main__":
    unittest.main()

