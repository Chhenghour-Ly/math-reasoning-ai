"""Check mathematical correctness, reproducibility, split integrity, and storage."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from dataset import DEFAULT_DIRECTORY, SPLITS, generate_datasets, save_datasets


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = generate_datasets()

    def test_sizes_correctness_and_integer_values(self):
        self.assertEqual(set(self.datasets), set(SPLITS))
        for name, records in self.datasets.items():
            self.assertEqual(len(records), SPLITS[name][0])
            for a, b, c, x in records:
                self.assertTrue(all(type(v) is int for v in (a, b, c, x)))
                self.assertNotEqual(a, 0)
                self.assertEqual(a * x + b, c)
                self.assertEqual((c - b) / a, x)

    def test_uniqueness_and_split_integrity(self):
        seen = set()
        for records in self.datasets.values():
            equations = {(a, b, c) for a, b, c, x in records}
            self.assertEqual(len(equations), len(records))
            self.assertTrue(seen.isdisjoint(equations))
            seen.update(equations)
        self.assertEqual(len(seen), 7000)

    def test_documented_ranges(self):
        for name, records in self.datasets.items():
            for a, b, c, x in records:
                if name == "test_ood":
                    self.assertTrue(21 <= abs(a) <= 30)
                    self.assertTrue(50 <= abs(b) <= 100)
                    self.assertTrue(50 <= abs(x) <= 100)
                    self.assertTrue(950 <= abs(c) <= 3100)
                else:
                    self.assertTrue(1 <= abs(a) <= 10)
                    self.assertTrue(-20 <= b <= 20)
                    self.assertTrue(-20 <= x <= 20)
                    self.assertTrue(-220 <= c <= 220)

    def test_reproducibility(self):
        self.assertEqual(self.datasets, generate_datasets())

    def assert_saved_matches(self, directory):
        for name, records in self.datasets.items():
            with (directory / f"{name}.csv").open(newline="") as handle:
                reader = csv.reader(handle)
                self.assertEqual(next(reader), ["a", "b", "c", "x"])
                self.assertEqual([tuple(map(int, row)) for row in reader], records)
        metadata = json.loads((directory / "metadata.json").read_text())
        self.assertEqual(metadata["inputs"], ["a", "b", "c"])
        self.assertEqual(metadata["target"], "x")
        for name, (size, seed) in SPLITS.items():
            self.assertEqual(metadata["splits"][name], {"size": size, "seed": seed})

    def test_save_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = save_datasets(Path(temp) / "equations")
            self.assert_saved_matches(directory)
            sentinel = directory / "unrelated.txt"
            sentinel.write_text("preserve me")
            with self.assertRaises(FileExistsError):
                save_datasets(directory)
            self.assertEqual(sentinel.read_text(), "preserve me")
            self.assert_saved_matches(directory)

    def test_project_saved_data(self):
        self.assert_saved_matches(DEFAULT_DIRECTORY)


if __name__ == "__main__":
    unittest.main()
