import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from src import dataset
from src.utils import read_json


class DatasetTests(unittest.TestCase):
    def test_split_uses_whole_groups_and_both_classes(self):
        labels = {f"{label}-{i}": label for label in range(2) for i in range(10)}
        assignments = dataset.split_components(labels)
        self.assertEqual(assignments, dataset.split_components(labels))
        self.assertEqual(sum(value == "train" for value in assignments.values()), 14)
        for part in ("train", "validation", "test"):
            self.assertEqual({labels[name] for name, value in assignments.items() if value == part},
                             {0, 1})

    def test_excludes_corrupt_and_cross_group_duplicates(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw"
            raw.mkdir()
            rows = []
            for label, name in enumerate(("normal", "crack")):
                for i in range(7):
                    image = f"{name}-{i}.png"
                    Image.new("RGB", (16, 12), (i * 10 + label, 21, 42)).save(raw / image)
                    rows.append((image, name, f"{name}-{i}"))
            original = raw / "normal-0.png"
            (raw / "duplicate.png").write_bytes(original.read_bytes())
            (raw / "corrupt.png").write_bytes(b"not a PNG")
            rows.extend([("duplicate.png", "crack", "different"), ("corrupt.png", "normal", "invalid")])
            manifest = raw / "labels.csv"
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("image", "class", "component"))
                writer.writerows(rows)

            processed = root / "processed"
            with patch.multiple(dataset, RAW=raw, GRAPHS=root / "graphs", PROCESSED=processed):
                dataset.prepare(manifest, 32)
            audit = read_json(processed / "audit.json")
            self.assertEqual({row["image"] for row in audit["excluded"]},
                             {"normal-0.png", "duplicate.png", "corrupt.png"})
            with (processed / "splits.csv").open(newline="", encoding="utf-8") as file:
                output = list(csv.DictReader(file))
            self.assertEqual(len(output), 13)
            self.assertTrue(all((processed / row["image"]).is_file() for row in output))
