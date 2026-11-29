import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from config import LABELS
from src.database import add_many, delete, history
from src.predict import decision, inspect, load_model
from src.preprocessing import model_input, read_rgb


class InspectionTests(unittest.TestCase):
    def test_decode_letterbox_and_normalize(self):
        file = io.BytesIO()
        Image.new("L", (20, 10), 255).save(file, format="PNG")
        file.seek(0)
        rgb = read_rgb(file)
        self.assertEqual(rgb.shape, (10, 20, 3))
        inputs, bounds = model_input(rgb, 32)
        self.assertEqual(inputs.shape, (1, 32, 32, 3))
        self.assertEqual(bounds, (0, 8, 32, 16))
        self.assertTrue(np.all(inputs[0, 8:24] == 1))
        self.assertTrue(np.all(inputs[0, :8] == 0))

    def test_corrupt_file(self):
        with self.assertRaisesRegex(ValueError, "decode"):
            read_rgb(io.BytesIO(b"invalid image"))

    def test_threshold_and_certainty(self):
        self.assertEqual(decision(0.5, 0.7)["prediction"], LABELS[1])
        self.assertEqual(decision(0.5, 0.7)["status"], "Manual Review")
        self.assertEqual(decision(0.24, 0.7)["status"], LABELS[0])
        self.assertEqual(decision(0.88, 0.7)["status"], LABELS[1])
        with self.assertRaises(ValueError):
            decision(float("nan"), 0.7)

    def test_prediction_prepares_input_and_calls_model(self):
        class Model:
            input_shape = (None, 32, 32, 3)

            def __call__(self, inputs, training):
                assert not training
                assert inputs.shape == (1, 32, 32, 3)
                assert inputs.max() == 1
                return self

            def numpy(self):
                return np.array([[0.90]])

        result, heat = inspect(Model(), np.full((20, 30, 3), 255, dtype=np.uint8), 0.7)
        self.assertEqual(result["prediction"], LABELS[1])
        self.assertGreaterEqual(result["processing_ms"], 0)
        self.assertIsNone(heat)

    def test_missing_model(self):
        with TemporaryDirectory() as location:
            with self.assertRaisesRegex(FileNotFoundError, "checkpoint|model"):
                load_model(Path(location) / "missing.keras")

    def test_save_query_delete_and_batch_rollback(self):
        with TemporaryDirectory() as location:
            path = Path(location) / "test.sqlite3"
            result = {**decision(0.88, 0.7), "processing_ms": 13.0}
            records = add_many([("plate.png", result), ("plate-2.png", result)], path)
            self.assertEqual([row["filename"] for row in history(path)], ["plate-2.png", "plate.png"])
            with self.assertRaises(KeyError):
                add_many([("good.png", result), ("bad.png", {})], path)
            self.assertEqual(len(history(path)), 2)
            delete([records[0]["id"]], path)
            self.assertEqual(len(history(path)), 1)


if __name__ == "__main__":
    unittest.main()
