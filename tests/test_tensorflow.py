from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(find_spec("tensorflow"), "TensorFlow environment unavailable")
class TensorFlowTests(unittest.TestCase):
    def test_checkpoint_prediction_and_gradcam(self):
        from src.model import build_model
        from src.predict import inspect, load_model

        with TemporaryDirectory() as directory:
            model = build_model(32, 0.001, 321)
            path = Path(directory) / "test.keras"
            model.save(path)
            image = np.indices((47, 65)).sum(axis=0).astype(np.uint8)
            image = np.repeat(image[..., None], 3, axis=-1)
            restored = load_model(path)
            plain, _ = inspect(restored, image, 0.7)
            explained, heat = inspect(restored, image, 0.7, explain=True)
            self.assertAlmostEqual(plain["crack_probability"], explained["crack_probability"])
            self.assertEqual(heat.shape, image.shape[:2])
            self.assertTrue(np.isfinite(heat).all())
            self.assertGreaterEqual(float(heat.min()), 0)
            self.assertLessEqual(float(heat.max()), 1)

    def test_one_training_step_updates_weights(self):
        from src.model import build_model

        model = build_model(32, 0.001, 321)
        image = np.random.default_rng(321).random((4, 32, 32, 3), dtype=np.float32)
        before = model.get_layer("crack_logit").get_weights()[0].copy()
        result = model.train_on_batch(image, np.array([[1], [0], [1], [0]], dtype=np.float32),
                                      return_dict=True)
        self.assertTrue(np.isfinite(result["loss"]))
        self.assertFalse(np.array_equal(before, model.get_layer("crack_logit").get_weights()[0]))
