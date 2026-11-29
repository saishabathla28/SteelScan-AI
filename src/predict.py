import math
from pathlib import Path
from time import perf_counter

from config import DECISION_THRESHOLD, LABELS
from src.preprocessing import model_input


def load_model(path):
    if not Path(path).is_file():
        raise FileNotFoundError("Trained model missing. Run python -m src.train first.")
    from tensorflow import keras

    return keras.models.load_model(path, compile=False)


def decision(probability, minimum_confidence):
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Invalid crack probability.")
    if not 0.5 <= minimum_confidence <= 1:
        raise ValueError("Minimum confidence must be between 0.5 and 1.")
    label = int(probability >= DECISION_THRESHOLD)
    confidence = probability if label else 1 - probability
    status = ("Manual Review" if confidence < minimum_confidence else LABELS[label])
    return {"prediction": LABELS[label], "status": status,
            "confidence": confidence, "crack_probability": probability}


def inspect(model, rgb, minimum_confidence, explain=False):
    start = perf_counter()
    size = model.input_shape[1]
    inputs, bounds = model_input(rgb, size)
    if explain:
        from src.gradcam import explain_image
        probability, heat = explain_image(model, inputs, bounds, rgb.shape[:2])
    else:
        probability, heat = float(model(inputs, training=False).numpy()[0, 0]), None
    result = decision(probability, minimum_confidence)
    result["processing_ms"] = (perf_counter() - start) * 1000
    return result, heat
