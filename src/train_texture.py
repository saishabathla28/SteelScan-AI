"""Reproduce the texture CNN without overwriting the app's checkpoint."""
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd
from PIL import Image

from config import APP_RESULTS, RAW, RESULTS
from src.preprocessing import read_rgb, resize
from src.texture_model import build_texture_model
from src.train import train
from src.utils import file_hash


def main():
    manifest = APP_RESULTS / "training_splits.csv"
    run = RESULTS / "texture-retrain"
    frame = pd.read_csv(manifest)
    frame = frame[frame.split.isin(["train", "validation"])].copy()
    with TemporaryDirectory() as directory:
        paths = []
        for row in frame.itertuples():
            source = RAW / row.source
            if not source.is_file():
                source = RAW.parent / "texture" / row.source
            target = Path(directory) / f"{row.digest}.png"
            pixels, _ = resize(read_rgb(source), 224)
            Image.fromarray(pixels).save(target)
            paths.append(target)
        frame["path"] = paths
        train(24, 16, 0.0005, builder=build_texture_model,
              splits_loader=lambda: (frame, 224, file_hash(manifest)),
              model_path=run / "steelscan_texture.keras", results_path=run)


if __name__ == "__main__":
    main()
