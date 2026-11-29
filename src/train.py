import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

from config import MODEL, RESULTS, SEED
from src.dataset import load_splits
from src.model import build_model
from src.preprocessing import image_dataset
from src.utils import file_hash, write_json


def train(epochs, batch_size, learning_rate, *, builder=build_model,
          splits_loader=load_splits, model_path=MODEL, results_path=RESULTS):
    graphs = results_path / "graphs"
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    frame, size, split_hash = splits_loader()
    train_frame = frame[frame.split == "train"]
    train_data = image_dataset(train_frame, size, batch_size, training=True)
    validation = image_dataset(frame[frame.split == "validation"], size, batch_size)
    model = builder(size, learning_rate, SEED)
    model.summary()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    graphs.mkdir(parents=True, exist_ok=True)
    checkpoint = model_path.with_name(f"{model_path.stem}-training.keras")
    counts = train_frame.label.value_counts()
    weights = {int(k): len(train_frame) / (2 * int(v)) for k, v in counts.items()}
    history = model.fit(
        train_data, validation_data=validation, epochs=epochs, class_weight=weights,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(checkpoint, save_best_only=True),
            tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(patience=2, factor=0.5, min_lr=1e-6),
        ],
    ).history
    images, _ = next(iter(train_data))
    example = images[:1]
    fig, axes = plt.subplots(1, 4, figsize=(10, 3))
    for i, axis in enumerate(axes):
        pixels = example if i == 0 else model.get_layer("training_augmentation")(example, training=True)
        axis.imshow(tf.clip_by_value(pixels[0], 0, 1))
        axis.set_title("Prepared" if i == 0 else f"Augmented view {i}")
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(graphs / "augmentation.png", dpi=150)
    plt.close(fig)
    checkpoint.replace(model_path)
    write_json(results_path / "training.json", {
        "model_sha256": file_hash(model_path), "splits_sha256": split_hash,
        "size": size, "seed": SEED, "batch_size": batch_size, "learning_rate": learning_rate,
        "class_weights": weights,
        "history": {key: [float(value) for value in values] for key, values in history.items()},
    })


def main():
    parser = argparse.ArgumentParser(description="Train the custom CNN.")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not (0 < args.learning_rate < 1):
        parser.error("Use positive epochs and batch size and a learning rate between 0 and 1.")
    try:
        train(args.epochs, args.batch_size, args.learning_rate)
    except (ValueError, OSError, tf.errors.OpError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
