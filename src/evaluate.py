import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)

from config import DECISION_THRESHOLD, GRAPHS, LABELS, MODEL, RAW, RESULTS
from src.dataset import load_splits
from src.predict import load_model
from src.preprocessing import image_dataset, read_rgb
from src.utils import file_hash, read_json, write_json


def finish(fig, name):
    fig.tight_layout()
    fig.savefig(GRAPHS / f"{name}.png", dpi=150)
    plt.close(fig)


def show_examples(rows, name):
    if rows.empty:
        (GRAPHS / f"{name}.png").unlink(missing_ok=True)
        return
    fig, axes = plt.subplots(1, len(rows), figsize=(3.1 * len(rows), 3.5), squeeze=False)
    for axis, row in zip(axes[0], rows.itertuples(index=False)):
        axis.imshow(read_rgb(RAW / row.source))
        axis.set_title(f"True: {LABELS[row.label]}\nPred: {LABELS[row.prediction]}\n"
                       f"P(crack) = {row.probability:.4f}", fontsize=9)
        axis.axis("off")
    finish(fig, name)


def evaluate(batch_size):
    frame, size, split_hash = load_splits()
    model_hash = file_hash(MODEL)
    run = read_json(RESULTS / "training.json")
    if run["model_sha256"] != model_hash or run["splits_sha256"] != split_hash:
        raise ValueError("Model and split must belong to the same training run. Retrain first.")
    model = load_model(MODEL)
    test = frame[frame.split == "test"].copy()
    probabilities = model.predict(image_dataset(test, size, batch_size), verbose=0).ravel()
    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned invalid probabilities.")
    predictions = (probabilities >= DECISION_THRESHOLD).astype(int)
    truth = test.label.to_numpy()
    matrix = confusion_matrix(truth, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    auc = roc_auc_score(truth, probabilities)
    metrics = {
        "model_sha256": model_hash, "splits_sha256": split_hash,
        "threshold": DECISION_THRESHOLD, "test_images": len(test),
        "accuracy": accuracy_score(truth, predictions),
        "precision": precision_score(truth, predictions, zero_division=0),
        "recall": recall_score(truth, predictions, zero_division=0),
        "f1": f1_score(truth, predictions, zero_division=0),
        "auc": auc, "true_negative": tn, "false_positive": fp,
        "false_negative": fn, "true_positive": tp, "false_negative_rate": fn / (fn + tp),
        "classification_report": classification_report(
            truth, predictions, labels=[0, 1], target_names=LABELS, output_dict=True, zero_division=0),
    }
    GRAPHS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS,
                yticklabels=LABELS, ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual", title="Held-out confusion matrix")
    finish(fig, "confusion")
    fpr, tpr, _ = roc_curve(truth, probabilities)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Held-out ROC curve")
    ax.legend()
    finish(fig, "roc")
    for key in ("accuracy", "loss"):
        fig, ax = plt.subplots()
        for prefix, label in (("", "Training"), ("val_", "Validation")):
            values = run["history"][prefix + key]
            ax.plot(range(1, len(values) + 1), values, label=label)
        ax.set(xlabel="Epoch", ylabel=key.title(), title=f"Training and validation {key}")
        ax.legend()
        finish(fig, key)
    test["prediction"], test["probability"] = predictions, probabilities
    test["false_negative"] = (test.label == 1) & (test.prediction == 0)
    test = test.sort_values("false_negative", ascending=False, kind="stable")
    test[["source", "component", "label", "prediction", "probability", "false_negative"]].to_csv(
        RESULTS / "test_predictions.csv", index=False)
    show_examples(test[test.label == test.prediction].head(4), "correct")
    show_examples(test[test.label != test.prediction].head(4), "incorrect")
    write_json(RESULTS / "metrics.json", metrics)
    print(classification_report(truth, predictions, target_names=LABELS, zero_division=0))
    print(f"AUC {auc:.3f} | missed cracks {fn}/{fn + tp}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the saved checkpoint on held-out images.")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    try:
        evaluate(args.batch_size)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
