"""Prepare a reviewed manifest of metal images without splitting capture groups."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import GRAPHS, LABELS, PROCESSED, RAW, SEED, SIZE
from src.preprocessing import read_rgb, resize
from src.utils import file_hash, write_json


def split_components(labels_by_component, seed=SEED):
    """Shuffle within classes and assign whole components to three partitions."""
    randomizer = random.Random(seed)
    assignments = {}
    for label in range(len(LABELS)):
        components = sorted(name for name, value in labels_by_component.items() if value == label)
        if len(components) < 3:
            raise ValueError("Need at least three independent components of each class.")
        randomizer.shuffle(components)
        train_end = min(len(components) - 2, round(0.7 * len(components)))
        holdout = len(components) - train_end
        # Alternate which split receives the extra component when the holdout is odd.
        val_end = train_end + (holdout + label % 2) // 2
        for name, part in (("train", components[:train_end]),
                           ("validation", components[train_end:val_end]),
                           ("test", components[val_end:])):
            assignments.update(dict.fromkeys(part, name))
    return assignments


def read_manifest(manifest):
    labels = {"normal": 0, "crack": 1}
    class_counts = Counter()
    labels_by_component = {}
    sources = set()
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"image", "class", "component"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest requires image,class,component columns.")
        rows = []
        for row in reader:
            relative = (row["image"] or "").strip()
            component = (row["component"] or "").strip()
            category = (row["class"] or "").strip()
            if not relative or not component or category not in labels:
                raise ValueError(f"Invalid image, class or component on line {reader.line_num}.")
            path = (RAW / relative).resolve()
            if not path.is_relative_to(RAW.resolve()):
                raise ValueError(f"Image path outside data/raw: {relative}")
            if not path.is_file():
                raise ValueError(f"Image does not exist: {relative}")
            if path in sources:
                raise ValueError(f"Each source image must appear once: {relative}")
            sources.add(path)
            label = labels[category]
            if labels_by_component.setdefault(component, label) != label:
                raise ValueError(f"A component has conflicting classes: {component}")
            rows.append((relative, path, component, label))
            class_counts[category] += 1
    return rows, class_counts


def prepare(manifest, size):
    sources, class_counts = read_manifest(manifest)
    GRAPHS.mkdir(parents=True, exist_ok=True)
    # Content-addressed cache keeps the previous model inputs readable.
    cache = PROCESSED / f"rgb-{size}"
    cache.mkdir(parents=True, exist_ok=True)
    by_digest = defaultdict(list)
    skipped = []
    for relative, path, component, label in sources:
        try:
            rgb = read_rgb(path)
        except ValueError as error:
            skipped.append({"image": relative, "reason": str(error)})
            continue
        digest = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
        target = cache / f"{digest}.png"
        if not target.exists():
            temporary = target.with_suffix(".tmp")
            Image.fromarray(resize(rgb, size)[0]).save(temporary, format="PNG")
            temporary.replace(target)
        by_digest[digest].append({"source": relative, "image": f"{cache.name}/{target.name}",
                                  "component": component, "label": label, "digest": digest,
                                  "size": size})
    rows = []
    for group in by_digest.values():
        # Exclude all copies if the same image was assigned to different components.
        if len({row["component"] for row in group}) == 1:
            rows.append(group[0])
            group = group[1:]
        for row in group:
            skipped.append({"image": row["source"], "reason": "Repeated decoded pixels"})
    if not rows:
        raise ValueError("No unique decodable images found.")
    assignment = split_components({row["component"]: row["label"] for row in rows})
    parts = ("train", "validation", "test")
    counts = {part: dict.fromkeys(LABELS, 0) for part in parts}
    for row in rows:
        row["split"] = assignment[row["component"]]
        counts[row["split"]][LABELS[row["label"]]] += 1

    for name, counts_by_label in counts.items():
        print(f"{name}: {counts_by_label}")
    print(f"Excluded {len(skipped)} corrupt or duplicate entries.")
    write_json(PROCESSED / "audit.json", {
        "size": size, "seed": SEED, "raw_class_counts": dict(class_counts),
        "class_counts_by_split": counts, "components": dict(Counter(assignment.values())),
        "excluded": skipped,
    })
    visualize(rows, counts)
    target = PROCESSED / "splits.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def visualize(rows, counts):
    chart, axis = plt.subplots(figsize=(7, 4))
    positions = range(len(counts))
    for i, label in enumerate(LABELS):
        bars = axis.bar([p + (i - 0.5) * 0.34 for p in positions],
                        [count[label] for count in counts.values()], width=0.34, label=label)
        axis.bar_label(bars, padding=3)
    axis.set(xticks=list(positions), xticklabels=list(counts), ylabel="Images",
             title="Image count by class and split")
    axis.margins(y=0.2)
    axis.legend()
    chart.tight_layout()
    chart.savefig(GRAPHS / "distribution.png", dpi=150)
    plt.close(chart)

    fig, axes = plt.subplots(2, 2, figsize=(8, 7), layout="constrained")
    for axis_row, label in zip(axes, range(2)):
        row = next(row for row in rows if row["label"] == label and row["split"] == "train")
        axis_row[0].imshow(read_rgb(RAW / row["source"]))
        axis_row[1].imshow(read_rgb(PROCESSED / row["image"]))
        category = "crack" if label else "non-defective"
        for axis, title in zip(axis_row, (f"Original · labeled {category}", "Letterboxed model input")):
            axis.set_title(title)
            axis.axis("off")
    fig.savefig(GRAPHS / "preprocessing.png", dpi=150)
    plt.close(fig)


def load_splits():
    import pandas as pd

    path = PROCESSED / "splits.csv"
    if not path.is_file():
        raise ValueError("Prepared dataset missing. Run python -m src.dataset first.")
    frame = pd.read_csv(path, dtype={"component": str})
    frame["path"] = frame.image.map(lambda value: PROCESSED / value)
    return frame, int(frame["size"].iloc[0]), file_hash(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=RAW / "labels.csv")
    parser.add_argument("--image-size", type=int, default=SIZE)
    args = parser.parse_args()
    if args.image_size < 32:
        parser.error("--image-size must be at least 32")
    try:
        prepare(args.manifest, args.image_size)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")


if __name__ == "__main__":
    main()
