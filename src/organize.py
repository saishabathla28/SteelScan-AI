"""Build a reviewable label manifest from explicitly chosen class folders."""
import argparse
import csv
from pathlib import Path
import re

from config import RAW


def organize(crack_dir, normal_dir, group_pattern, output):
    pattern = re.compile(group_pattern)
    if "component" not in pattern.groupindex:
        raise ValueError("Group pattern must include a named component capture.")
    entries = []
    for label, base in (("crack", crack_dir), ("normal", normal_dir)):
        base = base.resolve()
        if not base.is_dir() or not base.is_relative_to(RAW.resolve()):
            raise ValueError(f"Class folder must be inside {RAW}: {base}")
        count = 0
        for path in sorted(base.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp",
                                                               ".tiff", ".tif", ".webp"}:
                continue
            match = pattern.fullmatch(path.relative_to(base).with_suffix("").as_posix())
            if not match or not match["component"]:
                raise ValueError(f"Component pattern did not match {path}")
            entries.append((path.relative_to(RAW.resolve()).as_posix(), label, match["component"]))
            count += 1
        if not count:
            raise ValueError(f"No images found in {base}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image", "class", "component"))
        writer.writerows(entries)
    print(f"Wrote {len(entries)} views to {output}. Verify physical component IDs before preparing.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crack-dir", type=Path, required=True)
    parser.add_argument("--normal-dir", type=Path, required=True)
    parser.add_argument("--group-pattern", required=True)
    parser.add_argument("--output", type=Path, default=RAW / "labels.csv")
    args = parser.parse_args()
    try:
        organize(args.crack_dir, args.normal_dir, args.group_pattern, args.output)
    except (ValueError, OSError, re.error) as error:
        parser.exit(1, f"Could not organize data: {error}\n")


if __name__ == "__main__":
    main()
