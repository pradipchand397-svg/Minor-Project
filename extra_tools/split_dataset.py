"""
split_dataset.py
=================

Splits an already-generated dataset (images/ + labels.csv, produced by
dataset/generate_dataset.py) into train / validation / test subsets.

The split is done by WORD, not by individual image. This matters
because each word has 10-15 near-duplicate image variations -- if we
split by image instead of by word, the model could see 12 variations
of "नेपाल" in train and 3 more variations of the exact same word in
test, which would make the test score artificially high (the model
already learned that word). Splitting by word keeps train/val/test
truly independent.

Usage
-----
    python split_dataset.py \\
        --labels data/generated/labels.csv \\
        --images data/generated/images \\
        --output data/split \\
        --train-ratio 0.8 \\
        --val-ratio 0.1 \\
        --test-ratio 0.1
python extra_tools/split_dataset.py --labels data/generated/labels.csv --images data/generated/images --output data/split
Output
------
data/split/
├── train/
│   ├── images/
│   └── labels.csv
├── val/
│   ├── images/
│   └── labels.csv
└── test/
    ├── images/
    └── labels.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger("split_dataset")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        The parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        description="Split a generated OCR dataset into train/val/test sets by word."
    )
    parser.add_argument("--labels", type=Path, default=Path("data/generated/labels.csv"))
    parser.add_argument("--images", type=Path, default=Path("data/generated/images"))
    parser.add_argument("--output", type=Path, default=Path("data/split"))
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mode",
        choices=["copy", "move"],
        default="copy",
        help="Copy images (keeps originals intact) or move them (default: copy)",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def read_labels(labels_path: Path) -> list[tuple[str, str]]:
    """Read (filename, label) rows from labels.csv.

    Args:
        labels_path: Path to the labels CSV file with a header row.

    Returns:
        A list of ``(filename, label)`` tuples.

    Raises:
        FileNotFoundError: If ``labels_path`` does not exist.
    """
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    rows: list[tuple[str, str]] = []
    with labels_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) >= 2:
                rows.append((row[0], row[1]))
    return rows


def group_by_word(rows: list[tuple[str, str]]) -> dict[str, list[str]]:
    """Group image filenames by their word label.

    Args:
        rows: List of ``(filename, label)`` tuples.

    Returns:
        Mapping from word -> list of filenames that show that word.
    """
    grouped: dict[str, list[str]] = defaultdict(list)
    for filename, label in rows:
        grouped[label].append(filename)
    return grouped


def split_words(
    words: list[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[list[str], list[str], list[str]]:
    """Randomly split a list of unique words into train/val/test groups.

    Args:
        words: List of unique word labels.
        train_ratio: Fraction of words assigned to train.
        val_ratio: Fraction of words assigned to validation.
        test_ratio: Fraction of words assigned to test.

    Returns:
        A ``(train_words, val_words, test_words)`` tuple.

    Raises:
        ValueError: If the ratios do not sum to (approximately) 1.0.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"train/val/test ratios must sum to 1.0, got {total_ratio}")

    shuffled = words.copy()
    random.shuffle(shuffled)

    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_words = shuffled[:n_train]
    val_words = shuffled[n_train:n_train + n_val]
    test_words = shuffled[n_train + n_val:]

    return train_words, val_words, test_words


def write_split(
    split_name: str,
    words: list[str],
    grouped: dict[str, list[str]],
    images_dir: Path,
    output_dir: Path,
    mode: str,
) -> int:
    """Copy/move images for a split and write its labels.csv.

    Args:
        split_name: One of ``"train"``, ``"val"``, ``"test"`` (used for
            logging only).
        words: Word labels assigned to this split.
        grouped: Mapping from word -> list of filenames, from
            :func:`group_by_word`.
        images_dir: Source directory containing the generated images.
        output_dir: Root output directory for this split (a
            ``images/`` subfolder and ``labels.csv`` are created
            inside it).
        mode: ``"copy"`` or ``"move"``.

    Returns:
        The number of images written for this split.
    """
    split_images_dir = output_dir / "images"
    split_images_dir.mkdir(parents=True, exist_ok=True)

    transfer = shutil.copy2 if mode == "copy" else shutil.move
    rows: list[tuple[str, str]] = []

    for word in words:
        for filename in grouped[word]:
            src = images_dir / filename
            dst = split_images_dir / filename
            if not src.is_file():
                logger.warning("Missing image, skipping: %s", src)
                continue
            transfer(src, dst)
            rows.append((filename, word))

    with (output_dir / "labels.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("filename", "label"))
        writer.writerows(rows)

    logger.info("%s: %d words, %d images -> %s", split_name, len(words), len(rows), output_dir)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        Process exit code (``0`` on success, ``1`` on failure).
    """
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    random.seed(args.seed)

    try:
        rows = read_labels(args.labels)
        grouped = group_by_word(rows)
        unique_words = list(grouped.keys())

        train_words, val_words, test_words = split_words(
            unique_words, args.train_ratio, args.val_ratio, args.test_ratio
        )

        total_images = 0
        total_images += write_split("train", train_words, grouped, args.images, args.output / "train", args.mode)
        total_images += write_split("val", val_words, grouped, args.images, args.output / "val", args.mode)
        total_images += write_split("test", test_words, grouped, args.images, args.output / "test", args.mode)

        logger.info(
            "Done. %d unique words -> %d train / %d val / %d test words, %d total images written to %s",
            len(unique_words), len(train_words), len(val_words), len(test_words), total_images, args.output,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Split aborted: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
