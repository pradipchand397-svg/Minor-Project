"""
clean_labels.py
================

Removes rows from labels.csv whose referenced image file no longer
exists on disk -- e.g. after manually deleting blank/bad images from
data/generated/images/. Run this BEFORE split_dataset.py so the CSV
that feeds everything downstream is accurate at the source, rather
than relying on each script to defensively skip missing files.

Usage
-----
    python clean_labels.py --labels data/generated/labels.csv --images data/generated/images
"""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
import sys
from pathlib import Path

logger = logging.getLogger("clean_labels")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        The parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        description="Remove labels.csv rows whose image file no longer exists."
    )
    parser.add_argument("--labels", type=Path, default=Path("data/generated/labels.csv"))
    parser.add_argument("--images", type=Path, default=Path("data/generated/images"))
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating a labels.csv.bak backup before overwriting.",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def clean_labels(labels_path: Path, images_dir: Path, make_backup: bool = True) -> tuple[int, int]:
    """Rewrite a labels CSV keeping only rows whose image file exists.

    Args:
        labels_path: Path to the ``filename,label`` CSV file.
        images_dir: Directory the ``filename`` column is relative to.
        make_backup: If True, copy the original file to
            ``<labels_path>.bak`` before overwriting it.

    Returns:
        A ``(kept, removed)`` tuple with row counts.

    Raises:
        FileNotFoundError: If ``labels_path`` does not exist.
    """
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    with labels_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, ("filename", "label"))
        rows = list(reader)

    kept_rows = []
    removed_rows = []
    for row in rows:
        if len(row) < 2:
            continue
        filename = row[0]
        if (images_dir / filename).is_file():
            kept_rows.append(row)
        else:
            removed_rows.append(row)

    if make_backup:
        backup_path = labels_path.with_suffix(labels_path.suffix + ".bak")
        shutil.copy2(labels_path, backup_path)
        logger.info("Backed up original labels file to %s", backup_path)

    with labels_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(kept_rows)

    logger.info("Kept %d rows, removed %d rows with missing images", len(kept_rows), len(removed_rows))
    if removed_rows:
        sample = ", ".join(row[0] for row in removed_rows[:5])
        logger.info("Example removed filenames: %s%s", sample, " ..." if len(removed_rows) > 5 else "")

    return len(kept_rows), len(removed_rows)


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

    try:
        clean_labels(args.labels, args.images, make_backup=not args.no_backup)
    except FileNotFoundError as exc:
        logger.error("Cleanup aborted: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
