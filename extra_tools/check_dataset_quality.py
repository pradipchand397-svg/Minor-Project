"""
check_dataset_quality.py
=========================

Scans a generated dataset (images/ + labels.csv) and flags images that
are likely unusable for training:

- **Blank / low-contrast**: text has little to no contrast against its
  background (e.g. similar-toned text and background color).
- **Cutoff**: text appears to be clipped by the image frame -- content
  touching an edge only partially, rather than a deliberate full
  rectangular border (signboards in this dataset sometimes have an
  intentional decorative border drawn around the whole edge, which
  this deliberately does NOT flag).

Does not delete anything by default -- writes a report so you can
review first. Pass --delete to remove flagged images directly (run
clean_labels.py afterward to keep labels.csv in sync).

KNOWN LIMITATION: cutoff detection reliably distinguishes genuine
clipped text from a straight, axis-aligned decorative border. It is
LESS reliable when a border has been rotated/perspective-warped by
augmentation (its coverage becomes partial rather than a clean ~100%,
which can look similar to genuine partial cutoff), or when a shadow
effect sits near an edge. In testing, this produced real false
positives. Treat "flagged" as "worth a quick look", not "definitely
bad" -- review the report (or at least a sample of it) before using
--delete, rather than trusting it blindly on a large dataset.

Usage
-----
    python extra_tools/check_dataset_quality.py --labels data/generated/labels.csv --images data/generated/images

    # After reviewing the report:
    python extra_tools/check_dataset_quality.py --labels data/generated/labels.csv --images data/generated/images --delete
    python extra_tools/clean_labels.py --labels data/generated/labels.csv --images data/generated/images
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger("check_dataset_quality")

#: Below this standard-deviation-of-pixel-intensity threshold, an image
#: is considered blank/near-blank (text has little to no contrast
#: against its background).
DEFAULT_CONTRAST_THRESHOLD = 15.0

#: Cutoff-detection tuning. See detect_cutoff() for what each controls.
DEFAULT_RING_DEPTH = 4
DEFAULT_REF_GAP = 1
DEFAULT_REF_WIDTH = 5
DEFAULT_DIFF_THRESHOLD = 35.0
DEFAULT_PARTIAL_LOW = 0.06
DEFAULT_PARTIAL_HIGH = 0.35
DEFAULT_COLOR_CONSISTENCY_THRESHOLD = 25.0


def compute_contrast_score(image: Image.Image) -> float:
    """Compute a simple contrast score (std. dev. of pixel intensity).

    Args:
        image: Input PIL image (any mode).

    Returns:
        Standard deviation of grayscale pixel intensities. Low values
        mean the image is close to a single flat color (blank).
    """
    array = np.asarray(image.convert("L"), dtype=np.float64)
    return float(array.std())


def detect_cutoff(
    image: Image.Image,
    ring_depth: int = DEFAULT_RING_DEPTH,
    ref_gap: int = DEFAULT_REF_GAP,
    ref_width: int = DEFAULT_REF_WIDTH,
    diff_threshold: float = DEFAULT_DIFF_THRESHOLD,
    partial_low: float = DEFAULT_PARTIAL_LOW,
    partial_high: float = DEFAULT_PARTIAL_HIGH,
    color_consistency_threshold: float = DEFAULT_COLOR_CONSISTENCY_THRESHOLD,
) -> tuple[bool, dict[str, float]]:
    """Detect whether text content appears clipped by the image frame.

    For each edge, compares a thin outer ring of pixels against a
    nearby interior reference strip (same row/column position, just
    further inside). This is a LOCAL comparison, so it correctly
    ignores smooth gradients, lighting, and colored/textured
    backgrounds -- something a single global background estimate or a
    pure edge/gradient detector both get wrong (a gradient drifts
    slowly and a solid-colored border has no internal gradient at all).

    A full, uniformly-colored border drawn around all four edges (a
    deliberate design feature of this dataset's signboards) is
    distinguished from genuine cutoff by coverage pattern: a real
    border shows near-100% coverage on 3+ sides with consistent color;
    genuine cut-off text is partial (only where the clipped character
    happens to sit) and typically affects one or two edges.

    Args:
        image: Input PIL image (any mode).
        ring_depth: Thickness (px) of the outer ring checked at each edge.
        ref_gap: Gap (px) between the ring and its interior reference strip.
        ref_width: Width (px) of the interior reference strip.
        diff_threshold: Minimum mean-intensity difference between ring
            and reference to count that position as "content present".
        partial_low: Coverage fraction above which an edge is flagged
            (unless excluded as a full border).
        partial_high: Coverage fraction above which an edge counts as
            a candidate for being part of a full decorative border.
        color_consistency_threshold: Maximum color std. dev. across
            high-coverage edges for them to be classified as one
            consistent decorative border rather than unrelated content.

    Returns:
        A ``(flagged, coverage)`` tuple. ``coverage`` maps each edge
        name to its content-coverage fraction (0-1), for inspection.
    """
    arr_rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    arr = np.asarray(image.convert("L"), dtype=np.float32)
    h, w = arr.shape
    corner_margin = max(3, min(h, w) // 20)

    def compare_band(ring: np.ndarray, reference: np.ndarray) -> np.ndarray:
        ring_mean = ring.mean(axis=-1)
        ref_mean = reference.mean(axis=-1)
        return np.abs(ring_mean - ref_mean) > diff_threshold

    top_ring = arr[0:ring_depth, corner_margin:w - corner_margin]
    top_ref = arr[ring_depth + ref_gap:ring_depth + ref_gap + ref_width, corner_margin:w - corner_margin]
    bottom_ring = arr[h - ring_depth:h, corner_margin:w - corner_margin]
    bottom_ref = arr[h - ring_depth - ref_gap - ref_width:h - ring_depth - ref_gap, corner_margin:w - corner_margin]
    left_ring = arr[corner_margin:h - corner_margin, 0:ring_depth]
    left_ref = arr[corner_margin:h - corner_margin, ring_depth + ref_gap:ring_depth + ref_gap + ref_width]
    right_ring = arr[corner_margin:h - corner_margin, w - ring_depth:w]
    right_ref = arr[corner_margin:h - corner_margin, w - ring_depth - ref_gap - ref_width:w - ring_depth - ref_gap]

    top_flag = compare_band(top_ring.T, top_ref.T)
    bottom_flag = compare_band(bottom_ring.T, bottom_ref.T)
    left_flag = compare_band(left_ring, left_ref)
    right_flag = compare_band(right_ring, right_ref)

    coverage = {
        "top": float(top_flag.mean()) if top_flag.size else 0.0,
        "bottom": float(bottom_flag.mean()) if bottom_flag.size else 0.0,
        "left": float(left_flag.mean()) if left_flag.size else 0.0,
        "right": float(right_flag.mean()) if right_flag.size else 0.0,
    }

    def mean_color(region: np.ndarray) -> np.ndarray:
        return region.reshape(-1, 3).mean(axis=0)

    mean_colors = {
        "top": mean_color(arr_rgb[0:ring_depth, corner_margin:w - corner_margin]),
        "bottom": mean_color(arr_rgb[h - ring_depth:h, corner_margin:w - corner_margin]),
        "left": mean_color(arr_rgb[corner_margin:h - corner_margin, 0:ring_depth]),
        "right": mean_color(arr_rgb[corner_margin:h - corner_margin, w - ring_depth:w]),
    }

    high_coverage_sides = [name for name, c in coverage.items() if c > partial_high]
    is_full_border = False
    if len(high_coverage_sides) >= 3:
        colors = [mean_colors[name] for name in high_coverage_sides]
        color_spread = float(np.std(np.stack(colors), axis=0).mean())
        is_full_border = color_spread < color_consistency_threshold

    flagged = False if is_full_border else any(c > partial_low for c in coverage.values())
    return flagged, coverage


def check_dataset(
    labels_path: Path,
    images_dir: Path,
    contrast_threshold: float,
    **cutoff_kwargs,
) -> list[dict]:
    """Scan every labeled image and flag blank or cutoff problems.

    Args:
        labels_path: Path to the ``filename,label`` CSV file.
        images_dir: Directory the ``filename`` column is relative to.
        contrast_threshold: Images with contrast score below this are
            flagged as low-contrast/blank.
        **cutoff_kwargs: Forwarded to :func:`detect_cutoff`.

    Returns:
        A list of dicts (one per flagged image) with keys: filename,
        label, contrast, issues.

    Raises:
        FileNotFoundError: If ``labels_path`` does not exist.
    """
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")

    with labels_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)  # skip header
        rows = [(row[0], row[1]) for row in reader if len(row) >= 2]

    logger.info("Scanning %d images for quality issues...", len(rows))

    flagged: list[dict] = []
    missing_count = 0
    for i, (filename, label) in enumerate(rows, start=1):
        image_path = images_dir / filename
        if not image_path.is_file():
            missing_count += 1
            continue

        try:
            with Image.open(image_path) as image:
                contrast = compute_contrast_score(image)
                is_cutoff, coverage = detect_cutoff(image, **cutoff_kwargs)
        except Exception as exc:  # noqa: BLE001 - a single unreadable file shouldn't stop the scan
            logger.warning("Could not read %s: %s", image_path, exc)
            continue

        issues = []
        if contrast < contrast_threshold:
            issues.append("blank")
        if is_cutoff:
            worst_edge = max(coverage, key=coverage.get)
            issues.append(f"cutoff({worst_edge})")

        if issues:
            flagged.append({
                "filename": filename,
                "label": label,
                "contrast": round(contrast, 2),
                "issues": ";".join(issues),
            })

        if i % 5000 == 0:
            logger.info("Scanned %d/%d images (%d flagged so far)", i, len(rows), len(flagged))

    if missing_count:
        logger.warning(
            "%d row(s) referenced images that don't exist on disk (run clean_labels.py to fix labels.csv)",
            missing_count,
        )

    logger.info(
        "Scan complete: %d/%d images flagged (%.2f%%)",
        len(flagged), len(rows), len(flagged) / len(rows) * 100 if rows else 0,
    )
    return flagged


def write_report(flagged: list[dict], report_path: Path) -> None:
    """Write flagged images to a CSV report.

    Args:
        flagged: List of flagged-image dicts from :func:`check_dataset`.
        report_path: Output CSV path.
    """
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "label", "contrast", "issues"])
        writer.writeheader()
        writer.writerows(flagged)
    logger.info("Wrote quality report to %s", report_path)


def delete_flagged(flagged: list[dict], images_dir: Path) -> int:
    """Delete every flagged image file from disk.

    Args:
        flagged: List of flagged-image dicts from :func:`check_dataset`.
        images_dir: Directory the filenames are relative to.

    Returns:
        Number of files actually deleted.
    """
    deleted = 0
    for entry in flagged:
        path = images_dir / entry["filename"]
        if path.is_file():
            path.unlink()
            deleted += 1
    return deleted


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        The parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        description="Flag blank/low-contrast and cutoff images in a generated dataset."
    )
    parser.add_argument("--labels", type=Path, default=Path("data/generated/labels.csv"))
    parser.add_argument("--images", type=Path, default=Path("data/generated/images"))
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Output CSV path for the flagged-image report (default: <labels_dir>/quality_report.csv)",
    )
    parser.add_argument("--contrast-threshold", type=float, default=DEFAULT_CONTRAST_THRESHOLD)
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete flagged images directly. Run clean_labels.py afterward to sync labels.csv.",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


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
        flagged = check_dataset(
            labels_path=args.labels,
            images_dir=args.images,
            contrast_threshold=args.contrast_threshold,
        )

        report_path = args.report or (args.labels.parent / "quality_report.csv")
        write_report(flagged, report_path)

        print("\n===== Dataset Quality Report =====")
        print(f"Flagged images: {len(flagged)}")
        print(f"Report saved to: {report_path}")

        if args.delete:
            if not flagged:
                print("Nothing to delete.")
            else:
                deleted = delete_flagged(flagged, args.images)
                print(f"Deleted {deleted} flagged image(s) from {args.images}")
                print("Run clean_labels.py next to remove their entries from labels.csv.")
        elif flagged:
            print("Re-run with --delete to remove these images, or review the report first.")

    except FileNotFoundError as exc:
        logger.error("Quality check aborted: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
