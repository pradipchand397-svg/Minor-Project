"""
generate_dataset.py
====================

Command line entry point that generates the full synthetic Nepali
signboard OCR dataset by tying together font loading, text rendering,
background generation, signboard compositing, and augmentation.

Usage
-----
    python dataset/generate_dataset.py \\
        --words data/words.txt \\
        --fonts data/Fonts \\
        --output data/generated \\
        --samples-per-word 12

    python dataset/generate_dataset.py --words data/words.txt --fonts data/Fonts --output data/generated --samples-per-word 12

Output
------
- ``<output>/images/img_00001.png`` ... one PNG per generated sample.
- ``<output>/labels.csv`` with ``filename,label`` columns.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

# Allow running this file directly (``python dataset/generate_dataset.py``)
# as well as as a module (``python -m dataset.generate_dataset``).
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from dataset.dataset_utils import (  # type: ignore[no-redef]
        append_csv_rows,
        create_directory,
        generate_filename,
        read_words,
    )
    from dataset.font_manager import FontManager  # type: ignore[no-redef]
    from dataset.image_augmentation import augment_image  # type: ignore[no-redef]
    from dataset.signboard_generator import create_signboard  # type: ignore[no-redef]
else:
    from dataset.dataset_utils import (
        append_csv_rows,
        create_directory,
        generate_filename,
        read_words,
    )
    from dataset.font_manager import FontManager
    from dataset.image_augmentation import augment_image
    from dataset.signboard_generator import create_signboard

logger = logging.getLogger("dataset.generate_dataset")

DEFAULT_WORDS_PATH = Path("data/words.txt")
DEFAULT_FONTS_DIR = Path("data/Fonts")
DEFAULT_OUTPUT_DIR = Path("data/generated")
DEFAULT_SAMPLES_PER_WORD = 12
DEFAULT_MIN_SAMPLES_PER_WORD = 10
DEFAULT_MAX_SAMPLES_PER_WORD = 15

#: How often (in generated samples) to flush label rows to disk. Keeps
#: memory bounded and preserves progress if generation is interrupted.
CSV_FLUSH_INTERVAL = 200

#: How often to log a progress update, in generated samples.
PROGRESS_LOG_INTERVAL = 250


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments for the dataset generator.

    Args:
        argv: Optional explicit argument list (mainly for testing). Uses
            ``sys.argv[1:]`` when ``None``.

    Returns:
        The parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        prog="generate_dataset.py",
        description=(
            "Generate a synthetic Nepali signboard OCR dataset from a word "
            "list and a directory of Nepali Unicode fonts."
        ),
    )
    parser.add_argument(
        "--words",
        type=Path,
        default=DEFAULT_WORDS_PATH,
        help=f"Path to newline-delimited Nepali words file (default: {DEFAULT_WORDS_PATH})",
    )
    parser.add_argument(
        "--fonts",
        type=Path,
        default=DEFAULT_FONTS_DIR,
        help=f"Path to directory containing .ttf/.otf fonts (default: {DEFAULT_FONTS_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for images and labels.csv (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--samples-per-word",
        type=int,
        default=None,
        help=(
            "Exact number of image variations to generate per word. If "
            f"omitted, a random count between {DEFAULT_MIN_SAMPLES_PER_WORD} "
            f"and {DEFAULT_MAX_SAMPLES_PER_WORD} is chosen per word."
        ),
    )
    parser.add_argument(
        "--min-augmentations",
        type=int,
        default=1,
        help="Minimum number of augmentations applied per image (default: 1)",
    )
    parser.add_argument(
        "--max-augmentations",
        type=int,
        default=4,
        help="Maximum number of augmentations applied per image (default: 4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible dataset generation (default: unset)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: INFO)",
    )
    return parser.parse_args(argv)


def configure_logging(level: str) -> None:
    """Configure root logging format and verbosity for the CLI run.

    Args:
        level: One of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``.
    """
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def generate_samples_for_word(
    word: str,
    font_manager: FontManager,
    num_samples: int,
    start_index: int,
    images_dir: Path,
    min_augmentations: int,
    max_augmentations: int,
) -> list[tuple[str, str]]:
    """Generate ``num_samples`` augmented signboard images for a single word.

    Args:
        word: The Nepali word/phrase to render.
        font_manager: Shared :class:`FontManager` used for font
            selection.
        num_samples: Number of image variations to generate.
        start_index: Global 1-based image index to start naming from.
        images_dir: Directory where PNG images are written.
        min_augmentations: Minimum augmentations per image.
        max_augmentations: Maximum augmentations per image.

    Returns:
        A list of ``(filename, label)`` tuples for every successfully
        generated sample. Individual sample failures are logged and
        skipped rather than aborting the whole word.
    """
    rows: list[tuple[str, str]] = []

    for offset in range(num_samples):
        image_index = start_index + offset
        filename = generate_filename(image_index)

        try:
            signboard = create_signboard(word, font_manager=font_manager)
            augmented = augment_image(
                signboard,
                min_augmentations=min_augmentations,
                max_augmentations=max_augmentations,
            )
            augmented.save(images_dir / filename, format="PNG")
            rows.append((filename, word))
        except Exception as exc:  # noqa: BLE001 - one bad sample must not stop the run
            logger.error("Failed to generate sample %s for word %r: %s", filename, word, exc)

    return rows


def generate_dataset(
    words_path: Path,
    fonts_dir: Path,
    output_dir: Path,
    samples_per_word: int | None,
    min_augmentations: int,
    max_augmentations: int,
    seed: int | None = None,
) -> int:
    """Generate the full synthetic dataset end to end.

    Args:
        words_path: Path to the newline-delimited words file.
        fonts_dir: Directory containing Nepali Unicode fonts.
        output_dir: Root output directory (images subfolder + labels.csv
            are created inside it).
        samples_per_word: Exact number of samples per word, or ``None``
            to pick a random count (10-15) per word.
        min_augmentations: Minimum augmentations applied per image.
        max_augmentations: Maximum augmentations applied per image.
        seed: Optional random seed for reproducibility.

    Returns:
        The total number of images successfully generated.

    Raises:
        FileNotFoundError: If the words file or fonts directory is
            missing.
        ValueError: If no words or no valid fonts could be loaded.
    """
    if seed is not None:
        random.seed(seed)

    words = read_words(words_path)
    font_manager = FontManager(fonts_dir)

    images_dir = create_directory(output_dir / "images")
    labels_path = output_dir / "labels.csv"
    if labels_path.exists():
        labels_path.unlink()

    total_generated = 0
    pending_rows: list[tuple[str, str]] = []

    for word_number, word in enumerate(words, start=1):
        num_samples = (
            samples_per_word
            if samples_per_word is not None
            else random.randint(DEFAULT_MIN_SAMPLES_PER_WORD, DEFAULT_MAX_SAMPLES_PER_WORD)
        )

        word_rows = generate_samples_for_word(
            word=word,
            font_manager=font_manager,
            num_samples=num_samples,
            start_index=total_generated + 1,
            images_dir=images_dir,
            min_augmentations=min_augmentations,
            max_augmentations=max_augmentations,
        )

        pending_rows.extend(word_rows)
        total_generated += len(word_rows)

        if len(pending_rows) >= CSV_FLUSH_INTERVAL:
            append_csv_rows(pending_rows, labels_path)
            pending_rows.clear()

        if word_number % PROGRESS_LOG_INTERVAL == 0 or word_number == len(words):
            logger.info(
                "Processed %d/%d words | %d images generated so far",
                word_number,
                len(words),
                total_generated,
            )

    if pending_rows:
        append_csv_rows(pending_rows, labels_path)

    logger.info("Dataset generation complete: %d images written to %s", total_generated, images_dir)
    logger.info("Labels written to %s", labels_path)
    return total_generated


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        Process exit code (``0`` on success, ``1`` on failure).
    """
    args = parse_args(argv)
    configure_logging(args.log_level)

    try:
        generate_dataset(
            words_path=args.words,
            fonts_dir=args.fonts,
            output_dir=args.output,
            samples_per_word=args.samples_per_word,
            min_augmentations=args.min_augmentations,
            max_augmentations=args.max_augmentations,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Dataset generation aborted: %s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001 - top-level CLI safety net
        logger.exception("Unexpected error during dataset generation: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
