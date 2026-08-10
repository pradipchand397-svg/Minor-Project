"""
dataset_utils.py
=================

Shared helper functions used across the dataset generation package:
reading word lists, discovering font files, filesystem helpers, CSV
writing, and deterministic-but-unique filename generation.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Iterable, Sequence

logger = logging.getLogger(__name__)

#: Font file extensions supported by the dataset generator.
SUPPORTED_FONT_EXTENSIONS: tuple[str, ...] = (".ttf", ".otf")


def read_words(words_path: Path) -> list[str]:
    """Read a newline-delimited list of Nepali words from disk.

    Blank lines and lines that contain only whitespace are skipped.
    Duplicate whitespace inside a word is normalized to single spaces.

    Args:
        words_path: Path to a UTF-8 text file containing one word per
            line.

    Returns:
        A list of cleaned, non-empty words in file order.

    Raises:
        FileNotFoundError: If ``words_path`` does not exist.
        ValueError: If the file exists but contains no usable words.
    """
    words_path = Path(words_path)
    if not words_path.is_file():
        raise FileNotFoundError(f"Words file not found: {words_path}")

    words: list[str] = []
    with words_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            word = " ".join(raw_line.strip().split())
            if word:
                words.append(word)

    if not words:
        raise ValueError(f"No usable words found in: {words_path}")

    logger.info("Loaded %d words from %s", len(words), words_path)
    return words


def get_all_fonts(fonts_dir: Path) -> list[Path]:
    """Recursively discover all supported font files in a directory.

    Args:
        fonts_dir: Directory that (possibly recursively) contains
            ``.ttf`` and/or ``.otf`` font files.

    Returns:
        A sorted list of font file paths.

    Raises:
        FileNotFoundError: If ``fonts_dir`` does not exist.
        ValueError: If no supported font files are found.
    """
    fonts_dir = Path(fonts_dir)
    if not fonts_dir.is_dir():
        raise FileNotFoundError(f"Fonts directory not found: {fonts_dir}")

    fonts = sorted(
        path
        for path in fonts_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_FONT_EXTENSIONS
    )

    if not fonts:
        raise ValueError(f"No .ttf/.otf font files found in: {fonts_dir}")

    logger.info("Discovered %d font files in %s", len(fonts), fonts_dir)
    return fonts


def create_directory(directory: Path) -> Path:
    """Create a directory (including parents) if it does not exist.

    Args:
        directory: Directory path to create.

    Returns:
        The same directory path, as a :class:`~pathlib.Path`, for
        convenient chaining.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_csv(
    rows: Sequence[tuple[str, str]],
    csv_path: Path,
    header: Sequence[str] = ("filename", "label"),
) -> None:
    """Write ``(filename, label)`` rows to a CSV file.

    Args:
        rows: Sequence of ``(filename, label)`` tuples.
        csv_path: Destination path for the CSV file.
        header: Column header row to write first.

    Raises:
        OSError: If the file cannot be written.
    """
    csv_path = Path(csv_path)
    create_directory(csv_path.parent)

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)

    logger.info("Saved %d label entries to %s", len(rows), csv_path)


def append_csv_rows(
    rows: Iterable[tuple[str, str]],
    csv_path: Path,
) -> None:
    """Append ``(filename, label)`` rows to an existing CSV file.

    Useful for incrementally flushing labels during long generation
    runs so partial progress is not lost if the process is interrupted.

    Args:
        rows: Iterable of ``(filename, label)`` tuples to append.
        csv_path: Path to the CSV file. Created with a header if it
            does not already exist.
    """
    csv_path = Path(csv_path)
    create_directory(csv_path.parent)
    file_exists = csv_path.is_file()

    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if not file_exists:
            writer.writerow(("filename", "label"))
        writer.writerows(rows)


def generate_filename(index: int, extension: str = ".png", prefix: str = "img") -> str:
    """Generate a zero-padded, deterministic image filename.

    Args:
        index: 1-based (or 0-based) sequential image index.
        extension: File extension, including the leading dot.
        prefix: Filename prefix.

    Returns:
        A filename such as ``"img_00001.png"``.
    """
    if not extension.startswith("."):
        extension = f".{extension}"
    return f"{prefix}_{index:05d}{extension}"
