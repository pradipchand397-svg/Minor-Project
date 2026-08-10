"""
font_manager.py
================

Font discovery, loading, and randomized selection for Nepali Unicode
fonts used when rendering synthetic signboard text.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

from PIL import ImageFont

from dataset.dataset_utils import get_all_fonts

logger = logging.getLogger(__name__)

#: Default inclusive font-size range (in pixels) used when a caller does
#: not request a specific size.
DEFAULT_MIN_FONT_SIZE: int = 28
DEFAULT_MAX_FONT_SIZE: int = 72


class FontManager:
    """Discovers and serves random Nepali Unicode fonts for rendering.

    Attributes:
        fonts_dir: Directory that was scanned for font files.
        font_paths: All valid font file paths discovered on disk.
    """

    def __init__(self, fonts_dir: Path) -> None:
        """Initialize the font manager and eagerly validate available fonts.

        Args:
            fonts_dir: Directory containing ``.ttf`` / ``.otf`` fonts.

        Raises:
            FileNotFoundError: If ``fonts_dir`` does not exist.
            ValueError: If no usable font files could be loaded.
        """
        self.fonts_dir = Path(fonts_dir)
        self.font_paths: list[Path] = load_fonts(self.fonts_dir)

    def get_random_font(
        self,
        size: int | None = None,
        min_size: int = DEFAULT_MIN_FONT_SIZE,
        max_size: int = DEFAULT_MAX_FONT_SIZE,
    ) -> ImageFont.FreeTypeFont:
        """Return a randomly chosen, loaded font at a given or random size.

        Args:
            size: Exact font size to use. If ``None``, a random size is
                chosen using :func:`get_random_font_size`.
            min_size: Minimum font size when ``size`` is ``None``.
            max_size: Maximum font size when ``size`` is ``None``.

        Returns:
            A loaded Pillow ``FreeTypeFont`` instance.
        """
        chosen_size = size if size is not None else get_random_font_size(min_size, max_size)
        font_path = random.choice(self.font_paths)
        return load_font_file(font_path, chosen_size)


def load_fonts(fonts_dir: Path) -> list[Path]:
    """Discover and validate all usable fonts within a directory.

    Fonts that fail to load with Pillow (corrupt or unsupported files)
    are logged and skipped rather than raising, so a single bad font
    does not halt dataset generation.

    Args:
        fonts_dir: Directory to scan for ``.ttf`` / ``.otf`` files.

    Returns:
        List of font file paths that were successfully validated.

    Raises:
        FileNotFoundError: If ``fonts_dir`` does not exist.
        ValueError: If no valid fonts remain after validation.
    """
    candidate_fonts = get_all_fonts(fonts_dir)

    valid_fonts: list[Path] = []
    for font_path in candidate_fonts:
        try:
            ImageFont.truetype(str(font_path), size=DEFAULT_MIN_FONT_SIZE)
        except OSError as exc:
            logger.warning("Skipping unreadable font %s (%s)", font_path, exc)
            continue
        valid_fonts.append(font_path)

    if not valid_fonts:
        raise ValueError(f"No valid, loadable fonts found in: {fonts_dir}")

    logger.info("Validated %d/%d fonts as usable", len(valid_fonts), len(candidate_fonts))
    return valid_fonts


def load_font_file(font_path: Path, size: int) -> ImageFont.FreeTypeFont:
    """Load a single font file at a specific pixel size.

    Args:
        font_path: Path to a ``.ttf`` or ``.otf`` file.
        size: Font size in pixels.

    Returns:
        A loaded Pillow ``FreeTypeFont`` instance.

    Raises:
        OSError: If the font file cannot be read by Pillow.
    """
    try:
        return ImageFont.truetype(str(font_path), size=size)
    except OSError as exc:
        logger.error("Failed to load font %s at size %d: %s", font_path, size, exc)
        raise


def get_random_font(font_paths: list[Path], size: int | None = None) -> ImageFont.FreeTypeFont:
    """Load a randomly chosen font from a list of candidate paths.

    Standalone functional counterpart to :meth:`FontManager.get_random_font`
    for callers that only have a list of font paths rather than a
    :class:`FontManager` instance.

    Args:
        font_paths: List of candidate font file paths.
        size: Exact font size to use. If ``None``, a random size in the
            default range is chosen.

    Returns:
        A loaded Pillow ``FreeTypeFont`` instance.

    Raises:
        ValueError: If ``font_paths`` is empty.
    """
    if not font_paths:
        raise ValueError("font_paths must not be empty")

    chosen_size = size if size is not None else get_random_font_size()
    font_path = random.choice(font_paths)
    return load_font_file(font_path, chosen_size)


def get_random_font_size(
    min_size: int = DEFAULT_MIN_FONT_SIZE,
    max_size: int = DEFAULT_MAX_FONT_SIZE,
) -> int:
    """Return a random font size within an inclusive range.

    Args:
        min_size: Minimum font size in pixels.
        max_size: Maximum font size in pixels.

    Returns:
        A randomly chosen integer font size.

    Raises:
        ValueError: If ``min_size`` is greater than ``max_size``.
    """
    if min_size > max_size:
        raise ValueError("min_size must be <= max_size")
    return random.randint(min_size, max_size)
