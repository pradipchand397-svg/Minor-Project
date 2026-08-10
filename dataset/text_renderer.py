"""
text_renderer.py
=================

Renders Nepali (Devanagari) Unicode text onto transparent RGBA images
using Pillow, with support for random fonts, sizes, colors, alignment,
and padding.
"""

from __future__ import annotations

import logging
import random
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

Alignment = Literal["left", "center", "right"]

#: Try to use Pillow's RAQM layout engine when available, since it
#: produces correct shaping/reordering for complex scripts such as
#: Devanagari (conjunct consonants, matras, etc). Pillow silently falls
#: back to the basic layout engine if RAQM/HarfBuzz is not installed.
_LAYOUT_ENGINE: "ImageFont.Layout | None"
try:
    _LAYOUT_ENGINE = ImageFont.Layout.RAQM
except AttributeError:  # pragma: no cover - depends on Pillow build
    _LAYOUT_ENGINE = None


def _reload_with_layout_engine(
    font: ImageFont.FreeTypeFont,
) -> ImageFont.FreeTypeFont:
    """Reload a font with the RAQM layout engine if it is available.

    Falls back silently to the original font object when RAQM/HarfBuzz
    support is not compiled into the installed Pillow build.

    Args:
        font: An already-loaded ``FreeTypeFont`` instance.

    Returns:
        A ``FreeTypeFont`` using RAQM layout if possible, otherwise the
        original ``font`` unchanged.
    """
    if _LAYOUT_ENGINE is None:
        return font
    try:
        return ImageFont.truetype(font.path, size=font.size, layout_engine=_LAYOUT_ENGINE)
    except Exception:  # noqa: BLE001 - RAQM may not be available at runtime
        return font


def get_random_text_color() -> tuple[int, int, int, int]:
    """Generate a random, fully opaque RGBA text color with no contrast guarantee.

    Kept for backward compatibility / standalone use of ``render_text``
    without a known background. Prefer :func:`get_contrasting_text_color`
    whenever the background is known, since this function alone can
    occasionally produce near-invisible text against a similar-toned
    background.

    Returns:
        An ``(R, G, B, A)`` tuple with ``A == 255``.
    """
    r = random.randint(0, 255)
    g = random.randint(0, 255)
    b = random.randint(0, 255)
    return (r, g, b, 255)


def _perceived_luminance(r: int, g: int, b: int) -> float:
    """Compute perceived luminance (0-255) using the standard Rec. 601 weights."""
    return 0.299 * r + 0.587 * g + 0.114 * b


def get_contrasting_text_color(
    background_luminance: float,
    min_contrast: float = 110.0,
) -> tuple[int, int, int, int]:
    """Generate a random opaque RGBA color guaranteed to contrast with a background.

    Rather than picking a fully random color and hoping it differs from
    the background (which occasionally produces near-invisible text,
    e.g. light-gray-on-white), this picks a random hue and then scales
    its brightness so the resulting color's perceived luminance is at
    least ``min_contrast`` away from the background's luminance --
    landing solidly on the opposite end of the light/dark spectrum.

    Args:
        background_luminance: Perceived luminance (0-255) of the
            background the text will be drawn on. See
            :func:`_perceived_luminance`.
        min_contrast: Minimum required luminance difference (0-255)
            between the text color and the background.

    Returns:
        An ``(R, G, B, A)`` tuple with ``A == 255``, whose perceived
        luminance differs from ``background_luminance`` by at least
        ``min_contrast`` (clamped to the valid 0-255 range when the
        background is already very light or very dark).
    """
    if background_luminance > 127.5:
        # Background is light -> force dark text.
        target_luminance = random.uniform(0, max(0.0, background_luminance - min_contrast))
    else:
        # Background is dark -> force light text.
        target_luminance = random.uniform(min(255.0, background_luminance + min_contrast), 255.0)

    # Pick a random hue/tint, then rescale it to hit the target luminance
    # so text still has color variety instead of always being pure
    # black/white.
    base_r, base_g, base_b = (random.randint(20, 255) for _ in range(3))
    base_luminance = _perceived_luminance(base_r, base_g, base_b)

    if base_luminance <= 1e-3:
        # Degenerate near-black base color; fall back to a flat gray at
        # the target luminance rather than dividing by ~zero.
        gray = int(round(target_luminance))
        return (gray, gray, gray, 255)

    scale = target_luminance / base_luminance
    r = int(round(min(255.0, max(0.0, base_r * scale))))
    g = int(round(min(255.0, max(0.0, base_g * scale))))
    b = int(round(min(255.0, max(0.0, base_b * scale))))
    return (r, g, b, 255)


def measure_text(
    text: str,
    font: ImageFont.FreeTypeFont,
) -> tuple[int, int]:
    """Measure the pixel width and height a piece of text will occupy.

    Args:
        text: The text string to measure.
        font: A loaded Pillow font instance.

    Returns:
        A ``(width, height)`` tuple in pixels.
    """
    scratch = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    draw = ImageDraw.Draw(scratch)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return int(right - left), int(bottom - top)


def render_text(
    text: str,
    font: ImageFont.FreeTypeFont,
    image_size: tuple[int, int],
    color: tuple[int, int, int, int] | None = None,
    alignment: Alignment = "center",
    padding: int = 10,
) -> Image.Image:
    """Render Nepali Unicode text onto a transparent RGBA canvas.

    Args:
        text: The Nepali Unicode string to render.
        font: A loaded Pillow font capable of rendering Devanagari
            glyphs.
        image_size: ``(width, height)`` of the output canvas in pixels.
        color: Optional ``(R, G, B, A)`` text color. A random opaque
            color is chosen when ``None``.
        alignment: Horizontal alignment of the text within the canvas:
            ``"left"``, ``"center"``, or ``"right"``.
        padding: Minimum pixel padding kept clear of every canvas edge.

    Returns:
        A transparent RGBA :class:`PIL.Image.Image` of size
        ``image_size`` containing the rendered text.

    Raises:
        ValueError: If ``alignment`` is not one of the supported values
            or ``image_size`` contains non-positive dimensions.
    """
    if alignment not in ("left", "center", "right"):
        raise ValueError(f"Unsupported alignment: {alignment!r}")

    width, height = image_size
    if width <= 0 or height <= 0:
        raise ValueError("image_size dimensions must be positive")

    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    render_font = _reload_with_layout_engine(font)
    text_color = color if color is not None else get_random_text_color()

    text_width, text_height = measure_text(text, render_font)

    usable_width = max(width - 2 * padding, 1)
    usable_height = max(height - 2 * padding, 1)

    if alignment == "left":
        x = padding
    elif alignment == "right":
        x = max(width - padding - text_width, padding)
    else:  # center
        x = padding + max(usable_width - text_width, 0) // 2

    y = padding + max(usable_height - text_height, 0) // 2

    try:
        draw.text((x, y), text, font=render_font, fill=text_color, embedded_color=False)
    except TypeError:
        # Older Pillow versions may not support all keyword arguments.
        draw.text((x, y), text, font=render_font, fill=text_color)

    return canvas


def fit_image_size_to_text(
    text: str,
    font: ImageFont.FreeTypeFont,
    padding: int = 10,
    min_width: int = 120,
    min_height: int = 60,
) -> tuple[int, int]:
    """Compute a canvas size that comfortably fits the rendered text.

    Args:
        text: The Nepali Unicode string that will be rendered.
        font: The font that will be used for rendering.
        padding: Padding to reserve on every side of the text.
        min_width: Minimum canvas width regardless of text size.
        min_height: Minimum canvas height regardless of text size.

    Returns:
        A ``(width, height)`` tuple suitable for :func:`render_text`.
    """
    text_width, text_height = measure_text(text, font)
    width = max(text_width + 2 * padding, min_width)
    height = max(text_height + 2 * padding, min_height)
    return width, height
