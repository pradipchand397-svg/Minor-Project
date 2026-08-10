"""
signboard_generator.py
=======================

Combines procedurally generated backgrounds with rendered Nepali text
to produce realistic-looking synthetic signboard images, including
random borders, padding, text placement, lighting, and shadow effects.
"""

from __future__ import annotations

import logging
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from dataset.background_generator import generate_background
from dataset.font_manager import FontManager
from dataset.text_renderer import Alignment, fit_image_size_to_text, get_contrasting_text_color, render_text

logger = logging.getLogger(__name__)

#: Inclusive pixel ranges used when randomizing signboard canvas size.
MIN_SIGNBOARD_WIDTH: int = 220
MAX_SIGNBOARD_WIDTH: int = 640
MIN_SIGNBOARD_HEIGHT: int = 90
MAX_SIGNBOARD_HEIGHT: int = 220


def _random_canvas_size(text_width: int, text_height: int, padding: int) -> tuple[int, int]:
    """Pick a random canvas size that is guaranteed to fit the given text.

    Args:
        text_width: Rendered text width in pixels.
        text_height: Rendered text height in pixels.
        padding: Padding to reserve around the text.

    Returns:
        A ``(width, height)`` tuple.
    """
    min_width = max(MIN_SIGNBOARD_WIDTH, text_width + 2 * padding)
    max_width = max(min_width, MAX_SIGNBOARD_WIDTH, min_width + 40)
    width = random.randint(min_width, max_width)

    min_height = max(MIN_SIGNBOARD_HEIGHT, text_height + 2 * padding)
    max_height = max(min_height, MAX_SIGNBOARD_HEIGHT, min_height + 20)
    height = random.randint(min_height, max_height)

    return width, height


def _apply_shadow(canvas: Image.Image) -> Image.Image:
    """Overlay a soft, randomly positioned rectangular shadow.

    Args:
        canvas: RGB signboard image to modify in place (a copy is
            returned; the input is not mutated).

    Returns:
        A new RGB image with a shadow effect applied.
    """
    width, height = canvas.size
    shadow_layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadow_layer)

    shadow_w = int(width * random.uniform(0.3, 0.6))
    shadow_h = int(height * random.uniform(0.3, 0.6))
    x0 = random.randint(-shadow_w // 2, width - shadow_w // 2)
    y0 = random.randint(-shadow_h // 2, height - shadow_h // 2)
    opacity = random.randint(20, 70)

    draw.rectangle([x0, y0, x0 + shadow_w, y0 + shadow_h], fill=(0, 0, 0, opacity))
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=random.uniform(10, 25)))

    composited = Image.alpha_composite(canvas.convert("RGBA"), shadow_layer)
    return composited.convert("RGB")


def _apply_lighting(canvas: Image.Image) -> Image.Image:
    """Apply a smooth directional lighting gradient to a signboard image.

    Args:
        canvas: RGB signboard image to modify.

    Returns:
        A new RGB image with a lighting gradient applied.
    """
    width, height = canvas.size
    array = np.asarray(canvas, dtype=np.float32)

    direction = random.choice(["left", "right", "top", "bottom", "center"])
    intensity = random.uniform(0.15, 0.4)

    if direction in ("left", "right"):
        ramp = np.linspace(-1, 1, width, dtype=np.float32).reshape(1, width, 1)
        if direction == "right":
            ramp = -ramp
    elif direction in ("top", "bottom"):
        ramp = np.linspace(-1, 1, height, dtype=np.float32).reshape(height, 1, 1)
        if direction == "bottom":
            ramp = -ramp
    else:  # radial "center" highlight
        x = np.linspace(-1, 1, width, dtype=np.float32)
        y = np.linspace(-1, 1, height, dtype=np.float32)
        xv, yv = np.meshgrid(x, y)
        radial = np.sqrt(xv**2 + yv**2)
        ramp = (1 - np.clip(radial, 0, 1))[..., None]
        intensity *= 1.5

    lighting = array * (1 + intensity * ramp)
    array = np.clip(lighting, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def _apply_border(canvas: Image.Image) -> Image.Image:
    """Draw a random-width, random-colored border around the signboard.

    Args:
        canvas: RGB signboard image to modify.

    Returns:
        The same image, modified in place, with a border drawn.
    """
    width, height = canvas.size
    draw = ImageDraw.Draw(canvas)
    border_width = random.randint(2, max(3, min(width, height) // 25))
    border_color = tuple(random.randint(0, 255) for _ in range(3))
    draw.rectangle(
        [0, 0, width - 1, height - 1],
        outline=border_color,
        width=border_width,
    )
    return canvas


def create_signboard(
    text: str,
    font_manager: FontManager | None = None,
    font_paths: list | None = None,
) -> Image.Image:
    """Compose a realistic synthetic signboard image containing ``text``.

    The generated signboard has a randomized size, background style,
    text alignment/placement, optional border, and optional lighting or
    shadow effects layered on top.

    Args:
        text: The Nepali Unicode word/phrase to render on the
            signboard.
        font_manager: A pre-built :class:`FontManager` to source fonts
            from. Either this or ``font_paths`` must be provided.
        font_paths: A list of font file paths to choose from, used only
            if ``font_manager`` is ``None``.

    Returns:
        The final composited RGB :class:`PIL.Image.Image`.

    Raises:
        ValueError: If neither ``font_manager`` nor ``font_paths`` is
            provided.
    """
    if font_manager is None and not font_paths:
        raise ValueError("Either font_manager or font_paths must be provided")

    if font_manager is not None:
        font = font_manager.get_random_font()
    else:
        from dataset.font_manager import get_random_font  # local import avoids cycle

        font = get_random_font(font_paths)  # type: ignore[arg-type]

    text_width, text_height = fit_image_size_to_text(text, font, padding=0)

    # Padding here does double duty: it's the blank space around the
    # rendered text AND the safety margin later augmentation steps
    # (rotation, scaling, translation, perspective) have to work with
    # before they start cropping into the text itself. A small fixed
    # padding (previously as low as 8px) was fine for the text render
    # itself but left too little room once those geometric transforms
    # were applied on top -- so the margin here scales with the text's
    # own size, not just a small fixed pixel range.
    base_padding = random.randint(20, 45)
    scaled_margin = int(0.08 * max(text_width, text_height))
    padding = max(base_padding, scaled_margin)

    canvas_width, canvas_height = _random_canvas_size(text_width, text_height, padding)

    background = generate_background(canvas_width, canvas_height)

    # Compute the background's average perceived luminance so the text
    # color can be chosen to guarantee contrast against it, rather than
    # picking text color fully independently (which occasionally landed
    # on a near-invisible color, e.g. light gray text on a white board).
    background_gray = np.asarray(background.convert("L"), dtype=np.float32)
    background_luminance = float(background_gray.mean())
    text_color = get_contrasting_text_color(background_luminance)

    alignment: Alignment = random.choice(["left", "center", "right"])
    text_layer = render_text(
        text=text,
        font=font,
        image_size=(canvas_width, canvas_height),
        color=text_color,
        alignment=alignment,
        padding=padding,
    )

    signboard = Image.alpha_composite(background.convert("RGBA"), text_layer).convert("RGB")

    if random.random() < 0.6:
        signboard = _apply_border(signboard)
    if random.random() < 0.5:
        signboard = _apply_lighting(signboard)
    if random.random() < 0.4:
        signboard = _apply_shadow(signboard)

    return signboard
