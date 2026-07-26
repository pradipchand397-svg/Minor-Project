"""
background_generator.py
========================

Procedurally generates realistic synthetic signboard background
textures (no external images are used). Supports plain boards,
gradients, and several material textures such as concrete, metal,
wood, wall plaster, paper, and cloth banners.
"""

from __future__ import annotations

import logging
import random
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

logger = logging.getLogger(__name__)

#: Names of every background style the generator can produce.
BACKGROUND_STYLES: tuple[str, ...] = (
    "white_board",
    "colored_board",
    "gradient",
    "concrete",
    "metal",
    "wood",
    "wall",
    "paper",
    "cloth_banner",
    "painted_signboard",
)


def _clip_to_uint8(array: np.ndarray) -> np.ndarray:
    """Clip a float array to the valid ``[0, 255]`` range and cast to uint8."""
    return np.clip(array, 0, 255).astype(np.uint8)


def _random_base_color(light: bool = True) -> tuple[int, int, int]:
    """Sample a random RGB base color, optionally biased toward light tones."""
    if light:
        return tuple(random.randint(160, 245) for _ in range(3))  # type: ignore[return-value]
    return tuple(random.randint(30, 200) for _ in range(3))  # type: ignore[return-value]


def _add_noise(array: np.ndarray, sigma: float) -> np.ndarray:
    """Add zero-mean Gaussian noise with the given standard deviation."""
    noise = np.random.normal(0, sigma, array.shape)
    return _clip_to_uint8(array.astype(np.float32) + noise)


def generate_white_board(width: int, height: int) -> Image.Image:
    """Generate a plain, near-white board background with subtle noise.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    base = random.randint(225, 250)
    array = np.full((height, width, 3), base, dtype=np.float32)
    array = _add_noise(array, sigma=3.0)
    return Image.fromarray(array, mode="RGB")


def generate_colored_board(width: int, height: int) -> Image.Image:
    """Generate a solid, randomly colored board background.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    color = _random_base_color(light=random.random() < 0.5)
    array = np.zeros((height, width, 3), dtype=np.float32)
    array[:, :] = color
    array = _add_noise(array, sigma=4.0)
    return Image.fromarray(array, mode="RGB")


def generate_gradient(width: int, height: int) -> Image.Image:
    """Generate a smooth linear gradient background.

    The gradient direction (horizontal, vertical, or diagonal) and the
    two endpoint colors are chosen randomly.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    color_a = np.array(_random_base_color(light=True), dtype=np.float32)
    color_b = np.array(_random_base_color(light=True), dtype=np.float32)

    direction = random.choice(["horizontal", "vertical", "diagonal"])
    if direction == "horizontal":
        ramp = np.linspace(0, 1, width, dtype=np.float32).reshape(1, width, 1)
        ramp = np.repeat(ramp, height, axis=0)
    elif direction == "vertical":
        ramp = np.linspace(0, 1, height, dtype=np.float32).reshape(height, 1, 1)
        ramp = np.repeat(ramp, width, axis=1)
    else:  # diagonal
        x_ramp = np.linspace(0, 1, width, dtype=np.float32).reshape(1, width, 1)
        y_ramp = np.linspace(0, 1, height, dtype=np.float32).reshape(height, 1, 1)
        ramp = (np.repeat(x_ramp, height, axis=0) + np.repeat(y_ramp, width, axis=1)) / 2.0

    array = color_a * (1 - ramp) + color_b * ramp
    array = _add_noise(array, sigma=2.0)
    return Image.fromarray(array, mode="RGB")


def _fractal_noise(width: int, height: int, octaves: int = 4) -> np.ndarray:
    """Generate normalized (0-1) fractal value noise via upsampled random grids.

    A cheap, dependency-free stand-in for Perlin/Simplex noise: several
    octaves of small random grids are upsampled with bicubic
    interpolation and summed.

    Args:
        width: Output width in pixels.
        height: Output height in pixels.
        octaves: Number of noise octaves to combine.

    Returns:
        A ``(height, width)`` float32 array normalized to ``[0, 1]``.
    """
    result = np.zeros((height, width), dtype=np.float32)
    amplitude = 1.0
    total_amplitude = 0.0
    for octave in range(octaves):
        grid_size = max(2, 2 ** (octave + 2))
        grid = np.random.rand(grid_size, grid_size).astype(np.float32) * 255.0
        layer = Image.fromarray(grid.astype(np.uint8), mode="L").resize(
            (width, height), resample=Image.BICUBIC
        )
        result += amplitude * (np.asarray(layer, dtype=np.float32) / 255.0)
        total_amplitude += amplitude
        amplitude *= 0.5
    return result / total_amplitude


def generate_concrete(width: int, height: int) -> Image.Image:
    """Generate a mottled gray concrete-like texture.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    noise = _fractal_noise(width, height, octaves=5)
    base_gray = random.randint(120, 190)
    variation = 60
    gray = base_gray + (noise - 0.5) * variation
    array = np.stack([gray, gray, gray], axis=-1)
    array = _add_noise(array, sigma=6.0)
    return Image.fromarray(array, mode="RGB")


def generate_metal(width: int, height: int) -> Image.Image:
    """Generate a brushed-metal-like texture with horizontal streaks.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    base_gray = random.randint(150, 210)
    row_noise = np.random.normal(0, 18, (height, 1)).astype(np.float32)
    streaks = np.repeat(row_noise, width, axis=1)
    fine_noise = np.random.normal(0, 8, (height, width)).astype(np.float32)
    gray = base_gray + streaks + fine_noise
    array = np.stack([gray, gray, gray], axis=-1)
    tint = np.array(_random_base_color(light=True), dtype=np.float32)
    array = array * 0.85 + tint * 0.15
    return Image.fromarray(_clip_to_uint8(array), mode="RGB")


def generate_wood(width: int, height: int) -> Image.Image:
    """Generate a wood-grain-like texture using sinusoidal ring patterns.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    x = np.linspace(0, 1, width, dtype=np.float32)
    y = np.linspace(0, 1, height, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)

    frequency = random.uniform(20, 45)
    grain = np.sin(frequency * xv + 3.0 * _fractal_noise(width, height, octaves=3))
    grain = (grain + 1) / 2.0

    wood_tones = [
        (120, 81, 45),
        (150, 105, 60),
        (95, 60, 35),
        (170, 130, 85),
    ]
    base_color = np.array(random.choice(wood_tones), dtype=np.float32)
    dark_color = base_color * 0.55

    array = base_color * (1 - grain[..., None]) + dark_color * grain[..., None]
    array = _add_noise(array, sigma=4.0)
    return Image.fromarray(array, mode="RGB")


def generate_wall(width: int, height: int) -> Image.Image:
    """Generate a plastered/painted wall-like texture.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    noise = _fractal_noise(width, height, octaves=6)
    base_color = np.array(_random_base_color(light=True), dtype=np.float32)
    variation = 35
    array = base_color + (noise[..., None] - 0.5) * variation
    array = _add_noise(array, sigma=5.0)
    return Image.fromarray(array, mode="RGB")


def generate_paper(width: int, height: int) -> Image.Image:
    """Generate an off-white paper-like texture with fine grain.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    base = random.randint(215, 245)
    noise = _fractal_noise(width, height, octaves=6)
    array = base + (noise - 0.5) * 20
    array = np.stack([array, array, array * 0.97], axis=-1)
    array = _add_noise(array, sigma=3.0)
    return Image.fromarray(array, mode="RGB")


def generate_cloth_banner(width: int, height: int) -> Image.Image:
    """Generate a woven cloth banner texture with a colored dye base.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    base_color = np.array(_random_base_color(light=random.random() < 0.6), dtype=np.float32)
    x = np.arange(width)
    y = np.arange(height)
    weave_x = (np.sin(x * np.pi / 2.0) * 6.0).reshape(1, width)
    weave_y = (np.sin(y * np.pi / 2.0) * 6.0).reshape(height, 1)
    weave = weave_x + weave_y
    array = base_color + weave[..., None]
    array = _add_noise(array, sigma=5.0)
    return Image.fromarray(array, mode="RGB")


def generate_painted_signboard(width: int, height: int) -> Image.Image:
    """Generate a flat, saturated painted-signboard-style background.

    Occasionally includes a subtle darker border to mimic a painted
    board frame.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.

    Returns:
        An RGB :class:`PIL.Image.Image`.
    """
    color = tuple(random.randint(20, 235) for _ in range(3))
    image = Image.new("RGB", (width, height), color)
    array = np.asarray(image, dtype=np.float32)
    array = _add_noise(array, sigma=3.0)
    image = Image.fromarray(array, mode="RGB")

    if random.random() < 0.5:
        draw = ImageDraw.Draw(image)
        border_width = max(2, min(width, height) // 40)
        border_color = tuple(max(0, c - 60) for c in color)
        draw.rectangle(
            [0, 0, width - 1, height - 1],
            outline=border_color,
            width=border_width,
        )
    return image


#: Mapping from style name to the generator function that implements it.
_GENERATORS: dict[str, Callable[[int, int], Image.Image]] = {
    "white_board": generate_white_board,
    "colored_board": generate_colored_board,
    "gradient": generate_gradient,
    "concrete": generate_concrete,
    "metal": generate_metal,
    "wood": generate_wood,
    "wall": generate_wall,
    "paper": generate_paper,
    "cloth_banner": generate_cloth_banner,
    "painted_signboard": generate_painted_signboard,
}


def generate_background(
    width: int,
    height: int,
    style: str | None = None,
) -> Image.Image:
    """Generate a procedural signboard background image.

    Args:
        width: Output image width in pixels.
        height: Output image height in pixels.
        style: One of :data:`BACKGROUND_STYLES`. A style is chosen
            uniformly at random when ``None``.

    Returns:
        An RGB :class:`PIL.Image.Image` of size ``(width, height)``.

    Raises:
        ValueError: If ``style`` is provided but not recognized, or if
            dimensions are non-positive.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    chosen_style = style if style is not None else random.choice(BACKGROUND_STYLES)
    if chosen_style not in _GENERATORS:
        raise ValueError(f"Unknown background style: {chosen_style!r}")

    background = _GENERATORS[chosen_style](width, height)

    # Occasionally apply a very light blur to soften harsh procedural
    # edges and make textures look less synthetic.
    if random.random() < 0.3:
        background = background.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))

    return background.convert("RGB")
