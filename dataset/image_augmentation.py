"""
image_augmentation.py
======================

Applies a randomized combination of realistic augmentations (noise,
blur, geometric distortion, photometric adjustment, compression, and
surface-damage effects) to synthetic signboard images.

Albumentations is used where available for standard photometric /
geometric / noise transforms. Effects that Albumentations does not
provide out of the box (dust spots, scratches, small occlusions,
random lines, salt-and-pepper, speckle noise) are implemented directly
with NumPy and Pillow. If Albumentations is not installed at all, every
effect gracefully falls back to an equivalent NumPy/Pillow
implementation so this module has no hard runtime dependency on it.
"""

from __future__ import annotations

import io
import logging
import random
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

logger = logging.getLogger(__name__)

try:
    import albumentations as A

    _ALBUMENTATIONS_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only when dependency missing
    _ALBUMENTATIONS_AVAILABLE = False
    logger.warning("albumentations not installed; using NumPy/Pillow fallbacks only")


def _to_array(image: Image.Image) -> np.ndarray:
    """Convert a PIL RGB image to a uint8 NumPy array."""
    return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _to_image(array: np.ndarray) -> Image.Image:
    """Convert a uint8 NumPy array back to a PIL RGB image."""
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), mode="RGB")


def _run_albumentations(image: Image.Image, transform: "A.BasicTransform") -> Image.Image | None:
    """Run a single Albumentations transform, returning ``None`` on failure.

    Any exception (e.g. due to an API mismatch across Albumentations
    versions) is caught so callers can fall back to a manual
    implementation instead of crashing the whole pipeline.

    Args:
        image: Input PIL image.
        transform: An instantiated Albumentations transform.

    Returns:
        The augmented PIL image, or ``None`` if the transform failed.
    """
    try:
        result = transform(image=_to_array(image))
        return _to_image(result["image"])
    except Exception as exc:  # noqa: BLE001 - deliberate broad fallback boundary
        logger.debug("Albumentations transform %s failed, using fallback: %s", transform, exc)
        return None


# --------------------------------------------------------------------------
# Noise
# --------------------------------------------------------------------------

def add_gaussian_noise(image: Image.Image, sigma: float | None = None) -> Image.Image:
    """Add Gaussian sensor noise to an image.

    Args:
        image: Input PIL image.
        sigma: Noise standard deviation. Randomized when ``None``.

    Returns:
        The noisy PIL image.
    """
    sigma = sigma if sigma is not None else random.uniform(5, 25)
    if _ALBUMENTATIONS_AVAILABLE:
        transform = A.GaussNoise(std_range=(sigma / 255, min(sigma / 255 * 1.5, 1.0)), p=1.0)
        result = _run_albumentations(image, transform)
        if result is not None:
            return result

    array = _to_array(image).astype(np.float32)
    noise = np.random.normal(0, sigma, array.shape)
    return _to_image(array + noise)


def add_salt_and_pepper_noise(image: Image.Image, amount: float | None = None) -> Image.Image:
    """Add salt-and-pepper (impulse) noise to an image.

    Args:
        image: Input PIL image.
        amount: Fraction of pixels to corrupt (0-1). Randomized when
            ``None``.

    Returns:
        The noisy PIL image.
    """
    amount = amount if amount is not None else random.uniform(0.005, 0.03)
    array = _to_array(image).copy()
    height, width, _ = array.shape
    num_pixels = int(amount * height * width)

    salt_coords = (
        np.random.randint(0, height, num_pixels // 2),
        np.random.randint(0, width, num_pixels // 2),
    )
    array[salt_coords[0], salt_coords[1]] = 255

    pepper_coords = (
        np.random.randint(0, height, num_pixels // 2),
        np.random.randint(0, width, num_pixels // 2),
    )
    array[pepper_coords[0], pepper_coords[1]] = 0

    return _to_image(array)


def add_speckle_noise(image: Image.Image, sigma: float | None = None) -> Image.Image:
    """Add multiplicative speckle noise to an image.

    Args:
        image: Input PIL image.
        sigma: Noise intensity. Randomized when ``None``.

    Returns:
        The noisy PIL image.
    """
    sigma = sigma if sigma is not None else random.uniform(0.05, 0.25)
    array = _to_array(image).astype(np.float32)
    noise = np.random.normal(0, sigma, array.shape)
    return _to_image(array + array * noise)


# --------------------------------------------------------------------------
# Blur
# --------------------------------------------------------------------------

def apply_gaussian_blur(image: Image.Image, radius: float | None = None) -> Image.Image:
    """Apply Gaussian blur.

    Args:
        image: Input PIL image.
        radius: Blur radius. Randomized when ``None``.

    Returns:
        The blurred PIL image.
    """
    radius = radius if radius is not None else random.uniform(0.5, 2.5)
    if _ALBUMENTATIONS_AVAILABLE:
        blur_px = max(3, int(radius * 2) | 1)
        transform = A.GaussianBlur(blur_limit=(3, max(3, blur_px)), p=1.0)
        result = _run_albumentations(image, transform)
        if result is not None:
            return result
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_motion_blur(image: Image.Image, kernel_size: int | None = None) -> Image.Image:
    """Apply directional motion blur.

    Args:
        image: Input PIL image.
        kernel_size: Blur kernel size. Randomized when ``None``.

    Returns:
        The blurred PIL image.
    """
    kernel_size = kernel_size if kernel_size is not None else random.choice([3, 5, 7, 9])
    if _ALBUMENTATIONS_AVAILABLE:
        transform = A.MotionBlur(blur_limit=(3, max(3, kernel_size)), p=1.0)
        result = _run_albumentations(image, transform)
        if result is not None:
            return result

    # Fallback: approximate motion blur with a directional box blur via
    # repeated small-radius Gaussian blur along a random angle using
    # Pillow's built-in kernel-based BoxBlur as a reasonable stand-in.
    return image.filter(ImageFilter.BoxBlur(radius=max(1, kernel_size // 3)))


def apply_defocus_blur(image: Image.Image, radius: float | None = None) -> Image.Image:
    """Apply defocus (disk) blur.

    Args:
        image: Input PIL image.
        radius: Defocus radius. Randomized when ``None``.

    Returns:
        The blurred PIL image.
    """
    radius = radius if radius is not None else random.uniform(2, 5)
    if _ALBUMENTATIONS_AVAILABLE:
        transform = A.Defocus(radius=(2, max(2, int(radius))), alias_blur=(0.1, 0.3), p=1.0)
        result = _run_albumentations(image, transform)
        if result is not None:
            return result
    return image.filter(ImageFilter.GaussianBlur(radius=radius))


# --------------------------------------------------------------------------
# Geometric
# --------------------------------------------------------------------------

def apply_rotation(image: Image.Image, angle: float | None = None) -> Image.Image:
    """Rotate an image by a small random angle, keeping canvas size.

    Args:
        image: Input PIL image.
        angle: Rotation angle in degrees. Randomized when ``None``.

    Returns:
        The rotated PIL image.
    """
    angle = angle if angle is not None else random.uniform(-8, 8)
    fill_color = tuple(int(c) for c in np.median(_to_array(image).reshape(-1, 3), axis=0))
    return image.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=fill_color)


def apply_scaling(image: Image.Image, scale: float | None = None) -> Image.Image:
    """Scale an image up or down and re-crop/pad back to the original size.

    Zoom-out (scale < 1) is safe: it only ever adds white padding.
    Zoom-in (scale > 1) crops the outer margin to fit back into the
    original canvas -- if text sits close to the edge, an aggressive
    zoom-in can crop part of it. The range here is biased toward mild
    zoom-out and only very slight zoom-in to keep this safe by default;
    ``signboard_generator.py`` also reserves extra edge margin so even
    the zoom-in case has room to spare.

    Args:
        image: Input PIL image.
        scale: Scale factor. Randomized when ``None``.

    Returns:
        The scaled PIL image at the original dimensions.
    """
    scale = scale if scale is not None else random.uniform(0.85, 1.06)
    width, height = image.size
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    resized = image.resize(new_size, resample=Image.BICUBIC)

    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    paste_x = (width - new_size[0]) // 2
    paste_y = (height - new_size[1]) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


def apply_translation(image: Image.Image, shift: tuple[int, int] | None = None) -> Image.Image:
    """Translate (shift) an image within its canvas.

    Args:
        image: Input PIL image.
        shift: ``(dx, dy)`` pixel shift. Randomized when ``None``.

    Returns:
        The translated PIL image.
    """
    width, height = image.size
    if shift is None:
        dx = random.randint(-width // 18, width // 18)
        dy = random.randint(-height // 18, height // 18)
    else:
        dx, dy = shift
    return image.transform(
        (width, height),
        Image.AFFINE,
        (1, 0, -dx, 0, 1, -dy),
        resample=Image.BICUBIC,
        fillcolor=(255, 255, 255),
    )


def apply_perspective_transform(image: Image.Image, strength: float | None = None) -> Image.Image:
    """Apply a random perspective warp.

    Args:
        image: Input PIL image.
        strength: Fractional corner-jitter strength (0-1). Randomized
            when ``None``.

    Returns:
        The perspective-warped PIL image.
    """
    strength = strength if strength is not None else random.uniform(0.03, 0.1)
    if _ALBUMENTATIONS_AVAILABLE:
        transform = A.Perspective(scale=(strength * 0.5, strength), p=1.0)
        result = _run_albumentations(image, transform)
        if result is not None:
            return result

    width, height = image.size
    jitter_x = width * strength
    jitter_y = height * strength

    src = [(0, 0), (width, 0), (width, height), (0, height)]
    dst = [
        (random.uniform(0, jitter_x), random.uniform(0, jitter_y)),
        (width - random.uniform(0, jitter_x), random.uniform(0, jitter_y)),
        (width - random.uniform(0, jitter_x), height - random.uniform(0, jitter_y)),
        (random.uniform(0, jitter_x), height - random.uniform(0, jitter_y)),
    ]
    coeffs = _perspective_coefficients(src, dst)
    return image.transform(
        (width, height),
        Image.PERSPECTIVE,
        coeffs,
        resample=Image.BICUBIC,
        fillcolor=(255, 255, 255),
    )


def _perspective_coefficients(
    src: list[tuple[float, float]],
    dst: list[tuple[float, float]],
) -> list[float]:
    """Solve for Pillow's 8 perspective-transform coefficients.

    Args:
        src: Four ``(x, y)`` source corner points.
        dst: Four ``(x, y)`` destination corner points mapping from
            ``src``.

    Returns:
        The 8 coefficients expected by ``Image.transform`` with
        ``Image.PERSPECTIVE``.
    """
    matrix = []
    for (x, y), (x_dst, y_dst) in zip(dst, src):
        matrix.append([x, y, 1, 0, 0, 0, -x_dst * x, -x_dst * y])
        matrix.append([0, 0, 0, x, y, 1, -y_dst * x, -y_dst * y])
    a = np.array(matrix, dtype=np.float32)
    b = np.array(src, dtype=np.float32).reshape(8)
    solution = np.linalg.solve(a, b)
    return solution.tolist()


def apply_affine_transform(image: Image.Image) -> Image.Image:
    """Apply a combined random affine transform (shear + slight scale/rotate).

    Args:
        image: Input PIL image.

    Returns:
        The affine-transformed PIL image.
    """
    if _ALBUMENTATIONS_AVAILABLE:
        transform = A.Affine(
            scale=(0.9, 1.1),
            translate_percent=(-0.05, 0.05),
            rotate=(-6, 6),
            shear=(-8, 8),
            p=1.0,
        )
        result = _run_albumentations(image, transform)
        if result is not None:
            return result

    width, height = image.size
    shear = random.uniform(-0.15, 0.15)
    coeffs = (1, shear, -shear * height / 2, 0, 1, 0)
    return image.transform(
        (width, height),
        Image.AFFINE,
        coeffs,
        resample=Image.BICUBIC,
        fillcolor=(255, 255, 255),
    )


# --------------------------------------------------------------------------
# Photometric
# --------------------------------------------------------------------------

def adjust_brightness(image: Image.Image, factor: float | None = None) -> Image.Image:
    """Adjust image brightness.

    Args:
        image: Input PIL image.
        factor: Multiplicative brightness factor. Randomized when
            ``None``.

    Returns:
        The brightness-adjusted PIL image.
    """
    from PIL import ImageEnhance

    factor = factor if factor is not None else random.uniform(0.7, 1.3)
    return ImageEnhance.Brightness(image).enhance(factor)


def adjust_contrast(image: Image.Image, factor: float | None = None) -> Image.Image:
    """Adjust image contrast.

    Args:
        image: Input PIL image.
        factor: Multiplicative contrast factor. Randomized when
            ``None``.

    Returns:
        The contrast-adjusted PIL image.
    """
    from PIL import ImageEnhance

    factor = factor if factor is not None else random.uniform(0.7, 1.3)
    return ImageEnhance.Contrast(image).enhance(factor)


def apply_gamma_correction(image: Image.Image, gamma: float | None = None) -> Image.Image:
    """Apply gamma correction.

    Args:
        image: Input PIL image.
        gamma: Gamma value (``<1`` brightens, ``>1`` darkens). Randomized
            when ``None``.

    Returns:
        The gamma-corrected PIL image.
    """
    gamma = gamma if gamma is not None else random.uniform(0.7, 1.5)
    array = _to_array(image).astype(np.float32) / 255.0
    array = np.power(array, gamma) * 255.0
    return _to_image(array)


def apply_color_jitter(image: Image.Image) -> Image.Image:
    """Randomly perturb hue, saturation, and value.

    Args:
        image: Input PIL image.

    Returns:
        The color-jittered PIL image.
    """
    if _ALBUMENTATIONS_AVAILABLE:
        transform = A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=25,
            val_shift_limit=15,
            p=1.0,
        )
        result = _run_albumentations(image, transform)
        if result is not None:
            return result

    from PIL import ImageEnhance

    jittered = ImageEnhance.Color(image).enhance(random.uniform(0.7, 1.3))
    jittered = ImageEnhance.Brightness(jittered).enhance(random.uniform(0.9, 1.1))
    return jittered


# --------------------------------------------------------------------------
# Lighting / shadow
# --------------------------------------------------------------------------

def apply_shadow_effect(image: Image.Image) -> Image.Image:
    """Overlay a soft random shadow polygon.

    Args:
        image: Input PIL image.

    Returns:
        The image with a shadow effect applied.
    """
    width, height = image.size
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadow_layer)

    num_points = random.randint(3, 5)
    points = [
        (random.randint(0, width), random.randint(0, height)) for _ in range(num_points)
    ]
    opacity = random.randint(25, 80)
    draw.polygon(points, fill=(0, 0, 0, opacity))
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=random.uniform(8, 20)))

    return Image.alpha_composite(image.convert("RGBA"), shadow_layer).convert("RGB")


def apply_lighting_variation(image: Image.Image) -> Image.Image:
    """Apply a smooth random directional lighting gradient.

    Args:
        image: Input PIL image.

    Returns:
        The image with a lighting gradient applied.
    """
    width, height = image.size
    array = _to_array(image).astype(np.float32)

    x = np.linspace(-1, 1, width, dtype=np.float32)
    y = np.linspace(-1, 1, height, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    angle = random.uniform(0, 2 * np.pi)
    ramp = xv * np.cos(angle) + yv * np.sin(angle)
    intensity = random.uniform(0.1, 0.3)

    array *= 1 + intensity * ramp[..., None]
    return _to_image(array)


# --------------------------------------------------------------------------
# Compression / resolution
# --------------------------------------------------------------------------

def apply_jpeg_compression(image: Image.Image, quality: int | None = None) -> Image.Image:
    """Simulate JPEG compression artifacts.

    Args:
        image: Input PIL image.
        quality: JPEG quality (1-100, lower is worse). Randomized when
            ``None``.

    Returns:
        The compressed-and-reloaded PIL image.
    """
    quality = quality if quality is not None else random.randint(35, 80)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def simulate_low_resolution(image: Image.Image, scale_factor: float | None = None) -> Image.Image:
    """Simulate a low-resolution capture by downscaling then upscaling.

    Args:
        image: Input PIL image.
        scale_factor: Downscale factor (0-1, smaller = blurrier).
            Randomized when ``None``.

    Returns:
        The resolution-degraded PIL image at the original size.
    """
    scale_factor = scale_factor if scale_factor is not None else random.uniform(0.25, 0.6)
    width, height = image.size
    small_size = (max(1, int(width * scale_factor)), max(1, int(height * scale_factor)))
    downscaled = image.resize(small_size, resample=Image.BILINEAR)
    return downscaled.resize((width, height), resample=Image.BILINEAR)


# --------------------------------------------------------------------------
# Morphological
# --------------------------------------------------------------------------

def apply_dilation(image: Image.Image, size: int | None = None) -> Image.Image:
    """Apply morphological dilation (thickens dark strokes/text).

    Args:
        image: Input PIL image.
        size: Structuring element size. Randomized when ``None``.

    Returns:
        The dilated PIL image.
    """
    size = size if size is not None else random.choice([3, 5])
    # MinFilter darkens (dilates dark text on a light background).
    return image.filter(ImageFilter.MinFilter(size=size))


def apply_erosion(image: Image.Image, size: int | None = None) -> Image.Image:
    """Apply morphological erosion (thins dark strokes/text).

    Args:
        image: Input PIL image.
        size: Structuring element size. Randomized when ``None``.

    Returns:
        The eroded PIL image.
    """
    size = size if size is not None else random.choice([3, 5])
    # MaxFilter lightens (erodes dark text on a light background).
    return image.filter(ImageFilter.MaxFilter(size=size))


# --------------------------------------------------------------------------
# Surface damage / clutter
# --------------------------------------------------------------------------

def add_dust_spots(image: Image.Image, count: int | None = None) -> Image.Image:
    """Scatter small semi-transparent dust specks over the image.

    Args:
        image: Input PIL image.
        count: Number of dust spots. Randomized when ``None``.

    Returns:
        The image with dust spots overlaid.
    """
    width, height = image.size
    count = count if count is not None else random.randint(15, 60)
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for _ in range(count):
        x = random.randint(0, width - 1)
        y = random.randint(0, height - 1)
        radius = random.uniform(0.5, 2.0)
        shade = random.randint(0, 255)
        opacity = random.randint(60, 160)
        draw.ellipse(
            [x - radius, y - radius, x + radius, y + radius],
            fill=(shade, shade, shade, opacity),
        )

    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def add_scratches(image: Image.Image, count: int | None = None) -> Image.Image:
    """Draw thin random scratch lines across the image.

    Args:
        image: Input PIL image.
        count: Number of scratches. Randomized when ``None``.

    Returns:
        The image with scratches overlaid.
    """
    width, height = image.size
    count = count if count is not None else random.randint(1, 4)
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for _ in range(count):
        x1, y1 = random.randint(0, width), random.randint(0, height)
        length = random.randint(int(min(width, height) * 0.2), int(min(width, height) * 0.7))
        angle = random.uniform(0, 2 * np.pi)
        x2 = int(x1 + length * np.cos(angle))
        y2 = int(y1 + length * np.sin(angle))
        shade = random.choice([255, 255, 0])
        opacity = random.randint(60, 140)
        draw.line([(x1, y1), (x2, y2)], fill=(shade, shade, shade, opacity), width=1)

    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def add_small_occlusions(image: Image.Image, count: int | None = None) -> Image.Image:
    """Overlay a few small opaque occluding patches (dirt, stickers, glare).

    Args:
        image: Input PIL image.
        count: Number of occlusion patches. Randomized when ``None``.

    Returns:
        The image with occlusions overlaid.
    """
    width, height = image.size
    count = count if count is not None else random.randint(1, 3)
    result = image.convert("RGBA")

    for _ in range(count):
        patch_w = random.randint(int(width * 0.03), int(width * 0.12))
        patch_h = random.randint(int(height * 0.05), int(height * 0.2))
        x = random.randint(0, max(1, width - patch_w))
        y = random.randint(0, max(1, height - patch_h))

        overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        color = tuple(random.randint(0, 255) for _ in range(3))
        opacity = random.randint(120, 220)
        draw.ellipse([x, y, x + patch_w, y + patch_h], fill=(*color, opacity))
        overlay = overlay.filter(ImageFilter.GaussianBlur(radius=random.uniform(1, 3)))
        result = Image.alpha_composite(result, overlay)

    return result.convert("RGB")


def add_random_lines(image: Image.Image, count: int | None = None) -> Image.Image:
    """Draw random straight lines (e.g. wires, cracks, shelf edges) over the image.

    Args:
        image: Input PIL image.
        count: Number of lines. Randomized when ``None``.

    Returns:
        The image with random lines overlaid.
    """
    width, height = image.size
    count = count if count is not None else random.randint(1, 3)
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for _ in range(count):
        x1, y1 = random.randint(0, width), random.randint(0, height)
        x2, y2 = random.randint(0, width), random.randint(0, height)
        color = tuple(random.randint(0, 255) for _ in range(3))
        opacity = random.randint(80, 180)
        line_width = random.randint(1, 2)
        draw.line([(x1, y1), (x2, y2)], fill=(*color, opacity), width=line_width)

    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


# --------------------------------------------------------------------------
# Combined pipeline
# --------------------------------------------------------------------------

#: Registry of every available augmentation, keyed by name, applied with
#: default (randomized) parameters when selected by :func:`augment_image`.
_AUGMENTATIONS: dict[str, Callable[[Image.Image], Image.Image]] = {
    "gaussian_noise": add_gaussian_noise,
    "salt_and_pepper_noise": add_salt_and_pepper_noise,
    "speckle_noise": add_speckle_noise,
    "gaussian_blur": apply_gaussian_blur,
    "motion_blur": apply_motion_blur,
    "defocus_blur": apply_defocus_blur,
    "rotation": apply_rotation,
    "scaling": apply_scaling,
    "translation": apply_translation,
    "perspective_transform": apply_perspective_transform,
    "affine_transform": apply_affine_transform,
    "brightness": adjust_brightness,
    "contrast": adjust_contrast,
    "gamma_correction": apply_gamma_correction,
    "color_jitter": apply_color_jitter,
    "shadow_effect": apply_shadow_effect,
    "lighting_variation": apply_lighting_variation,
    "jpeg_compression": apply_jpeg_compression,
    "low_resolution": simulate_low_resolution,
    "dilation": apply_dilation,
    "erosion": apply_erosion,
    "dust_spots": add_dust_spots,
    "scratches": add_scratches,
    "small_occlusions": add_small_occlusions,
    "random_lines": add_random_lines,
}

#: Category groups used to cap how many effects from the same "family"
#: can be stacked on a single image. Unlike a simple pairwise exclusion,
#: at most ONE augmentation is kept from each of these groups, no matter
#: how many were randomly sampled. This exists because effects within a
#: group compound destructively when combined:
#: - "blur": stacking 2+ of these (e.g. gaussian_blur + defocus_blur +
#:   low_resolution) can make text completely unreadable, even though
#:   any single one alone is a reasonable, mild degradation.
#: - "geometric": rotation/scaling/translation/perspective/affine each
#:   individually keep text within frame (by design), but stacking
#:   several compounds their edge displacement and can crop text that
#:   sits close to the canvas border.
#: - "morphological": dilation and erosion pull strokes in opposite
#:   directions; combining them tends to cancel out or destroy thin
#:   Devanagari conjuncts.
_CATEGORY_GROUPS: dict[str, tuple[str, ...]] = {
    "blur": ("gaussian_blur", "motion_blur", "defocus_blur", "low_resolution"),
    "geometric": ("rotation", "scaling", "translation", "perspective_transform", "affine_transform"),
    "morphological": ("dilation", "erosion"),
}


def augment_image(
    image: Image.Image,
    min_augmentations: int = 1,
    max_augmentations: int = 4,
) -> Image.Image:
    """Apply a random combination of augmentations to an image.

    Sampling is capped per category (see :data:`_CATEGORY_GROUPS`): at
    most one blur-type effect and at most one geometric transform are
    ever applied together, regardless of how many total augmentations
    are requested. This prevents two failure modes seen with flat
    random sampling: images degraded into unreadable mush by stacked
    blur effects, and text clipped at the canvas edge by compounded
    geometric transforms (e.g. zoom-in + translate + rotate all
    pushing the same edge further out of frame).

    Args:
        image: Input PIL image (any mode; converted to RGB internally).
        min_augmentations: Minimum number of augmentations to apply.
        max_augmentations: Maximum number of augmentations to apply.

    Returns:
        The augmented RGB PIL image.

    Raises:
        ValueError: If ``min_augmentations`` is negative or greater than
            ``max_augmentations``.
    """
    if min_augmentations < 0 or min_augmentations > max_augmentations:
        raise ValueError("Invalid min_augmentations/max_augmentations range")

    available_names = list(_AUGMENTATIONS.keys())
    num_augmentations = random.randint(min_augmentations, min(max_augmentations, len(available_names)))
    chosen_names = random.sample(available_names, num_augmentations)

    # Cap each category group to at most one member, no matter how many
    # of that group were sampled.
    for group in _CATEGORY_GROUPS.values():
        present = [name for name in chosen_names if name in group]
        if len(present) > 1:
            keep = random.choice(present)
            chosen_names = [name for name in chosen_names if name not in group or name == keep]

    result = image.convert("RGB")
    for name in chosen_names:
        try:
            result = _AUGMENTATIONS[name](result)
        except Exception as exc:  # noqa: BLE001 - a single bad augmentation must not fail the batch
            logger.warning("Augmentation '%s' failed and was skipped: %s", name, exc)

    return result
