"""
dataset
=======

Synthetic Nepali signboard OCR dataset generation package.

This package builds a synthetic dataset of Nepali signboard images (with
corresponding text labels) that can later be used to train a CRNN-based
text recognition model. It is intentionally decoupled from any model or
training code -- its sole responsibility is data generation.

Modules
-------
- font_manager: Loading and randomly selecting Nepali Unicode fonts.
- text_renderer: Rendering Nepali Unicode text onto transparent images.
- background_generator: Procedurally generating realistic signboard
  backgrounds (wood, metal, concrete, cloth, painted boards, etc.).
- signboard_generator: Compositing rendered text onto backgrounds to
  produce realistic-looking signboard images.
- image_augmentation: Applying a randomized combination of noise, blur,
  geometric, and photometric augmentations to generated images.
- dataset_utils: Shared filesystem, I/O, and naming helper functions.
- generate_dataset: The command line entry point that ties every module
  together to build the final dataset.

Example
-------
Run the dataset generator from the command line::

    python dataset/generate_dataset.py \\
        --words data/words.txt \\
        --fonts data/Fonts \\
        --output data/generated \\
        --samples-per-word 12
"""

from __future__ import annotations

__version__ = "1.0.0"

__all__ = [
    "font_manager",
    "text_renderer",
    "background_generator",
    "signboard_generator",
    "image_augmentation",
    "dataset_utils",
]
