"""
dataset_loader.py
==================

PyTorch ``Dataset`` for reading the ``labels.csv`` + ``images/`` format
produced by ``dataset/generate_dataset.py`` and ``split_dataset.py``.

This is deliberately separate from the reference repo's ``HindiDataset``
class, which expects a space-separated ``path label`` txt file. Our
generator instead produces a proper ``filename,label`` CSV, so this
loader is adapted to that format while keeping the same tensor output
contract (grayscale image tensor + list of character-index labels) so
it drops straight into a CTC training loop.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def load_charlist(charlist_path: Path) -> tuple[list[str], dict[str, int], dict[int, str]]:
    """Load a charlist file and build character <-> index mappings.

    Index ``0`` is reserved for the CTC blank label; real characters
    are indexed starting at ``1``, matching the convention used by the
    pretrained model.

    Args:
        charlist_path: Path to a UTF-8 text file containing every
            character as one contiguous string (no separators).

    Returns:
        A tuple of ``(charlist, char_to_idx, idx_to_char)``.

    Raises:
        FileNotFoundError: If ``charlist_path`` does not exist.
        ValueError: If the charlist file is empty.
    """
    charlist_path = Path(charlist_path)
    if not charlist_path.is_file():
        raise FileNotFoundError(f"Charlist file not found: {charlist_path}")

    with charlist_path.open("r", encoding="utf-8") as handle:
        charlist_str = handle.read()

    # Only strip a single trailing newline (however the file was saved),
    # NOT generic whitespace -- a plain .strip() would silently delete an
    # intentional space character if it sits at the start or end of the
    # charlist, which matters since Nepali signboard labels can contain
    # multi-word phrases (e.g. "गायत्री नदी").
    charlist_str = charlist_str.replace("\r\n", "\n")
    if charlist_str.endswith("\n"):
        charlist_str = charlist_str[:-1]

    if not charlist_str:
        raise ValueError(f"Charlist file is empty: {charlist_path}")

    charlist = list(charlist_str)
    char_to_idx = {char: idx + 1 for idx, char in enumerate(charlist)}
    idx_to_char = {idx: char for char, idx in char_to_idx.items()}
    return charlist, char_to_idx, idx_to_char


class SignboardDataset(Dataset):
    """Reads ``(filename, label)`` pairs from a labels.csv + images/ directory pair.

    Attributes:
        samples: List of ``(image_path, label_indices)`` tuples.
        missing_chars: Characters encountered in labels that are not
            present in ``char_to_idx`` (logged as a warning, not fatal
            so a single bad label doesn't stop the whole dataset from
            loading).
    """

    def __init__(
        self,
        labels_csv: Path,
        images_dir: Path,
        char_to_idx: dict[str, int],
        transform: Callable[[Image.Image], "torch.Tensor"] | None = None,  # noqa: F821
    ) -> None:
        """Initialize the dataset by reading the labels CSV into memory.

        Args:
            labels_csv: Path to a ``filename,label`` CSV file with a
                header row.
            images_dir: Directory containing the referenced image
                files.
            char_to_idx: Mapping from character to class index (see
                :func:`load_charlist`).
            transform: Optional callable applied to each loaded PIL
                image (resize/pad/augment/to-tensor pipeline).

        Raises:
            FileNotFoundError: If ``labels_csv`` does not exist.
        """
        labels_csv = Path(labels_csv)
        if not labels_csv.is_file():
            raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")

        self.images_dir = Path(images_dir)
        self.char_to_idx = char_to_idx
        self.transform = transform
        self.samples: list[tuple[str, str]] = []
        self.missing_chars: set[str] = set()

        with labels_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)  # skip header
            for row in reader:
                if len(row) < 2:
                    continue
                filename, label = row[0], row[1]
                self.samples.append((filename, label))
                for char in label:
                    if char not in self.char_to_idx:
                        self.missing_chars.add(char)

        if not self.samples:
            raise ValueError(f"No samples found in {labels_csv}")

        if self.missing_chars:
            logger.warning(
                "Labels contain %d character(s) not in charlist and will be dropped during "
                "training: %s",
                len(self.missing_chars),
                " ".join(sorted(self.missing_chars)),
            )

        logger.info("Loaded %d samples from %s", len(self.samples), labels_csv)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        filename, label = self.samples[idx]
        image_path = self.images_dir / filename
        image = Image.open(image_path).convert("L")  # grayscale, matches pretrained model input

        if self.transform:
            image = self.transform(image)

        label_indices = [self.char_to_idx[char] for char in label if char in self.char_to_idx]
        return image, label_indices


def collate_fn(batch):
    """Collate a batch of ``(image_tensor, label_indices)`` pairs for CTC training.

    Images are stacked into a single tensor (they are all the same
    fixed size after ``resize_and_pad``); labels are kept as a list
    since CTC loss expects variable-length concatenated targets rather
    than a padded tensor.

    Args:
        batch: List of ``(image_tensor, label_indices)`` tuples.

    Returns:
        A ``(stacked_images, list_of_label_index_lists)`` tuple.
    """
    import torch

    images, labels = zip(*batch)
    images = torch.stack(images)
    return images, labels
