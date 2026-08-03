"""
predict.py
==========

Runs a trained CRNN checkpoint on one or more individual images and
prints the predicted text. Unlike evaluate.py (which computes
aggregate accuracy/CER over a labeled test set), this is for manually
spot-checking the model -- e.g. a real photo of a signboard, or any
image without a known ground-truth label.

Usage
-----
    # Single image
    python train/predict.py --checkpoint models/CRNN_recognition_model_20260726.pth --image path/to/photo.jpg

    # Every image in a folder
    python train/predict.py --checkpoint models/CRNN_recognition_model_20260802.pth --folder "C:/Users/shahi/Desktop/New Nepali Dataset.v1i.coco/train"
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from model.crnn import CRNN, resize_and_pad  # type: ignore[no-redef]
    from train.dataset_loader import load_charlist  # type: ignore[no-redef]
else:
    from model.crnn import CRNN, resize_and_pad
    from train.dataset_loader import load_charlist

logger = logging.getLogger("predict")

#: Image file extensions scanned when --folder is used.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def greedy_decode(output: torch.Tensor, idx_to_char: dict[int, str], blank_label: int = 0) -> str:
    """Greedily decode CTC log-probabilities into a text string.

    Args:
        output: Log-probabilities of shape ``(time, num_classes)`` for
            a single image (batch dimension already removed).
        idx_to_char: Mapping from class index to character.
        blank_label: The CTC blank class index.

    Returns:
        The decoded string.
    """
    arg_max = output.argmax(dim=1)
    decoded_chars = []
    previous = None
    for idx_tensor in arg_max:
        idx = idx_tensor.item()
        if idx != blank_label and idx != previous:
            if idx in idx_to_char:
                decoded_chars.append(idx_to_char[idx])
        previous = idx
    return "".join(decoded_chars)


def load_model(checkpoint_path: Path, charlist_path: Path, device: torch.device) -> tuple[CRNN, dict[int, str]]:
    """Load a trained CRNN checkpoint ready for inference.

    Args:
        checkpoint_path: Path to the trained ``.pth`` state dict.
        charlist_path: Path to the charlist the checkpoint was trained
            with (must match, or predictions will be garbage/misaligned).
        device: Device to load the model onto.

    Returns:
        A ``(model, idx_to_char)`` tuple, with the model in eval mode.

    Raises:
        FileNotFoundError: If either path does not exist.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    charlist, char_to_idx, idx_to_char = load_charlist(charlist_path)
    num_classes = len(charlist) + 1

    model = CRNN(num_classes).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model, idx_to_char


def predict_image(model: CRNN, idx_to_char: dict[int, str], image_path: Path, device: torch.device) -> str:
    """Run the model on a single image and return the predicted text.

    Args:
        model: A loaded, eval-mode :class:`CRNN`.
        idx_to_char: Mapping from class index to character.
        image_path: Path to the image file.
        device: Device the model lives on.

    Returns:
        The predicted text string.

    Raises:
        FileNotFoundError: If ``image_path`` does not exist.
    """
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    transform = transforms.Compose([
        transforms.Lambda(lambda img: resize_and_pad(img)),
        transforms.ToTensor(),
    ])

    with Image.open(image_path) as img:
        image = img.convert("L")
        tensor = transform(image).unsqueeze(0).to(device)  # add batch dimension

    with torch.no_grad():
        output = model(tensor).permute(1, 0, 2)  # (time, batch, classes)
        log_probs = F.log_softmax(output, dim=2)
        prediction = greedy_decode(log_probs[:, 0, :], idx_to_char)

    return prediction


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        The parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(description="Run a trained CRNN checkpoint on one or more images.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the trained .pth checkpoint")
    parser.add_argument("--charlist", type=Path, default=Path("essential/charlist.txt"))
    parser.add_argument("--image", type=Path, default=None, help="Path to a single image to predict")
    parser.add_argument("--folder", type=Path, default=None, help="Path to a folder of images to predict")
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

    if not args.image and not args.folder:
        logger.error("Provide either --image <path> or --folder <path>")
        return 1

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, idx_to_char = load_model(args.checkpoint, args.charlist, device)

        if args.image:
            image_paths = [args.image]
        else:
            if not args.folder.is_dir():
                raise FileNotFoundError(f"Folder not found: {args.folder}")
            image_paths = sorted(
                p for p in args.folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not image_paths:
                logger.warning("No images found in %s", args.folder)
                return 0

        print("\n===== Predictions =====")
        for image_path in image_paths:
            try:
                prediction = predict_image(model, idx_to_char, image_path, device)
                print(f"{image_path.name}: {prediction}")
            except Exception as exc:  # noqa: BLE001 - one bad image shouldn't stop the batch
                logger.warning("Failed to predict %s: %s", image_path, exc)

    except (FileNotFoundError, ValueError) as exc:
        logger.error("Prediction aborted: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
