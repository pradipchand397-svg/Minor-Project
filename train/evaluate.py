"""
evaluate.py
===========

Evaluates a trained CRNN checkpoint against a held-out test set
(``data/split/test/`` by default) that the model has never seen during
training or validation-based early stopping decisions.

Reports:
- Word accuracy (exact string match)
- Character Error Rate (CER), based on Levenshtein edit distance
- A CSV of every mismatch (predicted vs ground truth) for manual review

Usage
-----
    python train/evaluate.py \\
        --test-labels data/split/test/labels.csv \\
        --test-images data/split/test/images \\
        --charlist essential/charlist.txt \\
        --checkpoint models/CRNN_recognition_model_20260726.pth \\
        --output-mismatches data/split/test/mismatches.csv

        python train/evaluate.py --test-labels data/split/test/labels.csv --test-images data/split/test/images --charlist essential/charlist.txt --checkpoint models/CRNN_recognition_model_20260803.pth --output-mismatches data/split/test/mismatches.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from model.crnn import CRNN, resize_and_pad  # type: ignore[no-redef]
    from train.dataset_loader import (  # type: ignore[no-redef]
        SignboardDataset,
        collate_fn,
        load_charlist,
    )
else:
    from model.crnn import CRNN, resize_and_pad
    from train.dataset_loader import SignboardDataset, collate_fn, load_charlist

logger = logging.getLogger("evaluate")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments for evaluation.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        The parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(description="Evaluate a trained CRNN checkpoint on a test set.")
    parser.add_argument("--test-labels", type=Path, default=Path("data/split/test/labels.csv"))
    parser.add_argument("--test-images", type=Path, default=Path("data/split/test/images"))
    parser.add_argument("--charlist", type=Path, default=Path("essential/charlist.txt"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to the trained .pth checkpoint")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--output-mismatches",
        type=Path,
        default=None,
        help="Optional CSV path to write every incorrect prediction to (default: <checkpoint_dir>/mismatches.csv)",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def levenshtein_distance(a: str, b: str) -> int:
    """Compute the Levenshtein (edit) distance between two strings.

    Args:
        a: First string.
        b: Second string.

    Returns:
        Minimum number of single-character insertions, deletions, or
        substitutions needed to turn ``a`` into ``b``.
    """
    if len(a) < len(b):
        a, b = b, a  # ensure a is the longer string, keeps the DP row shorter

    if len(b) == 0:
        return len(a)

    previous_row = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current_row = [i]
        for j, char_b in enumerate(b, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = previous_row[j] + 1
            substitute_cost = previous_row[j - 1] + (char_a != char_b)
            current_row.append(min(insert_cost, delete_cost, substitute_cost))
        previous_row = current_row

    return previous_row[-1]


def greedy_decode(output: torch.Tensor, idx_to_char: dict[int, str], blank_label: int = 0) -> list[str]:
    """Greedily decode CTC log-probabilities into text strings.

    Args:
        output: Log-probabilities of shape ``(time, batch, num_classes)``.
        idx_to_char: Mapping from class index to character.
        blank_label: The CTC blank class index.

    Returns:
        A list of decoded strings, one per batch item.
    """
    arg_max = output.argmax(dim=2).transpose(0, 1)
    decodes = []
    for seq in arg_max:
        decoded_chars = []
        previous = None
        for idx_tensor in seq:
            idx = idx_tensor.item()
            if idx != blank_label and idx != previous:
                if idx in idx_to_char:
                    decoded_chars.append(idx_to_char[idx])
            previous = idx
        decodes.append("".join(decoded_chars))
    return decodes


def evaluate(
    test_labels: Path,
    test_images: Path,
    charlist_path: Path,
    checkpoint_path: Path,
    batch_size: int = 32,
) -> tuple[float, float, list[tuple[str, str]]]:
    """Run full evaluation of a checkpoint against a test set.

    Args:
        test_labels: Path to the test labels CSV.
        test_images: Path to the test images directory.
        charlist_path: Path to the charlist file used to train the model.
        checkpoint_path: Path to the trained ``.pth`` state dict.
        batch_size: Evaluation batch size.

    Returns:
        A ``(word_accuracy, avg_cer, mismatches)`` tuple, where
        ``mismatches`` is a list of ``(predicted, ground_truth)`` pairs
        for every sample the model got wrong.

    Raises:
        FileNotFoundError: If any required path does not exist.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    charlist, char_to_idx, idx_to_char = load_charlist(charlist_path)
    num_classes = len(charlist) + 1

    from torchvision import transforms as T
    val_transform = T.Compose([
        T.Lambda(lambda img: resize_and_pad(img)),
        T.ToTensor(),
    ])

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    dataset = SignboardDataset(test_labels, test_images, char_to_idx, val_transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = CRNN(num_classes).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    correct = 0
    total = 0
    total_char_distance = 0
    total_char_count = 0
    mismatches: list[tuple[str, str]] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images).permute(1, 0, 2)
            log_probs = F.log_softmax(outputs, dim=2)
            preds = greedy_decode(log_probs, idx_to_char)

            for pred, label_indices in zip(preds, labels):
                ground_truth = "".join(idx_to_char[idx] for idx in label_indices)
                total += 1
                if pred == ground_truth:
                    correct += 1
                else:
                    mismatches.append((pred, ground_truth))

                distance = levenshtein_distance(pred, ground_truth)
                total_char_distance += distance
                total_char_count += max(len(ground_truth), 1)

    word_accuracy = correct / total if total else 0.0
    avg_cer = total_char_distance / total_char_count if total_char_count else 0.0

    logger.info("Evaluated %d test samples", total)
    logger.info("Word accuracy (exact match): %.4f (%d/%d)", word_accuracy, correct, total)
    logger.info("Character Error Rate (CER): %.4f", avg_cer)

    return word_accuracy, avg_cer, mismatches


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

    try:
        word_accuracy, avg_cer, mismatches = evaluate(
            test_labels=args.test_labels,
            test_images=args.test_images,
            charlist_path=args.charlist,
            checkpoint_path=args.checkpoint,
            batch_size=args.batch_size,
        )

        output_mismatches = args.output_mismatches or (args.checkpoint.parent / "mismatches.csv")
        with output_mismatches.open("w", encoding="utf-8", newline="") as handle:
            import csv

            writer = csv.writer(handle)
            writer.writerow(("predicted", "ground_truth"))
            writer.writerows(mismatches)
        logger.info("Wrote %d mismatches to %s", len(mismatches), output_mismatches)

        print("\n===== Evaluation Summary =====")
        print(f"Word accuracy: {word_accuracy * 100:.2f}%")
        print(f"Character Error Rate: {avg_cer * 100:.2f}%")
        print(f"Mismatches saved to: {output_mismatches}")

    except (FileNotFoundError, ValueError) as exc:
        logger.error("Evaluation aborted: %s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001 - top-level CLI safety net
        logger.exception("Unexpected error during evaluation: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
