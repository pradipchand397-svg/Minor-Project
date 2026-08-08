"""
lexicon_correct.py
===================

Post-processing correction step that exploits a fact about this
project: every signboard image is one of a fixed, known set of ~5000
words (words.txt). The model doesn't know that constraint -- it can
output any character sequence. This module snaps model predictions to
the nearest word in that known vocabulary whenever they're close
enough, which fixes exactly the "off by 1-2 characters" error pattern
that made up the majority of mismatches in evaluation (e.g. predicting
'सरकार' when the real word is 'सरोकार').

This requires NO retraining -- it's a pure post-processing step applied
after the model already runs.

Usage
-----
    # Compare raw vs. lexicon-corrected accuracy on the test set
    python train/lexicon_correct.py \\
        --checkpoint models/CRNN_recognition_model_20260803.pth \\
        --words data/words.txt \\
        --test-labels data/split/test/labels.csv \\
        --test-images data/split/test/images

python train/lexicon_correct.py --checkpoint models/CRNN_recognition_model_20260803.pth --words data/words.txt --test-labels data/split/test/labels.csv --test-images data/split/test/images
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from collections import defaultdict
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

logger = logging.getLogger("lexicon_correct")

#: Default maximum edit distance for a correction to be applied. Kept
#: small and conservative: a prediction 3+ characters away from every
#: vocabulary word is more likely a genuinely different failure than a
#: near-miss, so it's left uncorrected rather than risking snapping it
#: to an unrelated word.
DEFAULT_MAX_DISTANCE = 2


def levenshtein_distance(a: str, b: str, max_distance: int | None = None) -> int:
    """Compute Levenshtein edit distance, with a cheap early-exit bound.

    Args:
        a: First string.
        b: Second string.
        max_distance: If given and the two strings' length difference
            alone already exceeds it, returns immediately without
            running the full DP -- this is a mathematically guaranteed
            lower bound (edit distance >= |len(a) - len(b)|), so it's
            always safe.

    Returns:
        The exact edit distance, or ``max_distance + 1`` if the length
        difference alone proves it exceeds ``max_distance`` (exact
        value not computed in that case, since it isn't needed).
    """
    if max_distance is not None and abs(len(a) - len(b)) > max_distance:
        return max_distance + 1

    if len(a) < len(b):
        a, b = b, a

    if len(b) == 0:
        return len(a)

    previous_row = list(range(len(b) + 1))
    for char_a in a:
        current_row = [previous_row[0] + 1]
        for j, char_b in enumerate(b):
            insert_cost = current_row[j] + 1
            delete_cost = previous_row[j + 1] + 1
            substitute_cost = previous_row[j] + (char_a != char_b)
            current_row.append(min(insert_cost, delete_cost, substitute_cost))
        previous_row = current_row

    return previous_row[-1]


class Lexicon:
    """A known-vocabulary word list, bucketed by length for fast nearest-neighbor lookup."""

    def __init__(self, words: list[str]) -> None:
        """Build a length-bucketed lexicon from a word list.

        Args:
            words: The full list of known vocabulary words (duplicates
                are fine; they're deduplicated internally).
        """
        self.words: set[str] = set(words)
        self._by_length: dict[int, list[str]] = defaultdict(list)
        for word in self.words:
            self._by_length[len(word)].append(word)

    def correct(self, prediction: str, max_distance: int = DEFAULT_MAX_DISTANCE) -> tuple[str, int]:
        """Snap a prediction to the nearest vocabulary word, if close enough.

        Only candidate words whose length is within ``max_distance`` of
        the prediction's length are checked, since edit distance can
        never be smaller than the length difference -- this keeps
        lookups fast even against a large vocabulary.

        Args:
            prediction: The raw model prediction to correct.
            max_distance: Maximum edit distance for a correction to be
                applied. Predictions already in the vocabulary are
                returned unchanged (distance 0). Predictions farther
                than this from every vocabulary word are returned
                unchanged too.

        Returns:
            A ``(corrected_text, distance)`` tuple. ``distance`` is 0 if
            the prediction was already an exact vocabulary match, or if
            no correction was applied (in which case corrected_text ==
            prediction and distance is the best distance found, capped
            at max_distance + 1 to indicate "no correction applied").
        """
        if prediction in self.words:
            return prediction, 0

        best_word: str | None = None
        best_distance = max_distance + 1

        for length in range(len(prediction) - max_distance, len(prediction) + max_distance + 1):
            for candidate in self._by_length.get(length, []):
                distance = levenshtein_distance(prediction, candidate, max_distance=best_distance - 1 if best_distance > 0 else 0)
                if distance < best_distance:
                    best_distance = distance
                    best_word = candidate
                    if best_distance == 0:
                        break
            if best_distance == 0:
                break

        if best_word is not None and best_distance <= max_distance:
            return best_word, best_distance
        return prediction, best_distance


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


def evaluate_with_correction(
    checkpoint_path: Path,
    charlist_path: Path,
    words_path: Path,
    test_labels: Path,
    test_images: Path,
    max_distance: int,
    batch_size: int = 32,
) -> dict:
    """Run the model over the test set and compare raw vs. lexicon-corrected accuracy.

    Args:
        checkpoint_path: Trained model checkpoint.
        charlist_path: Charlist the checkpoint was trained with.
        words_path: The known-vocabulary word list to correct against.
        test_labels: Test set labels CSV.
        test_images: Test set images directory.
        max_distance: Maximum edit distance for a correction to apply.
        batch_size: Inference batch size.

    Returns:
        A dict with raw/corrected accuracy, CER, and per-sample detail
        rows for further inspection.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    charlist, char_to_idx, idx_to_char = load_charlist(charlist_path)
    num_classes = len(charlist) + 1

    with words_path.open("r", encoding="utf-8") as handle:
        vocabulary = [line.strip() for line in handle if line.strip()]
    lexicon = Lexicon(vocabulary)
    logger.info("Loaded lexicon with %d unique words", len(lexicon.words))

    from torchvision import transforms as T
    val_transform = T.Compose([
        T.Lambda(lambda img: resize_and_pad(img)),
        T.ToTensor(),
    ])

    dataset = SignboardDataset(test_labels, test_images, char_to_idx, val_transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = CRNN(num_classes).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    raw_correct = 0
    corrected_correct = 0
    total = 0
    fixed_by_correction = 0
    broken_by_correction = 0
    rows = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images).permute(1, 0, 2)
            log_probs = F.log_softmax(outputs, dim=2)
            preds = greedy_decode(log_probs, idx_to_char)

            for pred, label_indices in zip(preds, labels):
                ground_truth = "".join(idx_to_char[idx] for idx in label_indices)
                corrected, distance = lexicon.correct(pred, max_distance=max_distance)

                was_raw_correct = pred == ground_truth
                was_corrected_correct = corrected == ground_truth

                total += 1
                raw_correct += was_raw_correct
                corrected_correct += was_corrected_correct
                if not was_raw_correct and was_corrected_correct:
                    fixed_by_correction += 1
                elif was_raw_correct and not was_corrected_correct:
                    broken_by_correction += 1

                rows.append({
                    "raw_prediction": pred,
                    "corrected_prediction": corrected,
                    "ground_truth": ground_truth,
                    "correction_distance": distance,
                    "raw_correct": was_raw_correct,
                    "corrected_correct": was_corrected_correct,
                })

    return {
        "total": total,
        "raw_accuracy": raw_correct / total if total else 0.0,
        "corrected_accuracy": corrected_correct / total if total else 0.0,
        "fixed_by_correction": fixed_by_correction,
        "broken_by_correction": broken_by_correction,
        "rows": rows,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        The parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        description="Apply closed-vocabulary lexicon correction and compare against raw model accuracy."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--charlist", type=Path, default=Path("essential/charlist.txt"))
    parser.add_argument("--words", type=Path, default=Path("data/words.txt"))
    parser.add_argument("--test-labels", type=Path, default=Path("data/split/test/labels.csv"))
    parser.add_argument("--test-images", type=Path, default=Path("data/split/test/images"))
    parser.add_argument("--max-distance", type=int, default=DEFAULT_MAX_DISTANCE)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, default=None, help="CSV path for per-sample detail")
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

    try:
        result = evaluate_with_correction(
            checkpoint_path=args.checkpoint,
            charlist_path=args.charlist,
            words_path=args.words,
            test_labels=args.test_labels,
            test_images=args.test_images,
            max_distance=args.max_distance,
            batch_size=args.batch_size,
        )

        output_path = args.output or (args.test_labels.parent / "lexicon_correction_detail.csv")
        with output_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result["rows"][0].keys()) if result["rows"] else [])
            writer.writeheader()
            writer.writerows(result["rows"])

        print("\n===== Lexicon Correction Results =====")
        print(f"Total test samples: {result['total']}")
        print(f"Raw accuracy:       {result['raw_accuracy'] * 100:.2f}%")
        print(f"Corrected accuracy: {result['corrected_accuracy'] * 100:.2f}%")
        print(f"  Fixed by correction:  {result['fixed_by_correction']}")
        print(f"  Broken by correction: {result['broken_by_correction']}")
        print(f"Per-sample detail written to: {output_path}")

    except (FileNotFoundError, ValueError) as exc:
        logger.error("Lexicon correction aborted: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
