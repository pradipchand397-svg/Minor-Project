"""
train.py
========

Fine-tunes the CRNN model (architecture in ``model/crnn.py``) on your
synthetic Nepali signboard dataset, starting from the pretrained Hindi
Text_recognition_model.pth weights.

Usage
-----
    python train/train.py \\
        --train-labels data/split/train/labels.csv \\
        --train-images data/split/train/images \\
        --val-labels data/split/val/labels.csv \\
        --val-images data/split/val/images \\
        --charlist essential/charlist.txt \\
        --pretrained pretrained/Text_recognition_model.pth \\
        --save-path models/ \\
        --epochs 25 \\
        --patience 5

        python train/train.py --train-labels data/split/train/labels.csv --train-images data/split/train/images --val-labels data/split/val/labels.csv --val-images data/split/val/images --charlist essential/charlist.txt --pretrained pretrained/Text_recognition_model.pth --save-path models/ --epochs 25 --patience 10
        python train/train.py --pretrained models/CRNN_recognition_model_20260803.pth --save-path models/ --epochs 25 --patience 5
Output
------
Checkpoints are saved to ``<save-path>/CRNN_recognition_model_<YYYYMMDD>.pth``
whenever validation loss improves, matching the reference repo's naming
convention (but with a distinct prefix so you never confuse your
fine-tuned checkpoints with the original pretrained/ files).
"""

from __future__ import annotations

import argparse
import datetime
import logging
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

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

logger = logging.getLogger("train")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments for fine-tuning.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        The parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(description="Fine-tune CRNN on Nepali signboard data.")
    parser.add_argument("--train-labels", type=Path, default=Path("data/split/train/labels.csv"))
    parser.add_argument("--train-images", type=Path, default=Path("data/split/train/images"))
    parser.add_argument("--val-labels", type=Path, default=Path("data/split/val/labels.csv"))
    parser.add_argument("--val-images", type=Path, default=Path("data/split/val/images"))
    parser.add_argument("--charlist", type=Path, default=Path("essential/charlist.txt"))
    parser.add_argument(
        "--pretrained",
        type=Path,
        default=Path("pretrained/Text_recognition_model.pth"),
        help="Pretrained checkpoint to initialize from. Pass an empty string to train from scratch.",
    )
    parser.add_argument("--save-path", type=Path, default=Path("models/"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (epochs)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args(argv)


def build_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Build the train (with light augmentation) and validation (no augmentation) transforms.

    Note: your dataset images are already heavily augmented at
    generation time (noise, blur, perspective, etc. via
    ``dataset/image_augmentation.py``), so this stage intentionally
    only applies mild additional geometric/color jitter, matching the
    reference repo's approach, rather than stacking on more heavy
    distortion.

    Returns:
        A ``(train_transform, val_transform)`` tuple.
    """
    train_transform = transforms.Compose([
        transforms.Lambda(lambda img: resize_and_pad(img)),
        transforms.RandomRotation(5),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
    ])
    val_transform = transforms.Compose([
        transforms.Lambda(lambda img: resize_and_pad(img)),
        transforms.ToTensor(),
    ])
    return train_transform, val_transform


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


def load_pretrained_weights(model: CRNN, pretrained_path: Path | None) -> CRNN:
    """Load pretrained weights into the model, if a path is provided.

    Tries a strict load first (every layer shape matches exactly, as
    verified by ``check_charlist.py`` when your charlist is unchanged
    from the pretrained model's). If the charlist was extended (e.g. a
    space character was added for multi-word phrases), the number of
    output classes changes, which changes the final linear layer's
    shape. In that case, this falls back to a partial load: every layer
    except ``linear.weight``/``linear.bias`` is still reused from the
    pretrained CNN + BLSTM (the expensive, generally-useful part of
    transfer learning), and only the final classification layer is
    left at its fresh random initialization to be learned from scratch.

    Args:
        model: A freshly constructed :class:`CRNN` instance.
        pretrained_path: Path to a ``.pth`` state dict, or ``None`` to
            skip and train from scratch.

    Returns:
        The same model, with weights loaded in place if a path was
        given.
    """
    if pretrained_path is None:
        logger.info("No pretrained path given; training from scratch (random init).")
        return model

    if not pretrained_path.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {pretrained_path}")

    state_dict = torch.load(pretrained_path, map_location="cpu", weights_only=True)

    try:
        model.load_state_dict(state_dict, strict=True)
        logger.info("Loaded pretrained weights from %s (exact match, strict=True)", pretrained_path)
        return model
    except RuntimeError as exc:
        logger.warning(
            "Strict load failed (likely a charlist size change): %s. "
            "Falling back to partial load: reusing CNN + BLSTM weights, "
            "reinitializing only the final classification layer.",
            exc,
        )

    model_state = model.state_dict()
    compatible_state = {}
    skipped_keys = []
    for key, value in state_dict.items():
        if key in model_state and model_state[key].shape == value.shape:
            compatible_state[key] = value
        else:
            skipped_keys.append(key)

    model_state.update(compatible_state)
    model.load_state_dict(model_state)
    logger.info(
        "Partially loaded pretrained weights from %s. Reused %d/%d layers. "
        "Reinitialized (not loaded): %s",
        pretrained_path, len(compatible_state), len(state_dict), skipped_keys,
    )
    return model


def save_checkpoint(model: CRNN, accuracy: float, best_accuracy: float, save_path: Path) -> float:
    """Save the model if validation accuracy improved.

    Args:
        model: The model to save.
        accuracy: This epoch's validation accuracy.
        best_accuracy: The best validation accuracy seen so far.
        save_path: Directory to save the checkpoint into.

    Returns:
        The updated best accuracy (unchanged if this epoch didn't improve).
    """
    save_path.mkdir(parents=True, exist_ok=True)
    today = datetime.date.today().strftime("%Y%m%d")
    checkpoint_path = save_path / f"CRNN_recognition_model_{today}.pth"

    if accuracy > best_accuracy:
        torch.save(model.state_dict(), checkpoint_path)
        logger.info("New best accuracy %.4f > %.4f. Saved to %s", accuracy, best_accuracy, checkpoint_path)
        return accuracy

    logger.info("Accuracy %.4f <= %.4f. Checkpoint not saved.", accuracy, best_accuracy)
    return best_accuracy


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for fine-tuning.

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
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Using device: %s", device)

        charlist, char_to_idx, idx_to_char = load_charlist(args.charlist)
        num_classes = len(charlist) + 1  # +1 for CTC blank
        logger.info("Loaded %d characters (%d classes including blank)", len(charlist), num_classes)

        train_transform, val_transform = build_transforms()
        train_dataset = SignboardDataset(args.train_labels, args.train_images, char_to_idx, train_transform)
        val_dataset = SignboardDataset(args.val_labels, args.val_images, char_to_idx, val_transform)

        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
        )
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn
        )

        model = CRNN(num_classes).to(device)
        pretrained_path = args.pretrained if str(args.pretrained) else None
        model = load_pretrained_weights(model, pretrained_path)

        criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        best_val_loss = float("inf")
        best_accuracy = -float("inf")
        patience_counter = 0

        for epoch in range(args.epochs):
            model.train()
            total_loss = 0.0
            for images, labels in train_loader:
                images = images.to(device)
                optimizer.zero_grad()
                outputs = model(images).permute(1, 0, 2)  # (time, batch, classes)
                log_probs = F.log_softmax(outputs, dim=2)
                targets = torch.cat([torch.tensor(label, dtype=torch.long) for label in labels]).to(device)
                target_lengths = torch.tensor([len(label) for label in labels], dtype=torch.long)
                input_lengths = torch.full((images.size(0),), outputs.size(0), dtype=torch.long).to(device)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_train_loss = total_loss / len(train_loader)
            logger.info("Epoch %d/%d | Train loss: %.4f", epoch + 1, args.epochs, avg_train_loss)

            model.eval()
            correct, total, val_loss = 0, 0, 0.0
            sample_preds: list[tuple[str, str]] = []
            with torch.no_grad():
                for images, labels in val_loader:
                    images = images.to(device)
                    outputs = model(images).permute(1, 0, 2)
                    log_probs = F.log_softmax(outputs, dim=2)
                    targets = torch.cat([torch.tensor(label, dtype=torch.long) for label in labels]).to(device)
                    target_lengths = torch.tensor([len(label) for label in labels], dtype=torch.long)
                    input_lengths = torch.full((images.size(0),), outputs.size(0), dtype=torch.long).to(device)
                    loss = criterion(log_probs, targets, input_lengths, target_lengths)
                    val_loss += loss.item()

                    preds = greedy_decode(log_probs, idx_to_char)
                    for pred, label in zip(preds, labels):
                        label_str = "".join(idx_to_char[idx] for idx in label)
                        if pred == label_str:
                            correct += 1
                        total += 1
                        if len(sample_preds) < 3:
                            sample_preds.append((pred, label_str))

            accuracy = correct / total if total else 0.0
            avg_val_loss = val_loss / len(val_loader)
            logger.info(
                "Epoch %d/%d | Val loss: %.4f | Val accuracy: %.4f",
                epoch + 1, args.epochs, avg_val_loss, accuracy,
            )
            for pred, truth in sample_preds:
                logger.info("  sample -> predicted: %r | ground truth: %r", pred, truth)

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_accuracy = save_checkpoint(model, accuracy, best_accuracy, args.save_path)
            else:
                patience_counter += 1
                logger.info("Validation loss did not improve for %d epoch(s).", patience_counter)
                if patience_counter >= args.patience:
                    logger.info("Early stopping triggered.")
                    break

    except (FileNotFoundError, ValueError) as exc:
        logger.error("Training aborted: %s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001 - top-level CLI safety net
        logger.exception("Unexpected error during training: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
