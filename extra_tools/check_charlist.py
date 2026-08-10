"""
check_charlist.py
==================

Verifies that every character in your Nepali word list is covered by
the pretrained model's charlist.txt. Run this BEFORE fine-tuning to
confirm whether you can reuse the pretrained model's final layer
as-is, or whether you'll need to extend the charlist (and therefore
partially reinitialize the final linear layer).

Usage
-----
    python extra_tools/check_charlist.py --words data/words.txt --charlist essential/charlist.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Check word list coverage against a charlist.")
    parser.add_argument("--words", type=Path, default=Path("data/words.txt"))
    parser.add_argument("--charlist", type=Path, default=Path("essential/charlist.txt"))
    args = parser.parse_args()

    with args.words.open("r", encoding="utf-8") as f:
        words = [line.strip() for line in f if line.strip()]

    with args.charlist.open("r", encoding="utf-8") as f:
        charlist = set(f.read().strip())

    chars_in_words: set[str] = set()
    for word in words:
        chars_in_words.update(word)

    missing = sorted(chars_in_words - charlist)

    print(f"Words checked: {len(words)}")
    print(f"Unique characters in your words: {len(chars_in_words)}")
    print(f"Characters in pretrained charlist: {len(charlist)}")

    if not missing:
        print("\nFULL COVERAGE. Every character in your word list exists in the pretrained charlist.")
        print("You can reuse the entire pretrained model, including the final linear layer, unmodified.")
    else:
        print(f"\n{len(missing)} character(s) in your words are MISSING from the pretrained charlist:")
        print(" ".join(missing))
        print(
            "\nYou'll need to add these to essential/charlist.txt and expand the model's "
            "final linear layer to match (reusing the CNN + BLSTM weights, reinitializing "
            "only the last layer)."
        )


if __name__ == "__main__":
    main()
