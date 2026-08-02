"""
analyze_mismatches.py
======================

Mines a ``mismatches.csv`` (produced by ``train/evaluate.py``) for
patterns: which characters get confused with which, how close the
near-misses are, and whether errors cluster around word length. This
turns "59.7% accuracy" into an actionable diagnosis instead of a
single opaque number.

Usage
-----
    python train/analyze_mismatches.py --mismatches data/split/test/mismatches.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


def levenshtein_ops(a: str, b: str) -> list[tuple[str, str, str]]:
    """Compute an alignment between two strings and return substitution ops.

    Args:
        a: Predicted string.
        b: Ground truth string.

    Returns:
        A list of ``(op, char_a, char_b)`` tuples where ``op`` is one
        of ``"match"``, ``"sub"``, ``"ins"`` (extra char in ``a``), or
        ``"del"`` (missing char from ``b``).
    """
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i - 1] == b[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("match", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("ins", a[i - 1], ""))
            i -= 1
        else:
            ops.append(("del", "", b[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def analyze(mismatches_path: Path, top_n: int = 20) -> None:
    """Analyze a mismatches CSV and print a diagnostic report.

    Args:
        mismatches_path: Path to a ``predicted,ground_truth`` CSV.
        top_n: How many top confusion pairs / examples to print.

    Raises:
        FileNotFoundError: If ``mismatches_path`` does not exist.
    """
    if not mismatches_path.is_file():
        raise FileNotFoundError(f"Mismatches file not found: {mismatches_path}")

    with mismatches_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        rows = [(pred, truth) for pred, truth in reader if pred != truth]

    if not rows:
        print("No mismatches found (or all rows were identical) -- nothing to analyze.")
        return

    substitution_counter: Counter[tuple[str, str]] = Counter()
    insertion_counter: Counter[str] = Counter()
    deletion_counter: Counter[str] = Counter()
    near_misses: list[tuple[int, str, str]] = []  # (edit_distance, pred, truth)
    length_buckets: Counter[str] = Counter()

    for pred, truth in rows:
        ops = levenshtein_ops(pred, truth)
        distance = sum(1 for op, _, _ in ops if op != "match")
        near_misses.append((distance, pred, truth))

        for op, char_a, char_b in ops:
            if op == "sub":
                substitution_counter[(char_a, char_b)] += 1
            elif op == "ins":
                insertion_counter[char_a] += 1
            elif op == "del":
                deletion_counter[char_b] += 1

        truth_len = len(truth)
        if truth_len <= 3:
            length_buckets["short (<=3 chars)"] += 1
        elif truth_len <= 6:
            length_buckets["medium (4-6 chars)"] += 1
        else:
            length_buckets["long (7+ chars)"] += 1

    total = len(rows)
    near_misses.sort(key=lambda x: x[0])
    off_by_one = sum(1 for d, _, _ in near_misses if d == 1)
    off_by_two = sum(1 for d, _, _ in near_misses if d == 2)

    print("===== Mismatch Analysis =====")
    print(f"Total mismatches analyzed: {total}\n")

    print(f"Off by exactly 1 character: {off_by_one} ({off_by_one / total * 100:.1f}%)")
    print(f"Off by exactly 2 characters: {off_by_two} ({off_by_two / total * 100:.1f}%)")
    print(f"Off by 3+ characters: {total - off_by_one - off_by_two} "
          f"({(total - off_by_one - off_by_two) / total * 100:.1f}%)\n")

    print("Mismatches by ground-truth word length:")
    for bucket, count in length_buckets.most_common():
        print(f"  {bucket}: {count} ({count / total * 100:.1f}%)")
    print()

    print(f"Top {top_n} character substitutions (predicted -> actual):")
    for (char_a, char_b), count in substitution_counter.most_common(top_n):
        print(f"  '{char_a}' -> '{char_b}': {count} times")
    print()

    if insertion_counter:
        print(f"Top {top_n} extra (hallucinated) characters:")
        for char, count in insertion_counter.most_common(top_n):
            print(f"  '{char}': {count} times")
        print()

    if deletion_counter:
        print(f"Top {top_n} missing (dropped) characters:")
        for char, count in deletion_counter.most_common(top_n):
            print(f"  '{char}': {count} times")
        print()

    print(f"Closest near-misses (smallest edit distance first), showing up to {top_n}:")
    for distance, pred, truth in near_misses[:top_n]:
        print(f"  distance={distance} | predicted: {pred!r} | ground truth: {truth!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        The parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(description="Analyze mismatches.csv for error patterns.")
    parser.add_argument("--mismatches", type=Path, default=Path("data/split/test/mismatches.csv"))
    parser.add_argument("--top-n", type=int, default=20)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Optional explicit argument list (mainly for testing).

    Returns:
        Process exit code (``0`` on success, ``1`` on failure).
    """
    args = parse_args(argv)
    try:
        analyze(args.mismatches, args.top_n)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
