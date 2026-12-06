"""Inter-rater agreement for the citation audit, as Cohen's kappa.

Reads a ratings file with one row per audited record and two columns holding
the raters' yes/no answers to one question, for example whether the cited
sentences establish the gold label. Reports raw agreement, kappa, and a 95%
interval, and writes the full counts so the two raters stay auditable. Zero
model calls.

Rows a rater left blank are excluded pairwise and counted, so a second rater
who sees only part of the records is handled without editing the file.

Usage:
  python -m scripts.audit_agreement ratings.csv --rater-a author --rater-b colleague
"""
import argparse
import csv
import json
import math
from pathlib import Path

YES = {"yes", "y", "true", "1"}
NO = {"no", "n", "false", "0"}


def parse_rating(value: str | None):
    """True, False, or None when the rater left the cell blank."""
    text = (value or "").strip().lower()
    if text == "":
        return None
    if text in YES:
        return True
    if text in NO:
        return False
    raise ValueError(f"Not a yes/no rating: {value!r}")


def cohens_kappa(rater_a: list[bool], rater_b: list[bool]) -> dict:
    if len(rater_a) != len(rater_b) or not rater_a:
        raise ValueError("Ratings must be two equal, non-empty lists")
    n = len(rater_a)
    both_yes = sum(a and b for a, b in zip(rater_a, rater_b))
    both_no = sum(not a and not b for a, b in zip(rater_a, rater_b))
    a_yes = sum(rater_a)
    b_yes = sum(rater_b)
    observed = (both_yes + both_no) / n
    expected = (a_yes * b_yes + (n - a_yes) * (n - b_yes)) / (n * n)
    kappa = None if expected == 1 else (observed - expected) / (1 - expected)
    standard_error = None if kappa is None else math.sqrt(
        observed * (1 - observed) / (n * (1 - expected) ** 2)
    )
    return {
        "n": n,
        "both_yes": both_yes,
        "both_no": both_no,
        "a_only_yes": a_yes - both_yes,
        "b_only_yes": b_yes - both_yes,
        "observed_agreement": observed,
        "expected_agreement": expected,
        "kappa": kappa,
        "kappa_ci95": None if standard_error is None else [
            kappa - 1.96 * standard_error, kappa + 1.96 * standard_error,
        ],
        "ci_method": "normal approximation with the Fleiss, Nee and Landis (1979) standard error",
    }


def agreement(rows: list[dict], rater_a: str, rater_b: str) -> dict:
    """Kappa over the rows both raters answered; the exclusions are reported."""
    rated = [(parse_rating(row.get(rater_a)), parse_rating(row.get(rater_b)))
             for row in rows]
    shared = [(a, b) for a, b in rated if a is not None and b is not None]
    return {
        "rater_a": rater_a,
        "rater_b": rater_b,
        "rows": len(rows),
        "rows_excluded": len(rows) - len(shared),
        "a_unrated": sum(a is None for a, _ in rated),
        "b_unrated": sum(b is None for _, b in rated),
        "model_calls": 0,
        "agreement": cohens_kappa([a for a, _ in shared], [b for _, b in shared]),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ratings", type=Path)
    parser.add_argument("--rater-a", required=True)
    parser.add_argument("--rater-b", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    with args.ratings.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for column in (args.rater_a, args.rater_b):
        if rows and column not in rows[0]:
            raise SystemExit(f"Column not found: {column}")
    result = agreement(rows, args.rater_a, args.rater_b)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")


if __name__ == "__main__":
    main()
