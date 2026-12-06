"""Check a rebuilt SciFact manifest against published reference values.

scripts.build_manifest.py rebuilds the claim splits and evidence pools from the
official SciFact release. The frozen manifests carry SciFact text and are not
redistributed, so a reader who rebuilds them needs a way to check the result.
Two digests are published for each file:

  sha256          of the whole file; it matches only on a platform that prints
                  the embedding similarity scores with the same digits
  structural      over the columns that decide a split or an evidence pool,
                  with the similarity column left out; it matches wherever the
                  selection is the same

With a frozen copy at hand the script also compares the two files column by
column. Structural columns must agree exactly and similarity scores within a
tolerance. Zero model calls.

Usage:
  python -m scripts.verify_manifest_rebuild <rebuilt dir> [--frozen <dir>] \\
      [--expect sample_manifest.csv=<sha256> sample_manifest.csv.structural=<sha256> ...]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

FILES = ("sample_manifest.csv", "evidence_manifest.csv")
# Printed digits of the embedding similarity can move with the BLAS build.
TOLERANCE_COLUMNS = {"similarity_score": 1e-9}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def structural_sha256(path: Path) -> str:
    """SHA-256 over the columns that decide a split or an evidence pool."""
    digest = hashlib.sha256()
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = [name for name in reader.fieldnames if name not in TOLERANCE_COLUMNS]
        digest.update("\x1f".join(columns).encode("utf-8"))
        for row in reader:
            digest.update(b"\x1e")
            digest.update("\x1f".join(row[name] for name in columns).encode("utf-8"))
    return digest.hexdigest()


def column_differences(rebuilt: Path, frozen: Path) -> list[str]:
    """Differences that would change a split or an evidence pool, if any."""
    new_rows, old_rows = read_rows(rebuilt), read_rows(frozen)
    problems = []
    if len(new_rows) != len(old_rows):
        problems.append(f"row count {len(new_rows)} against {len(old_rows)}")
    columns = sorted(set(new_rows[0] if new_rows else []) | set(old_rows[0] if old_rows else []))
    for position, (new, old) in enumerate(zip(new_rows, old_rows)):
        for column in columns:
            new_value, old_value = new.get(column), old.get(column)
            tolerance = TOLERANCE_COLUMNS.get(column)
            # Gold rows carry no similarity score, so empty values are legitimate.
            missing = (None, "")
            if tolerance is None:
                if new_value != old_value:
                    problems.append(f"row {position} column {column}: {new_value!r} against {old_value!r}")
            elif (new_value in missing) != (old_value in missing):
                problems.append(f"row {position} column {column}: {new_value!r} against {old_value!r}")
            elif new_value not in missing and abs(
                    float(new_value) - float(old_value)) > tolerance:
                problems.append(f"row {position} column {column}: {new_value} against {old_value}")
    return problems


def check(rebuilt_dir: Path, frozen_dir: Path | None = None,
          expected: dict | None = None) -> dict:
    """Passes when every published digest matches and no structural column differs."""
    expected = expected or {}
    result = {}
    for name in FILES:
        rebuilt = rebuilt_dir / name
        if not rebuilt.exists():
            result[name] = {"present": False}
            continue
        entry = {
            "present": True,
            "rows": len(read_rows(rebuilt)),
            "sha256": sha256(rebuilt),
            "structural_sha256": structural_sha256(rebuilt),
        }
        if name in expected:
            entry["matches_published_sha256"] = entry["sha256"] == expected[name]
        if f"{name}.structural" in expected:
            entry["matches_published_structural_sha256"] = (
                entry["structural_sha256"] == expected[f"{name}.structural"]
            )
        if frozen_dir is not None and (frozen_dir / name).exists():
            # Byte identity is reported, not required: it also depends on how
            # the similarity scores were printed.
            entry["byte_identical_to_frozen"] = entry["sha256"] == sha256(frozen_dir / name)
            problems = column_differences(rebuilt, frozen_dir / name)
            entry["structural_differences"] = len(problems)
            entry["first_differences"] = problems[:5]
        result[name] = entry
    entries = list(result.values())
    result["passed"] = all(
        entry.get("present")
        and entry.get("matches_published_sha256", True)
        and entry.get("matches_published_structural_sha256", True)
        and entry.get("structural_differences", 0) == 0
        for entry in entries
    ) and len(entries) == len(FILES)
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rebuilt", type=Path)
    parser.add_argument("--frozen", type=Path,
                        help="a directory holding the frozen manifests, if available")
    parser.add_argument("--expect", nargs="*", default=[], metavar="[FILE|FILE.structural]=SHA256")
    args = parser.parse_args(argv)
    expected = dict(item.split("=", 1) for item in args.expect)
    allowed = {name for base in FILES for name in (base, f"{base}.structural")}
    unknown = sorted(set(expected) - allowed)
    if unknown:
        raise SystemExit(f"Not a manifest file: {unknown}")
    result = check(args.rebuilt, args.frozen, expected)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit("The rebuilt manifest does not match")


if __name__ == "__main__":
    main()
