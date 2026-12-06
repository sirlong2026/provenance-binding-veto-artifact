"""Check that files meant for release carry no SciFact-derived text.

The frozen manifests and run records embed SciFact claims, abstracts and gold
sentences. They are not redistributed, and no file that quotes them may be.
This script cuts the official SciFact corpus and claims into word shingles and
reports every file under review that holds a run of eight or more consecutive
words from the corpus, or five or more from a claim. Zero model calls. It reads
the SciFact files locally and prints where a run was found, never the text.

Usage:
  python -m scripts.check_release_text <file or directory> [<file or directory> ...]
The exit status is 1 when a file under review holds SciFact text.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

from scripts.build_manifest import load_jsonl

ROOT = Path(__file__).resolve().parents[1]
CORPUS_WORDS, CLAIM_WORDS = 8, 5


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def shingles(tokens: list[str], size: int) -> set[int]:
    return {hash(tuple(tokens[start:start + size]))
            for start in range(len(tokens) - size + 1)}


def load_reference(data_dir: Path) -> tuple[set[int], set[int]]:
    corpus, claims = set(), set()
    for doc in load_jsonl(data_dir / "corpus.jsonl"):
        text = " ".join([doc.get("title", "")] + doc["abstract"])
        corpus |= shingles(words(text), CORPUS_WORDS)
    for name in ("claims_dev.jsonl", "claims_train.jsonl", "claims_test.jsonl"):
        path = data_dir / name
        if path.exists():
            for claim in load_jsonl(path):
                claims |= shingles(words(claim["claim"]), CLAIM_WORDS)
    return corpus, claims


def strings_in(path: Path) -> list[str]:
    """Every text string a file holds, whatever its format."""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".jsonl":
        return [piece for line in text.splitlines() if line.strip()
                for piece in strings_in_json(json.loads(line))]
    if path.suffix == ".json":
        return strings_in_json(json.loads(text))
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            return [value for row in csv.reader(handle) for value in row]
    return [text]


def strings_in_json(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [piece for item in value.values() for piece in strings_in_json(item)]
    if isinstance(value, list):
        return [piece for item in value for piece in strings_in_json(item)]
    return []


def runs(text: str, reference: set[int], size: int) -> int:
    tokens = words(text)
    return sum(hash(tuple(tokens[start:start + size])) in reference
               for start in range(len(tokens) - size + 1))


def check(paths: list[Path], corpus: set[int], claims: set[int]) -> dict:
    """{relative file name: number of SciFact word runs it holds}, per path."""
    report = {}
    for path in paths:
        if not path.exists():
            # A path that is not there would read as a clean one.
            raise SystemExit(f"not found: {path}")
        files = (sorted(item for item in path.rglob("*") if item.is_file())
                 if path.is_dir() else [path])
        for item in files:
            found = 0
            for piece in strings_in(item):
                found += runs(piece, corpus, CORPUS_WORDS) + runs(piece, claims, CLAIM_WORDS)
            if found:
                report[item.relative_to(path).as_posix() if path.is_dir() else item.name] = found
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "scifact" / "data")
    args = parser.parse_args(argv)
    corpus, claims = load_reference(args.data_dir)
    report = check(args.paths, corpus, claims)
    print(json.dumps({"files_with_scifact_text": report}, ensure_ascii=False, indent=2))
    if report:
        raise SystemExit("SciFact text found in files meant for release")


if __name__ == "__main__":
    main()
