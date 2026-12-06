"""Build a blinded rating sheet for the 20-claim citation audit.

One row per audited record (40 = 20 claims in two conditions) with the claim,
its gold label, and every quotation the system cited. Each rater answers one
question: do the cited sentences, read together, establish the gold label?

The sheet withholds the condition, the system's verdict, the scripted score, and
every earlier judgement, and lists the records in a seeded random order, so
neither rater can see what the other decided or what the audit concluded. A
separate key file maps record IDs back to claims and conditions for analysis.

The sheet contains SciFact-derived text: it is for the raters and is not
released. Fill the two rating columns with yes or no and run
scripts.audit_agreement on the file. Zero model calls.

Usage:  python -m scripts.build_rating_sheet
"""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUPPLEMENT = ROOT / "results" / "supplement"
RECORDS = SUPPLEMENT / "citation_audit_20_records.json"
SHEET = SUPPLEMENT / "citation_audit_rating_sheet.csv"
KEY = SUPPLEMENT / "citation_audit_rating_sheet_key.json"
SEED = 20261205
QUESTION = "Do the cited sentences, read together, establish the gold label? (yes/no)"

COLUMNS = [
    "record_id",
    "claim",
    "gold_label",
    "cited_evidence",
    f"Rater 1: {QUESTION}",
    "Rater 1: note",
    f"Rater 2: {QUESTION}",
    "Rater 2: note",
]


def build_rows(records: list[dict]) -> tuple[list[dict], dict]:
    """The shuffled sheet rows and the key that identifies each record."""
    if len(records) != 40:
        raise ValueError(f"Expected 40 audit records, found {len(records)}")
    order = list(range(len(records)))
    random.Random(SEED).shuffle(order)
    rows, key = [], {}
    for position, index in enumerate(order, start=1):
        record = records[index]
        record_id = f"R{position:02d}"
        rows.append({
            "record_id": record_id,
            "claim": record["claim"],
            "gold_label": record["gold_label"],
            "cited_evidence": "\n".join(
                f"[doc {citation['doc_id']}] {citation['quote']}"
                for citation in record["citation_checks"]
            ),
        })
        key[record_id] = {
            "claim_id": record["claim_id"],
            "condition": record["condition"],
        }
    return rows, key


def main() -> None:
    records = json.loads(RECORDS.read_text(encoding="utf-8"))["records"]
    rows, key = build_rows(records)
    with SHEET.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in COLUMNS})
    KEY.write_text(
        json.dumps({"seed": SEED, "sheet": SHEET.name, "records": key},
                   ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(f"wrote {SHEET.name}: {len(rows)} records, {len(key)} key entries")
    print(f"rater columns: {COLUMNS[4]!r} and {COLUMNS[6]!r}")


if __name__ == "__main__":
    main()
