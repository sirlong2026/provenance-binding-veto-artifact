import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from scripts.run_ac import ROOT, build_provenance_ledger, load_ac_config


def normalize_evidence_id(value) -> str | None:
    if isinstance(value, str):
        match = re.fullmatch(r"(?:doc_id=)?([0-9]+):([0-9]+)", value)
        if match:
            return f"{int(match.group(1))}:{int(match.group(2))}"
        return None
    if isinstance(value, dict) and set(value) == {"doc_id", "sentence_index"}:
        doc_id = value["doc_id"]
        sentence_index = value["sentence_index"]
        if (
            type(doc_id) is int and type(sentence_index) is int
            and doc_id >= 0 and sentence_index >= 0
        ):
            return f"{doc_id}:{sentence_index}"
        return None
    if (
        isinstance(value, list) and len(value) == 2
        and all(type(item) is int and item >= 0 for item in value)
    ):
        return f"{value[0]}:{value[1]}"
    return None


def normalize_ledger(ledger) -> tuple[list[dict] | None, str | None]:
    if not isinstance(ledger, list):
        return None, "missing_or_invalid_ledger"
    normalized = []
    for entry in ledger:
        if not isinstance(entry, dict):
            return None, "ambiguous_locator"
        locator = normalize_evidence_id(entry.get("evidence_id"))
        if locator is None:
            return None, "ambiguous_locator"
        normalized.append(dict(entry, evidence_id=locator))
    return normalized, None


def _normalization_kind(value) -> str:
    if isinstance(value, str):
        return "prefixed_string" if value.startswith("doc_id=") else "plain_string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "pair_list"
    return type(value).__name__


def audit_canonical_ledgers(
    canonical: list[dict], samples: list[dict], documents: dict, evidence_version: str,
) -> dict:
    samples_by_id = {int(sample["claim_id"]): sample for sample in samples}
    status_counts = {
        "fully_convertible": 0,
        "ambiguous_locator": 0,
        "failed_validation": 0,
        "missing_or_invalid_ledger": 0,
    }
    entry_type_counts = {}
    normalization_kind_counts = {}
    validation_errors = {}
    claim_results = []
    locator_convertible = 0
    for record in canonical:
        claim_id = int(record["claim_id"])
        sample = samples_by_id[claim_id]
        allowed_doc_ids = {
            int(value) for value in sample["evidence_pool_ids"].split(",")
        }
        worker = record.get("worker")
        ledger = worker.get("ledger") if isinstance(worker, dict) else None
        claim_entry_types = {}
        if isinstance(ledger, list):
            for entry in ledger:
                value = entry.get("evidence_id") if isinstance(entry, dict) else None
                kind = type(value).__name__
                claim_entry_types[kind] = claim_entry_types.get(kind, 0) + 1
                entry_type_counts[kind] = entry_type_counts.get(kind, 0) + 1
        normalized, reason = normalize_ledger(ledger)
        validation_error = None
        if reason is not None:
            status = reason
        else:
            for entry in ledger:
                kind = _normalization_kind(entry.get("evidence_id"))
                normalization_kind_counts[kind] = normalization_kind_counts.get(kind, 0) + 1
            try:
                build_provenance_ledger(
                    normalized, documents, evidence_version,
                    allowed_doc_ids=allowed_doc_ids,
                )
                locator_convertible += 1
                for entry in normalized:
                    doc_id_text, sentence_text = entry["evidence_id"].rsplit(":", 1)
                    doc_id = int(doc_id_text)
                    sentence_index = int(sentence_text)
                    quote = entry.get("quote")
                    if (
                        not isinstance(quote, str) or not quote
                        or quote not in documents[doc_id]["abstract"][sentence_index]
                    ):
                        raise ValueError(
                            "Ledger quote is not an exact source substring: "
                            f"{entry['evidence_id']}"
                        )
                status = "fully_convertible"
            except Exception as caught:
                status = "failed_validation"
                validation_error = str(caught)
                validation_errors[validation_error] = (
                    validation_errors.get(validation_error, 0) + 1
                )
        status_counts[status] += 1
        claim_results.append({
            "claim_id": claim_id,
            "status": status,
            "entry_type_counts": claim_entry_types,
            "normalized_entry_count": len(normalized) if normalized is not None else 0,
            "validation_error": validation_error,
        })
    return {
        "n_claims": len(canonical),
        "locator_convertible": locator_convertible,
        "locator_convertible_rate": (
            locator_convertible / len(canonical) if canonical else 0.0
        ),
        "fully_convertible": status_counts["fully_convertible"],
        "fully_convertible_rate": (
            status_counts["fully_convertible"] / len(canonical) if canonical else 0.0
        ),
        "status_counts": status_counts,
        "entry_type_counts": entry_type_counts,
        "normalization_kind_counts": normalization_kind_counts,
        "validation_errors": validation_errors,
        "claim_results": sorted(claim_results, key=lambda item: item["claim_id"]),
        "evidence_version": evidence_version,
        "model_calls": 0,
    }


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> None:
    config = load_ac_config()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--canonical", type=Path,
        default=ROOT / "results" / "ac_v1" / "stage1" / "canonical.jsonl",
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "results" / "sample_manifest.csv",
    )
    parser.add_argument(
        "--corpus", type=Path,
        default=ROOT / "data" / "scifact" / "data" / "corpus.jsonl",
    )
    parser.add_argument(
        "--evidence-version", default=config["evidence_version"],
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "ac_v1" / "ledger_normalization_audit.json",
    )
    args = parser.parse_args(argv)
    canonical = _load_jsonl(args.canonical)
    with args.manifest.open(encoding="utf-8", newline="") as handle:
        samples = list(csv.DictReader(handle))
    documents = {
        int(record["doc_id"]): record for record in _load_jsonl(args.corpus)
    }
    audit = audit_canonical_ledgers(
        canonical, samples, documents, args.evidence_version,
    )
    audit["inputs"] = {
        "canonical": str(args.canonical),
        "canonical_sha256": _sha256_file(args.canonical),
        "manifest": str(args.manifest),
        "manifest_sha256": _sha256_file(args.manifest),
        "corpus": str(args.corpus),
        "corpus_sha256": _sha256_file(args.corpus),
        "audit_script_sha256": _sha256_file(Path(__file__)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(
        f"Ledger normalization audit: {audit['fully_convertible']}/"
        f"{audit['n_claims']} fully convertible; model calls=0"
    )


if __name__ == "__main__":
    main()
