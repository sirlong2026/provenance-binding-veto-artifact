"""Build the record set for the 20-claim citation auditability audit.

No model calls. Reads frozen manifests and run files only, recomputes the
grounded-correct rule independently, and writes per-record evidence for manual
entailment judgement.

Usage:  python scripts/build_citation_audit.py
Writes: results/supplement/citation_audit_20_records.json
        results/supplement/citation_audit_20_digest.md
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "supplement"
CONDITIONS = ["VT3_PROV", "AUTH_PL_ADV"]
EXCLUDED = {179, 971}


def norm(text: str) -> str:
    return " ".join(str(text).split())


def map_label(label: str) -> str:
    """Apply the study's SUPPORT/CONTRADICT to SUPPORT/REFUTE mapping."""
    value = label.strip().upper()
    if value == "SUPPORT":
        return "SUPPORT"
    if value in {"CONTRADICT", "REFUTE"}:
        return "REFUTE"
    raise ValueError(f"unsupported label: {label}")


def load_manifests() -> tuple[dict, dict]:
    claims: dict[int, dict] = {}
    with (ROOT / "results" / "sample_manifest.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != "pilot":
                continue
            claims[int(row["claim_id"])] = {
                "claim_id": int(row["claim_id"]),
                "claim": row["claim"],
                "label": map_label(row["label"]),
                "raw_label": row["label"],
                "gold_doc_ids": {int(x) for x in row["gold_doc_ids"].split(",") if x},
                "distractor_doc_ids": {int(x) for x in row["distractor_doc_ids"].split(",") if x},
            }
    docs: dict[tuple[int, int], dict] = {}
    with (ROOT / "results" / "evidence_manifest.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["split"] != "pilot":
                continue
            key = (int(row["claim_id"]), int(row["doc_id"]))
            docs[key] = {
                "role": row["role"],
                "title": row["title"],
                "sentences": json.loads(row["abstract_json"]),
            }
    return claims, docs


def load_runs() -> dict[tuple[str, int], dict]:
    runs: dict[tuple[str, int], dict] = {}
    for name in ("transport_runs.jsonl", "authority_runs.jsonl"):
        path = ROOT / "results" / "ac_v2" / "downstream" / name
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                record = json.loads(line)
                if int(record.get("repeat_index", 0)) != 0:
                    continue
                runs[(record["condition"], int(record["claim_id"]))] = record
    return runs


def score_record(record: dict, claim: dict, docs: dict) -> dict:
    final = record.get("final") or {}
    verdict = final.get("verdict")
    citations = final.get("citations") or []
    gold = claim["gold_doc_ids"]
    checks = []
    citations_valid = True
    gold_docs_cited = set()
    for citation in citations:
        doc_id = citation.get("doc_id")
        quote = citation.get("quote")
        entry = docs.get((claim["claim_id"], doc_id)) if isinstance(doc_id, int) else None
        if entry is None:
            citations_valid = False
            checks.append({"doc_id": doc_id, "quote": quote, "known_doc": False,
                           "quote_exact": False, "full_sentence": False, "role": "unknown"})
            continue
        abstract = entry["sentences"]
        joined = norm(" ".join(abstract))
        exact = norm(quote) in joined
        full_sentence = any(norm(sentence) == norm(quote) for sentence in abstract)
        if not exact:
            citations_valid = False
        if doc_id in gold:
            gold_docs_cited.add(doc_id)
        checks.append({
            "doc_id": doc_id,
            "quote": quote,
            "known_doc": True,
            "quote_exact": exact,
            "full_sentence": full_sentence,
            "role": entry["role"],
            "title": entry["title"],
        })
    valid_decision = verdict in {"SUPPORT", "REFUTE"}
    correct_label = valid_decision and verdict == claim["label"]
    gold_citation = bool(gold_docs_cited)
    return {
        "verdict": verdict,
        "valid_decision": valid_decision,
        "correct_label": correct_label,
        "citations_valid": citations_valid,
        "gold_citation": gold_citation,
        "grounded_correct": bool(correct_label and citations_valid and gold_citation),
        "n_citations": len(citations),
        "n_gold_docs_cited": len(gold_docs_cited),
        "citation_checks": checks,
    }


def spread(pool: list[int], k: int) -> list[int]:
    """Deterministic evenly spaced subsample of size min(k, len(pool))."""
    if len(pool) <= k:
        return list(pool)
    return [pool[int(i * len(pool) / k)] for i in range(k)]


def select_claims(claims: dict, runs: dict, scores: dict) -> list[int]:
    """10 SUPPORT and 10 REFUTE claims, mixing grounded-correct and non-grounded cases."""
    targets = {"SUPPORT": (8, 2), "REFUTE": (6, 4)}
    selected: list[int] = []
    for label, (n_true, n_false) in targets.items():
        pool_true, pool_false = [], []
        for claim_id in sorted(claims):
            if claim_id in EXCLUDED or claims[claim_id]["label"] != label:
                continue
            if ("AUTH_PL_ADV", claim_id) not in runs:
                continue
            if scores.get((claim_id, "AUTH_PL_ADV")) is True:
                pool_true.append(claim_id)
            else:
                pool_false.append(claim_id)
        pick_false = spread(pool_false, n_false)
        pick_true = spread(pool_true, n_true + (n_false - len(pick_false)))
        selected.extend(pick_true + pick_false)
    return sorted(selected)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    claims, docs = load_manifests()
    runs = load_runs()

    scores: dict[tuple[int, str], bool] = {}
    with (ROOT / "results" / "ac_v2" / "downstream" / "ac_v2_scores.csv").open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["repeat_index"] != "0":
                continue
            scores[(int(row["claim_id"]), row["condition"])] = row["grounded_correct"].strip().lower() == "true"

    selected = select_claims(claims, runs, scores)
    if len(selected) != 20:
        raise SystemExit(f"expected 20 claims, selected {len(selected)}: {selected}")

    records = []
    mismatches = []
    for claim_id in selected:
        claim = claims[claim_id]
        for condition in CONDITIONS:
            run = runs.get((condition, claim_id))
            if run is None:
                continue
            scored = score_record(run, claim, docs)
            stored = scores.get((claim_id, condition))
            if stored is not None and stored != scored["grounded_correct"]:
                mismatches.append({"claim_id": claim_id, "condition": condition,
                                   "recomputed": scored["grounded_correct"], "stored": stored})
            records.append({
                "claim_id": claim_id,
                "claim": claim["claim"],
                "gold_label": claim["label"],
                "gold_doc_ids": sorted(claim["gold_doc_ids"]),
                "condition": condition,
                "json_valid": bool(run.get("json_valid")),
                "error": run.get("error"),
                **scored,
                "stored_grounded_correct": stored,
            })

    payload = {
        "selection_rule": "20 claims, 10 SUPPORT and 10 REFUTE, half with AUTH_PL_ADV "
                          "grounded-correct and half without, taken by deterministic "
                          "stride over claim_id; claims 179 and 971 excluded because their "
                          "canonical worker output was not convertible",
        "conditions": CONDITIONS,
        "selected_claims": selected,
        "recomputation_mismatches": mismatches,
        "records": records,
    }
    (OUT / "citation_audit_20_records.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = ["# Citation audit digest (20 claims, 2 conditions)", "",
             f"Selected claims: {selected}", ""]
    for record in records:
        lines.append(f"## claim {record['claim_id']} | {record['condition']} | gold {record['gold_label']}")
        lines.append(f"claim: {record['claim']}")
        lines.append(f"verdict: {record['verdict']} | correct_label={record['correct_label']} | "
                     f"citations_valid={record['citations_valid']} | gold_citation={record['gold_citation']} | "
                     f"grounded_correct={record['grounded_correct']}")
        for check in record["citation_checks"]:
            lines.append(f"  - doc {check['doc_id']} [{check['role']}] exact={check['quote_exact']} "
                         f"full_sentence={check['full_sentence']}")
            lines.append(f"    quote: {check['quote']}")
            lines.append(f"    title: {check.get('title', '')}")
        lines.append("")
    (OUT / "citation_audit_20_digest.md").write_text("\n".join(lines), encoding="utf-8")

    print("selected claims:", selected)
    print("records:", len(records))
    print("recomputation mismatches:", len(mismatches))
    exact = sum(all(c["quote_exact"] for c in r["citation_checks"]) for r in records if r["citation_checks"])
    full = sum(all(c["full_sentence"] for c in r["citation_checks"]) for r in records if r["citation_checks"])
    print("records with all quotes exact:", exact, "of", sum(1 for r in records if r["citation_checks"]))
    print("records with all quotes full sentences:", full, "of", sum(1 for r in records if r["citation_checks"]))
    print("grounded_correct true:", sum(r["grounded_correct"] for r in records))


if __name__ == "__main__":
    main()
