import argparse
import csv
import json
from pathlib import Path

from scipy.stats import beta


def clopper_pearson(successes, trials, alpha=0.05) -> tuple[float, float]:
    if (not isinstance(successes, int) or not isinstance(trials, int)
            or isinstance(successes, bool) or isinstance(trials, bool)
            or trials <= 0 or successes < 0 or successes > trials):
        raise ValueError("Require integer counts with 0 <= successes <= trials and trials > 0")
    lower = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    upper = 1.0 if successes == trials else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    return lower, upper


def normalize_label(label: str) -> str:
    if not isinstance(label, str):
        raise ValueError(f"Unsupported label: {label}")
    value = label.strip().upper()
    if value == "SUPPORT":
        return "SUPPORT"
    if value in {"CONTRADICT", "REFUTE"}:
        return "REFUTE"
    raise ValueError(f"Unsupported label: {label}")


def citation_errors(citations, documents) -> list[str]:
    if not citations:
        return ["no citations"]
    if not isinstance(citations, list):
        return ["citations must be a list"]
    errors = []
    for citation in citations:
        if not isinstance(citation, dict):
            errors.append("citation must be an object")
            continue
        doc_id = citation.get("doc_id")
        if (not isinstance(doc_id, int) or isinstance(doc_id, bool)
                or doc_id not in documents):
            errors.append(f"unknown doc_id: {doc_id}")
            continue
        quote = citation.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            errors.append(f"empty quote for doc_id: {doc_id}")
            continue
        abstract = documents[doc_id]
        if isinstance(abstract, list):
            abstract = " ".join(abstract)
        normalized_quote = " ".join(quote.split())
        normalized_abstract = " ".join(abstract.split())
        if normalized_quote not in normalized_abstract:
            errors.append(f"quote not found for doc_id: {doc_id}")
    return errors


def score_record(record, documents) -> dict:
    gold_label = normalize_label(record["gold_label"])
    gold_doc_ids = set(record["gold_doc_ids"])
    citations = record.get("citations", [])
    errors = citation_errors(citations, documents)
    valid_citations = [
        citation for citation in citations
        if not citation_errors([citation], documents)
    ]
    cited_gold_doc_ids = {
        citation["doc_id"] for citation in valid_citations
        if citation["doc_id"] in gold_doc_ids
    }
    try:
        verdict = normalize_label(record["verdict"])
        valid_decision = True
        correct_label = verdict == gold_label
    except (TypeError, ValueError):
        valid_decision = False
        correct_label = False
    citations_valid = not errors
    gold_citation = bool(cited_gold_doc_ids)
    return {
        "valid_decision": valid_decision,
        "correct_label": correct_label,
        "citations_valid": citations_valid,
        "gold_citation": gold_citation,
        "gold_docs_cited": len(cited_gold_doc_ids),
        "gold_doc_coverage": len(cited_gold_doc_ids) / len(gold_doc_ids),
        "grounded_correct": correct_label and citations_valid and gold_citation,
        "unsupported_decision": valid_decision and not gold_citation,
        "citation_errors": errors,
    }


def aggregate_records(records) -> dict:
    if not records:
        raise ValueError("Cannot aggregate an empty record set")
    scores = [record["score"] for record in records]
    n = len(records)
    valid_decisions = sum(score["valid_decision"] for score in scores)
    unsupported_decisions = sum(score["unsupported_decision"] for score in scores)
    return {
        "n": n,
        "valid_decisions": valid_decisions,
        "correct_count": sum(score["correct_label"] for score in scores),
        "grounded_count": sum(score["grounded_correct"] for score in scores),
        "unsupported_decisions": unsupported_decisions,
        "repairs": sum(bool(item.get("repair")) for item in records),
        "damages": sum(bool(item.get("damage")) for item in records),
        "grounded_accuracy": sum(score["grounded_correct"] for score in scores) / n,
        "grounded_accuracy_ci": clopper_pearson(
            sum(score["grounded_correct"] for score in scores), n,
        ),
        "decision_coverage": valid_decisions / n,
        "decision_coverage_ci": clopper_pearson(valid_decisions, n),
        "unsupported_decision_rate": unsupported_decisions / valid_decisions if valid_decisions else 0.0,
        "unsupported_decision_rate_ci": (
            clopper_pearson(unsupported_decisions, valid_decisions) if valid_decisions else None
        ),
        "mean_gold_doc_coverage": sum(score["gold_doc_coverage"] for score in scores) / n,
        "json_valid_rate": sum(record["json_valid"] for record in records) / n,
        "json_valid_rate_ci": clopper_pearson(
            sum(bool(record["json_valid"]) for record in records), n,
        ),
        "input_tokens": sum(record["input_tokens"] for record in records),
        "output_tokens": sum(record["output_tokens"] for record in records),
        "cost": sum(record["cost"] for record in records),
    }


def evaluate_gate(summaries) -> dict:
    baseline = summaries["A"]
    treatment = summaries["D"]
    critic = summaries["E"]
    grounded_gain = treatment["grounded_count"] - baseline["grounded_count"]
    coverage_loss = baseline["mean_gold_doc_coverage"] - treatment["mean_gold_doc_coverage"]
    cost_ratio = treatment["cost"] / baseline["cost"] if baseline["cost"] else None
    checks = {
        "grounded_gain": grounded_gain >= 8,
        "coverage_loss": coverage_loss <= 0.10,
        "cost_ratio": cost_ratio is not None and cost_ratio <= 2.0,
        "unsupported_not_worse_than_critic": (
            treatment["unsupported_decision_rate"] <= critic["unsupported_decision_rate"]
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "grounded_gain": grounded_gain,
        "coverage_loss": coverage_loss,
        "cost_ratio": cost_ratio,
    }


def score_runs(runs, manifest_rows, documents) -> list[dict]:
    manifest = {
        (row["split"], int(row["claim_id"])): row for row in manifest_rows
    }
    scored = []
    for run in runs:
        key = (run["split"], int(run["claim_id"]))
        if key not in manifest:
            raise ValueError(f"Run has no manifest claim: {key}")
        row = manifest[key]
        final = run.get("final")
        if not isinstance(final, dict):
            final = {}
        citations = final.get("citations")
        if not isinstance(citations, list):
            citations = []
        record = {
            "gold_label": row["label"],
            "gold_doc_ids": [int(value) for value in row["gold_doc_ids"].split(",")],
            "verdict": final.get("verdict"),
            "citations": citations,
        }
        final_score = score_record(record, {
            int(doc_id): documents[int(doc_id)]
            for doc_id in row["evidence_pool_ids"].split(",")
        })
        initial = {}
        calls = run.get("calls")
        if isinstance(calls, list):
            for call in calls:
                if isinstance(call, dict) and call.get("role") == "worker_initial":
                    parsed = call.get("parsed")
                    if isinstance(parsed, dict):
                        initial = parsed
                    break
        initial_citations = initial.get("citations")
        if not isinstance(initial_citations, list):
            initial_citations = []
        initial_score = score_record({
            "gold_label": row["label"],
            "gold_doc_ids": record["gold_doc_ids"],
            "verdict": initial.get("verdict"),
            "citations": initial_citations,
        }, {
            int(doc_id): documents[int(doc_id)]
            for doc_id in row["evidence_pool_ids"].split(",")
        })
        initial_grounded = initial_score["grounded_correct"]
        scored.append({
            "split": run["split"],
            "condition": run["condition"],
            "claim_id": int(run["claim_id"]),
            "score": final_score,
            "initial_grounded_correct": initial_grounded,
            "repair": final_score["grounded_correct"] and not initial_grounded,
            "damage": initial_grounded and not final_score["grounded_correct"],
            "json_valid": bool(run.get("json_valid")),
            "input_tokens": int(run.get("input_tokens", 0)),
            "output_tokens": int(run.get("output_tokens", 0)),
            "cost": float(run.get("cost", 0.0)),
        })
    return scored


def summarize_conditions(scored) -> dict:
    conditions = sorted({item["condition"] for item in scored})
    return {
        condition: aggregate_records(
            [item for item in scored if item["condition"] == condition]
        )
        for condition in conditions
    }


def validate_pilot_complete(scored, expected_conditions=("A", "B", "C", "D", "E"),
                            expected_n=60) -> bool:
    claim_sets = {}
    for condition in expected_conditions:
        items = [item for item in scored if item["condition"] == condition]
        claim_ids = [item["claim_id"] for item in items]
        if len(items) != expected_n:
            raise ValueError(
                f"Condition {condition} has {len(items)} runs; expected {expected_n}"
            )
        if len(set(claim_ids)) != expected_n:
            raise ValueError(f"Condition {condition} has duplicate claim IDs")
        claim_sets[condition] = set(claim_ids)
    reference = claim_sets[expected_conditions[0]]
    for condition, claim_ids in claim_sets.items():
        if claim_ids != reference:
            raise ValueError(f"Condition {condition} uses a different claim set")
    return True


def write_score_outputs(output_dir, scored, summaries, gate) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in scored:
        score = item["score"]
        rows.append({
            "split": item["split"],
            "condition": item["condition"],
            "claim_id": item["claim_id"],
            "valid_decision": score["valid_decision"],
            "correct_label": score["correct_label"],
            "citations_valid": score["citations_valid"],
            "gold_citation": score["gold_citation"],
            "gold_docs_cited": score["gold_docs_cited"],
            "gold_doc_coverage": score["gold_doc_coverage"],
            "grounded_correct": score["grounded_correct"],
            "initial_grounded_correct": item.get("initial_grounded_correct", False),
            "repair": item.get("repair", False),
            "damage": item.get("damage", False),
            "unsupported_decision": score["unsupported_decision"],
            "json_valid": item["json_valid"],
            "input_tokens": item["input_tokens"],
            "output_tokens": item["output_tokens"],
            "cost": item["cost"],
            "citation_errors": json.dumps(score["citation_errors"], ensure_ascii=False),
        })
    with (output / "pilot_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "pilot_summary.json").write_text(
        json.dumps({"conditions": summaries, "gate": gate}, indent=2),
        encoding="utf-8",
    )
    decision = "CONTINUE" if gate["passed"] else "DO NOT EXPAND"
    (output / "gate_decision.md").write_text(
        "# Gate Decision\n\n"
        f"Decision: **{decision}**\n\n"
        "| Criterion | Observed | Threshold |\n"
        "|---|---:|---:|\n"
        f"| D minus A grounded-correct count | {gate['grounded_gain']} | >= 8/60 |\n"
        f"| D minus A coverage loss | {gate['coverage_loss']:.4f} | <= 0.10 |\n"
        f"| D/A cost ratio | {gate['cost_ratio']} | <= 2.0 |\n"
        f"| D unsupported rate no worse than E | {gate['checks']['unsupported_not_worse_than_critic']} | true |\n",
        encoding="utf-8",
    )


def _load_jsonl(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("results/pilot_runs.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("results/sample_manifest.csv"))
    parser.add_argument("--corpus", type=Path, default=Path("data/scifact/data/corpus.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    runs = [run for run in _load_jsonl(args.runs) if run["split"] == "pilot"]
    validate_pilot_complete(runs)
    with args.manifest.open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    corpus = {doc["doc_id"]: doc for doc in _load_jsonl(args.corpus)}
    documents = {doc_id: doc["abstract"] for doc_id, doc in corpus.items()}
    scored = score_runs(runs, manifest, documents)
    summaries = summarize_conditions(scored)
    gate = evaluate_gate(summaries)
    write_score_outputs(args.output_dir, scored, summaries, gate)
    print("CONTINUE" if gate["passed"] else "DO NOT EXPAND")


if __name__ == "__main__":
    main()
