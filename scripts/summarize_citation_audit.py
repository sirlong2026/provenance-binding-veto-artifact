"""Merge the 20-claim citation audit records with the auditor judgements.

No model calls. Produces the final audit table and the summary statistics used in
the manuscript, including two-sided 95% Clopper-Pearson intervals computed
without SciPy.

Usage:  python scripts/summarize_citation_audit.py
Writes: results/supplement/citation_audit_20.csv
        results/supplement/citation_audit_20_summary.json
        results/supplement/citation_audit_20_summary.md
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "supplement"


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    def tail_ge(p: float) -> float:
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))

    def tail_le(p: float) -> float:
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))

    lo = 0.0
    if k > 0:
        a, b = 0.0, 1.0
        for _ in range(200):
            m = (a + b) / 2
            if tail_ge(m) > alpha / 2:
                b = m
            else:
                a = m
        lo = (a + b) / 2
    hi = 1.0
    if k < n:
        a, b = 0.0, 1.0
        for _ in range(200):
            m = (a + b) / 2
            if tail_le(m) > alpha / 2:
                a = m
            else:
                b = m
        hi = (a + b) / 2
    return lo, hi


def pct(x: float) -> str:
    return f"{x * 100:.1f}"


def main() -> None:
    records = json.loads((OUT / "citation_audit_20_records.json").read_text(encoding="utf-8"))
    judgments = json.loads((OUT / "citation_audit_20_judgments.json").read_text(encoding="utf-8"))
    index = {(j["claim_id"], j["condition"]): j for j in judgments["judgements"]}

    rows = []
    missing = []
    for record in records["records"]:
        key = (record["claim_id"], record["condition"])
        judgement = index.get(key)
        if judgement is None:
            missing.append(key)
            continue
        all_exact = all(c["quote_exact"] for c in record["citation_checks"]) if record["citation_checks"] else False
        all_full = all(c["full_sentence"] for c in record["citation_checks"]) if record["citation_checks"] else False
        rows.append({
            "claim_id": record["claim_id"],
            "condition": record["condition"],
            "gold_label": record["gold_label"],
            "verdict": record["verdict"],
            "correct_label": record["correct_label"],
            "citations_valid": record["citations_valid"],
            "gold_citation": record["gold_citation"],
            "grounded_correct": record["grounded_correct"],
            "n_citations": record["n_citations"],
            "n_gold_docs_cited": record["n_gold_docs_cited"],
            "all_quotes_exact": all_exact,
            "all_quotes_full_sentence": all_full,
            "evidence_verdict": judgement["evidence_verdict"],
            "consistent_with_gold": judgement["consistent_with_gold"],
            "note": judgement["note"],
        })
    if missing:
        raise SystemExit(f"missing judgements for {missing}")
    if len(rows) != len(records["records"]):
        raise SystemExit("row count mismatch")

    with (OUT / "citation_audit_20.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    grounded = [r for r in rows if r["grounded_correct"]]
    not_grounded = [r for r in rows if not r["grounded_correct"]]
    grounded_consistent = [r for r in grounded if r["consistent_with_gold"]]
    grounded_inconsistent = [r for r in grounded if not r["consistent_with_gold"]]
    exact_records = sum(r["all_quotes_exact"] for r in rows)
    full_records = sum(r["all_quotes_full_sentence"] for r in rows)
    abstain = [r for r in not_grounded if r["verdict"] == "ABSTAIN"]
    wrong_label = [r for r in not_grounded if r["verdict"] in {"SUPPORT", "REFUTE"} and not r["correct_label"]]
    distractor_only = [r for r in not_grounded if not r["gold_citation"]]
    not_grounded_evidence_ok = [r for r in not_grounded if r["consistent_with_gold"]]

    lo_g, hi_g = clopper_pearson(len(grounded_consistent), len(grounded))
    lo_e, hi_e = clopper_pearson(exact_records, total)
    lo_f, hi_f = clopper_pearson(full_records, total)

    summary = {
        "auditor": judgments["auditor"],
        "auditor_note": judgments["auditor_note"],
        "claims_audited": len({r["claim_id"] for r in rows}),
        "records_audited": total,
        "conditions": sorted({r["condition"] for r in rows}),
        "recomputation_mismatches_vs_frozen_scores": len(records["recomputation_mismatches"]),
        "all_quotes_exact_records": {"k": exact_records, "n": total,
                                     "ci95": [round(lo_e, 4), round(hi_e, 4)]},
        "all_quotes_full_sentence_records": {"k": full_records, "n": total,
                                             "ci95": [round(lo_f, 4), round(hi_f, 4)]},
        "grounded_correct_records": len(grounded),
        "grounded_correct_with_evidence_matching_gold": {
            "k": len(grounded_consistent), "n": len(grounded),
            "ci95": [round(lo_g, 4), round(hi_g, 4)],
        },
        "grounded_correct_with_insufficient_evidence": {
            "k": len(grounded_inconsistent), "n": len(grounded),
            "claim_conditions": [[r["claim_id"], r["condition"]] for r in grounded_inconsistent],
        },
        "not_grounded_records": len(not_grounded),
        "not_grounded_breakdown": {
            "abstain": len(abstain),
            "wrong_label": len(wrong_label),
            "no_gold_citation": len(distractor_only),
            "evidence_would_have_supported_gold_label": len(not_grounded_evidence_ok),
        },
    }
    (OUT / "citation_audit_20_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Citation audit summary (20 claims, 2 conditions)",
        "",
        f"Auditor: {summary['auditor']}",
        "",
        f"- Records audited: {total} ({summary['claims_audited']} claims x 2 conditions)",
        f"- Independent recomputation mismatches against frozen scores: {summary['recomputation_mismatches_vs_frozen_scores']}",
        f"- All quotations exact: {exact_records}/{total} (95% CI {pct(lo_e)} to {pct(hi_e)}%)",
        f"- All quotations complete source sentences: {full_records}/{total} (95% CI {pct(lo_f)} to {pct(hi_f)}%)",
        f"- Grounded-correct records: {len(grounded)}",
        f"- Of those, evidence judged to match the gold label: {len(grounded_consistent)}/{len(grounded)} "
        f"(95% CI {pct(lo_g)} to {pct(hi_g)}%)",
        f"- Grounded-correct records whose evidence was judged insufficient: "
        f"{len(grounded_inconsistent)}/{len(grounded)} -> "
        f"{[[r['claim_id'], r['condition']] for r in grounded_inconsistent]}",
        f"- Not grounded: {len(not_grounded)} (ABSTAIN {len(abstain)}, wrong label {len(wrong_label)}, "
        f"no gold citation {len(distractor_only)}); in {len(not_grounded_evidence_ok)} of them the cited "
        f"evidence would have supported the gold label",
        "",
    ]
    (OUT / "citation_audit_20_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
