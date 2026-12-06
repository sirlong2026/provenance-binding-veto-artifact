"""Score the post hoc control arm AUTH_PL_ADV_NODRAFT with the frozen rule.

Zero model calls. Every recorded request is checked against the frozen inputs
it must have been built from, the records are scored with the frozen scoring
code, the frozen VT3_PROV, AUTH_NL_ADV and AUTH_PL_ADV arms are rescored to
confirm that this code reproduces the released counts, and the reading fixed in
configs/ac_v3_control_authorization.json before the run is applied.

Usage:  python -m scripts.score_ac_v3_control
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import run_ac_v3_control as control
from scripts.ac_v2 import ROOT
from scripts.run_ac import canonical_digest
from scripts.run_ac_v2_downstream import (
    _authority_input_digest,
    _read_jsonl,
    _sha256_file,
    _stable_digest,
    _write_json,
)
from scripts.score_ac import _condition_scores, _paired_from_scores, _write_csv
from scripts.score_ac_v2_downstream import _check_tokens
from scripts.score_pilot import aggregate_records, normalize_label, score_runs

REFERENCES = ("VT3_PROV", "AUTH_NL_ADV", control.PARENT_CONDITION)
# Counts that the rescored frozen arms must reproduce before the new arm is read.
RELEASED_FIELDS = (
    "n", "valid_decisions", "correct_count", "grounded_count",
    "unsupported_decisions", "mean_gold_doc_coverage", "input_tokens",
    "output_tokens", "grounded_accuracy_ci", "decision_coverage",
)


def read_band(grounded_count: int, bands: list[dict]) -> dict:
    """The band fixed before execution that holds this grounded-correct count."""
    for band in bands:
        if band.get("G_min", 0) <= grounded_count <= band.get("G_max", grounded_count):
            return dict(band, grounded_correct=grounded_count)
    raise ValueError(f"No band holds grounded-correct count {grounded_count}")


def _label(record: dict) -> str:
    return f"{record['condition']}:{record['claim_id']}"


def _is_blocked(record: dict) -> bool:
    return not record.get("json_valid") and not record.get("calls")


def transport_repeats(control_runs: list[dict], output_dir: Path) -> list[dict]:
    """Calls that earlier attempts made on records the final file no longer holds.

    Only a transport failure may be repeated, and it must have returned no output,
    so no record was ever chosen between two model outputs. Every other record
    must be the one the earlier attempt wrote.
    """
    final = {int(record["claim_id"]): record for record in control_runs}
    seen, repeats = set(), []
    for snapshot in control.attempt_snapshots(output_dir / "control_runs.jsonl"):
        for record in _read_jsonl(snapshot):
            claim_id = int(record["claim_id"])
            if record["condition"] != control.CONTROL_CONDITION or claim_id not in final:
                raise ValueError(f"Earlier attempt holds another record: {_label(record)}")
            version = json.dumps(record, sort_keys=True, ensure_ascii=False)
            if record == final[claim_id] or version in seen:
                continue
            seen.add(version)
            calls = record.get("calls", [])
            if (not record.get("retryable") or not calls
                    or any(call.get("content") is not None
                           or call.get("parsed") is not None for call in calls)):
                raise ValueError("An earlier record other than a transport failure "
                                 f"was replaced: {_label(record)}")
            repeats += [
                {
                    "claim_id": claim_id,
                    "snapshot": snapshot.name,
                    "error": call.get("error"),
                    "elapsed_seconds": call["elapsed_seconds"],
                    "runner_sha256": record.get("runner_sha256"),
                }
                for call in calls
            ]
    return sorted(repeats, key=lambda item: (item["claim_id"], item["elapsed_seconds"]))


def verify_runner_sources(context: dict, output_dir: Path | None,
                          bridge_records: list[dict], control_runs: list[dict]) -> dict:
    """How many records each runner wrote, after checking its source is at hand.

    The bridge records are made by the frozen runner and cite it. A control record
    made before a resume cites the control runner of that time; its source must be
    the current one or a copy kept beside the results.
    """
    frozen = ROOT / context["control"]["base"]["frozen_runner"]
    if _sha256_file(frozen) != context["control"]["base"]["frozen_runner_sha256"]:
        raise ValueError("The frozen runner differs from the authorized digest")
    known = {_sha256_file(frozen), _sha256_file(Path(control.__file__))}
    for kept in sorted(output_dir.glob("runner_attempt*.py.txt")) if output_dir else []:
        known.add(_sha256_file(kept))
    digests = dict(sorted(Counter(
        record["runner_sha256"] for record in bridge_records + control_runs
    ).items()))
    unknown = sorted(set(digests) - known)
    if unknown:
        raise ValueError(f"Records cite a runner whose source is not kept: {unknown}")
    return digests


def validate_control_runs(context: dict, control_runs: list[dict], metadata: dict,
                          bridge: dict, bridge_records: list[dict],
                          output_dir: Path | None = None) -> dict:
    expected = {(control.CONTROL_CONDITION, int(sample["claim_id"]))
                for sample in context["samples"]}
    keys = [(record["condition"], int(record["claim_id"])) for record in control_runs]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Control records are incomplete or duplicated")
    fingerprints = context["fingerprints"]
    if any(metadata.get(key) != value for key, value in fingerprints.items()):
        raise ValueError("Run metadata fingerprints differ from the scorer's context")

    valid = blocked = calls = 0
    for record in control_runs:
        if any(record.get(key) != value for key, value in fingerprints.items()):
            raise ValueError(f"Control record fingerprint mismatch: {_label(record)}")
        _check_tokens(record)
        claim_id = int(record["claim_id"])
        sample = context["samples_by_id"][claim_id]
        canonical = context["canonical_by_id"][claim_id]
        verifier_record = context["frozen_by_key"][("VT3_PROV", claim_id)]
        parent = context["frozen_by_key"][(control.PARENT_CONDITION, claim_id)]
        if (record.get("canonical_sha256") != canonical_digest(canonical)
                or record.get("verifier_sha256") != _stable_digest(verifier_record.get("final"))
                or record.get("authority_input_sha256")
                != _authority_input_digest(canonical, verifier_record)):
            raise ValueError(f"Control record was built from other inputs: {_label(record)}")
        # Withholding the draft cannot make a claim runnable where its parent was blocked.
        if _is_blocked(record) != _is_blocked(parent):
            raise ValueError(f"Dependency block differs from the parent arm: {_label(record)}")
        if _is_blocked(record):
            blocked += 1
            continue
        record_calls = record["calls"]
        if len(record_calls) != 1:
            raise ValueError(f"Control record must hold exactly one call: {_label(record)}")
        system, user = (message["content"] for message in record_calls[0]["messages"])
        if system != context["control_prompts"][control.PROMPT_KEY]:
            raise ValueError(f"Control prompt mismatch: {_label(record)}")
        provenance = control._provenance_for(
            canonical, sample, context["documents"], context["protocol"],
        )
        payload = control.control_payload(
            sample, context["documents"], verifier_record.get("final"), provenance,
        )
        if user != json.dumps(payload, ensure_ascii=False):
            raise ValueError(f"Control payload mismatch: {_label(record)}")
        if control.WITHHELD_KEY in json.loads(user):
            raise ValueError(f"Control payload carries the worker draft: {_label(record)}")
        if (record.get("json_valid") and record.get("final") != record_calls[0].get("parsed")
                or record.get("veto_applied") is not False):
            raise ValueError(f"Unexpected control override: {_label(record)}")
        valid += bool(record.get("json_valid"))
        calls += 1

    # The bridge is re-decided from the stored records, not read off its summary.
    expected_bridge = [int(value) for value in context["control"]["bridge"]["claim_ids"]]
    if sorted(int(record["claim_id"]) for record in bridge_records) != expected_bridge:
        raise ValueError("Bridge records do not cover the authorized claim set")
    recomputed = [
        control.compare_with_frozen(
            record, context["frozen_by_key"][
                (control.PARENT_CONDITION, int(record["claim_id"]))
            ],
        )
        for record in bridge_records
    ]
    if not control.bridge_passed([{"frozen_comparison": item} for item in recomputed]):
        raise ValueError("The runtime bridge does not reproduce the frozen outputs")
    if bridge.get("passed") is not True or any(
        bridge.get(key) != value for key, value in fingerprints.items()
    ):
        raise ValueError("Bridge result differs from the scorer's context")

    counts = {
        "records": len(control_runs),
        "valid_outputs": valid,
        "dependency_blocked_records": blocked,
        "new_control_model_calls": calls,
    }
    if (metadata.get("counts") != {"control": counts["records"]}
            or metadata.get("valid_json") != {"control": counts["valid_outputs"]}
            or metadata.get("dependency_blocked_records") != counts["dependency_blocked_records"]
            or metadata.get("new_control_model_calls") != counts["new_control_model_calls"]):
        raise ValueError("Run metadata counts do not match the validated records")
    repeats = transport_repeats(control_runs, output_dir) if output_dir is not None else []
    if metadata.get("transport_calls_repeated") != len(repeats):
        raise ValueError("Run metadata does not count the repeated transport calls")
    return {
        "complete": True,
        **counts,
        "requests_verified": True,
        "draft_withheld_verified": True,
        "runtime_bridge_recomputed_passed": True,
        "earlier_attempt_snapshots": sorted({item["snapshot"] for item in repeats}),
        "transport_repeats": repeats,
        "model_requests_issued": calls + len(repeats),
        "runner_sha256": verify_runner_sources(context, output_dir, bridge_records,
                                               control_runs),
    }


def transitions(scored: list[dict], treatment: str, reference: str,
                verdict_of: dict) -> list[dict]:
    """Claim-level moves in grounded correctness, treatment against reference."""
    new = {item["claim_id"]: item for item in _condition_scores(scored, treatment)}
    old = {item["claim_id"]: item for item in _condition_scores(scored, reference)}
    moves = []
    for claim_id in sorted(new):
        before = bool(old[claim_id]["score"]["grounded_correct"])
        after = bool(new[claim_id]["score"]["grounded_correct"])
        if before != after:
            moves.append({
                "claim_id": claim_id,
                "direction": "gained" if after else "lost",
                "reference_verdict": verdict_of[(reference, claim_id)],
                "treatment_verdict": verdict_of[(treatment, claim_id)],
                "reference_score": old[claim_id]["score"],
                "treatment_score": new[claim_id]["score"],
            })
    return moves


def build_summary(context: dict, control_runs: list[dict], metadata: dict,
                  bridge: dict, bridge_records: list[dict],
                  frozen_summary: dict, output_dir: Path | None = None) -> tuple[dict, list[dict]]:
    integrity = validate_control_runs(context, control_runs, metadata, bridge,
                                      bridge_records, output_dir)
    frozen = [
        record for record in context["authority"] + context["transport"]
        if record["condition"] in REFERENCES and int(record.get("repeat_index", 0)) == 0
    ]
    scored = score_runs(
        control_runs + frozen, context["samples"],
        {doc_id: document["abstract"] for doc_id, document in context["documents"].items()},
    )
    gold_labels = {
        (row["split"], int(row["claim_id"])): normalize_label(row["label"])
        for row in context["samples"]
    }
    for item, run in zip(scored, control_runs + frozen):
        item["gold_label"] = gold_labels[(item["split"], item["claim_id"])]
        item["repeat_index"] = int(run.get("repeat_index", 0))

    conditions = {}
    # score_runs keeps the verdict inside the raw run, not in the scored item.
    verdict_of = {
        (run["condition"], int(run["claim_id"])): (
            run["final"].get("verdict") if isinstance(run.get("final"), dict) else None
        )
        for run in control_runs + frozen
    }
    for name in (control.CONTROL_CONDITION,) + REFERENCES:
        rows = _condition_scores(scored, name)
        conditions[name] = dict(
            aggregate_records(rows),
            valid_citation_outputs=sum(
                bool(item["json_valid"] and item["score"]["citations_valid"]) for item in rows
            ),
            verdicts={
                verdict: sum(verdict_of[(name, item["claim_id"])] == verdict for item in rows)
                for verdict in ("SUPPORT", "REFUTE", "ABSTAIN", None)
            },
        )
    for name in REFERENCES:
        for field in RELEASED_FIELDS:
            # Intervals come back as tuples here and as lists from the stored summary.
            values = [
                value if isinstance(value, (list, tuple)) else [value]
                for value in (conditions[name][field], frozen_summary["conditions"][name][field])
            ]
            if any(abs(current - released) > 1e-9
                   for current, released in zip(*values)):
                raise ValueError(f"Rescored {name} differs from the released summary: {field}")

    contrasts = {
        f"{control.CONTROL_CONDITION}_vs_VT3_PROV": _paired_from_scores(
            scored, control.CONTROL_CONDITION, "VT3_PROV",
        ),
        f"{control.CONTROL_CONDITION}_vs_{control.PARENT_CONDITION}": _paired_from_scores(
            scored, control.CONTROL_CONDITION, control.PARENT_CONDITION,
        ),
    }
    summary = {
        "stage": "v3_control",
        "post_hoc": True,
        "stage2_authorized": False,
        "control_condition": control.CONTROL_CONDITION,
        "reading": read_band(
            conditions[control.CONTROL_CONDITION]["grounded_count"],
            context["control"]["analysis_plan"]["interpretation_rule"]["bands"],
        ),
        "conditions": conditions,
        "contrasts": contrasts,
        "transitions": {
            f"{control.CONTROL_CONDITION}_vs_VT3_PROV": transitions(
                scored, control.CONTROL_CONDITION, "VT3_PROV", verdict_of,
            ),
            f"{control.CONTROL_CONDITION}_vs_{control.PARENT_CONDITION}": transitions(
                scored, control.CONTROL_CONDITION, control.PARENT_CONDITION, verdict_of,
            ),
        },
        "reference_reproduction": {
            "frozen_arms_rescored_to_released_counts": True,
            "fields_checked": list(RELEASED_FIELDS),
        },
        "runtime_bridge": {
            "passed": bridge["passed"],
            "claims": bridge["claims"],
            "matches": bridge["matches"],
            "ollama_version": bridge["ollama_version"],
        },
        "integrity": integrity,
        "call_counts": {
            "new_control_model_calls": integrity["new_control_model_calls"],
            "bridge_model_calls": bridge["new_model_calls"],
            "scoring_model_calls": 0,
        },
        "fingerprints": {
            **context["fingerprints"],
            "scorer_sha256": _sha256_file(Path(__file__)),
        },
        "analysis_plan": context["control"]["analysis_plan"],
    }
    return summary, scored


def _write_report(path: Path, summary: dict) -> None:
    name = summary["control_condition"]
    reading = summary["reading"]
    lines = [
        "# Post hoc control arm: finalizer without the worker draft",
        "",
        f"Reading (band fixed before execution, G = grounded-correct count of {name}): "
        f"**G = {reading['grounded_correct']}**. {reading['reading']}",
        "",
        "Post hoc, exploratory, unadjusted exact McNemar. Reported regardless of outcome.",
        "",
        "| Condition | Grounded / 60 [95% CI] | Valid citations | Valid decisions | Gold coverage |",
        "|---|---:|---:|---:|---:|",
    ]
    for condition, values in summary["conditions"].items():
        low, high = values["grounded_accuracy_ci"]
        lines.append(
            f"| {condition} | {values['grounded_count']} [{100 * low:.1f}, {100 * high:.1f}] | "
            f"{values['valid_citation_outputs']} | {values['valid_decisions']} | "
            f"{values['mean_gold_doc_coverage']:.4f} |"
        )
    lines += ["", "| Contrast | Treat. | Ctrl. | Diff. | Discordant | Exact p |",
              "|---|---:|---:|---:|---:|---:|"]
    for contrast, values in summary["contrasts"].items():
        lines.append(
            f"| {contrast} | {values['treatment_successes']} | {values['control_successes']} | "
            f"{values['difference'] * 60:+.0f}/60 | {values['treatment_only']} / "
            f"{values['control_only']} | {values['p_value']:.4f} |"
        )
    lines += ["", "## Claim-level transitions", ""]
    for contrast, moves in summary["transitions"].items():
        lines.append(f"- {contrast}: " + "; ".join(
            f"{move['claim_id']} {move['direction']} "
            f"({move['reference_verdict']} -> {move['treatment_verdict']})"
            for move in moves
        ))
    lines += ["", f"Runtime bridge passed: {summary['runtime_bridge']['passed']} "
              f"({summary['runtime_bridge']['claims']} replayed calls, Ollama "
              f"{summary['runtime_bridge']['ollama_version']}).", ""]
    integrity = summary["integrity"]
    lines += [f"Model calls whose output was scored: {integrity['new_control_model_calls']}.", ""]
    repeats = integrity.get("transport_repeats", [])
    if repeats:
        lines += ["Calls repeated after a transport failure, which returned no output:", ""]
        lines += [f"- claim {item['claim_id']}: {item['error']} after "
                  f"{item['elapsed_seconds']:.0f} s (kept in {item['snapshot']})"
                  for item in repeats]
    else:
        lines.append("No call was repeated.")
    lines += ["", f"Model requests issued in the control arm: "
              f"{integrity.get('model_requests_issued', integrity['new_control_model_calls'])}.",
              ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=control.OUTPUT_DIR)
    parser.add_argument("--frozen-summary", type=Path, default=(
        ROOT / "results" / "ac_v2" / "downstream" / "downstream_summary.json"
    ))
    args = parser.parse_args(argv)
    read = lambda name: json.loads((args.output_dir / name).read_text(encoding="utf-8"))
    metadata = read("control_run_metadata.json")
    context = control.load_context(
        control._parse_args(["--phase", "control"]), metadata.get("ollama_version"),
    )
    summary, scored = build_summary(
        context,
        _read_jsonl(args.output_dir / "control_runs.jsonl"),
        metadata,
        read("bridge_result.json"),
        _read_jsonl(args.output_dir / "bridge_runs.jsonl"),
        json.loads(args.frozen_summary.read_text(encoding="utf-8")),
        output_dir=args.output_dir,
    )
    _write_json(args.output_dir / "control_summary.json", summary)
    _write_csv(args.output_dir / "control_scores.csv", [
        item for item in scored if item["condition"] == control.CONTROL_CONDITION
    ])
    _write_report(args.output_dir / "control_report.md", summary)
    print(json.dumps({
        "grounded_correct": summary["reading"]["grounded_correct"],
        "reading": summary["reading"]["reading"],
        "contrasts": summary["contrasts"],
        "model_calls": 0,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
