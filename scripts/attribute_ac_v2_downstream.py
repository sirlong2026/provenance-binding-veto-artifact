import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


BINARY_LABELS = {"SUPPORT", "REFUTE"}
TRANSPORT_CONDITIONS = (
    "VT0_NATIVE",
    "VT1_CURRENT_LEDGER",
    "VT2_NO_PROV",
    "VT3_PROV",
    "VT4_RESTORED",
)
AUTHORITY_CONDITIONS = (
    "AUTH_NL_ADV",
    "AUTH_NL_VETO",
    "AUTH_PL_ADV",
    "AUTH_PL_VETO",
)
ADVISORY_BY_VETO = {
    "AUTH_NL_VETO": "AUTH_NL_ADV",
    "AUTH_PL_VETO": "AUTH_PL_ADV",
}
CONTRASTS = (
    ("VT2_NO_PROV", "VT3_PROV"),
    ("VT3_PROV", "VT4_RESTORED"),
    ("AUTH_NL_ADV", "AUTH_NL_VETO"),
    ("AUTH_PL_ADV", "AUTH_PL_VETO"),
)


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_scores(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["claim_id"] = int(row["claim_id"])
        row["repeat_index"] = int(row.get("repeat_index", 0))
    return rows


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _key(record: dict, include_repeat: bool = False) -> tuple:
    key = (record["condition"], int(record["claim_id"]))
    if include_repeat:
        key += (int(record.get("repeat_index", 0)),)
    return key


def _index(records: list[dict], include_repeat: bool = False) -> dict:
    result = {}
    for record in records:
        key = _key(record, include_repeat)
        if key in result:
            raise ValueError(f"Duplicate attribution input key: {key}")
        result[key] = record
    return result


def _final(record: dict | None) -> dict:
    if not isinstance(record, dict) or not isinstance(record.get("final"), dict):
        return {}
    return record["final"]


def _verdict(record: dict | None) -> str | None:
    return _final(record).get("verdict")


def _raw_finalizer(record: dict) -> dict:
    for call in record.get("calls", []):
        if isinstance(call, dict) and isinstance(call.get("parsed"), dict):
            return call["parsed"]
    return {}


def _dependency_blocked(record: dict | None) -> bool:
    if not isinstance(record, dict):
        return False
    error = record.get("error")
    return (
        not _as_bool(record.get("json_valid"))
        and not record.get("calls")
        and isinstance(error, str)
        and error.startswith("Canonical")
    )


def verdict_transport_category(native: dict | None, arm: dict | None,
                               dependency_blocked: bool = False) -> str:
    if dependency_blocked:
        return "dependency_blocked"
    if not isinstance(native, dict) or not isinstance(arm, dict):
        return "missing_or_invalid"
    native_verdict = native.get("verdict")
    arm_verdict = arm.get("verdict")
    if native_verdict == arm_verdict:
        return "same"
    if native_verdict in BINARY_LABELS and arm_verdict == "ABSTAIN":
        return "binary_to_abstain"
    if native_verdict == "ABSTAIN" and arm_verdict in BINARY_LABELS:
        return "abstain_to_binary"
    if native_verdict in BINARY_LABELS and arm_verdict in BINARY_LABELS:
        return "binary_label_flip"
    return "other_verdict_change"


def grounded_transition_mechanism(native: dict, arm: dict,
                                  native_grounded: bool,
                                  arm_grounded: bool,
                                  dependency_blocked: bool = False) -> str:
    if native_grounded == arm_grounded:
        return "unchanged"
    if dependency_blocked:
        return "dependency_blocked"
    if not isinstance(native, dict) or not isinstance(arm, dict):
        return "invalid_output"
    if native.get("verdict") != arm.get("verdict"):
        return "verdict_change"
    return "citation_selection"


def authority_transition_mechanism(control: dict, treatment: dict,
                                   verifier: dict, control_grounded: bool,
                                   treatment_grounded: bool) -> str:
    if control_grounded == treatment_grounded:
        return "unchanged"
    if _as_bool(treatment.get("veto_applied")):
        return "mechanical_veto"
    control_final = _final(control)
    treatment_final = _final(treatment)
    if control_final.get("verdict") != treatment_final.get("verdict"):
        if (
            verifier.get("approved") is True
            and treatment_final.get("verdict") == verifier.get("verdict")
        ):
            return "finalizer_follows_approved_verifier"
        return "finalizer_verdict_choice"
    if control_final.get("citations") != treatment_final.get("citations"):
        return "finalizer_citation_selection"
    return "finalizer_other"


def _score_item(control_score: dict, treatment_score: dict,
                mechanism: str) -> dict:
    control_grounded = _as_bool(control_score.get("grounded_correct"))
    treatment_grounded = _as_bool(treatment_score.get("grounded_correct"))
    change = "unchanged" if control_grounded == treatment_grounded else (
        "gain" if treatment_grounded else "loss"
    )
    return {
        "claim_id": int(treatment_score["claim_id"]),
        "gold_label": treatment_score["gold_label"],
        "change": change,
        "mechanism": mechanism,
        "control_grounded_correct": control_grounded,
        "treatment_grounded_correct": treatment_grounded,
        "control_correct_label": _as_bool(control_score.get("correct_label")),
        "treatment_correct_label": _as_bool(treatment_score.get("correct_label")),
        "control_citations_valid": _as_bool(control_score.get("citations_valid")),
        "treatment_citations_valid": _as_bool(treatment_score.get("citations_valid")),
        "control_gold_citation": _as_bool(control_score.get("gold_citation")),
        "treatment_gold_citation": _as_bool(treatment_score.get("gold_citation")),
    }


def _grounded_changes(control_condition: str, treatment_condition: str,
                      records: dict, scores: dict) -> list[dict]:
    changes = []
    for (condition, claim_id), treatment in sorted(records.items()):
        if condition != treatment_condition:
            continue
        control = records.get((control_condition, claim_id))
        if control is None:
            continue
        control_score = scores[(control_condition, claim_id, 0)]
        treatment_score = scores[(treatment_condition, claim_id, 0)]
        control_grounded = _as_bool(control_score["grounded_correct"])
        treatment_grounded = _as_bool(treatment_score["grounded_correct"])
        if control_grounded == treatment_grounded:
            continue
        item = _score_item(control_score, treatment_score, "unchanged")
        item["mechanism"] = grounded_transition_mechanism(
            _final(control), _final(treatment), control_grounded,
            treatment_grounded, _dependency_blocked(control) or _dependency_blocked(treatment),
        )
        item["control_verdict"] = _verdict(control)
        item["treatment_verdict"] = _verdict(treatment)
        changes.append(item)
    return changes


def _verdict_failures(records: dict) -> dict:
    native = {claim_id: record for (condition, claim_id), record in records.items()
              if condition == "VT0_NATIVE"}
    result = {}
    for condition in TRANSPORT_CONDITIONS[1:]:
        category_ids = defaultdict(list)
        for (record_condition, claim_id), arm in sorted(records.items()):
            if record_condition != condition or claim_id not in native:
                continue
            category = verdict_transport_category(
                _final(native[claim_id]), _final(arm), _dependency_blocked(arm),
            )
            if category != "same":
                category_ids[category].append(claim_id)
        result[condition] = {
            "n": sum(len(ids) for ids in category_ids.values()),
            "counts": {category: len(ids) for category, ids in sorted(category_ids.items())},
            "claim_ids": {category: ids for category, ids in sorted(category_ids.items())},
        }
    return result


def _approval_cross_tab(verifier_records: dict, scores: dict) -> dict:
    groups = {
        "approved_true": {"approved": True},
        "approved_false": {"approved": False},
    }
    for name, group in groups.items():
        group.update({
            "n": 0,
            "correct_label": 0,
            "grounded_correct": 0,
            "citations_valid": 0,
            "gold_citation": 0,
            "verdicts": {},
            "claim_ids": [],
            "valid_gold_citation_claim_ids": [],
        })
    for (condition, claim_id), record in sorted(verifier_records.items()):
        if condition != "VT3_PROV":
            continue
        final = _final(record)
        if not isinstance(final.get("approved"), bool):
            continue
        name = "approved_true" if final["approved"] else "approved_false"
        group = groups[name]
        score = scores[(condition, claim_id, 0)]
        verdict = final.get("verdict")
        group["n"] += 1
        group["correct_label"] += _as_bool(score.get("correct_label"))
        group["grounded_correct"] += _as_bool(score.get("grounded_correct"))
        group["citations_valid"] += _as_bool(score.get("citations_valid"))
        group["gold_citation"] += _as_bool(score.get("gold_citation"))
        group["verdicts"][verdict] = group["verdicts"].get(verdict, 0) + 1
        group["claim_ids"].append(claim_id)
        if _as_bool(score.get("citations_valid")) and _as_bool(score.get("gold_citation")):
            group["valid_gold_citation_claim_ids"].append(claim_id)
    return groups


def _mechanical_veto(authority_records: dict, verifier_records: dict,
                     scores: dict) -> dict:
    result = {}
    for veto_condition, advisory_condition in ADVISORY_BY_VETO.items():
        items = []
        for (condition, claim_id), veto in sorted(authority_records.items()):
            if condition != veto_condition or not _as_bool(veto.get("veto_applied")):
                continue
            advisory = authority_records[(advisory_condition, claim_id)]
            verifier = _final(verifier_records.get(("VT3_PROV", claim_id)))
            raw = _raw_finalizer(veto)
            final = _final(veto)
            advisory_score = scores[(advisory_condition, claim_id, 0)]
            veto_score = scores[(veto_condition, claim_id, 0)]
            item = _score_item(advisory_score, veto_score, "mechanical_veto")
            item.update({
                "advisory_verdict": _verdict(advisory),
                "raw_finalizer_verdict": raw.get("verdict"),
                "verifier_verdict": verifier.get("verdict"),
                "verifier_approved": verifier.get("approved"),
                "veto_verdict": final.get("verdict"),
                "raw_finalizer_rationale": raw.get("rationale"),
                "verifier_rationale": verifier.get("rationale"),
                "veto_rationale": final.get("rationale"),
            })
            if (
                item["change"] == "loss"
                and item["control_correct_label"]
                and item["veto_verdict"] == "ABSTAIN"
                and item["raw_finalizer_verdict"] in BINARY_LABELS
            ):
                item["veto_effect"] = "overrode_correct_binary_with_abstain"
            elif (
                item["change"] == "unchanged"
                and not item["control_correct_label"]
                and item["veto_verdict"] == "ABSTAIN"
                and item["raw_finalizer_verdict"] in BINARY_LABELS
            ):
                item["veto_effect"] = "wrong_binary_to_abstain"
            elif item["change"] == "gain":
                item["veto_effect"] = "mechanical_veto_gain"
            else:
                item["veto_effect"] = "mechanical_veto_other"
            items.append(item)
        result[veto_condition] = {
            "count": len(items),
            "claim_ids": [item["claim_id"] for item in items],
            "items": items,
        }
    return result


def _authority_transitions(authority_records: dict, verifier_records: dict,
                           scores: dict) -> dict:
    result = {}
    for veto_condition, advisory_condition in ADVISORY_BY_VETO.items():
        items = []
        for (condition, claim_id), treatment in sorted(authority_records.items()):
            if condition != veto_condition:
                continue
            control = authority_records[(advisory_condition, claim_id)]
            control_score = scores[(advisory_condition, claim_id, 0)]
            treatment_score = scores[(veto_condition, claim_id, 0)]
            control_grounded = _as_bool(control_score["grounded_correct"])
            treatment_grounded = _as_bool(treatment_score["grounded_correct"])
            if control_grounded == treatment_grounded:
                continue
            verifier = _final(verifier_records.get(("VT3_PROV", claim_id)))
            item = _score_item(control_score, treatment_score, "unchanged")
            item.update({
                "mechanism": authority_transition_mechanism(
                    control, treatment, verifier, control_grounded, treatment_grounded,
                ),
                "advisory_verdict": _verdict(control),
                "veto_verdict": _verdict(treatment),
                "raw_finalizer_verdict": _raw_finalizer(treatment).get("verdict"),
                "verifier_verdict": verifier.get("verdict"),
                "verifier_approved": verifier.get("approved"),
                "veto_applied": _as_bool(treatment.get("veto_applied")),
            })
            items.append(item)
        result[f"{veto_condition}_vs_{advisory_condition}"] = {
            "treatment_only_claim_ids": [item["claim_id"] for item in items
                                        if item["change"] == "gain"],
            "control_only_claim_ids": [item["claim_id"] for item in items
                                       if item["change"] == "loss"],
            "items": items,
        }
    return result


def _repeat_noise(authority_records: dict, noise_records: dict) -> dict:
    result = {}
    for condition in AUTHORITY_CONDITIONS:
        valid_pairs = 0
        verdict_disagreements = 0
        citation_disagreements = 0
        claim_ids = []
        for (noise_condition, claim_id, repeat_index), noise in sorted(noise_records.items()):
            if noise_condition != condition or repeat_index != 1:
                continue
            baseline = authority_records.get((condition, claim_id))
            if baseline is None:
                continue
            claim_ids.append(claim_id)
            baseline_final = _final(baseline)
            noise_final = _final(noise)
            if not baseline_final or not noise_final:
                continue
            valid_pairs += 1
            verdict_disagreements += baseline_final.get("verdict") != noise_final.get("verdict")
            citation_disagreements += baseline_final.get("citations") != noise_final.get("citations")
        result[condition] = {
            "claim_ids": claim_ids,
            "valid_pairs": valid_pairs,
            "verdict_disagreements": verdict_disagreements,
            "citation_disagreements": citation_disagreements,
        }
    return result


def build_attribution(transport: list[dict], authority: list[dict],
                      noise: list[dict], score_rows: list[dict]) -> dict:
    transport_main = [record for record in transport
                      if int(record.get("repeat_index", 0)) == 0]
    authority_main = [record for record in authority
                      if int(record.get("repeat_index", 0)) == 0]
    transport_records = _index(transport_main)
    authority_records = _index(authority_main)
    noise_records = _index(noise, include_repeat=True)
    scores = _index(score_rows, include_repeat=True)
    verdict_failures = _verdict_failures(transport_records)
    ledger_conditions = ("VT1_CURRENT_LEDGER", "VT2_NO_PROV", "VT3_PROV")
    shared_flip_sets = [
        set(verdict_failures[condition]["claim_ids"].get("binary_label_flip", []))
        for condition in ledger_conditions
    ]
    shared_flips = sorted(set.intersection(*shared_flip_sets)) if shared_flip_sets else []
    vs_vt0 = {}
    for condition in TRANSPORT_CONDITIONS[1:]:
        changes = _grounded_changes("VT0_NATIVE", condition, transport_records, scores)
        gains = sum(item["change"] == "gain" for item in changes)
        losses = sum(item["change"] == "loss" for item in changes)
        vs_vt0[condition] = {
            "gain_count": gains,
            "loss_count": losses,
            "net_gain": gains - losses,
            "items": changes,
        }
    return {
        "scope": {
            "diagnostic_only": True,
            "new_model_calls": 0,
            "scoring_rules_changed": False,
            "primary_rows_only_for_mechanism_counts": True,
            "exploratory_attribution_not_confirmatory_causality": True,
        },
        "transport": {
            "verdict_failures": verdict_failures,
            "ledger_only_shared_binary_flip_claim_ids": shared_flips,
            "vt4_binary_flip_claim_ids": verdict_failures["VT4_RESTORED"]["claim_ids"].get(
                "binary_label_flip", [],
            ),
            "vs_vt0_grounded": vs_vt0,
            "vt3_vs_vt2_grounded_changes": _grounded_changes(
                "VT2_NO_PROV", "VT3_PROV", transport_records, scores,
            ),
            "vt4_vs_vt3_grounded_changes": _grounded_changes(
                "VT3_PROV", "VT4_RESTORED", transport_records, scores,
            ),
        },
        "authority": {
            "mechanical_veto": _mechanical_veto(authority_records, transport_records, scores),
            "grounded_transitions": _authority_transitions(
                authority_records, transport_records, scores,
            ),
        },
        "approval_cross_tab": _approval_cross_tab(transport_records, scores),
        "repeat_noise": _repeat_noise(authority_records, noise_records),
    }


def _validate_complete(transport: list[dict], authority: list[dict],
                       noise: list[dict], score_rows: list[dict]) -> None:
    transport_main = [record for record in transport
                      if int(record.get("repeat_index", 0)) == 0]
    authority_main = [record for record in authority
                      if int(record.get("repeat_index", 0)) == 0]
    transport_records = _index(transport_main)
    claim_sets = {
        condition: {claim_id for record_condition, claim_id in transport_records
                    if record_condition == condition}
        for condition in TRANSPORT_CONDITIONS
    }
    if set(transport_records) != {
        (condition, claim_id) for condition in TRANSPORT_CONDITIONS
        for claim_id in claim_sets["VT0_NATIVE"]
    }:
        raise ValueError("Transport attribution input is not the frozen 5-condition design")
    if len(claim_sets["VT0_NATIVE"]) != 60:
        raise ValueError("Transport attribution input does not contain 60 claims")
    if any(ids != claim_sets["VT0_NATIVE"] for ids in claim_sets.values()):
        raise ValueError("Transport conditions do not share the same claim set")
    claim_ids = claim_sets["VT0_NATIVE"]
    expected_authority = {(condition, claim_id) for condition in AUTHORITY_CONDITIONS
                          for claim_id in claim_ids}
    authority_keys = {_key(record) for record in authority_main}
    if authority_keys != expected_authority:
        raise ValueError("Authority attribution input is not the frozen 4 x 60 design")
    noise_keys = {_key(record, True) for record in noise}
    noise_claim_sets = {
        condition: {claim_id for noise_condition, claim_id, repeat in noise_keys
                    if noise_condition == condition and repeat == 1}
        for condition in AUTHORITY_CONDITIONS
    }
    if any(len(ids) != 20 or not ids <= claim_ids for ids in noise_claim_sets.values()):
        raise ValueError("Noise attribution input is not 20 repeats per authority condition")
    expected_scores = (
        {(condition, claim_id, 0) for condition, claim_id in transport_records}
        | {(condition, claim_id, 0) for condition, claim_id in expected_authority}
        | noise_keys
    )
    score_keys = {_key(record, True) for record in score_rows}
    if score_keys != expected_scores:
        raise ValueError("Score rows do not match all primary and repeat attribution inputs")


def _write_csv(path: Path, attribution: dict) -> None:
    rows = []
    for condition, summary in attribution["transport"]["verdict_failures"].items():
        for category, claim_ids in summary["claim_ids"].items():
            for claim_id in claim_ids:
                rows.append({
                    "analysis": "transport_verdict_failure",
                    "comparison": f"{condition}_vs_VT0_NATIVE",
                    "claim_id": claim_id,
                    "category": category,
                })
    for condition, summary in attribution["transport"]["vs_vt0_grounded"].items():
        for item in summary["items"]:
            rows.append({
                "analysis": "transport_grounded_change",
                "comparison": f"{condition}_vs_VT0_NATIVE",
                "claim_id": item["claim_id"],
                "category": item["mechanism"],
                "change": item["change"],
                "control_verdict": item["control_verdict"],
                "treatment_verdict": item["treatment_verdict"],
            })
    for comparison, summary in attribution["authority"]["grounded_transitions"].items():
        for item in summary["items"]:
            rows.append({
                "analysis": "authority_grounded_change",
                "comparison": comparison,
                "claim_id": item["claim_id"],
                "category": item["mechanism"],
                "change": item["change"],
                "advisory_verdict": item["advisory_verdict"],
                "veto_verdict": item["veto_verdict"],
                "raw_finalizer_verdict": item["raw_finalizer_verdict"],
                "verifier_verdict": item["verifier_verdict"],
                "verifier_approved": item["verifier_approved"],
                "veto_applied": item["veto_applied"],
            })
    fields = [
        "analysis", "comparison", "claim_id", "category", "change",
        "control_verdict", "treatment_verdict", "advisory_verdict", "veto_verdict",
        "raw_finalizer_verdict", "verifier_verdict", "verifier_approved", "veto_applied",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", type=Path,
                        default=Path("results/ac_v2/downstream/transport_runs.jsonl"))
    parser.add_argument("--authority", type=Path,
                        default=Path("results/ac_v2/downstream/authority_runs.jsonl"))
    parser.add_argument("--noise", type=Path,
                        default=Path("results/ac_v2/downstream/noise_runs.jsonl"))
    parser.add_argument("--scores", type=Path,
                        default=Path("results/ac_v2/downstream/ac_v2_scores.csv"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/ac_v2/downstream"))
    args = parser.parse_args()

    transport = _load_jsonl(args.transport)
    authority = _load_jsonl(args.authority)
    noise = _load_jsonl(args.noise)
    scores = _load_scores(args.scores)
    _validate_complete(transport, authority, noise, scores)
    attribution = build_attribution(transport, authority, noise, scores)
    attribution["inputs_sha256"] = {
        "transport_runs.jsonl": _sha256_file(args.transport),
        "authority_runs.jsonl": _sha256_file(args.authority),
        "noise_runs.jsonl": _sha256_file(args.noise),
        "ac_v2_scores.csv": _sha256_file(args.scores),
        "attribute_ac_v2_downstream.py": _sha256_file(Path(__file__)),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "mechanism_attribution.json"
    output.write_text(json.dumps(attribution, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_csv(args.output_dir / "mechanism_attribution.csv", attribution)
    print(f"Wrote {output}")
    print(f"New model calls: {attribution['scope']['new_model_calls']}")


if __name__ == "__main__":
    main()
