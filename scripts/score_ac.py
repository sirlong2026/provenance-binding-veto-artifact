import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import yaml

from scripts.run_ac import (
    ROOT,
    build_provenance_ledger,
    canonical_digest,
    load_ac_config,
    select_noise_claims,
)
from scripts.score_pilot import aggregate_records, normalize_label, score_runs


def transport_failure(native, abstracted) -> bool:
    if not isinstance(native, dict) or not isinstance(abstracted, dict):
        return True
    return native.get("verdict") != abstracted.get("verdict")


def mcnemar_exact(treatment_only: int, control_only: int) -> float:
    for name, value in (("treatment_only", treatment_only), ("control_only", control_only)):
        if (not isinstance(value, int) or isinstance(value, bool) or value < 0):
            raise ValueError(f"{name} must be a non-negative integer")
    discordant = treatment_only + control_only
    if discordant == 0:
        return 1.0
    tail = min(treatment_only, control_only)
    probability = sum(
        math.comb(discordant, index) for index in range(tail + 1)
    ) / (2 ** discordant)
    return min(1.0, 2 * probability)


def paired_grounded_contrast(treatment, control) -> dict:
    if len(treatment) != len(control):
        raise ValueError("Paired contrast inputs must have equal lengths")
    if not treatment:
        raise ValueError("Paired contrast inputs cannot be empty")
    treatment_values = [bool(value) for value in treatment]
    control_values = [bool(value) for value in control]
    treatment_successes = sum(treatment_values)
    control_successes = sum(control_values)
    treatment_only = sum(t and not c for t, c in zip(treatment_values, control_values))
    control_only = sum(c and not t for t, c in zip(treatment_values, control_values))
    return {
        "n": len(treatment_values),
        "treatment_successes": treatment_successes,
        "control_successes": control_successes,
        "difference": (treatment_successes - control_successes) / len(treatment_values),
        "treatment_only": treatment_only,
        "control_only": control_only,
        "p_value": mcnemar_exact(treatment_only, control_only),
    }


def noise_disagreement(original, repeat) -> dict:
    if len(original) != len(repeat):
        raise ValueError("Noise comparison inputs must have equal lengths")
    if not original:
        raise ValueError("Noise comparison inputs cannot be empty")
    verdict_disagreements = 0
    citation_disagreements = 0
    valid_pairs = 0
    valid_verdict_disagreements = 0
    valid_citation_disagreements = 0
    for first, second in zip(original, repeat):
        first = first if isinstance(first, dict) else {}
        second = second if isinstance(second, dict) else {}
        pair_valid = bool(first) and bool(second)
        valid_pairs += pair_valid
        verdict_disagreement = first.get("verdict") != second.get("verdict")
        citation_disagreement = first.get("citations", []) != second.get("citations", [])
        verdict_disagreements += verdict_disagreement
        citation_disagreements += citation_disagreement
        valid_verdict_disagreements += pair_valid and verdict_disagreement
        valid_citation_disagreements += pair_valid and citation_disagreement
    return {
        "n": len(original),
        "valid_pairs": valid_pairs,
        "valid_pair_rate": valid_pairs / len(original),
        "verdict_disagreements": verdict_disagreements,
        "citation_disagreements": citation_disagreements,
        "verdict_disagreement_rate": verdict_disagreements / len(original),
        "citation_disagreement_rate": citation_disagreements / len(original),
        "verdict_disagreement_rate_among_valid": (
            valid_verdict_disagreements / valid_pairs if valid_pairs else None
        ),
        "citation_disagreement_rate_among_valid": (
            valid_citation_disagreements / valid_pairs if valid_pairs else None
        ),
    }


def _load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _key(record: dict, include_repeat: bool = False):
    key = (record["condition"], int(record["claim_id"]))
    if include_repeat:
        key += (int(record.get("repeat_index", 0)),)
    return key


def _require_keys(records: list[dict], expected: set, label: str,
                  include_repeat: bool = False) -> None:
    actual = [_key(record, include_repeat) for record in records]
    if len(actual) != len(set(actual)):
        raise ValueError(f"{label} contains duplicate condition/claim/repeat keys")
    if set(actual) != expected:
        missing = sorted(expected - set(actual))
        extra = sorted(set(actual) - expected)
        raise ValueError(f"{label} is incomplete; missing={missing}, extra={extra}")


def validate_ac_complete(config: dict, samples: list[dict], canonical: list[dict],
                         transport: list[dict], authority: list[dict],
                         noise: list[dict], metadata: dict) -> dict:
    claim_ids = {int(sample["claim_id"]) for sample in samples}
    if len(canonical) != len(claim_ids) or len(samples) != config["stage1"]["expected_claims"]:
        raise ValueError("Canonical records do not match the expected Stage 1 claim set")
    canonical_by_id = {int(record["claim_id"]): record for record in canonical}
    if set(canonical_by_id) != claim_ids:
        raise ValueError("Canonical records do not match the manifest claim set")
    _require_keys(transport, {
        (item["name"], claim_id)
        for item in config["transport_conditions"] for claim_id in claim_ids
    }, "Transport")
    _require_keys(authority, {
        (item["name"], claim_id)
        for item in config["authority_conditions"] for claim_id in claim_ids
    }, "Authority")
    noise_ids = set(select_noise_claims(
        sorted(claim_ids), config["stage1"]["noise_claim_count"],
        config["stage1"]["noise_seed"],
    ))
    _require_keys(noise, {
        (item["name"], claim_id, 1)
        for item in config["authority_conditions"] for claim_id in noise_ids
    }, "Noise", include_repeat=True)

    transport_by_key = {_key(record): record for record in transport}
    verifier_condition = config["authority_verifier_condition"]
    for record in transport + authority + noise:
        canonical_record = canonical_by_id[int(record["claim_id"])]
        if record.get("canonical_sha256") != canonical_digest(canonical_record):
            raise ValueError("Dependent record is stale relative to canonical input")
    for record in authority + noise:
        verifier = transport_by_key[(verifier_condition, int(record["claim_id"]))]["final"]
        verifier_digest = json.dumps(verifier, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"))
        expected_digest = hashlib.sha256(verifier_digest.encode("utf-8")).hexdigest()
        if record.get("verifier_sha256") != expected_digest:
            raise ValueError("Authority record is stale relative to VT3 verifier")
    for claim_id in claim_ids:
        native = transport_by_key[("VT0_NATIVE", claim_id)]
        if native["final"] != canonical_by_id[claim_id].get("native_verifier"):
            raise ValueError("VT0 does not reuse the canonical native verifier")

    expected_counts = {
        "canonical": len(claim_ids),
        "transport": len(config["transport_conditions"]) * len(claim_ids),
        "authority": len(config["authority_conditions"]) * len(claim_ids),
        "noise": len(config["authority_conditions"]) * len(noise_ids),
    }
    if metadata.get("counts") != expected_counts:
        raise ValueError("Run metadata counts do not match validated records")
    actual_valid = {
        "canonical": sum(bool(record.get("worker") and record.get("native_verifier"))
                         for record in canonical),
        "transport": sum(bool(record.get("json_valid")) for record in transport),
        "authority": sum(bool(record.get("json_valid")) for record in authority),
        "noise": sum(bool(record.get("json_valid")) for record in noise),
    }
    if metadata.get("valid_json") != actual_valid:
        raise ValueError("Run metadata valid-JSON counts do not match validated records")
    retryable = {
        "canonical": sum(bool(record.get("retryable")) for record in canonical),
        "transport": sum(bool(record.get("retryable")) for record in transport),
        "authority": sum(bool(record.get("retryable")) for record in authority),
        "noise": sum(bool(record.get("retryable")) for record in noise),
    }
    if metadata.get("retryable_remaining") != retryable:
        raise ValueError("Run metadata retryable counts do not match validated records")
    return {
        "complete": True,
        "expected_counts": expected_counts,
        "retryable_remaining": retryable,
        "noise_claim_ids": sorted(noise_ids),
        "canonical_reuse_verified": True,
        "dependent_input_hashes_verified": True,
    }


def _canonical_role_validity(canonical: list[dict]) -> dict:
    worker_valid = sum(isinstance(record.get("worker"), dict) for record in canonical)
    verifier_valid = sum(
        isinstance(record.get("native_verifier"), dict) for record in canonical
    )
    return {
        "n": len(canonical),
        "worker_valid": worker_valid,
        "worker_invalid": len(canonical) - worker_valid,
        "native_verifier_valid": verifier_valid,
        "native_verifier_invalid": len(canonical) - verifier_valid,
    }


def _invalid_output_summary(records: list[dict]) -> dict:
    result = {}
    for record in records:
        repeat_index = int(record.get("repeat_index", 0))
        condition = record["condition"]
        if repeat_index:
            condition = f"{condition}__repeat"
        item = result.setdefault(condition, {
            "n": 0, "valid_records": 0, "invalid_records": 0,
            "dependency_blocked_records": 0, "model_output_invalid_records": 0,
            "other_no_call_records": 0, "recorded_calls": 0, "errors": {},
        })
        valid = bool(record.get("json_valid"))
        error = record.get("error")
        dependency_blocked = (
            not valid and isinstance(error, str)
            and error.startswith("Canonical ledger")
        )
        call_count = len(record.get("calls", []))
        item["n"] += 1
        item["valid_records"] += valid
        item["invalid_records"] += not valid
        item["dependency_blocked_records"] += dependency_blocked
        item["model_output_invalid_records"] += (
            not valid and not dependency_blocked and call_count > 0
        )
        item["other_no_call_records"] += (
            not valid and not dependency_blocked and call_count == 0
        )
        item["recorded_calls"] += call_count
        if error:
            item["errors"][error] = item["errors"].get(error, 0) + 1
    return result


def _condition_scores(scored: list[dict], condition: str, repeat_index=None):
    if repeat_index is None:
        repeat_index = 0
    return [item for item in scored
            if item["condition"] == condition
            and int(item.get("repeat_index", 0)) == repeat_index]


def _paired_from_scores(scored: list[dict], treatment: str, control: str,
                        repeat_index=None, claim_ids=None) -> dict:
    treatment_rows = _condition_scores(scored, treatment, repeat_index)
    control_rows = _condition_scores(scored, control, repeat_index)
    treatment_by_id = {item["claim_id"]: item for item in treatment_rows}
    control_by_id = {item["claim_id"]: item for item in control_rows}
    if set(treatment_by_id) != set(control_by_id):
        raise ValueError(f"Unpaired claims for {treatment} versus {control}")
    selected_ids = sorted(treatment_by_id if claim_ids is None else set(claim_ids))
    if not selected_ids:
        return {
            "n": 0, "treatment_successes": 0, "control_successes": 0,
            "difference": None, "treatment_only": 0, "control_only": 0,
            "p_value": None,
        }
    return paired_grounded_contrast(
        [treatment_by_id[claim_id]["score"]["grounded_correct"] for claim_id in selected_ids],
        [control_by_id[claim_id]["score"]["grounded_correct"] for claim_id in selected_ids],
    )


def _noise_summary(authority: list[dict], noise: list[dict], config: dict) -> dict:
    original = {_key(record): record for record in authority}
    repeated = {_key(record): record for record in noise}
    result = {}
    for condition in [item["name"] for item in config["authority_conditions"]]:
        claim_ids = sorted({claim_id for name, claim_id in repeated if name == condition})
        result[condition] = noise_disagreement(
            [original[(condition, claim_id)].get("final") for claim_id in claim_ids],
            [repeated[(condition, claim_id)].get("final") for claim_id in claim_ids],
        )
    return result


def _transport_failure_summary(transport: list[dict], config: dict) -> dict:
    by_key = {_key(record): record for record in transport}
    claim_ids = sorted({claim_id for _, claim_id in by_key})
    result = {}
    for condition in [item["name"] for item in config["transport_conditions"]]:
        if condition == "VT0_NATIVE":
            continue
        failures = sum(
            transport_failure(
                by_key[("VT0_NATIVE", claim_id)].get("final"),
                by_key[(condition, claim_id)].get("final"),
            ) for claim_id in claim_ids
        )
        result[condition] = {
            "n": len(claim_ids),
            "verdict_transport_failures": failures,
            "verdict_transport_failure_rate": failures / len(claim_ids),
        }
    return result


def _flat_score(item: dict) -> dict:
    row = {
        "split": item["split"],
        "condition": item["condition"],
        "claim_id": item["claim_id"],
        "gold_label": item.get("gold_label", ""),
        "repeat_index": item.get("repeat_index", 0),
        "json_valid": item["json_valid"],
        "input_tokens": item["input_tokens"],
        "output_tokens": item["output_tokens"],
        "cost": item["cost"],
    }
    row.update(item["score"])
    row["citation_errors"] = json.dumps(row["citation_errors"], ensure_ascii=False)
    return row


def _write_csv(path: Path, scored: list[dict]) -> None:
    rows = [_flat_score(item) for item in scored]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_report(path: Path, summary: dict) -> None:
    lines = [
        "# A+C Stage 1 Mechanism Report",
        "",
        f"Decision: **{summary['decision']}**",
        "",
        "Stage 2 is not authorized by this report. A separate review and go/no-go decision are required.",
        "Exact McNemar p-values are unadjusted; Stage 1 is exploratory and does not support confirmatory claims.",
        "",
        "## Condition summary",
        "",
        "| Condition | n | Grounded correct | Coverage | Unsupported rate | Direct tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition, values in summary["conditions"].items():
        if condition.endswith("__repeat"):
            continue
        lines.append(
            f"| {condition} | {values['n']} | {values['grounded_count']} | "
            f"{values['mean_gold_doc_coverage']:.4f} | "
            f"{values['unsupported_decision_rate']:.4f} | "
            f"{values['input_tokens'] + values['output_tokens']} |"
        )
    lines.extend([
        "",
        "## Primary transport contrast",
        "",
        "| Contrast | n | VT3 successes | VT2 successes | Difference | Exact p |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, contrast in summary["contrasts"].items():
        if name != "VT3_PROV_vs_VT2_NO_PROV":
            continue
        lines.append(
            f"| {name} | {contrast['n']} | {contrast['treatment_successes']} | "
            f"{contrast['control_successes']} | {contrast['difference']:.4f} | "
            f"{contrast['p_value']:.4f} |"
        )
    lines.extend(["", "## Authority contrasts", ""])
    for name, contrast in summary["contrasts"].items():
        if name == "VT3_PROV_vs_VT2_NO_PROV":
            continue
        lines.append(
            f"- {name}: n={contrast['n']}, treatment={contrast['treatment_successes']}, "
            f"control={contrast['control_successes']}, difference={contrast['difference']:.4f}, "
            f"exact p={contrast['p_value']:.4f}."
        )
    lines.extend(["", "## Conditional provenance-convertible contrasts", ""])
    lines.append(
        "- Diagnostic only; pre-registered primary contrasts retain all claims as the denominator."
    )
    for name, contrast in summary["conditional_provenance_convertible_contrasts"].items():
        if contrast["n"] == 0:
            lines.append(f"- {name}: n=0; not estimable.")
            continue
        lines.append(
            f"- {name}: n={contrast['n']}, treatment={contrast['treatment_successes']}, "
            f"control={contrast['control_successes']}, difference={contrast['difference']:.4f}, "
            f"exact p={contrast['p_value']:.4f}."
        )
    lines.extend(["", "## Secondary transport contrasts", ""])
    for name, contrast in summary["secondary_transport_contrasts"].items():
        lines.append(
            f"- {name}: n={contrast['n']}, treatment={contrast['treatment_successes']}, "
            f"control={contrast['control_successes']}, difference={contrast['difference']:.4f}, "
            f"exact p={contrast['p_value']:.4f}."
        )
    lines.extend(["", "## Authority ledger contrasts", ""])
    for name, contrast in summary["authority_ledger_contrasts"].items():
        lines.append(
            f"- {name}: n={contrast['n']}, treatment={contrast['treatment_successes']}, "
            f"control={contrast['control_successes']}, difference={contrast['difference']:.4f}, "
            f"exact p={contrast['p_value']:.4f}."
        )
    lines.append(
        f"- Descriptive authority difference-in-differences: "
        f"{summary['authority_interaction']['difference_in_differences']:.4f}."
    )
    lines.extend(["", "## Verdict transport failures relative to VT0", ""])
    for condition, failures in summary["transport_failures"].items():
        lines.append(
            f"- {condition}: {failures['verdict_transport_failures']}/"
            f"{failures['n']} ({failures['verdict_transport_failure_rate']:.4f})."
        )
    lines.extend(["", "## Repeat noise", ""])
    for condition, noise in summary["noise"].items():
        lines.append(
            f"- {condition}: valid repeat pairs {noise['valid_pairs']}/{noise['n']}; "
            f"verdict disagreement {noise['verdict_disagreements']}/"
            f"{noise['n']} ({noise['verdict_disagreement_rate']:.4f}); citation "
            f"disagreement {noise['citation_disagreements']}/{noise['n']}."
        )
    lines.append(
        "- Repeat-noise disagreement rates among valid pairs are undefined when "
        "valid_pairs=0; 0/20 disagreements in such arms is not evidence of zero noise."
    )
    lines.extend(["", "## Integrity", ""])
    lines.append(
        f"- Complete records: {summary['integrity']['complete']}."
    )
    lines.append(
        f"- Provenance-convertible canonical ledgers: "
        f"{summary['canonical_ledger_schema']['provenance_convertible']}/"
        f"{summary['canonical_ledger_schema']['n']}."
    )
    role_validity = summary["canonical_role_validity"]
    lines.append(
        f"- Canonical role validity: worker {role_validity['worker_valid']}/"
        f"{role_validity['n']}; native verifier {role_validity['native_verifier_valid']}/"
        f"{role_validity['n']}."
    )
    lines.append(
        f"- Retryable failures remaining: {summary['integrity']['retryable_remaining']}."
    )
    lines.append("- Invalid-record classification:")
    for condition, failures in summary["output_failures"].items():
        lines.append(
            f"  - {condition}: invalid={failures['invalid_records']}, "
            f"dependency-blocked={failures['dependency_blocked_records']}, "
            f"model-output-invalid={failures['model_output_invalid_records']}, "
            f"other-no-call={failures['other_no_call_records']}."
        )
    lines.append(
        f"- Unique model calls: {summary['call_counts']['unique_model_calls']}."
    )
    lines.append(
        f"- Total unique tokens: {summary['cost_accounting']['total_unique_tokens']}."
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_metadata_fingerprints(metadata: dict, model_config_path: Path) -> None:
    expected = {
        "protocol_sha256": _sha256_file(ROOT / "configs" / "ac_protocol.json"),
        "prompts_sha256": _sha256_file(ROOT / "configs" / "ac_prompts.json"),
        "runner_sha256": _sha256_file(ROOT / "scripts" / "run_ac.py"),
        "model_config_sha256": _sha256_file(model_config_path),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Run metadata fingerprint mismatch: {key}")
    runtime = json.loads((ROOT / "results" / "runtime_fingerprint.json").read_text(
        encoding="utf-8",
    ))
    if (metadata.get("model") != runtime["model"]["tag"]
            or metadata.get("model_digest") != runtime["model"]["digest"]):
        raise ValueError("A+C run does not use the frozen pilot backbone")
    original = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
    used = yaml.safe_load(model_config_path.read_text(encoding="utf-8"))
    if ({key: value for key, value in used.items() if key != "url"}
            != {key: value for key, value in original.items() if key != "url"}):
        raise ValueError("A+C generation parameters differ from the frozen pilot configuration")


def _canonical_ledger_schema(canonical: list[dict], samples: list[dict],
                             documents: dict, evidence_version: str) -> dict:
    pools = {
        int(sample["claim_id"]): {int(value) for value in sample["evidence_pool_ids"].split(",")}
        for sample in samples
    }
    counts = {}
    convertible = 0
    convertible_claim_ids = []
    for record in canonical:
        worker = record.get("worker")
        ledger = worker.get("ledger") if isinstance(worker, dict) else None
        if not isinstance(ledger, list):
            kind = "missing_or_invalid"
        elif not ledger:
            kind = "empty"
        else:
            types = {
                type(entry.get("evidence_id")).__name__
                for entry in ledger if isinstance(entry, dict)
            }
            kind = "+".join(sorted(types)) if types else "invalid_entries"
        counts[kind] = counts.get(kind, 0) + 1
        try:
            build_provenance_ledger(
                ledger, documents, evidence_version,
                allowed_doc_ids=pools[int(record["claim_id"])],
            )
            convertible += 1
            convertible_claim_ids.append(int(record["claim_id"]))
        except Exception:
            pass
    return {
        "n": len(canonical),
        "evidence_id_type_counts": counts,
        "provenance_convertible": convertible,
        "provenance_convertible_rate": convertible / len(canonical),
        "provenance_convertible_claim_ids": sorted(convertible_claim_ids),
    }


def score_stage(stage: str, run_dir: Path, manifest_path: Path, corpus_path: Path,
                model_config_path: Path) -> None:
    config = load_ac_config()
    if stage != "stage1":
        raise ValueError("Stage 1 scoring does not authorize or score Stage 2")
    canonical = _load_jsonl(run_dir / "canonical.jsonl")
    transport = _load_jsonl(run_dir / "transport_runs.jsonl")
    authority = _load_jsonl(run_dir / "authority_runs.jsonl")
    noise = _load_jsonl(run_dir / "noise_runs.jsonl")
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    _verify_metadata_fingerprints(metadata, model_config_path)
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        manifest = [row for row in csv.DictReader(handle)
                    if row["split"] == config["stage1"]["split"]]
    corpus = {
        record["doc_id"]: record for record in _load_jsonl(corpus_path)
    }
    documents = {doc_id: record["abstract"] for doc_id, record in corpus.items()}
    integrity = validate_ac_complete(
        config, manifest, canonical, transport, authority, noise, metadata,
    )
    raw_runs = transport + authority + noise
    scored = score_runs(raw_runs, manifest, documents)
    for item, raw_run in zip(scored, raw_runs):
        item["repeat_index"] = int(raw_run.get("repeat_index", 0))
    gold_labels = {
        (row["split"], int(row["claim_id"])): normalize_label(row["label"])
        for row in manifest
    }
    for item in scored:
        item["gold_label"] = gold_labels[(item["split"], item["claim_id"])]
    conditions = {}
    for condition in [item["name"] for item in config["transport_conditions"]]:
        conditions[condition] = aggregate_records(_condition_scores(scored, condition))
    for condition in [item["name"] for item in config["authority_conditions"]]:
        conditions[condition] = aggregate_records(_condition_scores(scored, condition))
        conditions[f"{condition}__repeat"] = aggregate_records(
            _condition_scores(scored, condition, repeat_index=1)
        )
    by_label = {}
    for condition in [item["name"] for item in config["transport_conditions"]]:
        by_label[condition] = {
            label: aggregate_records([
                item for item in _condition_scores(scored, condition)
                if item["gold_label"] == label
            ])
            for label in ("SUPPORT", "REFUTE")
        }
    for condition in [item["name"] for item in config["authority_conditions"]]:
        by_label[condition] = {
            label: aggregate_records([
                item for item in _condition_scores(scored, condition)
                if item["gold_label"] == label
            ])
            for label in ("SUPPORT", "REFUTE")
        }
    schema_diagnostics = _canonical_ledger_schema(
        canonical, manifest, corpus, config["evidence_version"],
    )
    convertible_ids = schema_diagnostics["provenance_convertible_claim_ids"]
    conditional_contrasts = {
        "VT3_PROV_vs_VT2_NO_PROV": _paired_from_scores(
            scored, "VT3_PROV", "VT2_NO_PROV", claim_ids=convertible_ids,
        ),
    }
    for veto, advisory in (
        ("AUTH_PL_VETO", "AUTH_PL_ADV"),
        ("AUTH_NL_VETO", "AUTH_NL_ADV"),
    ):
        conditional_contrasts[f"{veto}_vs_{advisory}"] = _paired_from_scores(
            scored, veto, advisory, claim_ids=convertible_ids,
        )
    contrasts = {
        "VT3_PROV_vs_VT2_NO_PROV": _paired_from_scores(
            scored, "VT3_PROV", "VT2_NO_PROV",
        ),
    }
    secondary_transport_contrasts = {
        "VT1_CURRENT_LEDGER_vs_VT0_NATIVE": _paired_from_scores(
            scored, "VT1_CURRENT_LEDGER", "VT0_NATIVE",
        ),
        "VT2_NO_PROV_vs_VT1_CURRENT_LEDGER": _paired_from_scores(
            scored, "VT2_NO_PROV", "VT1_CURRENT_LEDGER",
        ),
        "VT4_RESTORED_vs_VT3_PROV": _paired_from_scores(
            scored, "VT4_RESTORED", "VT3_PROV",
        ),
        "VT4_RESTORED_vs_VT0_NATIVE": _paired_from_scores(
            scored, "VT4_RESTORED", "VT0_NATIVE",
        ),
    }
    for veto, advisory in (
        ("AUTH_PL_VETO", "AUTH_PL_ADV"),
        ("AUTH_NL_VETO", "AUTH_NL_ADV"),
    ):
        contrasts[f"{veto}_vs_{advisory}"] = _paired_from_scores(scored, veto, advisory)
    authority_ledger_contrasts = {
        "AUTH_PL_ADV_vs_AUTH_NL_ADV": _paired_from_scores(
            scored, "AUTH_PL_ADV", "AUTH_NL_ADV",
        ),
        "AUTH_PL_VETO_vs_AUTH_NL_VETO": _paired_from_scores(
            scored, "AUTH_PL_VETO", "AUTH_NL_VETO",
        ),
    }
    authority_interaction = {
        "difference_in_differences": (
            contrasts["AUTH_PL_VETO_vs_AUTH_PL_ADV"]["difference"]
            - contrasts["AUTH_NL_VETO_vs_AUTH_NL_ADV"]["difference"]
        ),
        "note": "Descriptive Stage 1 interaction; no confirmatory inference.",
    }

    recorded_calls = sum(len(record.get("calls", []))
                         for record in canonical + transport + authority + noise)
    unique_model_calls = (
        sum(len(record.get("calls", [])) for record in canonical)
        + sum(len(record.get("calls", [])) for record in transport
              if record["condition"] != "VT0_NATIVE")
        + sum(len(record.get("calls", [])) for record in authority)
        + sum(len(record.get("calls", [])) for record in noise)
    )
    canonical_tokens = sum(record.get("input_tokens", 0) + record.get("output_tokens", 0)
                           for record in canonical)
    transport_tokens = sum(record.get("input_tokens", 0) + record.get("output_tokens", 0)
                           for record in transport if record["condition"] != "VT0_NATIVE")
    authority_tokens = sum(record.get("input_tokens", 0) + record.get("output_tokens", 0)
                           for record in authority)
    noise_tokens = sum(record.get("input_tokens", 0) + record.get("output_tokens", 0)
                       for record in noise)
    summary = {
        "stage": stage,
        "decision": "REVIEW_STAGE1_BEFORE_STAGE2",
        "conditions": conditions,
        "by_label": by_label,
        "canonical_role_validity": _canonical_role_validity(canonical),
        "output_failures": _invalid_output_summary(transport + authority + noise),
        "contrasts": contrasts,
        "conditional_provenance_convertible_contrasts": conditional_contrasts,
        "secondary_transport_contrasts": secondary_transport_contrasts,
        "authority_ledger_contrasts": authority_ledger_contrasts,
        "authority_interaction": authority_interaction,
        "transport_failures": _transport_failure_summary(transport, config),
        "noise": _noise_summary(authority, noise, config),
        "integrity": integrity,
        "canonical_ledger_schema": schema_diagnostics,
        "call_counts": {
            "unique_model_calls": unique_model_calls,
            "recorded_calls_including_canonical_reuse": recorded_calls,
        },
        "cost_accounting": {
            "canonical_tokens": canonical_tokens,
            "transport_direct_tokens": transport_tokens,
            "authority_direct_tokens": authority_tokens,
            "noise_direct_tokens": noise_tokens,
            "total_unique_tokens": canonical_tokens + transport_tokens
                                   + authority_tokens + noise_tokens,
            "note": "Condition tables report direct tokens; shared canonical and VT3 costs are not allocated.",
        },
        "fingerprints": {
            **{key: metadata.get(key) for key in (
                "protocol_sha256", "prompts_sha256", "runner_sha256",
                "model", "model_digest", "model_config_sha256", "endpoint",
            )},
            "scorer_sha256": _sha256_file(Path(__file__)),
        },
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(run_dir / "ac_scores.csv", scored)
    (run_dir / "stage1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (run_dir / "integrity_checks.json").write_text(
        json.dumps(integrity, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    _write_report(run_dir / "stage1_report.md", summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("stage1",), default="stage1")
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "results" / "ac_v1" / "stage1")
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "results" / "sample_manifest.csv")
    parser.add_argument("--corpus", type=Path,
                        default=ROOT / "data" / "scifact" / "data" / "corpus.jsonl")
    parser.add_argument("--model-config", type=Path,
                        default=ROOT / "configs" / "ac_model.yaml")
    args = parser.parse_args()
    score_stage(args.stage, args.run_dir, args.manifest, args.corpus,
                args.model_config)
    print("Scored Stage 1; Stage 2 remains unauthorized")


if __name__ == "__main__":
    main()
