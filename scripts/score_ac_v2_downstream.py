import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml

from scripts.ac_v2 import (
    ROOT,
    V2_CONFIG_PATH,
    load_v2_protocol,
    validate_worker_output,
    verify_v2_protocol,
)
from scripts.run_ac import (
    AUTHORITY_ARMS,
    TRANSPORT_VIEWS,
    _native_payload,
    canonical_digest,
    load_ac_config,
    select_noise_claims,
    transport_payload,
)
from scripts.run_ac_v2_downstream import (
    DOWNSTREAM_PROTOCOL_PATH,
    _authority_input_digest,
    _provenance_for,
    _read_jsonl,
    _sha256_file,
    _stable_digest,
    ensure_downstream_authorized,
    load_downstream_protocol,
)
from scripts.score_ac import (
    _canonical_ledger_schema,
    _canonical_role_validity,
    _condition_scores,
    _noise_summary,
    _paired_from_scores,
    _transport_failure_summary,
    _write_csv,
)
from scripts.score_pilot import aggregate_records, normalize_label, score_runs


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


def _v2_output_failure_summary(records: list[dict]) -> dict:
    result = {}
    for record in records:
        condition = record["condition"]
        if int(record.get("repeat_index", 0)):
            condition = f"{condition}__repeat"
        item = result.setdefault(condition, {
            "n": 0,
            "valid_records": 0,
            "invalid_records": 0,
            "dependency_blocked_records": 0,
            "transport_request_failures": 0,
            "model_output_invalid_records": 0,
            "other_no_call_records": 0,
            "recorded_calls": 0,
            "errors": {},
        })
        valid = bool(record.get("json_valid"))
        calls = record.get("calls", [])
        error = record.get("error")
        dependency_blocked = (
            not valid and not calls and isinstance(error, str)
            and error.startswith("Canonical")
        )
        request_failure = (
            not valid and bool(calls)
            and all(call.get("content") is None and call.get("parsed") is None
                    and call.get("error") for call in calls)
        )
        item["n"] += 1
        item["valid_records"] += valid
        item["invalid_records"] += not valid
        item["dependency_blocked_records"] += dependency_blocked
        item["transport_request_failures"] += request_failure
        item["model_output_invalid_records"] += (
            not valid and bool(calls) and not request_failure
        )
        item["other_no_call_records"] += (
            not valid and not calls and not dependency_blocked
        )
        item["recorded_calls"] += len(calls)
        if error:
            item["errors"][error] = item["errors"].get(error, 0) + 1
    return result


def _check_tokens(record: dict) -> None:
    calls = record.get("calls", [])
    input_tokens = sum(int(call.get("input_tokens", 0)) for call in calls)
    output_tokens = sum(int(call.get("output_tokens", 0)) for call in calls)
    if record.get("input_tokens") != input_tokens or record.get("output_tokens") != output_tokens:
        raise ValueError(f"Token accounting mismatch for {_key(record)}")
    if record.get("cost") != input_tokens + output_tokens:
        raise ValueError(f"Cost accounting mismatch for {_key(record)}")
    if bool(record.get("retryable")) != any(bool(call.get("retryable")) for call in calls):
        raise ValueError(f"Retryability mismatch for {_key(record)}")


def _check_call(record: dict, prompts: dict, authority: bool = False) -> None:
    calls = record.get("calls", [])
    if record.get("json_valid"):
        if len(calls) != 1:
            raise ValueError(f"Valid record must have one role call: {_key(record)}")
    elif calls:
        if len(calls) != 1 or record.get("final") is not None:
            raise ValueError(f"Invalid model output was not preserved: {_key(record)}")
    else:
        if not isinstance(record.get("error"), str) or not record["error"].startswith(
            "Canonical"
        ):
            raise ValueError(f"No-call record is not dependency-blocked: {_key(record)}")
        return
    call = calls[0]
    if call.get("role") != record["condition"] or call.get("format") != "json":
        raise ValueError(f"Role or decode format mismatch for {_key(record)}")
    if authority:
        expected_prompt = prompts[
            "finalizer_veto" if AUTHORITY_ARMS[record["condition"]][1] == "veto"
            else "finalizer_advisory"
        ]
    else:
        expected_prompt = prompts["verifier"]
    messages = call.get("messages", [])
    if len(messages) != 2 or messages[0] != {
        "role": "system", "content": expected_prompt,
    }:
        raise ValueError(f"Frozen role prompt mismatch for {_key(record)}")
    if record.get("json_valid") and call.get("parsed") is None:
        raise ValueError(f"Valid record lacks parsed output for {_key(record)}")


def validate_v2_downstream(config: dict, samples: list[dict], canonical: list[dict],
                           transport: list[dict], authority: list[dict],
                           noise: list[dict], metadata: dict, documents: dict,
                           protocol: dict, downstream: dict,
                           prompts: dict) -> dict:
    ensure_downstream_authorized(protocol, downstream)
    claim_ids = {int(sample["claim_id"]) for sample in samples}
    if len(samples) != config["stage1"]["expected_claims"] or len(claim_ids) != len(samples):
        raise ValueError("Manifest does not match the frozen Stage 1 claim set")
    if len(canonical) != len(claim_ids):
        raise ValueError("Canonical records do not match the expected claim set")
    canonical_by_id = {int(record["claim_id"]): record for record in canonical}
    if set(canonical_by_id) != claim_ids:
        raise ValueError("Canonical records do not match the manifest claim set")
    _require_keys(transport, {
        (item["name"], claim_id)
        for item in config["transport_conditions"] for claim_id in claim_ids
    }, "Transport")
    _require_keys(authority, {
        (item["name"], claim_id, 0)
        for item in config["authority_conditions"] for claim_id in claim_ids
    }, "Authority", include_repeat=True)
    noise_ids = set(select_noise_claims(
        sorted(claim_ids), config["stage1"]["noise_claim_count"],
        config["stage1"]["noise_seed"],
    ))
    _require_keys(noise, {
        (item["name"], claim_id, 1)
        for item in config["authority_conditions"] for claim_id in noise_ids
    }, "Noise", include_repeat=True)

    if metadata.get("stage") != "v2_downstream" or metadata.get("stage2_authorized") is not False:
        raise ValueError("Run metadata does not describe an authorized v2 downstream run")
    if metadata.get("authorization") != downstream:
        raise ValueError("Run metadata authorization differs from the sidecar")
    expected_counts = {
        "canonical": len(claim_ids),
        "transport": len(config["transport_conditions"]) * len(claim_ids),
        "authority": len(config["authority_conditions"]) * len(claim_ids),
        "noise": len(config["authority_conditions"]) * len(noise_ids),
    }
    if metadata.get("counts") != expected_counts:
        raise ValueError("Run metadata counts do not match validated records")
    fingerprints = {
        "model": metadata.get("model"),
        "model_digest": metadata.get("model_digest"),
        "protocol_sha256": _sha256_file(V2_CONFIG_PATH),
        "downstream_protocol_sha256": _stable_digest(downstream),
        "prompts_sha256": protocol["prompts_sha256"],
        "runner_sha256": _sha256_file(ROOT / "scripts" / "run_ac_v2_downstream.py"),
    }
    samples_by_id = {int(sample["claim_id"]): sample for sample in samples}
    for record in canonical:
        claim_id = int(record["claim_id"])
        sample = samples_by_id[claim_id]
        for key in ("model", "model_digest", "protocol_sha256", "prompts_sha256"):
            if record.get(key) != fingerprints[key]:
                raise ValueError(f"Canonical fingerprint mismatch for claim {claim_id}: {key}")
        validation = validate_worker_output(record.get("worker"), sample, documents, protocol)
        if record.get("validation") != validation:
            raise ValueError(f"Canonical validation cannot be reproduced for claim {claim_id}")
        if record.get("canonical_sha256") != canonical_digest(record):
            raise ValueError(f"Canonical digest mismatch for claim {claim_id}")
        if record.get("native_verifier_sha256") != _stable_digest(record.get("native_verifier")):
            raise ValueError(f"Native verifier digest mismatch for claim {claim_id}")

    for record in transport + authority + noise:
        for key, value in fingerprints.items():
            if record.get(key) != value:
                raise ValueError(f"Dependent fingerprint mismatch for {_key(record)}: {key}")
        canonical_record = canonical_by_id[int(record["claim_id"])]
        if record.get("canonical_sha256") != canonical_digest(canonical_record):
            raise ValueError(f"Dependent record is stale relative to canonical input: {_key(record)}")
        _check_tokens(record)

    transport_by_key = {_key(record): record for record in transport}
    for record in transport:
        condition = record["condition"]
        if condition == "VT0_NATIVE":
            if record.get("calls") or record.get("cost") != 0:
                raise ValueError("VT0 must reuse native verification with zero new call cost")
            if record.get("final") != canonical_by_id[int(record["claim_id"])].get(
                "native_verifier"
            ):
                raise ValueError("VT0 does not reuse the canonical native verifier")
        else:
            _check_call(record, prompts)
            if record.get("calls"):
                claim_id = int(record["claim_id"])
                canonical_record = canonical_by_id[claim_id]
                provenance = _provenance_for(
                    canonical_record, samples_by_id[claim_id], documents, protocol,
                )
                if provenance is None:
                    raise ValueError(f"Transport call used an unavailable ledger: {_key(record)}")
                expected_payload = transport_payload(
                    samples_by_id[claim_id], documents, TRANSPORT_VIEWS[condition],
                    canonical_record["worker"], provenance,
                )
                expected_content = json.dumps(expected_payload, ensure_ascii=False)
                if record["calls"][0]["messages"][1]["content"] != expected_content:
                    raise ValueError(f"Transport payload mismatch: {_key(record)}")
                if record.get("json_valid") and record.get("final") != record["calls"][0]["parsed"]:
                    raise ValueError(f"Transport final output was altered: {_key(record)}")

    verifier_condition = config["authority_verifier_condition"]
    original_authority = {_key(record): record for record in authority}
    repeated_authority = {_key(record, include_repeat=True): record for record in noise}
    for record in authority + noise:
        claim_id = int(record["claim_id"])
        canonical_record = canonical_by_id[claim_id]
        verifier_record = transport_by_key[(verifier_condition, claim_id)]
        verifier = verifier_record.get("final")
        if record.get("verifier_sha256") != _stable_digest(verifier):
            raise ValueError(f"Authority record is stale relative to VT3 verifier: {_key(record)}")
        if record.get("authority_input_sha256") != _authority_input_digest(
            canonical_record, verifier_record
        ):
            raise ValueError(f"Authority input digest mismatch: {_key(record)}")
        _check_call(record, prompts, authority=True)
        if record.get("calls"):
            provenance = _provenance_for(
                canonical_record, samples_by_id[claim_id], documents, protocol,
            )
            if provenance is None or not isinstance(verifier, dict):
                raise ValueError(f"Authority call used unavailable inputs: {_key(record)}")
            worker_view = {
                key: value for key, value in canonical_record["worker"].items()
                if key != "ledger"
            }
            expected_payload = _native_payload(samples_by_id[claim_id], documents)
            expected_payload.update({"worker": worker_view, "verifier": verifier})
            if AUTHORITY_ARMS[record["condition"]][0]:
                expected_payload["ledger"] = provenance
            expected_content = json.dumps(expected_payload, ensure_ascii=False)
            if record["calls"][0]["messages"][1]["content"] != expected_content:
                raise ValueError(f"Authority payload mismatch: {_key(record)}")
        if record.get("json_valid"):
            payload = json.loads(record["calls"][0]["messages"][1]["content"])
            ledger_visible = AUTHORITY_ARMS[record["condition"]][0]
            if ("ledger" in payload) != ledger_visible or "ledger" in payload["worker"]:
                raise ValueError(f"Authority ledger visibility mismatch: {_key(record)}")
            raw = record["calls"][0]["parsed"]
            authority_mode = AUTHORITY_ARMS[record["condition"]][1]
            must_veto = authority_mode == "veto" and verifier.get("approved") is False and (
                raw["verdict"] != verifier["verdict"]
                or raw["citations"] != verifier["citations"]
            )
            if must_veto:
                expected = {
                    "verdict": verifier["verdict"],
                    "citations": verifier["citations"],
                    "rationale": verifier["rationale"],
                }
                if record.get("final") != expected or record.get("veto_applied") is not True:
                    raise ValueError(f"Veto was not enforced for {_key(record)}")
            elif record.get("final") != raw or record.get("veto_applied") is not False:
                raise ValueError(f"Unexpected authority override for {_key(record)}")
    for condition, claim_id, _ in repeated_authority:
        original = original_authority[(condition, claim_id)]
        repeated = repeated_authority[(condition, claim_id, 1)]
        if original["calls"] != repeated["calls"]:
            if [call.get("messages") for call in original["calls"]] != [
                call.get("messages") for call in repeated["calls"]
            ]:
                raise ValueError(f"Repeat changed frozen inputs for {(condition, claim_id)}")
        if int(original.get("repeat_index", 0)) != 0:
            raise ValueError("Primary authority rows contain a nonzero repeat index")

    actual_valid = {
        "canonical": sum(record["validation"]["fully_convertible"] for record in canonical),
        "transport": sum(bool(record.get("json_valid")) for record in transport),
        "authority": sum(bool(record.get("json_valid")) for record in authority),
        "noise": sum(bool(record.get("json_valid")) for record in noise),
    }
    if metadata.get("valid_json") != actual_valid:
        raise ValueError("Run metadata valid-output counts do not match validated records")
    retryable = {
        label: sum(bool(record.get("retryable")) for record in records)
        for label, records in (
            ("canonical", canonical), ("transport", transport),
            ("authority", authority), ("noise", noise),
        )
    }
    if metadata.get("retryable_remaining") != retryable or any(retryable.values()):
        raise ValueError("Retryable transport failures remain")
    new_calls = sum(
        len(record.get("calls", [])) for record in transport + authority + noise
        if record["condition"] != "VT0_NATIVE"
    )
    if metadata.get("new_downstream_model_calls") != new_calls:
        raise ValueError("Run metadata new-call count does not match validated records")
    return {
        "complete": True,
        "expected_counts": expected_counts,
        "actual_valid_outputs": actual_valid,
        "retryable_remaining": retryable,
        "new_downstream_model_calls": new_calls,
        "noise_claim_ids": sorted(noise_ids),
        "canonical_reuse_verified": True,
        "dependent_input_hashes_verified": True,
        "repeat_isolation_verified": True,
        "veto_enforcement_verified": True,
        "blind_prompt_contract_verified": True,
    }


def build_v2_downstream_summary(config: dict, samples: list[dict],
                                canonical: list[dict], transport: list[dict],
                                authority: list[dict], noise: list[dict],
                                metadata: dict, documents: dict, protocol: dict,
                                downstream: dict, prompts: dict) -> dict:
    integrity = validate_v2_downstream(
        config, samples, canonical, transport, authority, noise, metadata,
        documents, protocol, downstream, prompts,
    )
    raw_runs = transport + authority + noise
    scored = score_runs(
        raw_runs, samples,
        {doc_id: document["abstract"] for doc_id, document in documents.items()},
    )
    for item, raw_run in zip(scored, raw_runs):
        item["repeat_index"] = int(raw_run.get("repeat_index", 0))
    gold_labels = {
        (row["split"], int(row["claim_id"])): normalize_label(row["label"])
        for row in samples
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
    def by_label_for(condition):
        return {
            label: aggregate_records([
                item for item in _condition_scores(scored, condition)
                if item["gold_label"] == label
            ]) if any(item["gold_label"] == label
                      for item in _condition_scores(scored, condition)) else None
            for label in ("SUPPORT", "REFUTE")
        }

    by_label = {}
    for condition in [item["name"] for item in config["transport_conditions"]]:
        by_label[condition] = by_label_for(condition)
    for condition in [item["name"] for item in config["authority_conditions"]]:
        by_label[condition] = by_label_for(condition)
    schema_diagnostics = _canonical_ledger_schema(
        canonical, samples, documents, protocol["evidence_version"],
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
    canonical_tokens = sum(
        record.get("input_tokens", 0) + record.get("output_tokens", 0)
        for record in canonical
    )
    transport_tokens = sum(
        record.get("input_tokens", 0) + record.get("output_tokens", 0)
        for record in transport if record["condition"] != "VT0_NATIVE"
    )
    authority_tokens = sum(
        record.get("input_tokens", 0) + record.get("output_tokens", 0)
        for record in authority
    )
    noise_tokens = sum(
        record.get("input_tokens", 0) + record.get("output_tokens", 0)
        for record in noise
    )
    return {
        "stage": "v2_downstream",
        "decision": "REVIEW_V2_DOWNSTREAM_BEFORE_STAGE2",
        "stage2_authorized": False,
        "conditions": conditions,
        "by_label": by_label,
        "canonical_role_validity": _canonical_role_validity(canonical),
        "output_failures": _v2_output_failure_summary(transport + authority + noise),
        "contrasts": contrasts,
        "conditional_provenance_convertible_contrasts": conditional_contrasts,
        "secondary_transport_contrasts": secondary_transport_contrasts,
        "authority_ledger_contrasts": authority_ledger_contrasts,
        "authority_interaction": {
            "difference_in_differences": (
                contrasts["AUTH_PL_VETO_vs_AUTH_PL_ADV"]["difference"]
                - contrasts["AUTH_NL_VETO_vs_AUTH_NL_ADV"]["difference"]
            ),
            "note": "Descriptive v2 downstream interaction; no confirmatory inference.",
        },
        "transport_failures": _transport_failure_summary(transport, config),
        "noise": _noise_summary(authority, noise, config),
        "integrity": integrity,
        "canonical_ledger_schema": schema_diagnostics,
        "call_counts": {
            "new_downstream_model_calls": integrity["new_downstream_model_calls"],
            "canonical_pilot_model_calls": sum(len(record.get("calls", []))
                                              for record in canonical),
            "scoring_model_calls": 0,
        },
        "cost_accounting": {
            "canonical_pilot_tokens_reused": canonical_tokens,
            "transport_direct_tokens": transport_tokens,
            "authority_direct_tokens": authority_tokens,
            "noise_direct_tokens": noise_tokens,
            "new_downstream_tokens": transport_tokens + authority_tokens + noise_tokens,
            "total_unique_tokens": canonical_tokens + transport_tokens
                                   + authority_tokens + noise_tokens,
            "note": "VT0 reuses native verification with zero new tokens; shared costs are not allocated.",
        },
        "fingerprints": {
            **{key: metadata.get(key) for key in (
                "model", "model_digest", "protocol_sha256",
                "downstream_protocol_sha256", "prompts_sha256", "runner_sha256",
            )},
            "model_config_sha256": metadata.get("model_config_sha256"),
            "endpoint": metadata.get("endpoint"),
            "scorer_sha256": _sha256_file(Path(__file__)),
        },
        "model_calls": 0,
    }


def _write_report(path: Path, summary: dict) -> None:
    lines = [
        "# A+C v2 Downstream Mechanism Report",
        "",
        f"Decision: **{summary['decision']}**",
        "",
        "Stage 2 remains unauthorized. Exact McNemar p-values are unadjusted; "
        "the 60-claim v2 downstream analysis is exploratory.",
        "Primary denominators include dependency-blocked claims; repeat rows are excluded.",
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
    lines.extend(["", "## Primary contrasts", ""])
    for name, contrast in summary["contrasts"].items():
        lines.append(
            f"- {name}: n={contrast['n']}, treatment={contrast['treatment_successes']}, "
            f"control={contrast['control_successes']}, difference={contrast['difference']:.4f}, "
            f"exact p={contrast['p_value']:.4f}."
        )
    lines.extend(["", "## Conditional provenance-convertible contrasts", "",
                  "Diagnostic only; primary contrasts retain all 60 claims."])
    for name, contrast in summary["conditional_provenance_convertible_contrasts"].items():
        if contrast["n"] == 0:
            lines.append(f"- {name}: n=0; not estimable.")
        else:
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
        f"- Descriptive difference-in-differences: "
        f"{summary['authority_interaction']['difference_in_differences']:.4f}."
    )
    lines.extend(["", "## Verdict transport failures relative to VT0", ""])
    for condition, failures in summary["transport_failures"].items():
        lines.append(
            f"- {condition}: {failures['verdict_transport_failures']}/{failures['n']} "
            f"({failures['verdict_transport_failure_rate']:.4f})."
        )
    lines.extend(["", "## Repeat noise", ""])
    for condition, noise in summary["noise"].items():
        lines.append(
            f"- {condition}: valid pairs {noise['valid_pairs']}/{noise['n']}; "
            f"verdict disagreement {noise['verdict_disagreements']}/{noise['n']} "
            f"({noise['verdict_disagreement_rate']:.4f}); citation disagreement "
            f"{noise['citation_disagreements']}/{noise['n']}."
        )
    lines.extend(["", "## Integrity and accounting", ""])
    for key, value in summary["integrity"].items():
        lines.append(f"- {key}: {value}.")
    lines.append(
        f"- New downstream model calls: {summary['call_counts']['new_downstream_model_calls']}."
    )
    lines.append(
        f"- New downstream tokens: {summary['cost_accounting']['new_downstream_tokens']}."
    )
    lines.append("- Invalid-record classification:")
    for condition, failures in summary["output_failures"].items():
        lines.append(
            f"  - {condition}: invalid={failures['invalid_records']}, "
            f"dependency-blocked={failures['dependency_blocked_records']}, "
            f"transport-request-failed={failures['transport_request_failures']}, "
            f"model-output-invalid={failures['model_output_invalid_records']}, "
            f"other-no-call={failures['other_no_call_records']}."
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _verify_metadata(metadata: dict, model_config_path: Path,
                     protocol: dict, downstream: dict) -> None:
    expected = {
        "protocol_sha256": _sha256_file(V2_CONFIG_PATH),
        "prompts_sha256": protocol["prompts_sha256"],
        "runner_sha256": _sha256_file(ROOT / "scripts" / "run_ac_v2_downstream.py"),
        "model_config_sha256": _sha256_file(model_config_path),
        "downstream_protocol_sha256": _stable_digest(downstream),
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"v2 downstream metadata fingerprint mismatch: {key}")
    runtime = json.loads((ROOT / "results" / "runtime_fingerprint.json").read_text(
        encoding="utf-8",
    ))
    if (metadata.get("model") != runtime["model"]["tag"]
            or metadata.get("model_digest") != runtime["model"]["digest"]):
        raise ValueError("v2 downstream does not use the frozen pilot backbone")
    original = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
    used = yaml.safe_load(model_config_path.read_text(encoding="utf-8"))
    if ({key: value for key, value in used.items() if key != "url"}
            != {key: value for key, value in original.items() if key != "url"}):
        raise ValueError("v2 downstream generation parameters differ from the frozen pilot")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path,
                        default=ROOT / "results" / "ac_v2" / "downstream")
    parser.add_argument("--canonical", type=Path,
                        default=ROOT / "results" / "ac_v2" / "pilot" / "canonical.jsonl")
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "results" / "sample_manifest.csv")
    parser.add_argument("--corpus", type=Path,
                        default=ROOT / "data" / "scifact" / "data" / "corpus.jsonl")
    parser.add_argument("--model-config", type=Path,
                        default=ROOT / "configs" / "ac_model.yaml")
    parser.add_argument("--downstream-protocol", type=Path,
                        default=DOWNSTREAM_PROTOCOL_PATH)
    args = parser.parse_args(argv)
    protocol = load_v2_protocol()
    verify_v2_protocol(protocol)
    downstream = load_downstream_protocol(args.downstream_protocol)
    ensure_downstream_authorized(protocol, downstream)
    config = load_ac_config()
    with args.manifest.open(encoding="utf-8", newline="") as handle:
        samples = [row for row in csv.DictReader(handle)
                   if row["split"] == config["stage1"]["split"]]
    documents = {
        int(record["doc_id"]): record for record in _read_jsonl(args.corpus)
    }
    canonical = _read_jsonl(args.canonical)
    transport = _read_jsonl(args.run_dir / "transport_runs.jsonl")
    authority = _read_jsonl(args.run_dir / "authority_runs.jsonl")
    noise = _read_jsonl(args.run_dir / "noise_runs.jsonl")
    metadata = json.loads((args.run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    _verify_metadata(metadata, args.model_config, protocol, downstream)
    prompts = json.loads((ROOT / protocol["prompts_path"]).read_text(encoding="utf-8"))
    summary = build_v2_downstream_summary(
        config, samples, canonical, transport, authority, noise, metadata,
        documents, protocol, downstream, prompts,
    )
    scored = score_runs(
        transport + authority + noise, samples,
        {doc_id: document["abstract"] for doc_id, document in documents.items()},
    )
    for item, raw in zip(scored, transport + authority + noise):
        item["repeat_index"] = int(raw.get("repeat_index", 0))
        item["gold_label"] = normalize_label(next(
            row["label"] for row in samples
            if row["split"] == item["split"] and int(row["claim_id"]) == item["claim_id"]
        ))
    _write_csv(args.run_dir / "ac_v2_scores.csv", scored)
    (args.run_dir / "downstream_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (args.run_dir / "integrity_checks.json").write_text(
        json.dumps(summary["integrity"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_report(args.run_dir / "downstream_report.md", summary)
    print(json.dumps({
        "decision": summary["decision"],
        "model_calls": summary["model_calls"],
        "stage2_authorized": summary["stage2_authorized"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
