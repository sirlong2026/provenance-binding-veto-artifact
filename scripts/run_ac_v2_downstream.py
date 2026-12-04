import argparse
import hashlib
import json
import time
import urllib.error
from pathlib import Path

import yaml

from scripts.ac_v2 import (
    ROOT,
    V2_CONFIG_PATH,
    ensure_v2_authorized,
    evaluate_v2_gate,
    load_v2_protocol,
    validate_worker_output,
    verify_v2_protocol,
)
from scripts.run_ac import (
    AUTHORITY_ARMS,
    TRANSPORT_VIEWS,
    _native_payload,
    build_provenance_ledger,
    canonical_digest,
    load_ac_config,
    select_noise_claims,
    transport_payload,
)
from scripts.run_pilot import (
    OllamaClient,
    _load_documents,
    _load_samples,
    _model_digest,
    _normalize_output,
    _require_fields,
    parse_json_content,
)


DOWNSTREAM_PROTOCOL_PATH = ROOT / "configs" / "ac_v2_downstream_authorization.json"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_digest(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    temporary.replace(path)


def load_downstream_protocol(path: Path = DOWNSTREAM_PROTOCOL_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_downstream_authorized(protocol: dict, downstream: dict) -> None:
    if downstream.get("authorized") is not True:
        raise ValueError("v2 downstream model calls are not authorized")
    if downstream.get("stage2_authorized") is not False:
        raise ValueError("Downstream authorization cannot authorize Stage 2")
    if downstream.get("base_protocol_sha256") != _sha256_file(V2_CONFIG_PATH):
        raise ValueError("Downstream authorization references a different v2 protocol")
    gate = downstream.get("pilot_gate", {})
    if gate.get("passed") is not True or gate.get("decision") != (
        "ELIGIBLE_FOR_EXPLICIT_DOWNSTREAM_APPROVAL"
    ):
        raise ValueError("Downstream authorization requires a passing v2 pilot Gate")
    ensure_v2_authorized(protocol, "pilot")


def verify_downstream_artifacts(downstream: dict, gate_path: Path,
                                canonical_path: Path) -> None:
    if downstream.get("pilot_gate_path_sha256") != _sha256_file(gate_path):
        raise ValueError("Downstream authorization references a different pilot Gate")
    if downstream.get("canonical_path_sha256") != _sha256_file(canonical_path):
        raise ValueError("Downstream authorization references different canonical input")


def _fingerprints(client, protocol: dict, downstream: dict) -> dict:
    return {
        "model": client.model,
        "model_digest": client.model_digest,
        "protocol_sha256": _sha256_file(V2_CONFIG_PATH),
        "downstream_protocol_sha256": _stable_digest(downstream),
        "prompts_sha256": protocol["prompts_sha256"],
        "runner_sha256": _sha256_file(Path(__file__)),
    }


def _resume_fingerprint(record: dict, client, protocol: dict, downstream: dict) -> None:
    for key, value in _fingerprints(client, protocol, downstream).items():
        if record.get(key) != value:
            raise ValueError(f"v2 downstream resume fingerprint mismatch: {key}")


def _provenance_for(canonical: dict, sample: dict, documents: dict,
                    protocol: dict) -> list[dict] | None:
    validation = validate_worker_output(
        canonical.get("worker"), sample, documents, protocol,
    )
    if not validation["fully_convertible"]:
        return None
    return build_provenance_ledger(
        canonical["worker"]["ledger"], documents, protocol["evidence_version"],
        allowed_doc_ids={int(value) for value in sample["evidence_pool_ids"].split(",")},
    )


def _call_role(client, role: str, system: str, payload: str, calls: list) -> dict:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": payload},
    ]
    call = {
        "role": role,
        "messages": messages,
        "format": "json",
        "content": None,
        "parsed": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "elapsed_seconds": 0.0,
        "error": None,
        "retryable": False,
    }
    calls.append(call)
    started = time.perf_counter()
    try:
        response = client.chat(messages)
    except urllib.error.HTTPError as caught:
        call["elapsed_seconds"] = time.perf_counter() - started
        call["error"] = str(caught)
        call["retryable"] = caught.code == 429 or caught.code >= 500
        raise
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as caught:
        call["elapsed_seconds"] = time.perf_counter() - started
        call["error"] = str(caught)
        call["retryable"] = True
        raise
    except Exception as caught:
        call["elapsed_seconds"] = time.perf_counter() - started
        call["error"] = str(caught)
        raise
    call["elapsed_seconds"] = time.perf_counter() - started
    call["content"] = response.get("message", {}).get("content", "")
    call["input_tokens"] = int(response.get("prompt_eval_count", 0))
    call["output_tokens"] = int(response.get("eval_count", 0))
    try:
        call["parsed"] = _normalize_output(parse_json_content(call["content"]))
    except (ValueError, TypeError, json.JSONDecodeError) as caught:
        call["error"] = f"Invalid JSON from {role}: {caught}"
        raise ValueError(call["error"]) from caught
    return call["parsed"]


def _record(condition: str, sample: dict, client, calls: list, final,
            json_valid: bool, error, canonical_hash: str, protocol: dict,
            downstream: dict, repeat_index: int = 0, **extra) -> dict:
    input_tokens = sum(int(call.get("input_tokens", 0)) for call in calls)
    output_tokens = sum(int(call.get("output_tokens", 0)) for call in calls)
    return {
        "split": sample["split"],
        "condition": condition,
        "claim_id": int(sample["claim_id"]),
        **_fingerprints(client, protocol, downstream),
        "canonical_sha256": canonical_hash,
        "repeat_index": repeat_index,
        "calls": calls,
        "final": final,
        "json_valid": json_valid,
        "retryable": any(bool(call.get("retryable")) for call in calls),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost": input_tokens + output_tokens,
        "error": error,
        **extra,
    }


def execute_v2_transport_arm(condition: str, sample: dict, documents: dict,
                             client, canonical: dict, provenance: list[dict],
                             prompts: dict, protocol: dict,
                             downstream: dict) -> dict:
    if condition not in TRANSPORT_VIEWS:
        raise ValueError(f"Unknown transport condition: {condition}")
    canonical_hash = canonical_digest(canonical)
    if condition == "VT0_NATIVE":
        final = canonical.get("native_verifier")
        if not isinstance(final, dict):
            return _record(
                condition, sample, client, [], None, False,
                "Canonical native verifier unavailable", canonical_hash,
                protocol, downstream,
            )
        return _record(
            condition, sample, client, [], final, True, None,
            canonical_hash, protocol, downstream,
        )
    if not isinstance(canonical.get("worker"), dict) or provenance is None:
        return _record(
            condition, sample, client, [], None, False,
            "Canonical ledger could not be converted to provenance",
            canonical_hash, protocol, downstream,
        )
    calls = []
    final = None
    error = None
    try:
        payload = transport_payload(
            sample, documents, TRANSPORT_VIEWS[condition],
            canonical["worker"], provenance,
        )
        final = _call_role(
            client, condition, prompts["verifier"],
            json.dumps(payload, ensure_ascii=False), calls,
        )
        _require_fields(
            final, ["approved", "verdict", "citations", "rationale"], condition,
        )
        if not isinstance(final["approved"], bool):
            raise ValueError(f"{condition} approved must be a boolean")
    except Exception as caught:
        error = str(caught)
        final = None
    return _record(
        condition, sample, client, calls, final, error is None, error,
        canonical_hash, protocol, downstream,
    )


def execute_v2_authority_arm(condition: str, sample: dict, documents: dict,
                             client, canonical: dict, verifier: dict,
                             provenance: list[dict], prompts: dict,
                             protocol: dict, downstream: dict) -> dict:
    if condition not in AUTHORITY_ARMS:
        raise ValueError(f"Unknown authority condition: {condition}")
    canonical_hash = canonical_digest(canonical)
    if not isinstance(canonical.get("worker"), dict) or not isinstance(verifier, dict):
        return _record(
            condition, sample, client, [], None, False,
            "Canonical worker or VT3 verifier unavailable", canonical_hash,
            protocol, downstream,
        )
    ledger_visible, authority = AUTHORITY_ARMS[condition]
    worker_view = {key: value for key, value in canonical["worker"].items()
                   if key != "ledger"}
    payload = _native_payload(sample, documents)
    payload.update({"worker": worker_view, "verifier": verifier})
    if ledger_visible:
        payload["ledger"] = provenance
    system = prompts["finalizer_veto" if authority == "veto" else "finalizer_advisory"]
    calls = []
    final = None
    veto_applied = False
    error = None
    try:
        final = _call_role(
            client, condition, system,
            json.dumps(payload, ensure_ascii=False), calls,
        )
        _require_fields(final, ["verdict", "citations", "rationale"], condition)
        if authority == "veto" and verifier.get("approved") is False and (
            final["verdict"] != verifier["verdict"]
            or final["citations"] != verifier["citations"]
        ):
            final = {
                "verdict": verifier["verdict"],
                "citations": verifier["citations"],
                "rationale": verifier["rationale"],
            }
            veto_applied = True
    except Exception as caught:
        error = str(caught)
        final = None
    return _record(
        condition, sample, client, calls, final, error is None, error,
        canonical_hash, protocol, downstream,
        veto_applied=veto_applied,
        verifier_approved=verifier.get("approved"),
        verifier_sha256=_stable_digest(verifier),
    )


def run_v2_transport_batch(samples: list[dict], documents: dict, client,
                           prompts: dict, protocol: dict, downstream: dict,
                           canonical_records: list[dict], output_path: Path,
                           resume: bool = False) -> list[dict]:
    ensure_downstream_authorized(protocol, downstream)
    canonical = {int(record["claim_id"]): record for record in canonical_records}
    samples_by_id = {int(sample["claim_id"]): sample for sample in samples}
    previous = {}
    if resume:
        for record in _read_jsonl(output_path):
            _resume_fingerprint(record, client, protocol, downstream)
            key = (record["condition"], int(record["claim_id"]))
            if key in previous:
                raise ValueError(f"Duplicate v2 transport resume record: {key}")
            previous[key] = record
    config = load_ac_config()
    order = [(item["name"], int(sample["claim_id"]))
             for item in config["transport_conditions"] for sample in samples]
    records = {}
    for condition, claim_id in order:
        sample = samples_by_id[claim_id]
        canonical_record = canonical[claim_id]
        current_digest = canonical_digest(canonical_record)
        old = previous.get((condition, claim_id))
        if resume and old is not None and not old.get("retryable"):
            if old.get("canonical_sha256") != current_digest:
                raise ValueError("Canonical input changed after dependent transport record")
            records[(condition, claim_id)] = old
            continue
        provenance = _provenance_for(canonical_record, sample, documents, protocol)
        record = execute_v2_transport_arm(
            condition, sample, documents, client, canonical_record,
            provenance, prompts, protocol, downstream,
        )
        records[(condition, claim_id)] = record
        _write_jsonl(output_path, [records[key] for key in order if key in records])
    return [records[key] for key in order]


def _authority_input_digest(canonical_record: dict, verifier_record: dict) -> str:
    return _stable_digest({
        "canonical": canonical_digest(canonical_record),
        "verifier": canonical_digest(verifier_record),
    })


def run_v2_authority_batch(samples: list[dict], documents: dict, client,
                           prompts: dict, protocol: dict, downstream: dict,
                           canonical_records: list[dict],
                           transport_records: list[dict], output_path: Path,
                           claim_ids: list[int] | None = None,
                           repeat_index: int = 0,
                           resume: bool = False) -> list[dict]:
    ensure_downstream_authorized(protocol, downstream)
    canonical = {int(record["claim_id"]): record for record in canonical_records}
    transport = {(record["condition"], int(record["claim_id"])): record
                 for record in transport_records}
    selected = set(claim_ids) if claim_ids is not None else None
    chosen_samples = [sample for sample in samples
                      if selected is None or int(sample["claim_id"]) in selected]
    samples_by_id = {int(sample["claim_id"]): sample for sample in samples}
    previous = {}
    if resume:
        for record in _read_jsonl(output_path):
            _resume_fingerprint(record, client, protocol, downstream)
            key = (record["condition"], int(record["claim_id"]), repeat_index)
            if key in previous:
                raise ValueError(f"Duplicate v2 authority resume record: {key}")
            if int(record.get("repeat_index", 0)) != repeat_index:
                raise ValueError("Repeat index changed in an authority resume file")
            previous[key] = record
    config = load_ac_config()
    order = [(item["name"], int(sample["claim_id"]), repeat_index)
             for item in config["authority_conditions"] for sample in chosen_samples]
    verifier_condition = config["authority_verifier_condition"]
    records = {}
    for condition, claim_id, _ in order:
        sample = samples_by_id[claim_id]
        canonical_record = canonical[claim_id]
        verifier_record = transport[(verifier_condition, claim_id)]
        verifier = verifier_record.get("final")
        input_digest = _authority_input_digest(canonical_record, verifier_record)
        key = (condition, claim_id, repeat_index)
        old = previous.get(key)
        if resume and old is not None and not old.get("retryable"):
            if old.get("canonical_sha256") != canonical_digest(canonical_record):
                raise ValueError("Canonical input changed after dependent authority record")
            if old.get("verifier_sha256") != _stable_digest(verifier):
                raise ValueError("VT3 verifier changed after dependent authority record")
            if old.get("authority_input_sha256") != input_digest:
                raise ValueError("Authority input changed after dependent authority record")
            records[key] = old
            continue
        provenance = _provenance_for(canonical_record, sample, documents, protocol)
        record = execute_v2_authority_arm(
            condition, sample, documents, client, canonical_record, verifier,
            provenance, prompts, protocol, downstream,
        )
        record["repeat_index"] = repeat_index
        record["authority_input_sha256"] = input_digest
        record["verifier_sha256"] = _stable_digest(verifier)
        record["verifier_approved"] = verifier.get("approved") if isinstance(verifier, dict) else None
        records[key] = record
        _write_jsonl(output_path, [records[item] for item in order if item in records])
    return [records[key] for key in order]


def write_v2_downstream_metadata(output_dir: Path, client, model_config: dict,
                                 model_config_path: Path, protocol: dict,
                                 downstream: dict, canonical: list[dict],
                                 transport: list[dict], authority: list[dict],
                                 noise: list[dict]) -> None:
    counts = {
        "canonical": len(canonical),
        "transport": len(transport),
        "authority": len(authority),
        "noise": len(noise),
    }
    valid = {
        "canonical": sum(record["validation"]["fully_convertible"] for record in canonical),
        "transport": sum(bool(record.get("json_valid")) for record in transport),
        "authority": sum(bool(record.get("json_valid")) for record in authority),
        "noise": sum(bool(record.get("json_valid")) for record in noise),
    }
    retryable = {
        label: sum(bool(record.get("retryable")) for record in records)
        for label, records in (
            ("canonical", canonical), ("transport", transport),
            ("authority", authority), ("noise", noise),
        )
    }
    new_calls = sum(
        len(record.get("calls", []))
        for record in transport + authority + noise
        if record["condition"] != "VT0_NATIVE"
    )
    metadata = {
        "stage": "v2_downstream",
        **_fingerprints(client, protocol, downstream),
        "model_config": model_config,
        "model_config_sha256": _sha256_file(model_config_path),
        "endpoint": client.url,
        "counts": counts,
        "valid_json": valid,
        "retryable_remaining": retryable,
        "new_downstream_model_calls": new_calls,
        "stage2_authorized": False,
        "authorization": downstream,
    }
    _write_json(output_dir / "run_metadata.json", metadata)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-downstream", action="store_true")
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "results" / "sample_manifest.csv")
    parser.add_argument("--corpus", type=Path,
                        default=ROOT / "data" / "scifact" / "data" / "corpus.jsonl")
    parser.add_argument("--model-config", type=Path,
                        default=ROOT / "configs" / "ac_model.yaml")
    parser.add_argument("--canonical", type=Path,
                        default=ROOT / "results" / "ac_v2" / "pilot" / "canonical.jsonl")
    parser.add_argument("--gate", type=Path,
                        default=ROOT / "results" / "ac_v2" / "pilot" / "gate.json")
    parser.add_argument("--downstream-protocol", type=Path,
                        default=DOWNSTREAM_PROTOCOL_PATH)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results" / "ac_v2" / "downstream")
    args = parser.parse_args(argv)

    protocol = load_v2_protocol()
    verify_v2_protocol(protocol)
    downstream = load_downstream_protocol(args.downstream_protocol)
    ensure_downstream_authorized(protocol, downstream)
    if not args.authorize_downstream:
        raise ValueError("Downstream execution also requires --authorize-downstream")
    verify_downstream_artifacts(downstream, args.gate, args.canonical)
    gate = json.loads(args.gate.read_text(encoding="utf-8"))
    if gate.get("passed") is not True or gate.get("decision") != (
        "ELIGIBLE_FOR_EXPLICIT_DOWNSTREAM_APPROVAL"
    ):
        raise ValueError("Saved pilot Gate does not authorize downstream execution")

    samples = _load_samples(args.manifest, protocol["pilot"]["split"])
    config = load_ac_config()
    if len(samples) != protocol["pilot"]["expected_claims"]:
        raise ValueError("Downstream requires the complete 60-claim pilot manifest")
    documents = _load_documents(args.corpus)
    model_config = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    canonical = _read_jsonl(args.canonical)
    canonical_by_id = {int(record["claim_id"]): record for record in canonical}
    if len(canonical_by_id) != len(canonical) or set(canonical_by_id) != {
        int(sample["claim_id"]) for sample in samples
    }:
        raise ValueError("Canonical input does not match the pilot manifest")
    for sample in samples:
        record = canonical_by_id[int(sample["claim_id"])]
        validation = validate_worker_output(
            record.get("worker"), sample, documents, protocol,
        )
        if record.get("validation") != validation:
            raise ValueError("Saved canonical validation cannot be reproduced")
        if record.get("canonical_sha256") != canonical_digest(record):
            raise ValueError("Canonical input digest mismatch")
        if record.get("native_verifier_sha256") != _stable_digest(
            record.get("native_verifier")
        ):
            raise ValueError("Canonical native verifier digest mismatch")
        if record.get("protocol_sha256") != _sha256_file(V2_CONFIG_PATH):
            raise ValueError("Canonical input fingerprint mismatch: protocol_sha256")
        if record.get("prompts_sha256") != protocol["prompts_sha256"]:
            raise ValueError("Canonical input fingerprint mismatch: prompts_sha256")
        if record.get("model") != model_config["model"]:
            raise ValueError("Canonical input fingerprint mismatch: model")
    recomputed_gate = evaluate_v2_gate(
        [record["validation"] for record in canonical], protocol,
        retryable_count=sum(bool(record.get("retryable")) for record in canonical),
    )
    if recomputed_gate["passed"] is not True or recomputed_gate != gate:
        raise ValueError("Saved pilot Gate does not match the canonical input")

    prompts = json.loads(
        (ROOT / protocol["prompts_path"]).read_text(encoding="utf-8"),
    )
    client = OllamaClient(**model_config)
    _model_digest(client)
    if any(record.get("model_digest") != client.model_digest for record in canonical):
        raise ValueError("Downstream model digest differs from the canonical pilot")

    transport = run_v2_transport_batch(
        samples, documents, client, prompts, protocol, downstream,
        canonical, args.output_dir / "transport_runs.jsonl", resume=args.resume,
    )
    if any(record.get("retryable") for record in transport):
        raise RuntimeError("Transport failures remain; rerun with --resume")
    authority = run_v2_authority_batch(
        samples, documents, client, prompts, protocol, downstream,
        canonical, transport, args.output_dir / "authority_runs.jsonl",
        resume=args.resume,
    )
    noise_ids = select_noise_claims(
        [int(sample["claim_id"]) for sample in samples],
        config["stage1"]["noise_claim_count"], config["stage1"]["noise_seed"],
    )
    noise = run_v2_authority_batch(
        samples, documents, client, prompts, protocol, downstream,
        canonical, transport, args.output_dir / "noise_runs.jsonl",
        claim_ids=noise_ids, repeat_index=1, resume=args.resume,
    )
    if any(record.get("retryable") for record in authority + noise):
        raise RuntimeError("Authority failures remain; rerun with --resume")
    write_v2_downstream_metadata(
        args.output_dir, client, model_config, args.model_config,
        protocol, downstream, canonical, transport, authority, noise,
    )
    print(json.dumps({
        "canonical": len(canonical),
        "transport": len(transport),
        "authority": len(authority),
        "noise": len(noise),
        "stage2_authorized": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
