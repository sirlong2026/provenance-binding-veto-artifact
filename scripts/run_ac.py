import argparse
import hashlib
import json
import random
from pathlib import Path

import yaml

from scripts.run_pilot import (
    ROOT,
    OllamaClient,
    _call,
    _evidence_text,
    _load_documents,
    _load_samples,
    _model_digest,
    _require_fields,
)


AC_CONFIG_PATH = ROOT / "configs" / "ac_protocol.json"
AC_PROMPT_PATH = ROOT / "configs" / "ac_prompts.json"
TRANSPORT_VIEWS = {
    "VT0_NATIVE": "native",
    "VT1_CURRENT_LEDGER": "current_ledger",
    "VT2_NO_PROV": "no_prov",
    "VT3_PROV": "prov",
    "VT4_RESTORED": "restored",
}
AUTHORITY_ARMS = {
    "AUTH_NL_ADV": (False, "advisory"),
    "AUTH_NL_VETO": (False, "veto"),
    "AUTH_PL_ADV": (True, "advisory"),
    "AUTH_PL_VETO": (True, "veto"),
}


def load_ac_config() -> dict:
    return json.loads(AC_CONFIG_PATH.read_text(encoding="utf-8"))


def load_ac_prompts() -> dict:
    return json.loads(AC_PROMPT_PATH.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_digest(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_digest(record: dict) -> str:
    return _stable_digest({
        "worker": record.get("worker"),
        "native_verifier": record.get("native_verifier"),
        "calls": record.get("calls", []),
    })


def ensure_stage_authorized(stage: str, authorize_stage2: bool, config: dict) -> None:
    if stage == "stage1":
        if not config["stage1"]["authorized"]:
            raise ValueError("Stage 1 is not authorized")
        return
    if stage == "stage2":
        if not authorize_stage2 or not config["stage2"]["authorized"]:
            raise ValueError("Stage 2 requires explicit authorization in the protocol and CLI")
        return
    raise ValueError(f"Unknown stage: {stage}")


def build_provenance_ledger(ledger: list, documents: dict,
                            evidence_version: str,
                            allowed_doc_ids: set[int] | None = None) -> list[dict]:
    if not isinstance(ledger, list):
        raise ValueError("worker ledger must be an array")
    provenance = []
    for entry in ledger:
        if not isinstance(entry, dict):
            raise ValueError("worker ledger entries must be objects")
        evidence_id = entry.get("evidence_id")
        if not isinstance(evidence_id, str) or ":" not in evidence_id:
            raise ValueError(f"Invalid evidence_id: {evidence_id!r}")
        doc_text, sentence_text = evidence_id.rsplit(":", 1)
        try:
            doc_id = int(doc_text)
            sentence_index = int(sentence_text)
        except ValueError as error:
            raise ValueError(f"Invalid evidence_id: {evidence_id!r}") from error
        if doc_id not in documents:
            raise ValueError(f"Unknown doc_id in evidence_id: {doc_id}")
        if allowed_doc_ids is not None and doc_id not in allowed_doc_ids:
            raise ValueError(f"doc_id {doc_id} is outside the frozen evidence pool")
        abstract = documents[doc_id]["abstract"]
        if sentence_index < 0 or sentence_index >= len(abstract):
            raise ValueError(f"Invalid sentence_index in evidence_id: {evidence_id!r}")
        source = {"doc_id": doc_id, "abstract": abstract}
        provenance.append({
            "doc_id": doc_id,
            "sentence_index": sentence_index,
            "quote": entry.get("quote"),
            "relation": entry.get("relation"),
            "verification_status": entry.get("verification_status"),
            "source_sha256": hashlib.sha256(
                json.dumps(source, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "evidence_version": evidence_version,
        })
    return provenance


def build_no_prov_ledger(provenance: list[dict]) -> list[dict]:
    return [{
        "doc_id": entry["doc_id"],
        "quote": entry["quote"],
        "relation": entry["relation"],
        "verification_status": entry["verification_status"],
    } for entry in provenance]


def _native_payload(sample: dict, documents: dict) -> dict:
    return {
        "claim": sample["claim"],
        "evidence": _evidence_text(sample, documents),
    }


def transport_payload(sample: dict, documents: dict, view: str,
                      worker: dict, provenance: list[dict]) -> dict:
    if view == "native":
        return _native_payload(sample, documents)
    if view == "current_ledger":
        ledger = worker["ledger"]
    elif view == "no_prov":
        ledger = build_no_prov_ledger(provenance)
    elif view == "prov":
        ledger = provenance
    elif view == "restored":
        payload = _native_payload(sample, documents)
        payload["ledger"] = provenance
        return payload
    else:
        raise ValueError(f"Unknown transport view: {view}")
    return {
        "claim": sample["claim"],
        "evidence": json.dumps(ledger, ensure_ascii=False),
    }


def _record(condition: str, sample: dict, client, calls: list, final,
            json_valid: bool, error, canonical_hash: str) -> dict:
    input_tokens = sum(int(call.get("input_tokens", 0)) for call in calls)
    output_tokens = sum(int(call.get("output_tokens", 0)) for call in calls)
    return {
        "split": sample["split"],
        "condition": condition,
        "claim_id": int(sample["claim_id"]),
        "model": getattr(client, "model", "unknown"),
        "model_digest": getattr(client, "model_digest", None),
        "prompt_sha256": _sha256_file(AC_PROMPT_PATH),
        "protocol_sha256": _sha256_file(AC_CONFIG_PATH),
        "canonical_sha256": canonical_hash,
        "calls": calls,
        "final": final,
        "json_valid": json_valid,
        "retryable": any(bool(call.get("retryable")) for call in calls),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost": input_tokens + output_tokens,
        "error": error,
    }


def execute_transport_arm(condition: str, sample: dict, documents: dict, client,
                          canonical: dict, provenance: list[dict],
                          prompts: dict) -> dict:
    if condition not in TRANSPORT_VIEWS:
        raise ValueError(f"Unknown transport condition: {condition}")
    canonical_hash = canonical_digest(canonical)
    if condition == "VT0_NATIVE":
        call = next((item for item in canonical.get("calls", [])
                     if item.get("role") == "verifier_native"), None)
        final = canonical.get("native_verifier")
        if call is None or not isinstance(final, dict):
            return _record(condition, sample, client, [call] if call else [], None,
                           False, "Canonical native verifier unavailable", canonical_hash)
        return _record(condition, sample, client, [call], final, True,
                       None, canonical_hash)

    worker = canonical.get("worker")
    if not isinstance(worker, dict):
        return _record(condition, sample, client, [], None, False,
                       "Canonical worker unavailable", canonical_hash)
    calls = []
    final = None
    error = None
    try:
        payload = transport_payload(
            sample, documents, TRANSPORT_VIEWS[condition], worker, provenance,
        )
        final = _call(client, condition, prompts["verifier"],
                      json.dumps(payload, ensure_ascii=False), calls)
        _require_fields(final, ["approved", "verdict", "citations", "rationale"],
                        condition)
        if not isinstance(final["approved"], bool):
            raise ValueError(f"{condition} approved must be a boolean")
    except Exception as caught:
        error = str(caught)
        final = None
    return _record(condition, sample, client, calls, final, error is None,
                   error, canonical_hash)


def execute_authority_arm(condition: str, sample: dict, documents: dict, client,
                          canonical: dict, verifier: dict, provenance: list[dict],
                          prompts: dict) -> dict:
    if condition not in AUTHORITY_ARMS:
        raise ValueError(f"Unknown authority condition: {condition}")
    canonical_hash = canonical_digest(canonical)
    worker = canonical.get("worker")
    if not isinstance(worker, dict) or not isinstance(verifier, dict):
        return _record(condition, sample, client, [], None, False,
                       "Canonical worker or VT3 verifier unavailable", canonical_hash)
    ledger_visible, authority = AUTHORITY_ARMS[condition]
    worker_view = {key: value for key, value in worker.items() if key != "ledger"}
    payload = _native_payload(sample, documents)
    payload.update({"worker": worker_view, "verifier": verifier})
    if ledger_visible:
        payload["ledger"] = provenance
    system = prompts["finalizer_veto" if authority == "veto" else "finalizer_advisory"]
    calls = []
    final = None
    error = None
    try:
        final = _call(client, condition, system,
                      json.dumps(payload, ensure_ascii=False), calls)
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
    except Exception as caught:
        error = str(caught)
        final = None
    record = _record(condition, sample, client, calls, final, error is None,
                     error, canonical_hash)
    record["verifier_sha256"] = _stable_digest(verifier)
    return record


def select_noise_claims(claim_ids: list[int], count: int, seed: int) -> list[int]:
    if count < 0 or count > len(claim_ids):
        raise ValueError("Noise claim count is outside the available claim set")
    return sorted(random.Random(seed).sample(sorted(set(claim_ids)), count))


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


def _validate_fingerprint(record: dict, client, prompts: dict) -> None:
    if record.get("model") != getattr(client, "model", "unknown"):
        raise ValueError("Resume file uses a different model tag")
    if record.get("model_digest") != getattr(client, "model_digest", None):
        raise ValueError("Resume file uses a different model digest")
    if record.get("prompt_sha256") != _sha256_file(AC_PROMPT_PATH):
        raise ValueError("Resume file uses a different A+C prompt version")


def _execute_role(client, role, system, payload, previous_call):
    if isinstance(previous_call, dict) and isinstance(previous_call.get("parsed"), dict):
        return previous_call
    if (isinstance(previous_call, dict) and previous_call.get("error")
            and not previous_call.get("retryable")):
        return previous_call
    calls = []
    parsed = None
    try:
        parsed = _call(client, role, system, payload, calls)
    except Exception:
        pass
    return calls[0]


def execute_canonical_record(sample: dict, documents: dict, client, prompts: dict,
                             previous: dict | None = None) -> dict:
    previous_calls = {
        call.get("role"): call for call in (previous or {}).get("calls", [])
        if isinstance(call, dict)
    }
    payload = json.dumps(_native_payload(sample, documents), ensure_ascii=False)
    worker_call = _execute_role(
        client, "worker_initial", prompts["worker"], payload,
        previous_calls.get("worker_initial"),
    )
    verifier_call = _execute_role(
        client, "verifier_native", prompts["verifier"], payload,
        previous_calls.get("verifier_native"),
    )
    worker = worker_call.get("parsed") if isinstance(worker_call.get("parsed"), dict) else None
    verifier = (verifier_call.get("parsed")
                if isinstance(verifier_call.get("parsed"), dict) else None)
    errors = {}
    if worker is not None:
        try:
            _require_fields(worker, ["ledger", "verdict", "citations", "rationale"],
                            "worker_initial")
            if not isinstance(worker["ledger"], list):
                raise ValueError("worker_initial ledger must be an array")
        except Exception as caught:
            errors["worker_initial"] = str(caught)
            worker = None
    if verifier is not None:
        try:
            _require_fields(verifier, ["approved", "verdict", "citations", "rationale"],
                            "verifier_native")
            if not isinstance(verifier["approved"], bool):
                raise ValueError("verifier_native approved must be a boolean")
        except Exception as caught:
            errors["verifier_native"] = str(caught)
            verifier = None
    calls = [worker_call, verifier_call]
    record = {
        "split": sample["split"],
        "claim_id": int(sample["claim_id"]),
        "model": getattr(client, "model", "unknown"),
        "model_digest": getattr(client, "model_digest", None),
        "prompt_sha256": _sha256_file(AC_PROMPT_PATH),
        "protocol_sha256": _sha256_file(AC_CONFIG_PATH),
        "worker": worker,
        "native_verifier": verifier,
        "calls": calls,
        "errors": errors,
        "retryable": any(bool(call.get("retryable")) for call in calls),
        "input_tokens": sum(int(call.get("input_tokens", 0)) for call in calls),
        "output_tokens": sum(int(call.get("output_tokens", 0)) for call in calls),
    }
    record["cost"] = record["input_tokens"] + record["output_tokens"]
    record["canonical_sha256"] = canonical_digest(record)
    return record


def run_canonical_batch(samples: list[dict], documents: dict, client, prompts: dict,
                        output_path: Path, resume: bool = False) -> list[dict]:
    records = {}
    if resume:
        for record in _read_jsonl(output_path):
            _validate_fingerprint(record, client, prompts)
            key = int(record["claim_id"])
            if key in records:
                raise ValueError(f"Duplicate canonical resume record: {key}")
            records[key] = record
    ordered_keys = [int(sample["claim_id"]) for sample in samples]
    for sample in samples:
        claim_id = int(sample["claim_id"])
        previous = records.get(claim_id)
        if resume and previous and not previous.get("retryable"):
            continue
        record = execute_canonical_record(sample, documents, client, prompts, previous)
        records[claim_id] = record
        _write_jsonl(output_path, [records[key] for key in ordered_keys if key in records])
    return [records[key] for key in ordered_keys]


def _provenance_for(record: dict, documents: dict, evidence_version: str,
                    allowed_doc_ids: set[int]):
    worker = record.get("worker")
    if not isinstance(worker, dict):
        return None
    try:
        return build_provenance_ledger(
            worker["ledger"], documents, evidence_version,
            allowed_doc_ids=allowed_doc_ids,
        )
    except Exception:
        return None


def run_transport_batch(samples: list[dict], documents: dict, client, prompts: dict,
                        config: dict, canonical_records: list[dict], output_path: Path,
                        resume: bool = False) -> list[dict]:
    canonical = {int(record["claim_id"]): record for record in canonical_records}
    previous = {}
    if resume:
        for record in _read_jsonl(output_path):
            _validate_fingerprint(record, client, prompts)
            key = (record["condition"], int(record["claim_id"]))
            if key in previous:
                raise ValueError(f"Duplicate transport resume record: {key}")
            previous[key] = record
    records = {}
    order = [(item["name"], int(sample["claim_id"]))
             for item in config["transport_conditions"] for sample in samples]
    for condition, claim_id in order:
        sample = next(item for item in samples if int(item["claim_id"]) == claim_id)
        canonical_record = canonical[claim_id]
        current_digest = canonical_digest(canonical_record)
        old = previous.get((condition, claim_id))
        if resume and old and not old.get("retryable"):
            if old.get("canonical_sha256") != current_digest:
                raise ValueError("Canonical input changed after dependent transport record")
            records[(condition, claim_id)] = old
            continue
        provenance = _provenance_for(
            canonical_record, documents, config["evidence_version"],
            {int(value) for value in sample["evidence_pool_ids"].split(",")},
        )
        if condition != "VT0_NATIVE" and provenance is None:
            record = _record(condition, sample, client, [], None, False,
                             "Canonical ledger could not be converted to provenance",
                             current_digest)
        else:
            record = execute_transport_arm(
                condition, sample, documents, client, canonical_record,
                provenance or [], prompts,
            )
        records[(condition, claim_id)] = record
        _write_jsonl(output_path, [records[key] for key in order if key in records])
    return [records[key] for key in order]


def _authority_input_digest(canonical_record: dict, verifier_record: dict) -> str:
    return _stable_digest({
        "canonical": canonical_digest(canonical_record),
        "verifier": canonical_digest(verifier_record),
    })


def run_authority_batch(samples: list[dict], documents: dict, client, prompts: dict,
                        config: dict, canonical_records: list[dict],
                        transport_records: list[dict], output_path: Path,
                        claim_ids: list[int] | None = None, repeat_index: int = 0,
                        resume: bool = False) -> list[dict]:
    canonical = {int(record["claim_id"]): record for record in canonical_records}
    transport = {(record["condition"], int(record["claim_id"])): record
                 for record in transport_records}
    selected = set(claim_ids) if claim_ids is not None else None
    chosen_samples = [sample for sample in samples
                      if selected is None or int(sample["claim_id"]) in selected]
    previous = {}
    if resume:
        for record in _read_jsonl(output_path):
            _validate_fingerprint(record, client, prompts)
            key = (record["condition"], int(record["claim_id"]), repeat_index)
            if key in previous:
                raise ValueError(f"Duplicate authority resume record: {key}")
            previous[key] = record
    records = {}
    order = [(item["name"], int(sample["claim_id"]), repeat_index)
             for item in config["authority_conditions"] for sample in chosen_samples]
    verifier_condition = config["authority_verifier_condition"]
    for condition, claim_id, _ in order:
        sample = next(item for item in samples if int(item["claim_id"]) == claim_id)
        canonical_record = canonical[claim_id]
        verifier_record = transport[(verifier_condition, claim_id)]
        input_digest = _authority_input_digest(canonical_record, verifier_record)
        key = (condition, claim_id, repeat_index)
        old = previous.get(key)
        if resume and old and not old.get("retryable"):
            if old.get("canonical_sha256") != canonical_digest(canonical_record):
                raise ValueError("Canonical input changed after dependent authority record")
            if old.get("verifier_sha256") != _stable_digest(verifier_record.get("final")):
                raise ValueError("VT3 verifier changed after dependent authority record")
            records[key] = old
            continue
        provenance = _provenance_for(
            canonical_record, documents, config["evidence_version"],
            {int(value) for value in sample["evidence_pool_ids"].split(",")},
        )
        verifier = verifier_record.get("final")
        if provenance is None or not isinstance(verifier, dict):
            record = _record(condition, sample, client, [], None, False,
                             "Canonical ledger or VT3 verifier unavailable",
                             canonical_digest(canonical_record))
            record["verifier_sha256"] = _stable_digest(verifier)
        else:
            record = execute_authority_arm(
                condition, sample, documents, client, canonical_record,
                verifier, provenance, prompts,
            )
        record["repeat_index"] = repeat_index
        record["authority_input_sha256"] = input_digest
        records[key] = record
        _write_jsonl(output_path, [records[item] for item in order if item in records])
    return [records[key] for key in order]


def _write_metadata(output_dir: Path, stage: str, config: dict, client,
                    model_config: dict, model_config_path: Path,
                    canonical: list[dict], transport: list[dict],
                    authority: list[dict], noise: list[dict]) -> None:
    metadata = {
        "stage": stage,
        "protocol_sha256": _sha256_file(AC_CONFIG_PATH),
        "prompts_sha256": _sha256_file(AC_PROMPT_PATH),
        "runner_sha256": _sha256_file(Path(__file__)),
        "model": client.model,
        "model_digest": client.model_digest,
        "model_config": model_config,
        "model_config_sha256": _sha256_file(model_config_path),
        "endpoint": client.url,
        "counts": {
            "canonical": len(canonical),
            "transport": len(transport),
            "authority": len(authority),
            "noise": len(noise),
        },
        "valid_json": {
            "canonical": sum(bool(record.get("worker") and record.get("native_verifier"))
                             for record in canonical),
            "transport": sum(bool(record.get("json_valid")) for record in transport),
            "authority": sum(bool(record.get("json_valid")) for record in authority),
            "noise": sum(bool(record.get("json_valid")) for record in noise),
        },
        "retryable_remaining": {
            "canonical": sum(bool(record.get("retryable")) for record in canonical),
            "transport": sum(bool(record.get("retryable")) for record in transport),
            "authority": sum(bool(record.get("retryable")) for record in authority),
            "noise": sum(bool(record.get("retryable")) for record in noise),
        },
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8",
    )


def run_stage(stage: str, manifest_path: Path, corpus_path: Path,
              model_config_path: Path, output_root: Path, resume: bool,
              authorize_stage2: bool, limit: int | None = None) -> None:
    config = load_ac_config()
    ensure_stage_authorized(stage, authorize_stage2, config)
    prompts = load_ac_prompts()
    stage_config = config[stage]
    samples = _load_samples(manifest_path, stage_config["split"])
    if limit is not None:
        samples = samples[:limit]
    elif len(samples) != stage_config["expected_claims"]:
        raise ValueError(
            f"{stage} has {len(samples)} claims; expected {stage_config['expected_claims']}"
        )
    documents = _load_documents(corpus_path)
    model_config = yaml.safe_load(model_config_path.read_text(encoding="utf-8"))
    client = OllamaClient(**model_config)
    _model_digest(client)
    output_dir = output_root / stage
    output_dir.mkdir(parents=True, exist_ok=True)
    canonical_path = output_dir / "canonical.jsonl"
    transport_path = output_dir / "transport_runs.jsonl"
    authority_path = output_dir / "authority_runs.jsonl"
    noise_path = output_dir / "noise_runs.jsonl"

    canonical = run_canonical_batch(
        samples, documents, client, prompts, canonical_path, resume,
    )
    if any(record.get("retryable") for record in canonical):
        raise RuntimeError("Canonical transport failures remain; rerun with --resume")
    transport = run_transport_batch(
        samples, documents, client, prompts, config, canonical,
        transport_path, resume,
    )
    if any(record.get("retryable") for record in transport):
        raise RuntimeError("Transport failures remain; rerun with --resume")
    authority = run_authority_batch(
        samples, documents, client, prompts, config, canonical, transport,
        authority_path, resume=resume,
    )
    noise_count = min(stage_config["noise_claim_count"], len(samples))
    noise_ids = select_noise_claims(
        [int(sample["claim_id"]) for sample in samples],
        noise_count, stage_config["noise_seed"],
    )
    noise = run_authority_batch(
        samples, documents, client, prompts, config, canonical, transport,
        noise_path, claim_ids=noise_ids, repeat_index=1, resume=resume,
    )
    _write_metadata(output_dir, stage, config, client, model_config,
                    model_config_path, canonical, transport, authority, noise)
    print(f"Completed {stage}: {len(canonical)} canonical, {len(transport)} transport, "
          f"{len(authority)} authority, {len(noise)} noise records")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("stage1", "stage2"), default="stage1")
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "results" / "sample_manifest.csv")
    parser.add_argument("--corpus", type=Path,
                        default=ROOT / "data" / "scifact" / "data" / "corpus.jsonl")
    parser.add_argument("--model-config", type=Path,
                        default=ROOT / "configs" / "ac_model.yaml")
    parser.add_argument("--output-root", type=Path,
                        default=ROOT / "results" / "ac_v1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--authorize-stage2", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run_stage(
        args.stage, args.manifest, args.corpus, args.model_config,
        args.output_root, args.resume, args.authorize_stage2, args.limit,
    )


if __name__ == "__main__":
    main()
