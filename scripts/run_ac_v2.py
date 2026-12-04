import argparse
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

from scripts.ac_v2 import (
    ROOT,
    V2_CONFIG_PATH,
    build_worker_chat_request,
    build_worker_schema,
    ensure_v2_authorized,
    evaluate_v2_gate,
    load_v2_protocol,
    validate_worker_output,
    verify_v2_protocol,
)
from scripts.run_ac import _native_payload
from scripts.run_pilot import (
    OllamaClient,
    _load_documents,
    _load_samples,
    _model_digest,
    parse_json_content,
)


V1_CANONICAL_PATH = ROOT / "results" / "ac_v1" / "stage1" / "canonical.jsonl"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_digest(value) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ConstrainedOllamaClient(OllamaClient):
    def __init__(self, model_config: dict):
        super().__init__(
            model=model_config["model"],
            url=model_config["url"],
            num_predict=model_config["num_predict"],
            temperature=model_config["temperature"],
            seed=model_config["seed"],
            num_ctx=model_config["num_ctx"],
        )
        self.model_config = model_config

    def chat(self, messages, schema):
        body = json.dumps(
            build_worker_chat_request(self.model_config, messages, schema),
            ensure_ascii=False,
        ).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=body, headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=1800) as response:
            return json.loads(response.read().decode("utf-8"))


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


def _resume_fingerprint(record: dict, client, protocol: dict) -> None:
    expected = {
        "model": client.model,
        "model_digest": client.model_digest,
        "protocol_sha256": _sha256_file(V2_CONFIG_PATH),
        "prompts_sha256": protocol["prompts_sha256"],
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise ValueError(f"v2 resume fingerprint mismatch: {key}")


def execute_v2_record(sample: dict, documents: dict, client, prompts: dict,
                      protocol: dict, native_record: dict) -> dict:
    native_verifier = native_record.get("native_verifier")
    if not isinstance(native_verifier, dict):
        return {
            "split": sample["split"],
            "claim_id": int(sample["claim_id"]),
            "model": client.model,
            "model_digest": client.model_digest,
            "protocol_sha256": _sha256_file(V2_CONFIG_PATH),
            "prompts_sha256": protocol["prompts_sha256"],
            "worker": None,
            "native_verifier": None,
            "calls": [],
            "validation": validate_worker_output(
                None, sample, documents, protocol,
            ),
            "error": "v1 native verifier unavailable",
            "retryable": False,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0,
        }

    schema = build_worker_schema(sample, documents, protocol)
    messages = [
        {"role": "system", "content": prompts["worker"]},
        {"role": "user", "content": json.dumps(
            _native_payload(sample, documents), ensure_ascii=False,
        )},
    ]
    call = {
        "role": "worker_initial",
        "messages": messages,
        "schema_sha256": _stable_digest(schema),
        "format": "ollama_schema_object",
        "content": None,
        "parsed": None,
        "input_tokens": 0,
        "output_tokens": 0,
        "elapsed_seconds": 0.0,
        "error": None,
        "retryable": False,
    }
    worker = None
    error = None
    started = time.perf_counter()
    try:
        response = client.chat(messages, schema)
    except urllib.error.HTTPError as caught:
        call["elapsed_seconds"] = time.perf_counter() - started
        call["error"] = str(caught)
        error = str(caught)
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as caught:
        call["elapsed_seconds"] = time.perf_counter() - started
        call["error"] = str(caught)
        call["retryable"] = True
        error = str(caught)
    except Exception as caught:
        call["elapsed_seconds"] = time.perf_counter() - started
        call["error"] = str(caught)
        error = str(caught)
    else:
        call["elapsed_seconds"] = time.perf_counter() - started
        call["content"] = response.get("message", {}).get("content", "")
        call["input_tokens"] = int(response.get("prompt_eval_count", 0))
        call["output_tokens"] = int(response.get("eval_count", 0))
        try:
            worker = parse_json_content(call["content"])
            call["parsed"] = worker
        except (ValueError, TypeError, json.JSONDecodeError) as caught:
            error = f"Invalid JSON from worker_initial: {caught}"

    validation = validate_worker_output(worker, sample, documents, protocol)
    if error is None and not validation["fully_convertible"]:
        error = "worker validation failed: " + "; ".join(validation["errors"])
    record = {
        "split": sample["split"],
        "claim_id": int(sample["claim_id"]),
        "model": client.model,
        "model_digest": client.model_digest,
        "protocol_sha256": _sha256_file(V2_CONFIG_PATH),
        "prompts_sha256": protocol["prompts_sha256"],
        "worker": worker,
        "native_verifier": native_verifier,
        "native_verifier_sha256": _stable_digest(native_verifier),
        "calls": [call],
        "validation": validation,
        "error": error,
        "retryable": call["retryable"],
        "input_tokens": call["input_tokens"],
        "output_tokens": call["output_tokens"],
    }
    record["cost"] = record["input_tokens"] + record["output_tokens"]
    record["canonical_sha256"] = _stable_digest({
        "worker": record["worker"],
        "native_verifier": record["native_verifier"],
        "calls": record["calls"],
    })
    return record


def run_v2_pilot(samples: list[dict], documents: dict, client, prompts: dict,
                 protocol: dict, v1_canonical: dict[int, dict], output_path: Path,
                 resume: bool = False) -> list[dict]:
    ensure_v2_authorized(protocol, "pilot")
    previous = {}
    if resume:
        for record in _read_jsonl(output_path):
            _resume_fingerprint(record, client, protocol)
            claim_id = int(record["claim_id"])
            if claim_id in previous:
                raise ValueError(f"Duplicate v2 resume record: {claim_id}")
            native = v1_canonical.get(claim_id, {}).get("native_verifier")
            if record.get("native_verifier_sha256") != _stable_digest(native):
                raise ValueError(f"v1 native verifier changed for claim {claim_id}")
            previous[claim_id] = record

    ordered_keys = [int(sample["claim_id"]) for sample in samples]
    records = {}
    for sample in samples:
        claim_id = int(sample["claim_id"])
        old = previous.get(claim_id)
        if resume and old is not None and not old.get("retryable"):
            records[claim_id] = old
            continue
        record = execute_v2_record(
            sample, documents, client, prompts, protocol,
            v1_canonical.get(claim_id, {}),
        )
        records[claim_id] = record
        _write_jsonl(
            output_path, [records[key] for key in ordered_keys if key in records],
        )
    return [records[key] for key in ordered_keys]


def score_v2_pilot(records: list[dict], protocol: dict) -> dict:
    validations = [record["validation"] for record in records]
    return evaluate_v2_gate(
        validations, protocol,
        retryable_count=sum(bool(record.get("retryable")) for record in records),
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    protocol = load_v2_protocol()
    verify_v2_protocol(protocol)
    ensure_v2_authorized(protocol, "pilot")
    model_config = yaml.safe_load(
        (ROOT / protocol["model_config_path"]).read_text(encoding="utf-8"),
    )
    prompts = json.loads(
        (ROOT / protocol["prompts_path"]).read_text(encoding="utf-8"),
    )
    client = ConstrainedOllamaClient(model_config)
    _model_digest(client)
    samples = _load_samples(ROOT / "results" / "sample_manifest.csv", "pilot")
    documents = _load_documents(ROOT / "data" / "scifact" / "data" / "corpus.jsonl")
    v1_canonical = {
        int(record["claim_id"]): record for record in _read_jsonl(V1_CANONICAL_PATH)
    }
    output_dir = ROOT / protocol["pilot"]["output_dir"]
    records = run_v2_pilot(
        samples, documents, client, prompts, protocol, v1_canonical,
        output_dir / "canonical.jsonl", resume=args.resume,
    )
    gate = score_v2_pilot(records, protocol)
    _write_json(output_dir / "gate.json", gate)
    print(json.dumps({
        "records": len(records),
        "retryable": sum(bool(record.get("retryable")) for record in records),
        "decision": gate["decision"],
        "stage2_authorized": protocol["stage2"]["authorized"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
