import argparse
import csv
import hashlib
import json
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "configs" / "prompts.json"
PROMPT_CONFIG = json.loads(PROMPT_PATH.read_text(encoding="utf-8"))
PROMPT_SHA256 = hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()

WORKER_SYSTEM = PROMPT_CONFIG["worker"]
VERIFIER_SYSTEM = PROMPT_CONFIG["verifier"]
CRITIC_SYSTEM = PROMPT_CONFIG["critic"]
FINALIZER_SYSTEM = PROMPT_CONFIG["finalizer"]


def call_roles(condition: str) -> list[str]:
    if condition in {"A", "C"}:
        return ["worker_initial", "worker_restart"]
    if condition in {"B", "D"}:
        return ["worker_initial", "verifier", "finalizer"]
    if condition == "E":
        return ["worker_initial", "critic", "finalizer"]
    raise ValueError(f"Unknown condition: {condition}")


def parse_json_content(content: str) -> dict:
    value = content.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        value = "\n".join(lines).strip()
    parsed = json.loads(value)
    if not isinstance(parsed, dict):
        raise ValueError("JSON output must be an object")
    return parsed


def _evidence_text(sample, documents) -> str:
    blocks = []
    for doc_id in map(int, sample["evidence_pool_ids"].split(",")):
        document = documents[doc_id]
        sentences = "\n".join(
            f"{index}: {sentence}" for index, sentence in enumerate(document["abstract"])
        )
        blocks.append(f"[doc_id={doc_id}] {document.get('title', '')}\n{sentences}")
    return "\n\n".join(blocks)


def _payload(sample, documents, **extra) -> str:
    payload = {"claim": sample["claim"], "evidence": _evidence_text(sample, documents)}
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _require_fields(output, fields, role):
    missing = [field for field in fields if field not in output]
    if missing:
        raise ValueError(f"{role} output missing fields: {missing}")


def _normalize_output(output):
    normalized = dict(output)
    if "verdict" in normalized and isinstance(normalized["verdict"], str):
        normalized["verdict"] = normalized["verdict"].strip().upper()
    if isinstance(normalized.get("citations"), list):
        for citation in normalized["citations"]:
            if isinstance(citation, dict) and "doc_id" in citation:
                citation["doc_id"] = int(citation["doc_id"])
    return normalized


def _call(client, role, system, payload, calls):
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": payload}]
    call = {
        "role": role,
        "messages": messages,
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
    except Exception as error:
        call["elapsed_seconds"] = time.perf_counter() - started
        call["error"] = str(error)
        call["retryable"] = True
        raise
    call["elapsed_seconds"] = time.perf_counter() - started
    call["content"] = response.get("message", {}).get("content", "")
    call["input_tokens"] = int(response.get("prompt_eval_count", 0))
    call["output_tokens"] = int(response.get("eval_count", 0))
    try:
        call["parsed"] = _normalize_output(parse_json_content(call["content"]))
    except (ValueError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid JSON from {role}: {error}") from error
    return call["parsed"]


def execute_condition(condition, sample, documents, client) -> dict:
    calls = []
    final = None
    error = None
    json_valid = False
    try:
        worker = _call(client, "worker_initial", WORKER_SYSTEM,
                       _payload(sample, documents), calls)
        _require_fields(worker, ["ledger", "verdict", "citations", "rationale"],
                        "worker_initial")
        if not isinstance(worker["ledger"], list):
            raise ValueError("worker_initial ledger must be an array")
        if condition in {"A", "C"}:
            extra = {"ledger": worker["ledger"]} if condition == "C" else {}
            final = _call(client, "worker_restart", WORKER_SYSTEM,
                          _payload(sample, documents, **extra), calls)
            _require_fields(final, ["verdict", "citations", "rationale"],
                            "worker_restart")
        elif condition in {"B", "D"}:
            verifier = _call(client, "verifier", VERIFIER_SYSTEM,
                             _payload(sample, documents), calls)
            _require_fields(verifier, ["approved", "verdict", "citations", "rationale"],
                            "verifier")
            if not isinstance(verifier["approved"], bool):
                raise ValueError("verifier approved must be a boolean")
            extra = {"worker": worker, "verifier": verifier}
            if condition == "D":
                extra["ledger"] = worker["ledger"]
            final = _call(client, "finalizer", FINALIZER_SYSTEM,
                          _payload(sample, documents, **extra), calls)
            _require_fields(final, ["verdict", "citations", "rationale"], "finalizer")
            if verifier["approved"] is False and (
                final["verdict"] != verifier["verdict"]
                or final["citations"] != verifier["citations"]
            ):
                final = {
                    "verdict": verifier["verdict"],
                    "citations": verifier["citations"],
                    "rationale": verifier["rationale"],
                }
        else:
            critic = _call(client, "critic", CRITIC_SYSTEM,
                           _payload(sample, documents, worker=worker,
                                    ledger=worker["ledger"]), calls)
            _require_fields(critic, ["suggestions", "citation_issues",
                                     "recommended_verdict"], "critic")
            final = _call(client, "finalizer", FINALIZER_SYSTEM,
                          _payload(sample, documents, worker=worker, critic=critic,
                                   ledger=worker["ledger"]), calls)
            _require_fields(final, ["verdict", "citations", "rationale"], "finalizer")
        json_valid = True
    except Exception as caught:
        error = str(caught)

    input_tokens = sum(call["input_tokens"] for call in calls)
    output_tokens = sum(call["output_tokens"] for call in calls)
    return {
        "split": sample["split"],
        "condition": condition,
        "claim_id": int(sample["claim_id"]),
        "model": getattr(client, "model", "unknown"),
        "model_digest": getattr(client, "model_digest", None),
        "prompt_sha256": PROMPT_SHA256,
        "calls": calls,
        "final": final,
        "json_valid": json_valid,
        "retryable": any(call["retryable"] for call in calls),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost": input_tokens + output_tokens,
        "monetary_cost": 0.0,
        "elapsed_seconds": sum(call["elapsed_seconds"] for call in calls),
        "error": error,
    }


def _read_runs(path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_runs(path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def run_batch(samples, documents, client, conditions=("A", "B", "C", "D", "E"),
              output_path=ROOT / "results" / "pilot_runs.jsonl", resume=False) -> list[dict]:
    if not samples:
        raise ValueError("Cannot run an empty sample set")
    for condition in conditions:
        call_roles(condition)
    output_path = Path(output_path)
    records = {}
    if resume:
        for record in _read_runs(output_path):
            key = (record["condition"], int(record["claim_id"]))
            if key in records:
                raise ValueError(f"Duplicate resume record: {key}")
            records[key] = record

    for record in records.values():
        if record.get("prompt_sha256") != PROMPT_SHA256:
            raise ValueError("Resume file uses a different frozen prompt version")
        if record.get("model") != getattr(client, "model", "unknown"):
            raise ValueError("Resume file uses a different model tag")
        if record.get("model_digest") != getattr(client, "model_digest", None):
            raise ValueError("Resume file uses a different model digest")

    order = [(condition, int(sample["claim_id"]))
             for condition in conditions for sample in samples]
    for condition, claim_id in order:
        key = (condition, claim_id)
        previous = records.get(key)
        if resume and previous:
            if previous.get("json_valid") and not previous.get("error"):
                continue
            retryable = previous.get("retryable")
            if retryable is None:
                retryable = any(
                    isinstance(call, dict) and call.get("error")
                    for call in previous.get("calls", [])
                )
            if not retryable:
                continue
        sample = next(sample for sample in samples if int(sample["claim_id"]) == claim_id)
        records[key] = execute_condition(condition, sample, documents, client)
        ordered_keys = [key for key in order if key in records]
        ordered_keys += sorted(set(records) - set(ordered_keys))
        _write_runs(output_path, [records[item] for item in ordered_keys])
    ordered_keys = [key for key in order if key in records]
    ordered_keys += sorted(set(records) - set(ordered_keys))
    return [records[item] for item in ordered_keys]


def _load_samples(path, split) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row["split"] == split]


def _load_documents(path) -> dict:
    documents = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                document = json.loads(line)
                documents[int(document["doc_id"])] = document
    return documents


def _model_digest(client) -> None:
    url = client.url.rsplit("/", 1)[0] + "/tags"
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    match = next((model for model in payload.get("models", [])
                  if model.get("name") == client.model), None)
    if not match or not match.get("digest"):
        raise ValueError(f"Ollama did not return a digest for {client.model}")
    client.model_digest = match["digest"]


class OllamaClient:
    def __init__(self, model="qwen2.5:7b-instruct-q4_K_M",
                 url="http://127.0.0.1:11434/api/chat", num_predict=1024,
                 temperature=0, seed=20261126, num_ctx=8192):
        self.model = model
        self.url = url
        self.num_predict = num_predict
        self.temperature = temperature
        self.seed = seed
        self.num_ctx = num_ctx
        self.model_digest = None

    def chat(self, messages):
        body = json.dumps({
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.temperature,
                "seed": self.seed,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
        }).encode("utf-8")
        request = urllib.request.Request(
            self.url, data=body, headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=1800) as response:
            return json.loads(response.read().decode("utf-8"))


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "pilot", "full"), default="dev")
    parser.add_argument("--manifest", type=Path,
                        default=ROOT / "results" / "sample_manifest.csv")
    parser.add_argument("--corpus", type=Path,
                        default=ROOT / "data" / "scifact" / "data" / "corpus.jsonl")
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs" / "model.yaml")
    parser.add_argument("--conditions-config", type=Path,
                        default=ROOT / "configs" / "conditions.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    model_config = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    conditions_config = json.loads(args.conditions_config.read_text(encoding="utf-8"))
    conditions = args.conditions or conditions_config["order"]
    samples = _load_samples(args.manifest, args.split)
    if args.limit is not None:
        samples = samples[:args.limit]
    documents = _load_documents(args.corpus)
    client = OllamaClient(**model_config)
    _model_digest(client)
    output = args.output or ROOT / "results" / f"{args.split}_runs.jsonl"
    records = run_batch(samples, documents, client, conditions, output, args.resume)
    valid = sum(record["json_valid"] for record in records)
    print(f"Completed {len(records)} runs; valid JSON: {valid}; output: {output}")


if __name__ == "__main__":
    main()
