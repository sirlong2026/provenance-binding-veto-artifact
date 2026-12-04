import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V2_CONFIG_PATH = ROOT / "configs" / "ac_v2_protocol.json"


def load_v2_protocol() -> dict:
    return json.loads(V2_CONFIG_PATH.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_v2_protocol(protocol: dict, root: Path = ROOT) -> None:
    for path_key, hash_key in (
        ("base_protocol", "base_protocol_sha256"),
        ("prompts_path", "prompts_sha256"),
        ("model_config_path", "model_config_sha256"),
    ):
        if path_key not in protocol:
            continue
        expected = protocol.get(hash_key)
        actual = _sha256_file(root / protocol[path_key])
        if actual != expected:
            raise ValueError(f"v2 fingerprint mismatch: {protocol[path_key]}")
    if protocol.get("silent_repairs") is not False:
        raise ValueError("v2 prohibits silent repairs")


def ensure_v2_authorized(protocol: dict, phase: str) -> None:
    if phase not in {"pilot", "downstream", "stage2"}:
        raise ValueError(f"Unknown v2 phase: {phase}")
    if protocol.get(phase, {}).get("authorized") is not True:
        raise ValueError(f"v2 {phase} model calls are not authorized")


def _allowed_doc_ids(sample: dict) -> set[int]:
    return {int(value) for value in sample["evidence_pool_ids"].split(",")}


def build_worker_schema(sample: dict, documents: dict, protocol: dict) -> dict:
    relation_values = protocol["worker_decode"]["relation_values"]
    status_values = protocol["worker_decode"]["verification_status_values"]
    additional = protocol["worker_decode"]["additional_properties"]
    ledger_branches = []
    citation_branches = []
    for doc_id in sorted(_allowed_doc_ids(sample)):
        abstract = documents[doc_id]["abstract"]
        quotes = [sentence for sentence in abstract if isinstance(sentence, str) and sentence]
        if quotes:
            citation_branches.append({
                "type": "object",
                "properties": {
                    "doc_id": {"const": doc_id},
                    "quote": {"enum": quotes},
                },
                "required": ["doc_id", "quote"],
                "additionalProperties": additional,
            })
        for sentence_index, quote in enumerate(abstract):
            if not isinstance(quote, str) or not quote:
                continue
            ledger_branches.append({
                "type": "object",
                "properties": {
                    "evidence_id": {"const": f"{doc_id}:{sentence_index}"},
                    "quote": {"const": quote},
                    "relation": {"enum": relation_values},
                    "verification_status": {"enum": status_values},
                },
                "required": [
                    "evidence_id", "quote", "relation", "verification_status",
                ],
                "additionalProperties": additional,
            })

    ledger_schema = {"type": "array"}
    if ledger_branches:
        ledger_schema["items"] = {"oneOf": ledger_branches}
    else:
        ledger_schema["maxItems"] = 0
    citation_schema = {"type": "array"}
    if citation_branches:
        citation_schema["items"] = {"oneOf": citation_branches}
    else:
        citation_schema["maxItems"] = 0
    return {
        "type": "object",
        "properties": {
            "ledger": ledger_schema,
            "verdict": {"type": "string", "enum": ["SUPPORT", "REFUTE", "ABSTAIN"]},
            "citations": citation_schema,
            "rationale": {"type": "string"},
        },
        "required": ["ledger", "verdict", "citations", "rationale"],
        "additionalProperties": additional,
    }


def build_worker_chat_request(model_config: dict, messages: list[dict],
                              schema: dict) -> dict:
    return {
        "model": model_config["model"],
        "messages": messages,
        "stream": False,
        "format": schema,
        "options": {
            "temperature": model_config["temperature"],
            "seed": model_config["seed"],
            "num_predict": model_config["num_predict"],
            "num_ctx": model_config["num_ctx"],
        },
    }


def validate_worker_output(worker, sample: dict, documents: dict,
                           protocol: dict) -> dict:
    errors = []
    schema_valid = True
    ledger_convertible = True
    citation_quote_exact = True
    ledger_entry_count = 0
    ledger_quote_exact_count = 0
    citation_count = 0
    citation_quote_exact_count = 0
    if not isinstance(worker, dict):
        return {
            "schema_valid": False,
            "fully_convertible": False,
            "nonempty_ledger": False,
            "ledger_entry_count": 0,
            "ledger_quote_exact_count": 0,
            "citation_count": 0,
            "citation_quote_exact_count": 0,
            "errors": ["worker output must be an object"],
        }

    expected_keys = {"ledger", "verdict", "citations", "rationale"}
    if set(worker) != expected_keys:
        schema_valid = False
        errors.append("worker output fields do not match the v2 schema")
    if worker.get("verdict") not in {"SUPPORT", "REFUTE", "ABSTAIN"}:
        schema_valid = False
        errors.append("worker verdict is invalid")
    if not isinstance(worker.get("rationale"), str):
        schema_valid = False
        errors.append("worker rationale must be a string")

    allowed_doc_ids = _allowed_doc_ids(sample)
    relation_values = set(protocol["worker_decode"]["relation_values"])
    status_values = set(protocol["worker_decode"]["verification_status_values"])
    ledger = worker.get("ledger")
    if not isinstance(ledger, list):
        schema_valid = False
        ledger_convertible = False
        errors.append("worker ledger must be an array")
    else:
        for index, entry in enumerate(ledger):
            ledger_entry_count += 1
            entry_valid = True
            if not isinstance(entry, dict):
                schema_valid = False
                ledger_convertible = False
                errors.append(f"ledger entry {index} must be an object")
                continue
            if set(entry) != {
                "evidence_id", "quote", "relation", "verification_status",
            }:
                schema_valid = False
                entry_valid = False
                errors.append(f"ledger entry {index} fields do not match the v2 schema")
            evidence_id = entry.get("evidence_id")
            match = re.fullmatch(r"([0-9]+):([0-9]+)", evidence_id) \
                if isinstance(evidence_id, str) else None
            if match is None:
                schema_valid = False
                entry_valid = False
                errors.append(f"ledger entry {index} has an invalid evidence_id")
            else:
                doc_id = int(match.group(1))
                sentence_index = int(match.group(2))
                if evidence_id != f"{doc_id}:{sentence_index}":
                    schema_valid = False
                    entry_valid = False
                    errors.append(f"ledger entry {index} evidence_id is not canonical")
                if doc_id not in allowed_doc_ids or doc_id not in documents:
                    schema_valid = False
                    entry_valid = False
                    errors.append(f"ledger entry {index} doc_id is outside the evidence pool")
                else:
                    abstract = documents[doc_id]["abstract"]
                    if sentence_index >= len(abstract):
                        schema_valid = False
                        entry_valid = False
                        errors.append(f"ledger entry {index} sentence_index is out of bounds")
                    elif entry.get("quote") != abstract[sentence_index]:
                        schema_valid = False
                        entry_valid = False
                        errors.append(f"ledger quote at entry {index} is not the exact source sentence")
                    else:
                        ledger_quote_exact_count += 1
            if entry.get("relation") not in relation_values:
                schema_valid = False
                entry_valid = False
                errors.append(f"ledger entry {index} relation is invalid")
            if entry.get("verification_status") not in status_values:
                schema_valid = False
                entry_valid = False
                errors.append(f"ledger entry {index} verification_status is invalid")
            if not entry_valid:
                ledger_convertible = False

    citations = worker.get("citations")
    if not isinstance(citations, list):
        schema_valid = False
        citation_quote_exact = False
        errors.append("worker citations must be an array")
    else:
        for index, citation in enumerate(citations):
            citation_count += 1
            citation_valid = True
            if not isinstance(citation, dict):
                schema_valid = False
                citation_quote_exact = False
                errors.append(f"citation {index} must be an object")
                continue
            if set(citation) != {"doc_id", "quote"}:
                schema_valid = False
                citation_valid = False
                errors.append(f"citation {index} fields do not match the v2 schema")
            doc_id = citation.get("doc_id")
            if type(doc_id) is not int or doc_id not in allowed_doc_ids or doc_id not in documents:
                schema_valid = False
                citation_valid = False
                errors.append(f"citation {index} doc_id is outside the evidence pool")
            elif citation.get("quote") not in documents[doc_id]["abstract"]:
                schema_valid = False
                citation_valid = False
                citation_quote_exact = False
                errors.append(f"citation quote at index {index} is not an exact source sentence")
            else:
                citation_quote_exact_count += 1
            if not citation_valid:
                citation_quote_exact = False

    return {
        "schema_valid": schema_valid,
        "fully_convertible": schema_valid and ledger_convertible and citation_quote_exact,
        "nonempty_ledger": isinstance(ledger, list) and bool(ledger),
        "ledger_entry_count": ledger_entry_count,
        "ledger_quote_exact_count": ledger_quote_exact_count,
        "citation_count": citation_count,
        "citation_quote_exact_count": citation_quote_exact_count,
        "errors": errors,
    }


def _rate(numerator: int, denominator: int, empty: float = 0.0) -> float:
    return numerator / denominator if denominator else empty


def evaluate_v2_gate(validations: list[dict], protocol: dict,
                     retryable_count: int = 0) -> dict:
    count = len(validations)
    ledger_entries = sum(item["ledger_entry_count"] for item in validations)
    citations = sum(item["citation_count"] for item in validations)
    metrics = {
        "n_claims": count,
        "schema_valid_rate": _rate(
            sum(bool(item["schema_valid"]) for item in validations), count,
        ),
        "fully_convertible_rate": _rate(
            sum(bool(item["fully_convertible"]) for item in validations), count,
        ),
        "nonempty_ledger_rate": _rate(
            sum(bool(item["nonempty_ledger"]) for item in validations), count,
        ),
        "ledger_quote_exact_rate": _rate(
            sum(item["ledger_quote_exact_count"] for item in validations),
            ledger_entries, empty=1.0,
        ),
        "citation_quote_exact_rate": _rate(
            sum(item["citation_quote_exact_count"] for item in validations),
            citations, empty=1.0,
        ),
        "retryable_failure_rate": _rate(retryable_count, count),
    }
    gate = protocol["gate"]
    checks = {
        "expected_claim_count": count == protocol["pilot"]["expected_claims"],
        "schema_valid_rate": metrics["schema_valid_rate"] >= gate["min_schema_valid_rate"],
        "fully_convertible_rate": (
            metrics["fully_convertible_rate"] >= gate["min_fully_convertible_rate"]
        ),
        "nonempty_ledger_rate": (
            metrics["nonempty_ledger_rate"] >= gate["min_nonempty_ledger_rate"]
        ),
        "ledger_quote_exact_rate": (
            metrics["ledger_quote_exact_rate"]
            >= gate["required_accepted_ledger_quote_exact_rate"]
        ),
        "citation_quote_exact_rate": (
            metrics["citation_quote_exact_rate"]
            >= gate["required_accepted_citation_quote_exact_rate"]
        ),
        "retryable_failure_rate": (
            metrics["retryable_failure_rate"] <= gate["max_retryable_failure_rate"]
        ),
    }
    passed = all(checks.values())
    return {
        "metrics": metrics,
        "checks": checks,
        "passed": passed,
        "decision": gate["decision_on_pass" if passed else "decision_on_fail"],
        "model_calls": 0,
    }
