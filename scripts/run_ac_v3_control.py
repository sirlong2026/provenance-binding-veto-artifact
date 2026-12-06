"""Run the post hoc control arm AUTH_PL_ADV_NODRAFT and its runtime bridge.

The advisory finalizer arms (AUTH_NL_ADV 40/60, AUTH_PL_ADV 41/60) sit above the
VT3 verifier (33/60), but they add a finalizer call that also sees the worker
draft, so the frozen study cannot tell an extra call from draft access. This arm
removes that confound: it is AUTH_PL_ADV with the worker draft withheld.

Two phases, both gated on configs/ac_v3_control_authorization.json:

  bridge   Replays the 20 frozen AUTH_PL_ADV finalizer calls of the repeat
           control set with the frozen prompt and payload. The frozen runs used
           Ollama 0.40.18 and this server may be a later build, so agreement
           with the frozen verdict and citations is checked before anything new
           runs. A failed bridge stops the control arm.
  control  58 new finalizer calls; claims 179 and 971 stay dependency-blocked as
           in every authority arm. The payload is the AUTH_PL_ADV payload
           without its "worker" key. The system prompt is the frozen advisory
           finalizer prompt with the reference to the worker output removed.

Nothing under results/ac_v2 is written. The frozen prompts, protocol, runner,
and run records are read only.

Usage:
  python -m scripts.run_ac_v3_control --phase bridge --authorize-control
  python -m scripts.run_ac_v3_control --phase control --authorize-control
Add --resume to redo only records whose last attempt failed in transport. Before
a resume the record file is copied aside, so the repeated call stays on record.
"""
import argparse
import json
import urllib.request
from pathlib import Path

import yaml

from scripts.ac_v2 import (
    ROOT,
    V2_CONFIG_PATH,
    load_v2_protocol,
    verify_v2_protocol,
)
from scripts.run_ac import (
    _native_payload,
    canonical_digest,
    load_ac_config,
    load_ac_prompts,
    select_noise_claims,
)
from scripts.run_ac_v2_downstream import (
    _authority_input_digest,
    _call_role,
    _provenance_for,
    _read_jsonl,
    _record,
    _sha256_file,
    _stable_digest,
    _write_json,
    _write_jsonl,
    ensure_downstream_authorized,
    execute_v2_authority_arm,
    load_downstream_protocol,
    verify_downstream_artifacts,
)
from scripts.run_pilot import (
    OllamaClient,
    _load_documents,
    _load_samples,
    _model_digest,
    _require_fields,
)

CONTROL_PATH = ROOT / "configs" / "ac_v3_control_authorization.json"
CONTROL_PROMPTS_PATH = ROOT / "configs" / "ac_v3_control_prompts.json"
OUTPUT_DIR = ROOT / "results" / "ac_v3_control"

CONTROL_CONDITION = "AUTH_PL_ADV_NODRAFT"
PARENT_CONDITION = "AUTH_PL_ADV"
PROMPT_KEY = "finalizer_advisory_nodraft"
WITHHELD_KEY = "worker"
FROZEN_PHRASE = "one input alongside the worker output and evidence ledger"
CONTROL_PHRASE = "one input alongside the evidence ledger"
BRIDGE_RULE = (
    "For every replayed claim the request must equal the frozen request, the "
    "output must be valid, and verdict and citations must equal the frozen output."
)
# What a resumed record, the bridge result, and the control run must agree on.
# The hash of this file is deliberately not among them: the bridge speaks about
# the runtime, not about the code that later assembles the control request.
AGREEMENT_KEYS = (
    "model", "model_digest", "protocol_sha256", "downstream_protocol_sha256",
    "prompts_sha256", "control_protocol_sha256", "control_prompts_sha256",
    "ollama_version",
)


def load_control_authorization(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_control_prompts() -> dict:
    return json.loads(CONTROL_PROMPTS_PATH.read_text(encoding="utf-8"))


def verify_control_authorization(control: dict, prompts: dict, downstream: dict,
                                 control_prompts: dict) -> None:
    if control.get("authorized") is not True:
        raise ValueError("v3 control model calls are not authorized")
    if control.get("stage2_authorized") is not False:
        raise ValueError("Control authorization cannot authorize Stage 2")
    if control.get("post_hoc") is not True:
        raise ValueError("The control arm must be recorded as post hoc")
    base = control["base"]
    for key, name in (
        ("v2_protocol_sha256", "v2_protocol"),
        ("frozen_prompts_sha256", "frozen_prompts"),
        ("model_config_sha256", "model_config"),
        ("frozen_runner_sha256", "frozen_runner"),
        ("frozen_canonical_sha256", "frozen_canonical"),
        ("frozen_transport_runs_sha256", "frozen_transport_runs"),
        ("frozen_authority_runs_sha256", "frozen_authority_runs"),
    ):
        if base.get(key) != _sha256_file(ROOT / base[name]):
            raise ValueError(f"Control authorization references a different file: {name}")
    if base.get("downstream_content_digest") != _stable_digest(downstream):
        raise ValueError("Control authorization references a different downstream authorization")
    if control.get("control_prompts_sha256") != _sha256_file(CONTROL_PROMPTS_PATH):
        raise ValueError("Control authorization references different control prompts")
    frozen_prompt = prompts["finalizer_advisory"]
    if frozen_prompt.count(FROZEN_PHRASE) != 1:
        raise ValueError("Frozen advisory finalizer prompt does not match the derivation")
    if control_prompts.get(PROMPT_KEY) != frozen_prompt.replace(FROZEN_PHRASE, CONTROL_PHRASE):
        raise ValueError("Control prompt is not the frozen prompt without the worker reference")


def control_payload(sample: dict, documents: dict, verifier: dict,
                    provenance: list[dict]) -> dict:
    """The AUTH_PL_ADV payload with its worker draft removed."""
    payload = _native_payload(sample, documents)
    payload.update({"verifier": verifier, "ledger": provenance})
    return payload


def execute_control_arm(sample: dict, documents: dict, client, canonical: dict,
                        verifier, provenance: list[dict], control_prompts: dict,
                        protocol: dict, downstream: dict, control: dict) -> dict:
    canonical_hash = canonical_digest(canonical)
    if not isinstance(canonical.get("worker"), dict) or not isinstance(verifier, dict):
        return _control_record(
            CONTROL_CONDITION, sample, client, [], None, False,
            "Canonical worker or VT3 verifier unavailable", canonical_hash,
            protocol, downstream, control, veto_applied=False,
        )
    payload = control_payload(sample, documents, verifier, provenance)
    calls = []
    final = None
    error = None
    try:
        final = _call_role(
            client, CONTROL_CONDITION, control_prompts[PROMPT_KEY],
            json.dumps(payload, ensure_ascii=False), calls,
        )
        _require_fields(final, ["verdict", "citations", "rationale"], CONTROL_CONDITION)
    except Exception as caught:
        error = str(caught)
        final = None
    return _control_record(
        CONTROL_CONDITION, sample, client, calls, final, error is None, error,
        canonical_hash, protocol, downstream, control, veto_applied=False,
    )


def _control_record(condition, sample, client, calls, final, json_valid, error,
                    canonical_hash, protocol, downstream, control, **extra) -> dict:
    # The frozen runner supplies the call wrapper and the parent fingerprints;
    # this file decides what goes into the request.
    record = _record(
        condition, sample, client, calls, final, json_valid, error,
        canonical_hash, protocol, downstream, **extra,
    )
    record["parent_runner_sha256"] = record["runner_sha256"]
    record["runner_sha256"] = _sha256_file(Path(__file__))
    record["control_protocol_sha256"] = _sha256_file(
        Path(control.get("control_path_resolved", CONTROL_PATH))
    )
    record["control_prompts_sha256"] = control["control_prompts_sha256"]
    return record


def compare_with_frozen(record: dict, frozen: dict) -> dict:
    """Field-level agreement between a replayed call and its frozen record."""
    new_final = record.get("final") if isinstance(record.get("final"), dict) else {}
    old_final = frozen.get("final") if isinstance(frozen.get("final"), dict) else {}
    new_call = (record.get("calls") or [{}])[0]
    old_call = (frozen.get("calls") or [{}])[0]
    return {
        "same_input": bool(new_call) and bool(old_call)
                      and new_call.get("messages") == old_call.get("messages"),
        "valid": bool(record.get("json_valid")) and bool(frozen.get("json_valid")),
        "verdict": bool(new_final) and new_final.get("verdict") == old_final.get("verdict"),
        "citations": bool(new_final)
                     and new_final.get("citations") == old_final.get("citations"),
        "rationale": bool(new_final)
                     and new_final.get("rationale") == old_final.get("rationale"),
        "content": bool(new_call) and new_call.get("content") == old_call.get("content"),
    }


def bridge_passed(records: list[dict]) -> bool:
    return bool(records) and all(
        record["frozen_comparison"]["same_input"]
        and record["frozen_comparison"]["valid"]
        and record["frozen_comparison"]["verdict"]
        and record["frozen_comparison"]["citations"]
        for record in records
    )


def summarize_bridge(records: list[dict], context: dict) -> dict:
    fields = ("same_input", "valid", "verdict", "citations", "rationale", "content")
    matches = {
        field: sum(bool(record["frozen_comparison"][field]) for record in records)
        for field in fields
    }
    return {
        "stage": "v3_control_bridge",
        "post_hoc": True,
        "stage2_authorized": False,
        **context["fingerprints"],
        "replayed_condition": PARENT_CONDITION,
        "rule": BRIDGE_RULE,
        "claims": len(records),
        "claim_ids": sorted(int(record["claim_id"]) for record in records),
        "matches": matches,
        "passed": bridge_passed(records),
        "new_model_calls": sum(len(record.get("calls", [])) for record in records),
    }


def _ollama_version(client) -> str:
    url = client.url.rsplit("/", 1)[0] + "/version"
    request = urllib.request.Request(url)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))["version"]


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("bridge", "control"), required=True)
    parser.add_argument("--authorize-control", action="store_true")
    parser.add_argument("--resume", action="store_true")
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
                        default=ROOT / "configs" / "ac_v2_downstream_authorization.json")
    parser.add_argument("--control-protocol", type=Path, default=CONTROL_PATH)
    parser.add_argument("--transport", type=Path,
                        default=ROOT / "results" / "ac_v2" / "downstream" / "transport_runs.jsonl")
    parser.add_argument("--authority", type=Path,
                        default=ROOT / "results" / "ac_v2" / "downstream" / "authority_runs.jsonl")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args(argv)


def load_context(args, ollama_version: str) -> dict:
    """Load every frozen input the control depends on and cross-check its hashes."""
    protocol = load_v2_protocol()
    verify_v2_protocol(protocol)
    downstream = load_downstream_protocol(args.downstream_protocol)
    ensure_downstream_authorized(protocol, downstream)
    control = load_control_authorization(args.control_protocol)
    prompts = load_ac_prompts()
    control_prompts = load_control_prompts()
    verify_control_authorization(control, prompts, downstream, control_prompts)
    control = dict(control, control_path_resolved=str(args.control_protocol))

    samples = _load_samples(args.manifest, protocol["pilot"]["split"])
    if len(samples) != protocol["pilot"]["expected_claims"]:
        raise ValueError("Control requires the complete 60-claim pilot manifest")
    documents = _load_documents(args.corpus)
    model_config = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))

    # File-level: the canonical records and the Gate are the authorized ones.
    verify_downstream_artifacts(downstream, args.gate, args.canonical)
    canonical = _read_jsonl(args.canonical)
    canonical_by_id = {int(record["claim_id"]): record for record in canonical}
    if len(canonical_by_id) != len(canonical) or set(canonical_by_id) != {
        int(sample["claim_id"]) for sample in samples
    }:
        raise ValueError("Canonical input does not match the pilot manifest")
    base = control["base"]
    for record in canonical:
        if record.get("canonical_sha256") != canonical_digest(record):
            raise ValueError("Canonical input digest mismatch")
        if (record.get("protocol_sha256") != _sha256_file(V2_CONFIG_PATH)
                or record.get("prompts_sha256") != protocol["prompts_sha256"]
                or record.get("model") != model_config["model"]
                or record.get("model_digest") != base["model_digest"]):
            raise ValueError("Canonical input fingerprint mismatch")

    # Record-level: every frozen run still points at the same inputs.
    transport = _read_jsonl(args.transport)
    authority = _read_jsonl(args.authority)
    frozen_by_key = {}
    for record in authority + transport:
        key = (record["condition"], int(record["claim_id"]))
        if key in frozen_by_key:
            raise ValueError(f"Duplicate frozen record: {key}")
        frozen_by_key[key] = record
        if record.get("canonical_sha256") != canonical_digest(canonical_by_id[key[1]]):
            raise ValueError(f"Frozen input digest mismatch for {key}")
        if (record.get("model_digest") != base["model_digest"]
                or record.get("runner_sha256") != base["frozen_runner_sha256"]
                or record.get("protocol_sha256") != _sha256_file(V2_CONFIG_PATH)
                or record.get("prompts_sha256") != protocol["prompts_sha256"]
                or record.get("downstream_protocol_sha256") != _stable_digest(downstream)):
            raise ValueError(f"Frozen record fingerprint mismatch for {key}")

    fingerprints = {
        "model": model_config["model"],
        "model_digest": base["model_digest"],
        "protocol_sha256": _sha256_file(V2_CONFIG_PATH),
        "downstream_protocol_sha256": _stable_digest(downstream),
        "prompts_sha256": protocol["prompts_sha256"],
        "control_protocol_sha256": _sha256_file(args.control_protocol),
        "control_prompts_sha256": control["control_prompts_sha256"],
        "ollama_version": ollama_version,
    }
    return {
        "protocol": protocol,
        "downstream": downstream,
        "control": control,
        "prompts": prompts,
        "control_prompts": control_prompts,
        "samples": samples,
        "samples_by_id": {int(sample["claim_id"]): sample for sample in samples},
        "documents": documents,
        "model_config": model_config,
        "model_config_path": args.model_config,
        "canonical_by_id": canonical_by_id,
        "transport": transport,
        "authority": authority,
        "frozen_by_key": frozen_by_key,
        "fingerprints": fingerprints,
    }


def _load_previous(output_path: Path, context: dict) -> dict:
    previous = {}
    for record in _read_jsonl(output_path):
        for key in AGREEMENT_KEYS:
            if record.get(key) != context["fingerprints"][key]:
                raise ValueError(f"control resume fingerprint mismatch: {key}")
        ident = (record["condition"], int(record["claim_id"]))
        if ident in previous:
            raise ValueError(f"Duplicate control resume record: {ident}")
        previous[ident] = record
    return previous


def attempt_snapshots(output_path: Path) -> list[Path]:
    """The states of a record file kept before earlier resumes, earliest first."""
    snapshots = [
        path for path in
        output_path.parent.glob(f"{output_path.stem}_attempt*{output_path.suffix}")
        if path.stem.rsplit("attempt", 1)[1].isdigit()
    ]
    return sorted(snapshots, key=lambda path: int(path.stem.rsplit("attempt", 1)[1]))


def keep_state_before_resume(output_path: Path, previous: dict) -> None:
    """Copy the record file aside before a resume can replace a failed call.

    The copy keeps the call that is about to be repeated, so the number of
    requests made can still be counted afterwards. Nothing is copied when no
    record is to be repeated, or when the latest copy already holds this state.
    """
    if not any(record.get("retryable") for record in previous.values()):
        return
    state = output_path.read_bytes()
    latest = 0
    for snapshot in attempt_snapshots(output_path):
        if snapshot.read_bytes() == state:
            return
        latest = int(snapshot.stem.rsplit("attempt", 1)[1])
    output_path.with_name(
        f"{output_path.stem}_attempt{latest + 1}{output_path.suffix}"
    ).write_bytes(state)


def _check_bridge_inputs(record: dict, frozen: dict, claim_id: int) -> None:
    if (record["verifier_sha256"] != frozen.get("verifier_sha256")
            or record["authority_input_sha256"] != frozen.get("authority_input_sha256")
            or not record["frozen_comparison"]["same_input"]):
        raise ValueError(f"Bridge request differs from the frozen record for claim {claim_id}")


def _stamp(record: dict, context: dict) -> None:
    record["control_protocol_sha256"] = context["fingerprints"]["control_protocol_sha256"]
    record["control_prompts_sha256"] = context["fingerprints"]["control_prompts_sha256"]
    record["ollama_version"] = context["fingerprints"]["ollama_version"]


def _progress(phase: str, position: int, total: int, record: dict) -> None:
    calls = record.get("calls", [])
    elapsed = sum(float(call.get("elapsed_seconds", 0.0)) for call in calls)
    print(
        f"[{phase} {position}/{total}] {record['condition']} claim {record['claim_id']} "
        f"valid={bool(record.get('json_valid'))} calls={len(calls)} "
        f"elapsed={elapsed:.0f}s error={record.get('error')}",
        flush=True,
    )


def _reusable(old: dict | None, resume: bool, canonical: dict,
              verifier_digest: str, input_digest: str, label) -> bool:
    if not resume or old is None or old.get("retryable"):
        return False
    if old.get("canonical_sha256") != canonical_digest(canonical):
        raise ValueError(f"Canonical input changed after a control record for {label}")
    if old.get("verifier_sha256") != verifier_digest or old.get("authority_input_sha256") != input_digest:
        raise ValueError(f"VT3 verifier changed after a control record for {label}")
    return True


def run_bridge(context: dict, client, output_path: Path, resume: bool = False) -> list[dict]:
    control = context["control"]
    bridge_ids = [int(value) for value in control["bridge"]["claim_ids"]]
    config = load_ac_config()
    selected = select_noise_claims(
        [int(sample["claim_id"]) for sample in context["samples"]],
        config["stage1"]["noise_claim_count"], config["stage1"]["noise_seed"],
    )
    if selected != bridge_ids:
        raise ValueError("Bridge claim set differs from the authorized set")
    verifier_condition = config["authority_verifier_condition"]
    previous = _load_previous(output_path, context) if resume else {}
    if resume:
        keep_state_before_resume(output_path, previous)
    records = {}
    for position, claim_id in enumerate(bridge_ids, start=1):
        key = (PARENT_CONDITION, claim_id)
        sample = context["samples_by_id"][claim_id]
        canonical = context["canonical_by_id"][claim_id]
        frozen = context["frozen_by_key"][key]
        verifier_record = context["frozen_by_key"][(verifier_condition, claim_id)]
        verifier = verifier_record.get("final")
        input_digest = _authority_input_digest(canonical, verifier_record)
        old = previous.get(key)
        if _reusable(old, resume, canonical, _stable_digest(verifier), input_digest, key):
            records[key] = old
        else:
            if not frozen.get("json_valid") or not isinstance(verifier, dict):
                raise ValueError(f"Bridge claim {claim_id} has no valid frozen record")
            provenance = _provenance_for(
                canonical, sample, context["documents"], context["protocol"],
            )
            record = execute_v2_authority_arm(
                PARENT_CONDITION, sample, context["documents"], client, canonical,
                verifier, provenance, context["prompts"], context["protocol"],
                context["downstream"],
            )
            record["verifier_sha256"] = _stable_digest(verifier)
            record["authority_input_sha256"] = input_digest
            record["frozen_comparison"] = compare_with_frozen(record, frozen)
            if record.get("json_valid"):
                _check_bridge_inputs(record, frozen, claim_id)
            _stamp(record, context)
            records[key] = record
            _progress("bridge", position, len(bridge_ids), record)
        # Written after every record, the reused ones too: a resume that repeats
        # one claim must not leave the later records out of the file.
        _write_jsonl(output_path, [records[(PARENT_CONDITION, i)] for i in bridge_ids
                                   if (PARENT_CONDITION, i) in records])
    return [records[(PARENT_CONDITION, i)] for i in bridge_ids]


def run_control_batch(context: dict, client, output_path: Path,
                      resume: bool = False) -> list[dict]:
    config = load_ac_config()
    verifier_condition = config["authority_verifier_condition"]
    previous = _load_previous(output_path, context) if resume else {}
    if resume:
        keep_state_before_resume(output_path, previous)
    records = {}
    total = len(context["samples"])
    for position, sample in enumerate(context["samples"], start=1):
        claim_id = int(sample["claim_id"])
        key = (CONTROL_CONDITION, claim_id)
        canonical = context["canonical_by_id"][claim_id]
        verifier_record = context["frozen_by_key"][(verifier_condition, claim_id)]
        verifier = verifier_record.get("final")
        input_digest = _authority_input_digest(canonical, verifier_record)
        old = previous.get(key)
        if _reusable(old, resume, canonical, _stable_digest(verifier), input_digest, key):
            records[key] = old
        else:
            provenance = _provenance_for(
                canonical, sample, context["documents"], context["protocol"],
            )
            record = execute_control_arm(
                sample, context["documents"], client, canonical, verifier, provenance,
                context["control_prompts"], context["protocol"], context["downstream"],
                context["control"],
            )
            record["verifier_sha256"] = _stable_digest(verifier)
            record["authority_input_sha256"] = input_digest
            record["verifier_approved"] = (
                verifier.get("approved") if isinstance(verifier, dict) else None
            )
            _stamp(record, context)
            records[key] = record
            _progress("control", position, total, record)
        # Written after every record, the reused ones too: a resume that repeats
        # one claim must not leave the later records out of the file.
        _write_jsonl(output_path, list(records.values()))
    return list(records.values())


def require_bridge(output_dir: Path, context: dict) -> dict:
    """Return the bridge result if it authorizes the control arm under this runtime."""
    path = output_dir / "bridge_result.json"
    if not path.exists():
        raise ValueError("Control execution requires a completed bridge")
    bridge = json.loads(path.read_text(encoding="utf-8"))
    for key in AGREEMENT_KEYS:
        if bridge.get(key) != context["fingerprints"][key]:
            raise ValueError(f"Bridge was run under a different runtime: {key}")
    if bridge.get("passed") is not True:
        raise ValueError("The runtime bridge did not reproduce the frozen outputs")
    if bridge.get("claims") != len(context["control"]["bridge"]["claim_ids"]):
        raise ValueError("Bridge claim count differs from the authorized set")
    return bridge


def write_control_metadata(output_dir: Path, client, context: dict,
                           control_records: list[dict], bridge: dict) -> dict:
    valid = sum(bool(record.get("json_valid")) for record in control_records)
    control_calls = sum(len(record.get("calls", [])) for record in control_records)
    # A call whose transport failed is repeated and leaves the record file; the
    # copies kept before each resume still hold it.
    repeated = sum(
        len(record.get("calls", []))
        for snapshot in attempt_snapshots(output_dir / "control_runs.jsonl")
        for record in _read_jsonl(snapshot) if record.get("retryable")
    )
    metadata = {
        "stage": "v3_control",
        "post_hoc": True,
        "stage2_authorized": False,
        "control_condition": CONTROL_CONDITION,
        **context["fingerprints"],
        "runner_sha256": _sha256_file(Path(__file__)),
        "parent_runner_sha256": context["control"]["base"]["frozen_runner_sha256"],
        "model_config": context["model_config"],
        "model_config_sha256": _sha256_file(context["model_config_path"]),
        "endpoint": client.url,
        "counts": {"control": len(control_records)},
        "valid_json": {"control": valid},
        "dependency_blocked_records": sum(
            not record.get("json_valid") and not record.get("calls")
            for record in control_records
        ),
        "retryable_remaining": {
            "control": sum(bool(record.get("retryable")) for record in control_records),
        },
        "new_control_model_calls": control_calls,
        "transport_calls_repeated": repeated,
        "bridge_model_calls": bridge["new_model_calls"],
        "total_new_model_calls": control_calls + bridge["new_model_calls"],
        "model_requests_issued": (
            control_calls + repeated + bridge["new_model_calls"]
        ),
        "maximum_planned_new_model_calls": context["control"]["maximum_planned_new_model_calls"],
        "runtime_bridge_passed": bridge["passed"],
        "authorization": {
            key: value for key, value in context["control"].items()
            if key != "control_path_resolved"
        },
    }
    # The ceiling counts every request made, the failed ones too.
    if metadata["model_requests_issued"] > metadata["maximum_planned_new_model_calls"]:
        raise ValueError("Control used more model calls than authorized")
    _write_json(output_dir / "control_run_metadata.json", metadata)
    return metadata


def main(argv=None) -> None:
    args = _parse_args(argv)
    if not args.authorize_control:
        raise ValueError("Control execution also requires --authorize-control")
    model_config = yaml.safe_load(args.model_config.read_text(encoding="utf-8"))
    client = OllamaClient(**model_config)
    _model_digest(client)
    control = load_control_authorization(args.control_protocol)
    if client.model_digest != control["base"]["model_digest"]:
        raise ValueError("Served model digest differs from the frozen model")
    context = load_context(args, _ollama_version(client))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.phase == "bridge":
        records = run_bridge(
            context, client, args.output_dir / "bridge_runs.jsonl", resume=args.resume,
        )
        if any(record.get("retryable") for record in records):
            raise RuntimeError("Bridge transport failures remain; rerun with --resume")
        bridge = summarize_bridge(records, context)
        _write_json(args.output_dir / "bridge_result.json", bridge)
        print(json.dumps({key: bridge[key] for key in ("claims", "matches", "passed")},
                         ensure_ascii=False), flush=True)
        if not bridge["passed"]:
            raise SystemExit("Bridge failed: the control arm is not run under this runtime")
        return

    bridge = require_bridge(args.output_dir, context)
    records = run_control_batch(
        context, client, args.output_dir / "control_runs.jsonl", resume=args.resume,
    )
    if any(record.get("retryable") for record in records):
        raise RuntimeError("Control transport failures remain; rerun with --resume")
    metadata = write_control_metadata(args.output_dir, client, context, records, bridge)
    print(json.dumps({
        "control": metadata["counts"]["control"],
        "valid": metadata["valid_json"]["control"],
        "dependency_blocked": metadata["dependency_blocked_records"],
        "new_control_model_calls": metadata["new_control_model_calls"],
        "stage2_authorized": False,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
