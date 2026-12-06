import copy
import hashlib
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path

from scripts.ac_v2 import ROOT, V2_CONFIG_PATH, load_v2_protocol, validate_worker_output
from scripts.run_ac import (
    AUTHORITY_ARMS,
    build_provenance_ledger,
    canonical_digest,
    load_ac_config,
    load_ac_prompts,
    TRANSPORT_VIEWS,
)
from scripts.run_ac_v2_downstream import (
    _authority_input_digest,
    _stable_digest,
    execute_v2_authority_arm,
    execute_v2_transport_arm,
    run_v2_authority_batch,
    run_v2_transport_batch,
    verify_downstream_artifacts,
    write_v2_downstream_metadata,
)
from scripts.score_ac_v2_downstream import (
    _v2_output_failure_summary,
    build_v2_downstream_summary,
    validate_v2_downstream,
)


# The frozen pilot records carry SciFact-derived text and are not redistributed,
# so a test that reads them is skipped where they are absent.
needs_frozen_pilot_records = unittest.skipUnless(
    (ROOT / "results" / "ac_v2" / "pilot" / "canonical.jsonl").exists()
    and (ROOT / "results" / "ac_v2" / "pilot" / "gate.json").exists(),
    "needs the frozen pilot records, which are not redistributed",
)


class FakeClient:
    model = "test-model"
    model_digest = "test-digest"
    url = "http://127.0.0.1:11435/api/chat"

    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages):
        self.calls.append(copy.deepcopy(messages))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        content = response if isinstance(response, str) else json.dumps(response)
        return {
            "message": {"content": content},
            "prompt_eval_count": 11,
            "eval_count": 17,
        }


class AcV2DownstreamTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_v2_protocol()
        self.downstream = {
            "version": 2,
            "authorized": True,
            "base_protocol_sha256": hashlib.sha256(
                V2_CONFIG_PATH.read_bytes()
            ).hexdigest(),
            "approved_date": "2026-11-29",
            "scope": "60-claim downstream mechanism experiment and repeat controls",
            "stage2_authorized": False,
            "pilot_gate": {
                "passed": True,
                "decision": "ELIGIBLE_FOR_EXPLICIT_DOWNSTREAM_APPROVAL",
            },
        }
        self.prompts = load_ac_prompts()
        self.sample = {
            "claim_id": 1,
            "split": "pilot",
            "claim": "Protein levels rise.",
            "evidence_pool_ids": "7",
        }
        self.documents = {
            7: {"doc_id": 7, "title": "Paper", "abstract": ["Protein levels rise."]},
        }
        self.worker = {
            "ledger": [{
                "evidence_id": "7:0",
                "quote": "Protein levels rise.",
                "relation": "SUPPORT",
                "verification_status": "verified",
            }],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "The source supports the claim.",
        }
        self.verifier = {
            "approved": False,
            "verdict": "REFUTE",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Independent veto.",
        }
        self.finalizer = {
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Finalizer disagrees.",
        }
        self.canonical = {
            "split": "pilot",
            "claim_id": 1,
            "model": FakeClient.model,
            "model_digest": FakeClient.model_digest,
            "protocol_sha256": self.downstream["base_protocol_sha256"],
            "prompts_sha256": self.protocol["prompts_sha256"],
            "worker": self.worker,
            "native_verifier": {
                "approved": True,
                "verdict": "SUPPORT",
                "citations": self.worker["citations"],
                "rationale": "Native verification.",
            },
            "calls": [],
        }
        self.canonical["canonical_sha256"] = canonical_digest(self.canonical)
        self.provenance = build_provenance_ledger(
            self.worker["ledger"], self.documents, self.protocol["evidence_version"],
            allowed_doc_ids={7},
        )

    def transport(self, condition, client, canonical=None):
        return execute_v2_transport_arm(
            condition, self.sample, self.documents, client,
            canonical or self.canonical, self.provenance, self.prompts,
            self.protocol, self.downstream,
        )

    def authority(self, condition, client, verifier=None, canonical=None):
        return execute_v2_authority_arm(
            condition, self.sample, self.documents, client,
            canonical or self.canonical, verifier or self.verifier,
            self.provenance, self.prompts, self.protocol, self.downstream,
        )

    def test_native_transport_reuses_verifier_without_new_call_or_cost(self):
        client = FakeClient()
        record = self.transport("VT0_NATIVE", client)
        self.assertEqual(record["final"], self.canonical["native_verifier"])
        self.assertTrue(record["json_valid"])
        self.assertEqual(record["calls"], [])
        self.assertEqual(record["cost"], 0)
        self.assertEqual(client.calls, [])

    def test_provenance_transport_preserves_frozen_verifier_prompt(self):
        client = FakeClient([self.verifier])
        record = self.transport("VT3_PROV", client)
        self.assertEqual(record["final"], self.verifier)
        self.assertEqual(client.calls[0][0]["content"], self.prompts["verifier"])
        payload = json.loads(client.calls[0][1]["content"])
        self.assertIn("source_sha256", payload["evidence"])
        self.assertEqual(record["protocol_sha256"],
                         self.downstream["base_protocol_sha256"])
        self.assertEqual(record["downstream_protocol_sha256"],
                         _stable_digest(self.downstream))

    def test_invalid_json_is_nonretryable_model_failure(self):
        record = self.transport("VT3_PROV", FakeClient(["{"]))

        self.assertIsNone(record["final"])
        self.assertFalse(record["json_valid"])
        self.assertFalse(record["retryable"])
        self.assertIn("Invalid JSON", record["error"])

    def test_http_400_is_nonretryable(self):
        error = urllib.error.HTTPError(FakeClient.url, 400, "Bad Request", {}, None)
        record = self.transport("VT3_PROV", FakeClient([error]))
        self.assertFalse(record["retryable"])
        self.assertIn("HTTP Error 400", record["error"])

    def test_http_503_is_retryable_infrastructure_failure(self):
        error = urllib.error.HTTPError(FakeClient.url, 503, "Service Unavailable", {}, None)
        record = self.transport("VT3_PROV", FakeClient([error]))
        self.assertTrue(record["retryable"])
        self.assertIsNone(record["final"])

    def test_connection_failure_is_retryable(self):
        record = self.transport("VT3_PROV", FakeClient([TimeoutError("interrupted")]))
        self.assertIsNone(record["final"])
        self.assertTrue(record["retryable"])

    def test_invalid_canonical_worker_dependency_blocks_without_call(self):
        canonical = copy.deepcopy(self.canonical)
        canonical["worker"] = None
        canonical["canonical_sha256"] = canonical_digest(canonical)
        client = FakeClient()
        record = self.transport("VT3_PROV", client, canonical)
        self.assertFalse(record["json_valid"])
        self.assertEqual(record["calls"], [])
        self.assertFalse(record["retryable"])
        self.assertIn("Canonical ledger", record["error"])
        self.assertEqual(client.calls, [])

    def test_veto_is_enforced_but_advisory_output_is_not_forced(self):
        veto = self.authority("AUTH_PL_VETO", FakeClient([self.finalizer]))
        advisory = self.authority("AUTH_PL_ADV", FakeClient([self.finalizer]))
        self.assertEqual(veto["final"]["verdict"], self.verifier["verdict"])
        self.assertEqual(veto["final"]["citations"], self.verifier["citations"])
        self.assertTrue(veto["veto_applied"])
        self.assertEqual(advisory["final"], self.finalizer)
        self.assertFalse(advisory["veto_applied"])

    def test_only_provenance_ledger_visibility_differs_between_authority_arms(self):
        hidden_client = FakeClient([self.finalizer])
        visible_client = FakeClient([self.finalizer])
        self.authority("AUTH_NL_ADV", hidden_client)
        self.authority("AUTH_PL_ADV", visible_client)
        hidden = json.loads(hidden_client.calls[0][1]["content"])
        visible = json.loads(visible_client.calls[0][1]["content"])
        self.assertNotIn("ledger", hidden)
        self.assertNotIn("ledger", hidden["worker"])
        self.assertIn("ledger", visible)
        self.assertNotIn("ledger", visible["worker"])
        visible.pop("ledger")
        self.assertEqual(hidden, visible)

    def test_transport_resume_retries_connection_failure_only(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "transport.jsonl"
            first = FakeClient([TimeoutError("interrupted")])
            run_v2_transport_batch(
                [self.sample], self.documents, first, self.prompts,
                self.protocol, self.downstream, [self.canonical], output,
            )
            second = FakeClient([self.verifier])
            records = run_v2_transport_batch(
                [self.sample], self.documents, second, self.prompts,
                self.protocol, self.downstream, [self.canonical], output,
                resume=True,
            )
            self.assertEqual(len(second.calls), 1)
            self.assertEqual(len(records), 5)
            self.assertFalse(any(record["retryable"] for record in records))

    def test_transport_resume_never_retries_invalid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "transport.jsonl"
            run_v2_transport_batch(
                [self.sample], self.documents, FakeClient(["{"],), self.prompts,
                self.protocol, self.downstream, [self.canonical], output,
            )
            second = FakeClient([self.verifier])
            records = run_v2_transport_batch(
                [self.sample], self.documents, second, self.prompts,
                self.protocol, self.downstream, [self.canonical], output,
                resume=True,
            )
            self.assertEqual(second.calls, [])
            invalid = [record for record in records if record["condition"] == "VT1_CURRENT_LEDGER"]
            self.assertIn("Invalid JSON", invalid[0]["error"])

    def test_authority_repeat_is_isolated_and_reuses_identical_messages(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            transport = run_v2_transport_batch(
                [self.sample], self.documents,
                FakeClient([self.verifier] * 4), self.prompts,
                self.protocol, self.downstream, [self.canonical],
                directory / "transport.jsonl",
            )
            first = run_v2_authority_batch(
                [self.sample], self.documents,
                FakeClient([self.finalizer] * 4), self.prompts,
                self.protocol, self.downstream, [self.canonical], transport,
                directory / "authority.jsonl",
            )
            repeat = run_v2_authority_batch(
                [self.sample], self.documents,
                FakeClient([self.finalizer] * 4), self.prompts,
                self.protocol, self.downstream, [self.canonical], transport,
                directory / "noise.jsonl", repeat_index=1,
            )
            self.assertEqual({record["repeat_index"] for record in first}, {0})
            self.assertEqual({record["repeat_index"] for record in repeat}, {1})
            for original, repeated in zip(first, repeat):
                self.assertEqual(original["calls"][0]["messages"],
                                 repeated["calls"][0]["messages"])

    def test_authority_resume_rejects_changed_vt3_verifier(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "authority.jsonl"
            run_v2_authority_batch(
                [self.sample], self.documents, FakeClient([self.finalizer]),
                self.prompts, self.protocol, self.downstream,
                [self.canonical], [{
                    "condition": "VT3_PROV", "claim_id": 1,
                    "canonical_sha256": self.canonical["canonical_sha256"],
                    "final": self.verifier,
                }], output,
            )
            changed = copy.deepcopy(self.verifier)
            changed["verdict"] = "SUPPORT"
            with self.assertRaisesRegex(ValueError, "VT3 verifier changed"):
                run_v2_authority_batch(
                    [self.sample], self.documents, FakeClient(), self.prompts,
                    self.protocol, self.downstream, [self.canonical], [{
                        "condition": "VT3_PROV", "claim_id": 1,
                        "canonical_sha256": self.canonical["canonical_sha256"],
                        "final": changed,
                    }], output, resume=True,
                )

    def test_missing_authorization_or_stage2_authorization_blocks_calls(self):
        for downstream in (
            {**self.downstream, "authorized": False},
            {**self.downstream, "stage2_authorized": True},
        ):
            client = FakeClient([self.verifier])
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    run_v2_transport_batch(
                        [self.sample], self.documents, client, self.prompts,
                        self.protocol, downstream, [self.canonical],
                        Path(directory) / "transport.jsonl",
                    )
            self.assertEqual(client.calls, [])

    def complete_fixture(self, directory, invalid_canonical=False):
        directory = Path(directory)
        config = load_ac_config()
        config["stage1"]["expected_claims"] = 1
        config["stage1"]["noise_claim_count"] = 1
        sample = {**self.sample, "label": "SUPPORT", "gold_doc_ids": "7"}
        canonical = copy.deepcopy(self.canonical)
        if invalid_canonical:
            canonical["worker"] = None
        canonical["validation"] = validate_worker_output(
            canonical["worker"], sample, self.documents, self.protocol,
        )
        canonical["native_verifier_sha256"] = _stable_digest(
            canonical["native_verifier"]
        )
        canonical["canonical_sha256"] = canonical_digest(canonical)
        transport = run_v2_transport_batch(
            [sample], self.documents, FakeClient([self.verifier] * 4),
            self.prompts, self.protocol, self.downstream, [canonical],
            directory / "transport.jsonl",
        )
        authority = run_v2_authority_batch(
            [sample], self.documents, FakeClient([self.finalizer] * 4),
            self.prompts, self.protocol, self.downstream, [canonical], transport,
            directory / "authority.jsonl",
        )
        noise = run_v2_authority_batch(
            [sample], self.documents, FakeClient([self.finalizer] * 4),
            self.prompts, self.protocol, self.downstream, [canonical], transport,
            directory / "noise.jsonl", claim_ids=[1], repeat_index=1,
        )
        client = FakeClient()
        write_v2_downstream_metadata(
            directory, client, {
                "model": client.model, "url": client.url,
            }, ROOT / "configs" / "ac_model.yaml", self.protocol,
            self.downstream, [canonical], transport, authority, noise,
        )
        metadata = json.loads((directory / "run_metadata.json").read_text(
            encoding="utf-8",
        ))
        return config, sample, canonical, transport, authority, noise, metadata

    def validate_fixture(self, fixture):
        config, sample, canonical, transport, authority, noise, metadata = fixture
        return validate_v2_downstream(
            config, [sample], [canonical], transport, authority, noise,
            metadata, self.documents, self.protocol, self.downstream,
            self.prompts,
        )

    def test_complete_fixture_passes_integrity_and_counts_only_new_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.complete_fixture(directory)
            integrity = self.validate_fixture(fixture)
            self.assertTrue(integrity["complete"])
            self.assertEqual(integrity["expected_counts"], {
                "canonical": 1, "transport": 5, "authority": 4, "noise": 4,
            })
            self.assertEqual(fixture[-1]["new_downstream_model_calls"], 12)
            self.assertEqual(integrity["retryable_remaining"], {
                "canonical": 0, "transport": 0, "authority": 0, "noise": 0,
            })

    def test_integrity_rejects_repeat_contamination_in_primary_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.complete_fixture(directory)
            fixture[4][0]["repeat_index"] = 1
            with self.assertRaisesRegex(ValueError, "Authority is incomplete"):
                self.validate_fixture(fixture)

    def test_integrity_rejects_stale_canonical_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.complete_fixture(directory)
            fixture[3][1]["canonical_sha256"] = "stale"
            with self.assertRaisesRegex(ValueError, "stale relative to canonical"):
                self.validate_fixture(fixture)

    def test_integrity_rejects_unenforced_veto(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.complete_fixture(directory)
            record = next(item for item in fixture[4]
                          if item["condition"] == "AUTH_PL_VETO")
            record["final"] = copy.deepcopy(self.finalizer)
            record["veto_applied"] = False
            with self.assertRaisesRegex(ValueError, "Veto was not enforced"):
                self.validate_fixture(fixture)

    def test_summary_recomputes_provenance_subset_from_full_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.complete_fixture(directory)
            config, sample, canonical, transport, authority, noise, metadata = fixture
            summary = build_v2_downstream_summary(
                config, [sample], [canonical], transport, authority, noise,
                metadata, self.documents, self.protocol, self.downstream,
                self.prompts,
            )
            self.assertEqual(summary["canonical_ledger_schema"]
                             ["provenance_convertible"], 1)
            self.assertEqual(
                summary["conditional_provenance_convertible_contrasts"]
                ["VT3_PROV_vs_VT2_NO_PROV"]["n"], 1,
            )

    def test_primary_denominator_retains_dependency_blocked_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.complete_fixture(directory, invalid_canonical=True)
            self.assertTrue(self.validate_fixture(fixture)["complete"])
            config, sample, canonical, transport, authority, noise, metadata = fixture
            summary = build_v2_downstream_summary(
                config, [sample], [canonical], transport, authority, noise,
                metadata, self.documents, self.protocol, self.downstream,
                self.prompts,
            )
            self.assertEqual(summary["contrasts"]["VT3_PROV_vs_VT2_NO_PROV"]["n"], 1)
            self.assertEqual(
                summary["contrasts"]["AUTH_PL_VETO_vs_AUTH_PL_ADV"]["n"], 1,
            )
            self.assertEqual(summary["output_failures"]["VT3_PROV"]
                             ["dependency_blocked_records"], 1)
            self.assertEqual(summary["model_calls"], 0)

    @needs_frozen_pilot_records
    def test_downstream_sidecar_binds_gate_and_canonical_hashes(self):
        downstream = copy.deepcopy(self.downstream)
        downstream["pilot_gate_path"] = "results/ac_v2/pilot/gate.json"
        downstream["pilot_gate_path_sha256"] = hashlib.sha256(
            (ROOT / downstream["pilot_gate_path"]).read_bytes()
        ).hexdigest()
        downstream["canonical_path"] = "results/ac_v2/pilot/canonical.jsonl"
        downstream["canonical_path_sha256"] = hashlib.sha256(
            (ROOT / downstream["canonical_path"]).read_bytes()
        ).hexdigest()
        verify_downstream_artifacts(
            downstream, ROOT / downstream["pilot_gate_path"],
            ROOT / downstream["canonical_path"],
        )
        downstream["canonical_path_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "canonical"):
            verify_downstream_artifacts(
                downstream, ROOT / downstream["pilot_gate_path"],
                ROOT / downstream["canonical_path"],
            )

    def test_integrity_rejects_tampered_transport_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.complete_fixture(directory)
            record = next(item for item in fixture[3] if item["condition"] == "VT3_PROV")
            payload = json.loads(record["calls"][0]["messages"][1]["content"])
            payload["evidence"] = "tampered"
            record["calls"][0]["messages"][1]["content"] = json.dumps(payload)
            with self.assertRaisesRegex(ValueError, "Transport payload mismatch"):
                self.validate_fixture(fixture)

    def test_integrity_rejects_tampered_authority_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = self.complete_fixture(directory)
            record = next(item for item in fixture[4] if item["condition"] == "AUTH_PL_ADV")
            payload = json.loads(record["calls"][0]["messages"][1]["content"])
            payload["verifier"]["verdict"] = "SUPPORT"
            record["calls"][0]["messages"][1]["content"] = json.dumps(payload)
            with self.assertRaisesRegex(ValueError, "Authority payload mismatch"):
                self.validate_fixture(fixture)

    def test_output_failure_summary_separates_dependency_request_and_model_failures(self):
        base = {
            "condition": "VT3_PROV", "claim_id": 1, "repeat_index": 0,
            "json_valid": False, "final": None, "calls": [],
        }
        records = [
            {**base, "error": "Canonical ledger unavailable"},
            {**base, "claim_id": 2, "error": "HTTP Error 503", "calls": [{
                "content": None, "parsed": None, "error": "HTTP Error 503",
            }]},
            {**base, "claim_id": 3, "error": "Invalid JSON", "calls": [{
                "content": "{", "parsed": None, "error": "Invalid JSON",
            }]},
        ]
        result = _v2_output_failure_summary(records)["VT3_PROV"]
        self.assertEqual(result["dependency_blocked_records"], 1)
        self.assertEqual(result["transport_request_failures"], 1)
        self.assertEqual(result["model_output_invalid_records"], 1)
        self.assertEqual(result["other_no_call_records"], 0)

    def test_authority_condition_table_remains_frozen(self):
        self.assertEqual(
            AUTHORITY_ARMS,
            {
                "AUTH_NL_ADV": (False, "advisory"),
                "AUTH_NL_VETO": (False, "veto"),
                "AUTH_PL_ADV": (True, "advisory"),
                "AUTH_PL_VETO": (True, "veto"),
            },
        )


if __name__ == "__main__":
    unittest.main()
