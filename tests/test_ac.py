import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_ac import (
    build_no_prov_ledger,
    build_provenance_ledger,
    canonical_digest,
    ensure_stage_authorized,
    execute_authority_arm,
    execute_transport_arm,
    load_ac_config,
    load_ac_prompts,
    run_authority_batch,
    run_canonical_batch,
    run_transport_batch,
    select_noise_claims,
    transport_payload,
)
from scripts.score_ac import (
    _canonical_ledger_schema,
    _canonical_role_validity,
    _condition_scores,
    _invalid_output_summary,
    _paired_from_scores,
    mcnemar_exact,
    noise_disagreement,
    paired_grounded_contrast,
    transport_failure,
    validate_ac_complete,
)


ROOT = Path(__file__).resolve().parents[1]


class FakeClient:
    model = "fake:q4"
    model_digest = "fake-digest"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.requests = []

    def chat(self, messages):
        self.requests.append(messages)
        value = self.outputs.pop(0)
        content = value if isinstance(value, str) else json.dumps(value)
        return {
            "message": {"content": content},
            "prompt_eval_count": 10,
            "eval_count": 5,
        }


class AcConfigTests(unittest.TestCase):
    def test_protocol_has_exact_transport_and_authority_arms(self):
        config = load_ac_config()
        self.assertEqual(
            [item["name"] for item in config["transport_conditions"]],
            ["VT0_NATIVE", "VT1_CURRENT_LEDGER", "VT2_NO_PROV",
             "VT3_PROV", "VT4_RESTORED"],
        )
        self.assertEqual(
            [(item["name"], item["ledger"], item["authority"])
             for item in config["authority_conditions"]],
            [("AUTH_NL_ADV", False, "advisory"),
             ("AUTH_NL_VETO", False, "veto"),
             ("AUTH_PL_ADV", True, "advisory"),
             ("AUTH_PL_VETO", True, "veto")],
        )
        self.assertEqual(config["stage1"]["expected_claims"], 60)
        self.assertEqual(config["stage2"]["expected_claims"], 300)
        self.assertFalse(config["stage2"]["authorized"])

    def test_locked_prompts_are_byte_equivalent_to_pilot_prompts(self):
        ac_prompts = load_ac_prompts()
        pilot_prompts = json.loads(
            (ROOT / "configs" / "prompts.json").read_text(encoding="utf-8")
        )
        for ac_key, pilot_key in (
            ("worker", "worker"),
            ("verifier", "verifier"),
            ("finalizer_veto", "finalizer"),
        ):
            self.assertEqual(ac_prompts[ac_key], pilot_prompts[pilot_key])
        self.assertIn("advisory", ac_prompts["finalizer_advisory"].lower())
        self.assertNotIn("binding", ac_prompts["finalizer_advisory"].lower())

    def test_stage2_requires_explicit_authorization(self):
        config = load_ac_config()
        ensure_stage_authorized("stage1", False, config)
        with self.assertRaisesRegex(ValueError, "Stage 2"):
            ensure_stage_authorized("stage2", False, config)
        config["stage2"]["authorized"] = True
        ensure_stage_authorized("stage2", True, config)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.documents = {
            7: {"doc_id": 7, "title": "Paper",
                "abstract": ["Protein levels rise.", "Cells were measured."]},
        }
        self.ledger = [{
            "evidence_id": "7:0",
            "quote": "Protein levels rise.",
            "relation": "SUPPORT",
            "verification_status": "verified",
        }]

    def test_provenance_adds_locator_hash_and_version_without_changing_content(self):
        result = build_provenance_ledger(
            self.ledger, self.documents, evidence_version="scifact-v1"
        )
        self.assertEqual(len(result), 1)
        entry = result[0]
        self.assertEqual(entry["doc_id"], 7)
        self.assertEqual(entry["sentence_index"], 0)
        self.assertEqual(entry["quote"], "Protein levels rise.")
        self.assertEqual(entry["relation"], "SUPPORT")
        self.assertEqual(entry["verification_status"], "verified")
        self.assertEqual(entry["evidence_version"], "scifact-v1")
        self.assertEqual(len(entry["source_sha256"]), 64)
        self.assertEqual(entry["source_sha256"], hashlib.sha256(
            json.dumps({"doc_id": 7, "abstract": self.documents[7]["abstract"]},
                       ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest())

    def test_no_provenance_control_keeps_semantic_content_only(self):
        provenance = build_provenance_ledger(
            self.ledger, self.documents, evidence_version="scifact-v1"
        )
        result = build_no_prov_ledger(provenance)
        self.assertEqual(result, [{
            "doc_id": 7,
            "quote": "Protein levels rise.",
            "relation": "SUPPORT",
            "verification_status": "verified",
        }])

    def test_invalid_evidence_locator_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "evidence_id"):
            build_provenance_ledger(
                [dict(self.ledger[0], evidence_id="7:x")],
                self.documents,
                evidence_version="scifact-v1",
            )

    def test_provenance_rejects_documents_outside_frozen_pool(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            build_provenance_ledger(
                self.ledger, self.documents, evidence_version="scifact-v1",
                allowed_doc_ids={8},
            )


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.sample = {
            "split": "pilot", "claim_id": 42,
            "claim": "Protein levels rise.", "evidence_pool_ids": "7",
        }
        self.documents = {
            7: {"doc_id": 7, "title": "Paper",
                "abstract": ["Protein levels rise."]},
        }
        self.worker = {
            "ledger": [{"evidence_id": "7:0", "quote": "Protein levels rise.",
                        "relation": "SUPPORT", "verification_status": "verified"}],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Supported.",
        }
        self.provenance = build_provenance_ledger(
            self.worker["ledger"], self.documents, evidence_version="scifact-v1"
        )
        self.verifier = {
            "approved": True, "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Verified.",
        }
        self.canonical = {
            "worker": self.worker,
            "native_verifier": self.verifier,
            "calls": [
                {"role": "worker_initial", "parsed": self.worker,
                 "input_tokens": 10, "output_tokens": 5, "retryable": False},
                {"role": "verifier_native", "parsed": self.verifier,
                 "input_tokens": 10, "output_tokens": 5, "retryable": False},
            ],
            "retryable": False,
        }

    def test_native_view_uses_raw_evidence_and_no_ledger(self):
        payload = transport_payload(
            self.sample, self.documents, "native", self.worker, self.provenance
        )
        self.assertIn("Protein levels rise.", payload["evidence"])
        self.assertNotIn("ledger", payload)

    def test_abstracted_views_use_only_the_selected_ledger_representation(self):
        current = transport_payload(
            self.sample, self.documents, "current_ledger", self.worker, self.provenance
        )
        no_prov = transport_payload(
            self.sample, self.documents, "no_prov", self.worker, self.provenance
        )
        prov = transport_payload(
            self.sample, self.documents, "prov", self.worker, self.provenance
        )
        self.assertIn("evidence_id", current["evidence"])
        self.assertNotIn("source_sha256", no_prov["evidence"])
        self.assertIn("source_sha256", prov["evidence"])
        self.assertNotIn("Paper", prov["evidence"])

    def test_restored_view_contains_raw_evidence_and_provenance_ledger(self):
        payload = transport_payload(
            self.sample, self.documents, "restored", self.worker, self.provenance
        )
        self.assertIn("Protein levels rise.", payload["evidence"])
        self.assertIn("source_sha256", json.dumps(payload["ledger"]))

    def test_transport_arm_reuses_canonical_worker_without_calling_it(self):
        client = FakeClient([self.verifier])
        record = execute_transport_arm(
            "VT3_PROV", self.sample, self.documents, client,
            self.canonical, self.provenance, load_ac_prompts(),
        )
        self.assertEqual(len(client.requests), 1)
        self.assertEqual([call["role"] for call in record["calls"]], ["VT3_PROV"])
        self.assertEqual(record["final"], self.verifier)
        self.assertTrue(record["json_valid"])

    def test_native_transport_arm_reuses_canonical_verifier_without_new_call(self):
        client = FakeClient([])
        record = execute_transport_arm(
            "VT0_NATIVE", self.sample, self.documents, client,
            self.canonical, self.provenance, load_ac_prompts(),
        )
        self.assertEqual(client.requests, [])
        self.assertEqual(record["final"], self.verifier)
        self.assertEqual(record["cost"], 15)

    def test_native_transport_arm_rejects_invalid_canonical_verifier(self):
        canonical = json.loads(json.dumps(self.canonical))
        canonical["native_verifier"] = None
        record = execute_transport_arm(
            "VT0_NATIVE", self.sample, self.documents, FakeClient([]),
            canonical, self.provenance, load_ac_prompts(),
        )
        self.assertIsNone(record["final"])
        self.assertFalse(record["json_valid"])

    def test_invalid_transport_schema_is_not_retained_as_final_output(self):
        client = FakeClient([{"approved": True}])
        record = execute_transport_arm(
            "VT3_PROV", self.sample, self.documents, client,
            self.canonical, self.provenance, load_ac_prompts(),
        )
        self.assertIsNone(record["final"])
        self.assertFalse(record["json_valid"])
        self.assertFalse(record["retryable"])

    def test_canonical_digest_changes_when_worker_changes(self):
        changed = json.loads(json.dumps(self.canonical))
        changed["worker"]["verdict"] = "REFUTE"
        self.assertNotEqual(canonical_digest(self.canonical), canonical_digest(changed))


class AuthorityTests(unittest.TestCase):
    def setUp(self):
        self.sample = {
            "split": "pilot", "claim_id": 42,
            "claim": "Protein levels rise.", "evidence_pool_ids": "7",
        }
        self.documents = {
            7: {"doc_id": 7, "title": "Paper",
                "abstract": ["Protein levels rise."]},
        }
        self.worker = {
            "ledger": [{"evidence_id": "7:0", "quote": "Protein levels rise.",
                        "relation": "SUPPORT", "verification_status": "verified"}],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Supported.",
        }
        self.provenance = build_provenance_ledger(
            self.worker["ledger"], self.documents, evidence_version="scifact-v1"
        )
        self.verifier = {
            "approved": False, "verdict": "REFUTE",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Veto.",
        }
        self.canonical = {"worker": self.worker, "native_verifier": self.verifier,
                          "calls": [], "retryable": False}
        self.override = {
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Finalizer overrides.",
        }

    def test_veto_is_mechanically_enforced(self):
        client = FakeClient([self.override])
        record = execute_authority_arm(
            "AUTH_PL_VETO", self.sample, self.documents, client,
            self.canonical, self.verifier, self.provenance, load_ac_prompts(),
        )
        self.assertEqual(record["final"]["verdict"], "REFUTE")
        self.assertEqual(record["final"]["citations"], self.verifier["citations"])

    def test_advisory_verifier_cannot_force_finalizer_output(self):
        client = FakeClient([self.override])
        record = execute_authority_arm(
            "AUTH_PL_ADV", self.sample, self.documents, client,
            self.canonical, self.verifier, self.provenance, load_ac_prompts(),
        )
        self.assertEqual(record["final"], self.override)

    def test_invalid_finalizer_schema_is_not_retained_as_final_output(self):
        client = FakeClient([{"verdict": "SUPPORT"}])
        record = execute_authority_arm(
            "AUTH_PL_ADV", self.sample, self.documents, client,
            self.canonical, self.verifier, self.provenance, load_ac_prompts(),
        )
        self.assertIsNone(record["final"])
        self.assertFalse(record["json_valid"])
        self.assertFalse(record["retryable"])

    def test_ledger_visibility_is_the_only_payload_difference_within_authority(self):
        hidden_client = FakeClient([self.override])
        visible_client = FakeClient([self.override])
        execute_authority_arm(
            "AUTH_NL_ADV", self.sample, self.documents, hidden_client,
            self.canonical, self.verifier, self.provenance, load_ac_prompts(),
        )
        execute_authority_arm(
            "AUTH_PL_ADV", self.sample, self.documents, visible_client,
            self.canonical, self.verifier, self.provenance, load_ac_prompts(),
        )
        hidden = json.loads(hidden_client.requests[0][1]["content"])
        visible = json.loads(visible_client.requests[0][1]["content"])
        self.assertNotIn("ledger", hidden)
        self.assertIn("ledger", visible)
        self.assertNotIn("ledger", hidden["worker"])
        self.assertNotIn("ledger", visible["worker"])
        visible.pop("ledger")
        self.assertEqual(hidden, visible)


class AcBatchTests(unittest.TestCase):
    def setUp(self):
        self.sample = {
            "split": "pilot", "claim_id": 42,
            "claim": "Protein levels rise.", "evidence_pool_ids": "7",
        }
        self.documents = {
            7: {"doc_id": 7, "title": "Paper",
                "abstract": ["Protein levels rise."]},
        }
        self.worker = {
            "ledger": [{"evidence_id": "7:0", "quote": "Protein levels rise.",
                        "relation": "SUPPORT", "verification_status": "verified"}],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Supported.",
        }
        self.verifier = {
            "approved": True, "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Verified.",
        }
        self.final = {
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Final.",
        }
        self.config = load_ac_config()
        self.config["stage1"]["expected_claims"] = 1
        self.config["stage1"]["noise_claim_count"] = 1
        self.prompts = load_ac_prompts()

    def test_full_batch_is_complete_and_resume_makes_no_new_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = [self.worker, self.verifier]
            outputs += [self.verifier] * 4
            outputs += [self.final] * 8
            client = FakeClient(outputs)
            canonical_path = root / "canonical.jsonl"
            transport_path = root / "transport.jsonl"
            authority_path = root / "authority.jsonl"
            noise_path = root / "noise.jsonl"
            canonical = run_canonical_batch(
                [self.sample], self.documents, client, self.prompts, canonical_path,
            )
            transport = run_transport_batch(
                [self.sample], self.documents, client, self.prompts, self.config,
                canonical, transport_path,
            )
            authority = run_authority_batch(
                [self.sample], self.documents, client, self.prompts, self.config,
                canonical, transport, authority_path,
            )
            noise = run_authority_batch(
                [self.sample], self.documents, client, self.prompts, self.config,
                canonical, transport, noise_path, claim_ids=[42], repeat_index=1,
            )
            metadata = {"counts": {
                "canonical": 1, "transport": 5, "authority": 4, "noise": 4,
            }, "valid_json": {
                "canonical": 1, "transport": 5, "authority": 4, "noise": 4,
            }, "retryable_remaining": {
                "canonical": 0, "transport": 0, "authority": 0, "noise": 0,
            }}
            integrity = validate_ac_complete(
                self.config, [self.sample], canonical, transport, authority,
                noise, metadata,
            )
            self.assertTrue(integrity["complete"])
            self.assertEqual(len(client.requests), 14)

            resumed_client = FakeClient([])
            run_canonical_batch(
                [self.sample], self.documents, resumed_client, self.prompts,
                canonical_path, resume=True,
            )
            run_transport_batch(
                [self.sample], self.documents, resumed_client, self.prompts,
                self.config, canonical, transport_path, resume=True,
            )
            run_authority_batch(
                [self.sample], self.documents, resumed_client, self.prompts,
                self.config, canonical, transport, authority_path, resume=True,
            )
            run_authority_batch(
                [self.sample], self.documents, resumed_client, self.prompts,
                self.config, canonical, transport, noise_path, claim_ids=[42],
                repeat_index=1, resume=True,
            )
            self.assertEqual(resumed_client.requests, [])

    def test_transport_failure_is_retried_but_malformed_json_is_preserved(self):
        class FlakyClient(FakeClient):
            def chat(self, messages):
                if not self.requests:
                    self.requests.append(messages)
                    raise OSError("connection lost")
                return super().chat(messages)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "canonical.jsonl"
            first = run_canonical_batch(
                [self.sample], self.documents, FlakyClient([]), self.prompts, path,
            )
            self.assertTrue(first[0]["retryable"])
            client = FakeClient([self.worker, self.verifier])
            second = run_canonical_batch(
                [self.sample], self.documents, client, self.prompts, path,
                resume=True,
            )
            self.assertFalse(second[0]["retryable"])
            self.assertEqual(len(client.requests), 2)

            malformed_path = Path(directory) / "malformed.jsonl"
            malformed = run_canonical_batch(
                [self.sample], self.documents, FakeClient(["not json", "not json"]),
                self.prompts, malformed_path,
            )
            self.assertFalse(malformed[0]["retryable"])
            no_retry = FakeClient([self.worker, self.verifier])
            preserved = run_canonical_batch(
                [self.sample], self.documents, no_retry, self.prompts,
                malformed_path, resume=True,
            )
            self.assertEqual(no_retry.requests, [])
            self.assertIsNone(preserved[0]["worker"])


class NoiseAndScoringTests(unittest.TestCase):
    def test_noise_claim_selection_is_deterministic_and_sized(self):
        first = select_noise_claims(list(range(1, 61)), count=20, seed=20261128)
        second = select_noise_claims(list(range(1, 61)), count=20, seed=20261128)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        self.assertEqual(len(set(first)), 20)

    def test_transport_failure_ignores_citation_only_changes(self):
        native = {"verdict": "SUPPORT", "citations": []}
        abstracted = {"verdict": "SUPPORT", "citations": [{"doc_id": 7, "quote": "x"}]}
        self.assertFalse(transport_failure(native, abstracted))
        abstracted["verdict"] = "REFUTE"
        self.assertTrue(transport_failure(native, abstracted))

    def test_paired_grounded_contrast_reports_direction_and_exact_p(self):
        treatment = [True, True, False, False]
        control = [False, False, True, True]
        result = paired_grounded_contrast(treatment, control)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["treatment_successes"], 2)
        self.assertEqual(result["control_successes"], 2)
        self.assertEqual(result["difference"], 0.0)
        self.assertEqual(result["p_value"], 1.0)

    def test_paired_contrast_can_restrict_to_convertible_claim_subset(self):
        scored = [
            {"condition": "VT3_PROV", "claim_id": 1,
             "score": {"grounded_correct": True}},
            {"condition": "VT2_NO_PROV", "claim_id": 1,
             "score": {"grounded_correct": False}},
            {"condition": "VT3_PROV", "claim_id": 2,
             "score": {"grounded_correct": False}},
            {"condition": "VT2_NO_PROV", "claim_id": 2,
             "score": {"grounded_correct": True}},
        ]
        result = _paired_from_scores(
            scored, "VT3_PROV", "VT2_NO_PROV", claim_ids=[1],
        )
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["difference"], 1.0)
        empty = _paired_from_scores(
            scored, "VT3_PROV", "VT2_NO_PROV", claim_ids=[],
        )
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["p_value"])

    def test_ledger_schema_reports_convertible_claim_ids(self):
        ledger = [{"evidence_id": "7:0", "quote": "Protein levels rise.",
                   "relation": "SUPPORT", "verification_status": "verified"}]
        canonical = [
            {"claim_id": 1, "worker": {"ledger": ledger}},
            {"claim_id": 2, "worker": {"ledger": [
                {"evidence_id": {"doc_id": 7}, "quote": "Protein levels rise.",
                 "relation": "SUPPORT", "verification_status": "verified"},
            ]}},
        ]
        samples = [{"claim_id": 1, "evidence_pool_ids": "7"},
                   {"claim_id": 2, "evidence_pool_ids": "7"}]
        documents = {7: {"doc_id": 7, "abstract": ["Protein levels rise."]}}
        result = _canonical_ledger_schema(
            canonical, samples, documents, "scifact-v1",
        )
        self.assertEqual(result["provenance_convertible_claim_ids"], [1])

    def test_invalid_output_summary_separates_dependency_blocks_from_model_failures(self):
        records = [
            {"condition": "VT3_PROV", "json_valid": True, "calls": [{}]},
            {"condition": "VT3_PROV", "json_valid": False, "calls": [],
             "error": "Canonical ledger could not be converted to provenance"},
            {"condition": "VT3_PROV", "json_valid": False, "calls": [{}]},
        ]
        result = _invalid_output_summary(records)["VT3_PROV"]
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["valid_records"], 1)
        self.assertEqual(result["invalid_records"], 2)
        self.assertEqual(result["dependency_blocked_records"], 1)
        self.assertEqual(result["model_output_invalid_records"], 1)
        self.assertEqual(result["other_no_call_records"], 0)

    def test_canonical_role_validity_counts_each_role_separately(self):
        canonical = [
            {"worker": {}, "native_verifier": {}},
            {"worker": None, "native_verifier": {}},
        ]
        result = _canonical_role_validity(canonical)
        self.assertEqual(result["worker_valid"], 1)
        self.assertEqual(result["worker_invalid"], 1)
        self.assertEqual(result["native_verifier_valid"], 2)
        self.assertEqual(result["native_verifier_invalid"], 0)

    def test_condition_scores_default_to_original_run_only(self):
        scored = [
            {"condition": "AUTH_NL_ADV", "claim_id": 1, "repeat_index": 0},
            {"condition": "AUTH_NL_ADV", "claim_id": 1, "repeat_index": 1},
        ]
        self.assertEqual(len(_condition_scores(scored, "AUTH_NL_ADV")), 1)
        self.assertEqual(len(_condition_scores(scored, "AUTH_NL_ADV", repeat_index=1)), 1)

    def test_paired_contrast_does_not_mix_repeat_rows_into_primary_contrast(self):
        scored = [
            {"condition": "AUTH_PL_VETO", "claim_id": 1, "repeat_index": 0,
             "score": {"grounded_correct": True}},
            {"condition": "AUTH_PL_VETO", "claim_id": 1, "repeat_index": 1,
             "score": {"grounded_correct": False}},
            {"condition": "AUTH_PL_ADV", "claim_id": 1, "repeat_index": 0,
             "score": {"grounded_correct": False}},
            {"condition": "AUTH_PL_ADV", "claim_id": 1, "repeat_index": 1,
             "score": {"grounded_correct": True}},
        ]
        result = _paired_from_scores(scored, "AUTH_PL_VETO", "AUTH_PL_ADV")
        self.assertEqual(result["treatment_successes"], 1)
        self.assertEqual(result["control_successes"], 0)
        self.assertEqual(result["difference"], 1.0)

    def test_invalid_output_summary_separates_repeat_records(self):
        records = [
            {"condition": "AUTH_NL_ADV", "repeat_index": 0, "json_valid": False,
             "calls": [], "error": "Canonical ledger or VT3 verifier unavailable"},
            {"condition": "AUTH_NL_ADV", "repeat_index": 1, "json_valid": False,
             "calls": [], "error": "Canonical ledger or VT3 verifier unavailable"},
        ]
        result = _invalid_output_summary(records)
        self.assertEqual(result["AUTH_NL_ADV"]["n"], 1)
        self.assertEqual(result["AUTH_NL_ADV__repeat"]["n"], 1)

    def test_mcnemar_exact_handles_no_discordant_pairs(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)

    def test_noise_disagreement_compares_same_condition_repeat(self):
        original = [{"verdict": "SUPPORT", "citations": [1]},
                    {"verdict": "REFUTE", "citations": [2]}]
        repeat = [{"verdict": "SUPPORT", "citations": [1]},
                  {"verdict": "SUPPORT", "citations": [2]}]
        result = noise_disagreement(original, repeat)
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["verdict_disagreements"], 1)
        self.assertEqual(result["citation_disagreements"], 0)
        self.assertEqual(result["verdict_disagreement_rate"], 0.5)


if __name__ == "__main__":
    unittest.main()
