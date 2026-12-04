import copy
import json
import tempfile
import unittest
from pathlib import Path

import jsonschema

from scripts.ac_v2 import (
    build_worker_chat_request,
    build_worker_schema,
    ensure_v2_authorized,
    evaluate_v2_gate,
    load_v2_protocol,
    validate_worker_output,
    verify_v2_protocol,
)


class AcV2ConstraintTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_v2_protocol()
        self.documents = {
            7: {"doc_id": 7, "abstract": [
                "Protein levels rise.", "Cells were measured.",
            ]},
            8: {"doc_id": 8, "abstract": ["Tumors shrank."]},
        }
        self.sample = {"claim_id": 1, "evidence_pool_ids": "7,8"}

    def test_schema_binds_ledger_and_citations_to_exact_pool_sentences(self):
        schema = build_worker_schema(self.sample, self.documents, self.protocol)
        valid = {
            "ledger": [{
                "evidence_id": "7:1",
                "quote": "Cells were measured.",
                "relation": "SUPPORT",
                "verification_status": "verified",
            }],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "The measurements support the claim.",
        }
        jsonschema.validate(valid, schema)

        invalid_outputs = []
        cross_document = copy.deepcopy(valid)
        cross_document["ledger"][0].update({
            "evidence_id": "7:0", "quote": "Tumors shrank.",
        })
        invalid_outputs.append(cross_document)
        substring = copy.deepcopy(valid)
        substring["ledger"][0]["quote"] = "Cells were"
        invalid_outputs.append(substring)
        unknown_document = copy.deepcopy(valid)
        unknown_document["ledger"][0].update({
            "evidence_id": "9:0", "quote": "Tumors shrank.",
        })
        invalid_outputs.append(unknown_document)
        cross_document_citation = copy.deepcopy(valid)
        cross_document_citation["citations"][0]["quote"] = "Tumors shrank."
        invalid_outputs.append(cross_document_citation)

        for output in invalid_outputs:
            with self.subTest(output=output):
                with self.assertRaises(jsonschema.ValidationError):
                    jsonschema.validate(output, schema)

    def test_request_adds_schema_without_changing_messages_or_model_options(self):
        model_config = {
            "model": "locked-model",
            "url": "http://127.0.0.1:11435/api/chat",
            "temperature": 0,
            "seed": 20261126,
            "num_predict": 1024,
            "num_ctx": 8192,
        }
        messages = [
            {"role": "system", "content": "Frozen worker prompt."},
            {"role": "user", "content": "Frozen evidence payload."},
        ]
        schema = {"type": "object", "required": ["ledger"]}
        request = build_worker_chat_request(model_config, messages, schema)
        self.assertEqual(request, {
            "model": "locked-model",
            "messages": messages,
            "stream": False,
            "format": schema,
            "options": {
                "temperature": 0,
                "seed": 20261126,
                "num_predict": 1024,
                "num_ctx": 8192,
            },
        })

    def test_validator_accepts_exact_whole_sentence_quotes_and_counts_entries(self):
        worker = {
            "ledger": [{
                "evidence_id": "7:0",
                "quote": "Protein levels rise.",
                "relation": "SUPPORT",
                "verification_status": "verified",
            }],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "The protein result supports the claim.",
        }
        result = validate_worker_output(
            worker, self.sample, self.documents, self.protocol,
        )
        self.assertTrue(result["schema_valid"])
        self.assertTrue(result["fully_convertible"])
        self.assertTrue(result["nonempty_ledger"])
        self.assertEqual(result["ledger_entry_count"], 1)
        self.assertEqual(result["ledger_quote_exact_count"], 1)
        self.assertEqual(result["citation_count"], 1)
        self.assertEqual(result["citation_quote_exact_count"], 1)
        self.assertEqual(result["errors"], [])

    def test_validator_does_not_count_quotes_from_outside_the_evidence_pool(self):
        documents = dict(self.documents)
        documents[9] = {"doc_id": 9, "abstract": ["Outside evidence."]}
        worker = {
            "ledger": [{
                "evidence_id": "9:0",
                "quote": "Outside evidence.",
                "relation": "SUPPORT",
                "verification_status": "verified",
            }],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 9, "quote": "Outside evidence."}],
            "rationale": "The quote is exact but the document is not allowed.",
        }
        result = validate_worker_output(
            worker, self.sample, documents, self.protocol,
        )
        self.assertFalse(result["fully_convertible"])
        self.assertEqual(result["ledger_quote_exact_count"], 0)
        self.assertEqual(result["citation_quote_exact_count"], 0)

    def test_validator_rejects_cross_document_quotes_without_silent_repair(self):
        worker = {
            "ledger": [{
                "evidence_id": "7:0",
                "quote": "Tumors shrank.",
                "relation": "SUPPORT",
                "verification_status": "verified",
            }],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Tumors shrank."}],
            "rationale": "Mismatched source quote.",
        }
        original = copy.deepcopy(worker)
        result = validate_worker_output(
            worker, self.sample, self.documents, self.protocol,
        )
        self.assertFalse(result["fully_convertible"])
        self.assertEqual(result["ledger_quote_exact_count"], 0)
        self.assertEqual(result["citation_quote_exact_count"], 0)
        self.assertTrue(any("ledger quote" in error for error in result["errors"]))
        self.assertTrue(any("citation quote" in error for error in result["errors"]))
        self.assertEqual(worker, original)


class AcV2GateTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_v2_protocol()
        self.valid = {
            "schema_valid": True,
            "fully_convertible": True,
            "nonempty_ledger": True,
            "ledger_entry_count": 1,
            "ledger_quote_exact_count": 1,
            "citation_count": 1,
            "citation_quote_exact_count": 1,
            "errors": [],
        }

    def test_gate_passes_only_with_required_coverage_and_exact_quotes(self):
        validations = [dict(self.valid) for _ in range(60)]
        passed = evaluate_v2_gate(validations, self.protocol)
        self.assertEqual(
            passed["decision"], "ELIGIBLE_FOR_EXPLICIT_DOWNSTREAM_APPROVAL",
        )
        self.assertTrue(all(passed["checks"].values()))

        insufficient = [dict(self.valid) for _ in range(60)]
        for item in insufficient[:13]:
            item["fully_convertible"] = False
        failed = evaluate_v2_gate(insufficient, self.protocol)
        self.assertEqual(failed["decision"], "NO_GO_V2")
        self.assertFalse(failed["checks"]["fully_convertible_rate"])

    def test_gate_rejects_any_inexact_emitted_quote(self):
        validations = [dict(self.valid) for _ in range(60)]
        validations[0]["ledger_quote_exact_count"] = 0
        validations[0]["citation_quote_exact_count"] = 0
        result = evaluate_v2_gate(validations, self.protocol)
        self.assertEqual(result["decision"], "NO_GO_V2")
        self.assertFalse(result["checks"]["ledger_quote_exact_rate"])
        self.assertFalse(result["checks"]["citation_quote_exact_rate"])

    def test_gate_rejects_vacuous_empty_ledgers_and_wrong_sample_count(self):
        empty = dict(self.valid, nonempty_ledger=False, ledger_entry_count=0,
                     ledger_quote_exact_count=0)
        result = evaluate_v2_gate([dict(empty) for _ in range(60)], self.protocol)
        self.assertEqual(result["decision"], "NO_GO_V2")
        self.assertFalse(result["checks"]["nonempty_ledger_rate"])

        wrong_count = evaluate_v2_gate(
            [dict(self.valid) for _ in range(59)], self.protocol,
        )
        self.assertEqual(wrong_count["decision"], "NO_GO_V2")
        self.assertFalse(wrong_count["checks"]["expected_claim_count"])

    def test_gate_rejects_remaining_retryable_failures(self):
        result = evaluate_v2_gate(
            [dict(self.valid) for _ in range(60)], self.protocol,
            retryable_count=1,
        )
        self.assertEqual(result["decision"], "NO_GO_V2")
        self.assertFalse(result["checks"]["retryable_failure_rate"])


class AcV2AuthorizationTests(unittest.TestCase):
    def test_model_calls_require_explicit_phase_authorization(self):
        protocol = load_v2_protocol()
        self.assertFalse(protocol["downstream"]["authorized"])
        self.assertFalse(protocol["stage2"]["authorized"])
        locked = copy.deepcopy(protocol)
        locked["pilot"]["authorized"] = False
        with self.assertRaises(ValueError):
            ensure_v2_authorized(locked, "pilot")
        authorized = copy.deepcopy(protocol)
        authorized["pilot"]["authorized"] = True
        ensure_v2_authorized(authorized, "pilot")
        with self.assertRaises(ValueError):
            ensure_v2_authorized(authorized, "stage2")

    def test_protocol_fingerprint_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "prompts.json").write_text("frozen", encoding="utf-8")
            protocol = {
                "prompts_path": "prompts.json",
                "prompts_sha256": "0" * 64,
                "silent_repairs": False,
            }
            with self.assertRaises(ValueError):
                verify_v2_protocol(protocol, root=root)


if __name__ == "__main__":
    unittest.main()
