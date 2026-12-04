import json
import unittest

from scripts.audit_ledger_normalization import (
    audit_canonical_ledgers,
    normalize_evidence_id,
    normalize_ledger,
)


class EvidenceIdNormalizationTests(unittest.TestCase):
    def test_unambiguous_string_object_and_pair_list_forms_normalize(self):
        self.assertEqual(normalize_evidence_id("7:0"), "7:0")
        self.assertEqual(normalize_evidence_id("doc_id=7:0"), "7:0")
        self.assertEqual(
            normalize_evidence_id({"doc_id": 7, "sentence_index": 0}), "7:0"
        )
        self.assertEqual(normalize_evidence_id([7, 0]), "7:0")

    def test_ambiguous_or_malformed_locators_are_rejected(self):
        for value in (
            "doc_id=7:0-2",
            "7:x",
            [7],
            [7, 0, 1],
            {"doc_id": 7, "sentence_index": 0, "extra": 1},
            {"doc_id": True, "sentence_index": 0},
            [7, -1],
            None,
        ):
            with self.subTest(value=value):
                self.assertIsNone(normalize_evidence_id(value))

    def test_ledger_normalization_preserves_semantic_fields(self):
        ledger = [{
            "evidence_id": {"doc_id": 7, "sentence_index": 0},
            "quote": "Protein levels rise.",
            "relation": "SUPPORT",
            "verification_status": "verified",
        }]
        normalized, reason = normalize_ledger(ledger)
        self.assertIsNone(reason)
        self.assertEqual(normalized, [{
            "evidence_id": "7:0",
            "quote": "Protein levels rise.",
            "relation": "SUPPORT",
            "verification_status": "verified",
        }])

    def test_ledger_with_one_ambiguous_entry_is_rejected_as_a_whole(self):
        ledger = [
            {"evidence_id": "7:0", "quote": "Protein levels rise."},
            {"evidence_id": "doc_id=7:1-2", "quote": "Cells were measured."},
        ]
        normalized, reason = normalize_ledger(ledger)
        self.assertIsNone(normalized)
        self.assertEqual(reason, "ambiguous_locator")


class LedgerNormalizationAuditTests(unittest.TestCase):
    def test_exact_quote_substring_is_accepted_but_empty_quote_is_rejected(self):
        canonical = [
            {"claim_id": 1, "worker": {"ledger": [{
                "evidence_id": "7:0", "quote": "Protein levels",
                "relation": "SUPPORT", "verification_status": "verified",
            }]}},
            {"claim_id": 2, "worker": {"ledger": [{
                "evidence_id": "7:0", "quote": "",
                "relation": "SUPPORT", "verification_status": "verified",
            }]}},
        ]
        samples = [
            {"claim_id": 1, "evidence_pool_ids": "7"},
            {"claim_id": 2, "evidence_pool_ids": "7"},
        ]
        documents = {7: {"doc_id": 7, "abstract": ["Protein levels rise."]}}
        result = audit_canonical_ledgers(
            canonical, samples, documents, "scifact-v1",
        )
        self.assertEqual(result["status_counts"]["fully_convertible"], 1)
        self.assertEqual(result["status_counts"]["failed_validation"], 1)

    def test_claim_audit_separates_conversion_ambiguity_and_validation_failure(self):
        canonical = [
            {"claim_id": 1, "verdict": "SUPPORT", "label": "SUPPORT",
             "worker": {"ledger": [{
                 "evidence_id": {"doc_id": 7, "sentence_index": 0},
                 "quote": "Protein levels rise.",
                 "relation": "SUPPORT",
                 "verification_status": "verified",
             }]}},
            {"claim_id": 2, "worker": {"ledger": [{
                "evidence_id": "doc_id=7:0-1",
                "quote": "Protein levels rise.",
                "relation": "SUPPORT",
                "verification_status": "verified",
            }]}},
            {"claim_id": 3, "worker": {"ledger": [{
                "evidence_id": [7, 0],
                "quote": "Not the exact quote.",
                "relation": "SUPPORT",
                "verification_status": "verified",
            }]}},
            {"claim_id": 4, "worker": None},
        ]
        samples = [
            {"claim_id": claim_id, "evidence_pool_ids": "7"}
            for claim_id in (1, 2, 3, 4)
        ]
        documents = {7: {"doc_id": 7, "abstract": ["Protein levels rise."]}}
        result = audit_canonical_ledgers(
            canonical, samples, documents, "scifact-v1",
        )
        self.assertEqual(result["n_claims"], 4)
        self.assertEqual(result["locator_convertible"], 2)
        self.assertEqual(result["fully_convertible"], 1)
        self.assertEqual(result["fully_convertible_rate"], 0.25)
        self.assertEqual(result["status_counts"], {
            "fully_convertible": 1,
            "ambiguous_locator": 1,
            "failed_validation": 1,
            "missing_or_invalid_ledger": 1,
        })
        serialized = json.dumps(result)
        self.assertNotIn('"verdict"', serialized)
        self.assertNotIn('"label"', serialized)


if __name__ == "__main__":
    unittest.main()
