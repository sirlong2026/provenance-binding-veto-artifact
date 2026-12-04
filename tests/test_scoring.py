import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.score_pilot import (
    aggregate_records,
    citation_errors,
    clopper_pearson,
    evaluate_gate,
    normalize_label,
    score_record,
    score_runs,
    summarize_conditions,
    validate_pilot_complete,
    write_score_outputs,
)


class NormalizeLabelTests(unittest.TestCase):
    def test_maps_scifact_contradict_to_refute(self):
        self.assertEqual(normalize_label("CONTRADICT"), "REFUTE")

    def test_preserves_support(self):
        self.assertEqual(normalize_label("SUPPORT"), "SUPPORT")

    def test_rejects_unknown_labels(self):
        with self.assertRaises(ValueError):
            normalize_label("NEI")

    def test_rejects_non_string_labels(self):
        with self.assertRaises(ValueError):
            normalize_label(None)


class CitationValidationTests(unittest.TestCase):
    def setUp(self):
        self.documents = {7: ["Protein levels rise.", "Cells were measured."]}

    def test_accepts_exact_quote_after_whitespace_normalization(self):
        citations = [{"doc_id": 7, "quote": "  Protein   levels rise. "}]
        self.assertEqual(citation_errors(citations, self.documents), [])

    def test_rejects_unknown_document_id(self):
        citations = [{"doc_id": 99, "quote": "Protein levels rise."}]
        errors = citation_errors(citations, self.documents)
        self.assertTrue(any("unknown doc_id" in error for error in errors))

    def test_rejects_quote_absent_from_document(self):
        citations = [{"doc_id": 7, "quote": "Protein levels fall."}]
        errors = citation_errors(citations, self.documents)
        self.assertTrue(any("quote not found" in error for error in errors))

    def test_rejects_empty_citations(self):
        self.assertEqual(citation_errors([], self.documents), ["no citations"])

    def test_rejects_non_object_citation_without_crashing(self):
        errors = citation_errors(["not a citation"], self.documents)
        self.assertTrue(any("object" in error for error in errors))

    def test_rejects_unhashable_document_id_without_crashing(self):
        errors = citation_errors([{"doc_id": [7], "quote": "Protein levels rise."}],
                                 self.documents)
        self.assertTrue(any("unknown doc_id" in error for error in errors))


class ScoreRecordTests(unittest.TestCase):
    def setUp(self):
        self.documents = {
            7: ["Protein levels rise."],
            8: ["Cells were measured."],
            9: ["The sample included mice."],
        }
        self.base = {
            "gold_label": "SUPPORT",
            "gold_doc_ids": [7],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
        }

    def test_correct_label_with_valid_gold_citation_is_grounded(self):
        result = score_record(self.base, self.documents)
        self.assertTrue(result["valid_decision"])
        self.assertTrue(result["grounded_correct"])
        self.assertFalse(result["unsupported_decision"])

    def test_correct_label_with_only_distractor_is_not_grounded(self):
        self.base["citations"] = [{"doc_id": 8, "quote": "Cells were measured."}]
        result = score_record(self.base, self.documents)
        self.assertTrue(result["correct_label"])
        self.assertFalse(result["grounded_correct"])
        self.assertTrue(result["unsupported_decision"])

    def test_invalid_quote_prevents_grounded_correct(self):
        self.base["citations"][0]["quote"] = "Protein levels fall."
        result = score_record(self.base, self.documents)
        self.assertFalse(result["citations_valid"])
        self.assertFalse(result["grounded_correct"])
        self.assertTrue(result["unsupported_decision"])

    def test_unknown_verdict_is_not_a_valid_decision(self):
        self.base["verdict"] = "NEI"
        result = score_record(self.base, self.documents)
        self.assertFalse(result["valid_decision"])
        self.assertFalse(result["grounded_correct"])
        self.assertFalse(result["unsupported_decision"])


class AggregateTests(unittest.TestCase):
    def test_clopper_pearson_handles_zero_and_full_counts(self):
        self.assertEqual(clopper_pearson(0, 60)[0], 0.0)
        self.assertEqual(clopper_pearson(60, 60)[1], 1.0)
        self.assertAlmostEqual(clopper_pearson(0, 60)[1], 0.0596, places=4)
        self.assertAlmostEqual(clopper_pearson(60, 60)[0], 0.9404, places=4)

    def test_rejects_invalid_confidence_interval_counts(self):
        with self.assertRaises(ValueError):
            clopper_pearson(-1, 60)
        with self.assertRaises(ValueError):
            clopper_pearson(61, 60)
        with self.assertRaises(ValueError):
            clopper_pearson(0, 0)

    def test_rejects_empty_record_set(self):
        with self.assertRaises(ValueError):
            aggregate_records([])

    def test_aggregates_counts_rates_tokens_and_cost_with_literal_expectations(self):
        records = [
            {"score": {"valid_decision": True, "correct_label": True,
                       "grounded_correct": True, "unsupported_decision": False,
                       "gold_doc_coverage": 1.0}, "json_valid": True,
             "input_tokens": 10, "output_tokens": 5, "cost": 0.01},
            {"score": {"valid_decision": True, "correct_label": True,
                       "grounded_correct": False, "unsupported_decision": True,
                       "gold_doc_coverage": 0.0}, "json_valid": True,
             "input_tokens": 20, "output_tokens": 10, "cost": 0.02,
             "repair": True, "damage": False},
            {"score": {"valid_decision": True, "correct_label": False,
                       "grounded_correct": False, "unsupported_decision": False,
                       "gold_doc_coverage": 1.0}, "json_valid": True,
             "input_tokens": 15, "output_tokens": 5, "cost": 0.015},
            {"score": {"valid_decision": False, "correct_label": False,
                       "grounded_correct": False, "unsupported_decision": False,
                       "gold_doc_coverage": 0.0}, "json_valid": False,
             "input_tokens": 1, "output_tokens": 0, "cost": 0.001},
        ]
        result = aggregate_records(records)
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["valid_decisions"], 3)
        self.assertEqual(result["correct_count"], 2)
        self.assertEqual(result["grounded_count"], 1)
        self.assertEqual(result["unsupported_decisions"], 1)
        self.assertEqual(result["repairs"], 1)
        self.assertEqual(result["damages"], 0)
        self.assertEqual(result["grounded_accuracy"], 0.25)
        self.assertAlmostEqual(result["grounded_accuracy_ci"][0], 0.0063, places=4)
        self.assertAlmostEqual(result["grounded_accuracy_ci"][1], 0.8059, places=4)
        self.assertAlmostEqual(result["unsupported_decision_rate"], 1 / 3)
        self.assertEqual(result["mean_gold_doc_coverage"], 0.5)
        self.assertEqual(result["json_valid_rate"], 0.75)
        self.assertEqual(result["input_tokens"], 46)
        self.assertEqual(result["output_tokens"], 20)
        self.assertAlmostEqual(result["cost"], 0.046)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.summaries = {
            "A": {"n": 60, "grounded_count": 30, "mean_gold_doc_coverage": 0.6,
                  "unsupported_decision_rate": 0.2, "cost": 10.0},
            "D": {"n": 60, "grounded_count": 38, "mean_gold_doc_coverage": 0.5,
                  "unsupported_decision_rate": 0.15, "cost": 20.0},
            "E": {"n": 60, "unsupported_decision_rate": 0.15, "cost": 20.0},
        }

    def test_passes_at_all_exact_thresholds(self):
        result = evaluate_gate(self.summaries)
        self.assertTrue(result["passed"])
        self.assertEqual(result["checks"]["grounded_gain"], True)
        self.assertEqual(result["checks"]["coverage_loss"], True)
        self.assertEqual(result["checks"]["cost_ratio"], True)
        self.assertEqual(result["checks"]["unsupported_not_worse_than_critic"], True)

    def test_seven_grounded_gain_fails(self):
        self.summaries["D"]["grounded_count"] = 37
        result = evaluate_gate(self.summaries)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["grounded_gain"])

    def test_eleven_point_coverage_loss_fails(self):
        self.summaries["D"]["mean_gold_doc_coverage"] = 0.49
        result = evaluate_gate(self.summaries)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["coverage_loss"])

    def test_cost_above_two_times_baseline_fails(self):
        self.summaries["D"]["cost"] = 20.01
        result = evaluate_gate(self.summaries)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["cost_ratio"])

    def test_unsupported_rate_worse_than_critic_fails(self):
        self.summaries["D"]["unsupported_decision_rate"] = 0.16
        result = evaluate_gate(self.summaries)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["unsupported_not_worse_than_critic"])

    def test_zero_baseline_cost_cannot_satisfy_ratio(self):
        self.summaries["A"]["cost"] = 0.0
        result = evaluate_gate(self.summaries)
        self.assertFalse(result["passed"])
        self.assertFalse(result["checks"]["cost_ratio"])


class RunScoringTests(unittest.TestCase):
    def setUp(self):
        self.manifest = [{
            "split": "pilot", "claim_id": 42, "claim": "Protein levels rise.",
            "label": "SUPPORT", "gold_doc_ids": "7",
            "evidence_pool_ids": "7,8",
        }]
        self.documents = {7: ["Protein levels rise."], 8: ["Cells were measured."],
                          9: ["An abstract outside the frozen pool."]}
        self.run = {
            "split": "pilot", "condition": "A", "claim_id": 42,
            "final": {"verdict": "SUPPORT",
                      "citations": [{"doc_id": 7, "quote": "Protein levels rise."}]},
            "json_valid": True, "input_tokens": 12, "output_tokens": 4,
            "cost": 0.01,
        }

    def test_scores_final_output_against_manifest_gold_evidence(self):
        result = score_runs([self.run], self.manifest, self.documents)[0]
        self.assertEqual(result["condition"], "A")
        self.assertEqual(result["claim_id"], 42)
        self.assertTrue(result["score"]["grounded_correct"])
        self.assertEqual(result["input_tokens"], 12)
        self.assertEqual(result["cost"], 0.01)

    def test_citation_outside_frozen_pool_invalidates_grounded_result(self):
        self.run["final"]["citations"].append({
            "doc_id": 9, "quote": "An abstract outside the frozen pool.",
        })
        result = score_runs([self.run], self.manifest, self.documents)[0]
        self.assertFalse(result["score"]["citations_valid"])
        self.assertFalse(result["score"]["grounded_correct"])

    def test_malformed_final_output_is_scored_as_invalid_decision(self):
        self.run["final"] = {"verdict": "NEI", "citations": []}
        self.run["json_valid"] = False
        result = score_runs([self.run], self.manifest, self.documents)[0]
        self.assertFalse(result["score"]["valid_decision"])
        self.assertFalse(result["score"]["unsupported_decision"])

    def test_missing_final_output_is_scored_as_invalid_decision(self):
        self.run["final"] = None
        result = score_runs([self.run], self.manifest, self.documents)[0]
        self.assertFalse(result["score"]["valid_decision"])
        self.assertFalse(result["score"]["grounded_correct"])

    def test_tracks_repair_from_initial_worker_to_final(self):
        self.run["calls"] = [{"role": "worker_initial", "parsed": {
            "verdict": "REFUTE",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
        }}]
        result = score_runs([self.run], self.manifest, self.documents)[0]
        self.assertFalse(result["initial_grounded_correct"])
        self.assertTrue(result["repair"])
        self.assertFalse(result["damage"])

    def test_tracks_damage_from_initial_worker_to_final(self):
        self.run["final"]["verdict"] = "REFUTE"
        self.run["calls"] = [{"role": "worker_initial", "parsed": {
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
        }}]
        result = score_runs([self.run], self.manifest, self.documents)[0]
        self.assertTrue(result["initial_grounded_correct"])
        self.assertFalse(result["repair"])
        self.assertTrue(result["damage"])

    def test_run_without_manifest_claim_is_rejected(self):
        self.run["claim_id"] = 99
        with self.assertRaises(ValueError):
            score_runs([self.run], self.manifest, self.documents)


class ScoreOutputTests(unittest.TestCase):
    def test_writes_per_claim_summary_and_gate_decision(self):
        scored = [{
            "split": "pilot", "condition": "D", "claim_id": 42,
            "score": {"valid_decision": True, "correct_label": True,
                      "citations_valid": True, "gold_citation": True,
                      "gold_docs_cited": 1, "gold_doc_coverage": 1.0,
                      "grounded_correct": True, "unsupported_decision": False,
                      "citation_errors": []},
            "json_valid": True, "input_tokens": 20, "output_tokens": 5,
            "cost": 0.02,
        }]
        summaries = {"D": {"n": 60, "grounded_count": 38,
                           "mean_gold_doc_coverage": 0.5,
                           "unsupported_decision_rate": 0.15, "cost": 20.0}}
        gate = {"passed": True, "grounded_gain": 8, "coverage_loss": 0.1,
                "cost_ratio": 2.0,
                "checks": {"grounded_gain": True, "coverage_loss": True,
                           "cost_ratio": True,
                           "unsupported_not_worse_than_critic": True}}
        with tempfile.TemporaryDirectory() as directory:
            write_score_outputs(directory, scored, summaries, gate)
            root = Path(directory)
            with (root / "pilot_scores.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
                self.assertEqual(rows[0]["grounded_correct"], "True")
                self.assertEqual(rows[0]["repair"], "False")
                self.assertEqual(rows[0]["damage"], "False")
                self.assertEqual(rows[0]["claim_id"], "42")
            summary = json.loads((root / "pilot_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["gate"]["passed"])
            decision = (root / "gate_decision.md").read_text(encoding="utf-8")
            self.assertIn("CONTINUE", decision)
            self.assertIn("8", decision)


class PilotCompletenessTests(unittest.TestCase):
    def setUp(self):
        self.scored = []
        for condition in ("A", "D"):
            for claim_id, grounded in ((1, True), (2, False)):
                self.scored.append({
                    "split": "pilot", "condition": condition, "claim_id": claim_id,
                    "score": {"valid_decision": True,
                              "correct_label": grounded,
                              "grounded_correct": grounded,
                              "unsupported_decision": not grounded,
                              "gold_doc_coverage": 1.0 if grounded else 0.0},
                    "json_valid": True, "input_tokens": 10,
                    "output_tokens": 5, "cost": 0.01,
                })

    def test_summarizes_each_condition_independently(self):
        result = summarize_conditions(self.scored)
        self.assertEqual(set(result), {"A", "D"})
        self.assertEqual(result["A"]["n"], 2)
        self.assertEqual(result["A"]["grounded_count"], 1)
        self.assertEqual(result["D"]["grounded_accuracy"], 0.5)

    def test_accepts_complete_matched_conditions(self):
        self.assertTrue(validate_pilot_complete(
            self.scored, expected_conditions=("A", "D"), expected_n=2,
        ))

    def test_rejects_missing_condition(self):
        with self.assertRaises(ValueError):
            validate_pilot_complete(
                self.scored, expected_conditions=("A", "D", "E"), expected_n=2,
            )

    def test_rejects_duplicate_claim_within_condition(self):
        self.scored.append(dict(self.scored[0]))
        with self.assertRaises(ValueError):
            validate_pilot_complete(
                self.scored, expected_conditions=("A", "D"), expected_n=2,
            )

    def test_rejects_different_claim_sets_between_conditions(self):
        self.scored[-1]["claim_id"] = 3
        with self.assertRaises(ValueError):
            validate_pilot_complete(
                self.scored, expected_conditions=("A", "D"), expected_n=2,
            )


if __name__ == "__main__":
    unittest.main()
