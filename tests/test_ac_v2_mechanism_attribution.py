import unittest

from scripts.attribute_ac_v2_downstream import (
    authority_transition_mechanism,
    build_attribution,
    grounded_transition_mechanism,
    verdict_transport_category,
)


def score(grounded, correct=True, citations_valid=True, gold=True):
    return {
        "grounded_correct": grounded,
        "correct_label": correct,
        "citations_valid": citations_valid,
        "gold_citation": gold,
    }


def run(condition, claim_id, verdict, citations=None, approved=None, repeat_index=0):
    final = {
        "verdict": verdict,
        "citations": citations or [{"doc_id": 7, "quote": "Evidence."}],
    }
    if approved is not None:
        final["approved"] = approved
    return {
        "condition": condition,
        "claim_id": claim_id,
        "repeat_index": repeat_index,
        "json_valid": True,
        "final": final,
        "calls": [{"role": condition, "parsed": dict(final)}],
    }


class AcV2MechanismAttributionTests(unittest.TestCase):
    def test_verdict_transport_categories_separate_abstention_and_label_flips(self):
        native = {"verdict": "REFUTE"}
        abstain = {"verdict": "ABSTAIN"}
        support = {"verdict": "SUPPORT"}

        self.assertEqual(verdict_transport_category(native, abstain), "binary_to_abstain")
        self.assertEqual(verdict_transport_category(abstain, support), "abstain_to_binary")
        self.assertEqual(verdict_transport_category(native, support), "binary_label_flip")
        self.assertEqual(verdict_transport_category(native, native), "same")

    def test_verdict_transport_dependency_block_is_not_a_label_change(self):
        native = {"verdict": "SUPPORT"}
        self.assertEqual(verdict_transport_category(native, None, True), "dependency_blocked")
        self.assertEqual(verdict_transport_category(native, None), "missing_or_invalid")

    def test_grounded_change_uses_verdict_before_citation_selection(self):
        native = {"verdict": "REFUTE"}
        abstain = {"verdict": "ABSTAIN"}
        refute_other_citation = {"verdict": "REFUTE"}

        self.assertEqual(
            grounded_transition_mechanism(native, abstain, True, False),
            "verdict_change",
        )
        self.assertEqual(
            grounded_transition_mechanism(native, refute_other_citation, False, True),
            "citation_selection",
        )
        self.assertEqual(
            grounded_transition_mechanism(native, native, True, True),
            "unchanged",
        )

    def test_authority_transition_distinguishes_veto_following_and_citations(self):
        verifier = {"approved": False, "verdict": "ABSTAIN"}
        raw = run("AUTH_PL_VETO", 1, "REFUTE")
        veto = run("AUTH_PL_VETO", 1, "ABSTAIN")
        veto["veto_applied"] = True
        advisory = run("AUTH_PL_ADV", 1, "REFUTE")
        self.assertEqual(
            authority_transition_mechanism(advisory, veto, verifier, True, False),
            "mechanical_veto",
        )

        verifier = {"approved": True, "verdict": "SUPPORT"}
        veto = run("AUTH_PL_VETO", 2, "SUPPORT")
        veto["veto_applied"] = False
        advisory = run("AUTH_PL_ADV", 2, "REFUTE")
        self.assertEqual(
            authority_transition_mechanism(advisory, veto, verifier, True, False),
            "finalizer_follows_approved_verifier",
        )

        veto = run("AUTH_NL_VETO", 3, "SUPPORT", [{"doc_id": 8, "quote": "Gold."}])
        veto["veto_applied"] = False
        advisory = run("AUTH_NL_ADV", 3, "SUPPORT", [{"doc_id": 9, "quote": "Other."}])
        self.assertEqual(
            authority_transition_mechanism(advisory, veto, verifier, False, True),
            "finalizer_citation_selection",
        )

    def test_build_attribution_preserves_counts_and_claim_level_evidence(self):
        transport = [
            run("VT0_NATIVE", 1, "REFUTE"),
            run("VT2_NO_PROV", 1, "REFUTE", [{"doc_id": 9, "quote": "Other."}]),
            run("VT3_PROV", 1, "ABSTAIN"),
            run("VT0_NATIVE", 2, "SUPPORT"),
            run("VT2_NO_PROV", 2, "SUPPORT"),
            run("VT3_PROV", 2, "SUPPORT", approved=False),
            run("VT0_NATIVE", 3, "SUPPORT"),
            run("VT2_NO_PROV", 3, "SUPPORT"),
            run("VT3_PROV", 3, "SUPPORT", approved=False),
        ]
        authority = [
            run("AUTH_PL_ADV", 1, "REFUTE"),
            run("AUTH_PL_VETO", 1, "ABSTAIN"),
            run("AUTH_PL_ADV", 2, "SUPPORT"),
            run("AUTH_PL_VETO", 2, "SUPPORT"),
            run("AUTH_PL_ADV", 3, "ABSTAIN"),
            run("AUTH_PL_VETO", 3, "ABSTAIN"),
        ]
        authority[1]["veto_applied"] = True
        authority[1]["verifier_approved"] = False
        authority[3]["veto_applied"] = False
        authority[3]["verifier_approved"] = False
        authority[5]["veto_applied"] = True
        authority[5]["verifier_approved"] = False
        authority[5]["calls"] = run("AUTH_PL_VETO", 3, "SUPPORT")["calls"]
        noise = [run("AUTH_PL_ADV", 2, "SUPPORT", repeat_index=1)]
        score_rows = [
            {"condition": "VT0_NATIVE", "claim_id": 1, "repeat_index": 0, "gold_label": "REFUTE", **score(True)},
            {"condition": "VT2_NO_PROV", "claim_id": 1, "repeat_index": 0, "gold_label": "REFUTE", **score(True)},
            {"condition": "VT3_PROV", "claim_id": 1, "repeat_index": 0, "gold_label": "REFUTE", **score(False, correct=False)},
            {"condition": "VT0_NATIVE", "claim_id": 2, "repeat_index": 0, "gold_label": "SUPPORT", **score(False)},
            {"condition": "VT2_NO_PROV", "claim_id": 2, "repeat_index": 0, "gold_label": "SUPPORT", **score(True)},
            {"condition": "VT3_PROV", "claim_id": 2, "repeat_index": 0, "gold_label": "SUPPORT", **score(True)},
            {"condition": "VT0_NATIVE", "claim_id": 3, "repeat_index": 0, "gold_label": "SUPPORT", **score(True)},
            {"condition": "VT2_NO_PROV", "claim_id": 3, "repeat_index": 0, "gold_label": "SUPPORT", **score(True)},
            {"condition": "VT3_PROV", "claim_id": 3, "repeat_index": 0, "gold_label": "SUPPORT", **score(True)},
            {"condition": "AUTH_PL_ADV", "claim_id": 1, "repeat_index": 0, "gold_label": "REFUTE", **score(True)},
            {"condition": "AUTH_PL_VETO", "claim_id": 1, "repeat_index": 0, "gold_label": "REFUTE", **score(False, correct=False)},
            {"condition": "AUTH_PL_ADV", "claim_id": 2, "repeat_index": 0, "gold_label": "SUPPORT", **score(True)},
            {"condition": "AUTH_PL_VETO", "claim_id": 2, "repeat_index": 0, "gold_label": "SUPPORT", **score(True)},
            {"condition": "AUTH_PL_ADV", "claim_id": 3, "repeat_index": 0, "gold_label": "SUPPORT", **score(False, correct=False)},
            {"condition": "AUTH_PL_VETO", "claim_id": 3, "repeat_index": 0, "gold_label": "SUPPORT", **score(False, correct=False)},
        ]

        result = build_attribution(transport, authority, noise, score_rows)

        self.assertEqual(
            result["transport"]["verdict_failures"]["VT3_PROV"]["claim_ids"]["binary_to_abstain"],
            [1],
        )
        changes = result["transport"]["vt3_vs_vt2_grounded_changes"]
        self.assertEqual([item["claim_id"] for item in changes], [1])
        self.assertEqual(changes[0]["mechanism"], "verdict_change")
        veto = result["authority"]["mechanical_veto"]["AUTH_PL_VETO"]
        self.assertEqual(veto["count"], 2)
        self.assertEqual(veto["items"][0]["claim_id"], 1)
        self.assertEqual(veto["items"][1]["change"], "unchanged")
        self.assertEqual(veto["items"][1]["veto_effect"], "wrong_binary_to_abstain")
        contrast = result["authority"]["grounded_transitions"]["AUTH_PL_VETO_vs_AUTH_PL_ADV"]
        self.assertEqual(contrast["control_only_claim_ids"], [1])
        self.assertEqual(contrast["items"][0]["mechanism"], "mechanical_veto")
        self.assertEqual(result["approval_cross_tab"]["approved_false"]["n"], 2)
        self.assertEqual(result["repeat_noise"]["AUTH_PL_ADV"]["valid_pairs"], 1)
        self.assertEqual(result["repeat_noise"]["AUTH_PL_ADV"]["verdict_disagreements"], 0)


if __name__ == "__main__":
    unittest.main()
