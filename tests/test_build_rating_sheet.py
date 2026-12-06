import unittest

from scripts import build_rating_sheet


def fake_records():
    return [
        {
            "claim_id": claim_id,
            "condition": condition,
            "claim": f"Claim {claim_id}",
            "gold_label": "SUPPORT" if claim_id % 2 else "REFUTE",
            "verdict": "SUPPORT",
            "grounded_correct": True,
            "evidence_verdict": "supports_gold",
            "note": "an earlier judgement that must not reach the sheet",
            "citation_checks": [
                {"doc_id": 7, "quote": "Quoted sentence.", "known_doc": True},
            ],
        }
        for claim_id in range(1, 21)
        for condition in ("VT3_PROV", "AUTH_PL_ADV")
    ]


class RatingSheetTests(unittest.TestCase):
    def test_sheet_hides_everything_but_claim_label_and_quotations(self):
        rows, key = build_rating_sheet.build_rows(fake_records())
        self.assertEqual(len(rows), 40)
        self.assertEqual(sorted(key), [f"R{position:02d}" for position in range(1, 41)])
        for row in rows:
            self.assertEqual(
                sorted(row), ["cited_evidence", "claim", "gold_label", "record_id"],
            )
            self.assertIn("[doc 7] Quoted sentence.", row["cited_evidence"])
        hidden = ("condition", "verdict", "grounded_correct", "evidence_verdict", "note",
                  "VT3_PROV", "AUTH_PL_ADV", "earlier judgement")
        text = build_rating_sheet.json.dumps(rows, ensure_ascii=False)
        for word in hidden:
            self.assertNotIn(word, text)
        for column in build_rating_sheet.COLUMNS:
            self.assertEqual(
                any(word in column for word in ("verdict", "condition", "grounded")),
                False,
            )

    def test_key_covers_both_conditions_of_every_claim(self):
        _, key = build_rating_sheet.build_rows(fake_records())
        pairs = sorted((entry["claim_id"], entry["condition"]) for entry in key.values())
        self.assertEqual(len(set(pairs)), 40)
        self.assertEqual(
            sorted({claim_id for claim_id, _ in pairs}), list(range(1, 21)),
        )

    def test_order_is_shuffled_and_reproducible(self):
        first, _ = build_rating_sheet.build_rows(fake_records())
        second, _ = build_rating_sheet.build_rows(fake_records())
        self.assertEqual(first, second)
        self.assertNotEqual(
            [row["claim"] for row in first],
            [record["claim"] for record in fake_records()],
        )

    def test_requires_the_full_audit(self):
        with self.assertRaises(ValueError):
            build_rating_sheet.build_rows(fake_records()[:39])


if __name__ == "__main__":
    unittest.main()
