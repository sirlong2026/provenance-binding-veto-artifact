import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_manifest import (
    build_evidence_pool,
    create_manifest_rows,
    select_distractors,
    select_full_study,
    split_claims,
    write_manifest_files,
)


class SplitClaimsTests(unittest.TestCase):
    def setUp(self):
        self.claims = [
            {"id": 1, "claim": "S1", "evidence": {101: [{"label": "SUPPORT", "sentences": [0]}]}},
            {"id": 2, "claim": "S2", "evidence": {102: [{"label": "SUPPORT", "sentences": [0]}]}},
            {"id": 3, "claim": "S3", "evidence": {103: [{"label": "SUPPORT", "sentences": [0]}]}},
            {"id": 4, "claim": "S4", "evidence": {104: [{"label": "SUPPORT", "sentences": [0]}]}},
            {"id": 5, "claim": "S5", "evidence": {105: [{"label": "SUPPORT", "sentences": [0]}]}},
            {"id": 6, "claim": "C1", "evidence": {201: [{"label": "CONTRADICT", "sentences": [0]}]}},
            {"id": 7, "claim": "C2", "evidence": {202: [{"label": "CONTRADICT", "sentences": [0]}]}},
            {"id": 8, "claim": "C3", "evidence": {203: [{"label": "CONTRADICT", "sentences": [0]}]}},
            {"id": 9, "claim": "C4", "evidence": {204: [{"label": "CONTRADICT", "sentences": [0]}]}},
            {"id": 10, "claim": "C5", "evidence": {205: [{"label": "CONTRADICT", "sentences": [0]}]}},
            {"id": 11, "claim": "NEI", "evidence": {}},
        ]

    def test_splits_are_balanced_disjoint_and_exclude_nei(self):
        result = split_claims(
            self.claims, seed=7, dev_per_label=2,
            pilot_per_label=2, holdout_per_label=1,
        )
        self.assertEqual({name: len(ids) for name, ids in result.items()}, {
            "dev": 4, "pilot": 4, "holdout": 2,
        })
        all_ids = [claim_id for ids in result.values() for claim_id in ids]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertNotIn(11, all_ids)
        by_id = {claim["id"]: claim["claim"] for claim in self.claims}
        for name, ids in result.items():
            labels = {by_id[claim_id][0] for claim_id in ids}
            self.assertEqual(labels, {"S", "C"})

    def test_same_seed_reproduces_partition(self):
        kwargs = {"seed": 7, "dev_per_label": 2, "pilot_per_label": 2,
                  "holdout_per_label": 1}
        self.assertEqual(split_claims(self.claims, **kwargs),
                         split_claims(self.claims, **kwargs))

    def test_insufficient_class_members_are_rejected(self):
        with self.assertRaises(ValueError):
            split_claims(self.claims, seed=7, dev_per_label=3,
                         pilot_per_label=3, holdout_per_label=1)


class EvidencePoolTests(unittest.TestCase):
    def setUp(self):
        self.corpus = {
            1: {"doc_id": 1, "title": "Gold A", "abstract": ["Protein levels rise."]},
            2: {"doc_id": 2, "title": "Gold B", "abstract": ["Cells were measured."]},
            3: {"doc_id": 3, "title": "Near", "abstract": ["Protein levels rise sharply."]},
            4: {"doc_id": 4, "title": "Other", "abstract": ["Mice were weighed."]},
            5: {"doc_id": 5, "title": "Also near", "abstract": ["Protein levels increase."]},
        }
        self.claim = {
            "id": 42,
            "claim": "Protein levels rise.",
            "evidence": {
                1: [{"label": "SUPPORT", "sentences": [0]}],
                2: [{"label": "SUPPORT", "sentences": [0]}],
            },
        }

    def test_selects_highest_similarity_non_gold_documents(self):
        scores = {3: 0.9, 4: 0.1, 5: 0.8}
        result = select_distractors(
            self.claim, self.corpus,
            similarity=lambda claim, doc_id: scores[doc_id],
            gold_doc_ids=[1, 2], count=2,
        )
        self.assertEqual(result, [3, 5])

    def test_breaks_similarity_ties_by_document_id(self):
        result = select_distractors(
            self.claim, self.corpus,
            similarity=lambda claim, doc_id: 0.5,
            gold_doc_ids=[1, 2], count=2,
        )
        self.assertEqual(result, [3, 4])

    def test_rejects_too_few_distractor_candidates(self):
        with self.assertRaises(ValueError):
            select_distractors(
                self.claim, self.corpus,
                similarity=lambda claim, doc_id: 0.5,
                gold_doc_ids=[1, 2, 4, 5], count=2,
            )

    def test_rejects_gold_document_as_distractor(self):
        with self.assertRaises(ValueError):
            build_evidence_pool(self.claim, self.corpus, [1, 3])

    def test_creates_sample_and_evidence_rows_for_all_gold_documents(self):
        sample_rows, evidence_rows = create_manifest_rows(
            "pilot", [self.claim], self.corpus,
            similarity=lambda claim, doc_id: {3: 0.9, 4: 0.1, 5: 0.8}[doc_id],
        )
        self.assertEqual(len(sample_rows), 1)
        self.assertEqual(sample_rows[0]["claim_id"], 42)
        self.assertEqual(sample_rows[0]["label"], "SUPPORT")
        self.assertEqual(sample_rows[0]["gold_doc_ids"], "1,2")
        self.assertEqual(sample_rows[0]["distractor_doc_ids"], "3,5")
        self.assertEqual(sample_rows[0]["evidence_pool_ids"], "1,2,3,5")
        self.assertEqual(len(evidence_rows), 4)
        self.assertEqual([row["doc_id"] for row in evidence_rows], [1, 2, 3, 5])
        self.assertEqual([row["role"] for row in evidence_rows],
                         ["gold", "gold", "distractor", "distractor"])


class FullStudyTests(unittest.TestCase):
    def test_combines_holdout_with_balanced_train_sample(self):
        holdout = [
            {"id": claim_id, "claim": f"H{claim_id}",
             "evidence": {100 + claim_id: [{"label": label, "sentences": [0]}]}}
            for label, start in (("SUPPORT", 1), ("CONTRADICT", 11))
            for claim_id in range(start, start + 5)
        ]
        train = [
            {"id": claim_id, "claim": f"T{claim_id}",
             "evidence": {100 + claim_id: [{"label": label, "sentences": [0]}]}}
            for label, start in (("SUPPORT", 101), ("CONTRADICT", 201))
            for claim_id in range(start, start + 7)
        ]
        result = select_full_study(holdout, train, seed=7, train_per_label=5)
        self.assertEqual(len(result), 20)
        self.assertEqual(len(set(result)), 20)
        self.assertTrue(set(range(1, 6)).issubset(result))
        self.assertTrue(set(range(11, 16)).issubset(result))
        by_id = {claim["id"]: claim for claim in holdout + train}
        labels = [
            next(iter(claim["evidence"].values()))[0]["label"]
            for claim_id in result for claim in [by_id[claim_id]]
        ]
        self.assertEqual(labels.count("SUPPORT"), 10)
        self.assertEqual(labels.count("CONTRADICT"), 10)


class ManifestFileTests(unittest.TestCase):
    def test_writes_combined_and_subset_manifests_with_metadata(self):
        sample_rows = [
            {"split": "dev", "claim_id": 1, "claim": "A", "label": "SUPPORT",
             "gold_doc_ids": "10", "cited_doc_ids": "10",
             "distractor_doc_ids": "11,12", "evidence_pool_ids": "10,11,12"},
            {"split": "full", "claim_id": 2, "claim": "B", "label": "CONTRADICT",
             "gold_doc_ids": "20", "cited_doc_ids": "20",
             "distractor_doc_ids": "21,22", "evidence_pool_ids": "20,21,22"},
        ]
        evidence_rows = [
            {"split": "dev", "claim_id": 1, "doc_id": 10, "role": "gold",
             "similarity_score": "", "title": "Gold", "abstract_json": '["Text"]'},
            {"split": "full", "claim_id": 2, "doc_id": 20, "role": "gold",
             "similarity_score": "", "title": "Gold", "abstract_json": '["Text"]'},
        ]
        metadata = {"seed": 7, "dev_count": 300}
        with tempfile.TemporaryDirectory() as directory:
            write_manifest_files(directory, sample_rows, evidence_rows, metadata)
            root = Path(directory)
            with (root / "sample_manifest.csv").open(encoding="utf-8", newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 2)
            with (root / "evidence_manifest.csv").open(encoding="utf-8", newline="") as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 2)
            with (root / "dev_manifest.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
                self.assertEqual([row["claim_id"] for row in rows], ["1"])
            with (root / "full_study_manifest.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
                self.assertEqual([row["claim_id"] for row in rows], ["2"])
            self.assertEqual(json.loads((root / "manifest_metadata.json").read_text(encoding="utf-8")),
                             metadata)


if __name__ == "__main__":
    unittest.main()
