import csv
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

from scripts import verify_manifest_rebuild as verify

SAMPLE = ("split,claim_id,claim,label,gold_doc_ids,cited_doc_ids,distractor_doc_ids,"
          "evidence_pool_ids")
EVIDENCE = "split,claim_id,doc_id,role,similarity_score,title,abstract_json"
SAMPLE_ROWS = [
    ["pilot", 1, "Claim one.", "SUPPORT", "7", "", "8,9", "7,8,9"],
    ["pilot", 2, "Claim two.", "CONTRADICT", "7", "", "8,9", "7,8,9"],
]
EVIDENCE_ROWS = [
    ["pilot", 1, 7, "gold", "", "Title", '["Sentence."]'],
    ["pilot", 1, 8, "distractor", "0.8123456789012345", "Title", '["Sentence."]'],
    ["pilot", 2, 7, "gold", "", "Title", '["Sentence."]'],
]


def write_csv(path: Path, header: str, rows: list) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header.split(","))
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ManifestRebuildCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.frozen = root / "frozen"
        self.rebuilt = root / "rebuilt"
        self.frozen.mkdir()
        write_csv(self.frozen / "sample_manifest.csv", SAMPLE, SAMPLE_ROWS)
        write_csv(self.frozen / "evidence_manifest.csv", EVIDENCE, EVIDENCE_ROWS)
        shutil.copytree(self.frozen, self.rebuilt)

    def published(self, structural_only=False):
        values = {}
        for name in verify.FILES:
            values[f"{name}.structural"] = verify.structural_sha256(self.frozen / name)
            if not structural_only:
                values[name] = sha256(self.frozen / name)
        return values

    def edit_evidence(self, row, column, value):
        path = self.rebuilt / "evidence_manifest.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        rows[row + 1][EVIDENCE.split(",").index(column)] = value
        with path.open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows(rows)

    def test_an_identical_rebuild_passes_against_the_published_digests(self):
        result = verify.check(self.rebuilt, self.frozen, self.published())
        self.assertTrue(result["passed"])
        evidence = result["evidence_manifest.csv"]
        self.assertTrue(evidence["byte_identical_to_frozen"])
        self.assertTrue(evidence["matches_published_sha256"])
        self.assertTrue(evidence["matches_published_structural_sha256"])
        # Gold rows carry an empty similarity score; that is not a difference.
        self.assertEqual(evidence["structural_differences"], 0)
        self.assertEqual(result["sample_manifest.csv"]["rows"], 2)

    def test_structural_digest_leaves_out_the_similarity_column(self):
        before = verify.structural_sha256(self.rebuilt / "evidence_manifest.csv")
        self.edit_evidence(1, "similarity_score", "0.5")
        self.assertEqual(
            verify.structural_sha256(self.rebuilt / "evidence_manifest.csv"), before,
        )

    def test_a_changed_selection_fails_even_without_a_frozen_copy(self):
        self.edit_evidence(1, "doc_id", "9")
        without_copy = verify.check(self.rebuilt, None, self.published(structural_only=True))
        self.assertFalse(without_copy["passed"])
        self.assertFalse(
            without_copy["evidence_manifest.csv"]["matches_published_structural_sha256"]
        )
        with_copy = verify.check(self.rebuilt, self.frozen)
        self.assertFalse(with_copy["passed"])
        self.assertEqual(with_copy["evidence_manifest.csv"]["structural_differences"], 1)
        self.assertIn("column doc_id",
                      with_copy["evidence_manifest.csv"]["first_differences"][0])

    def test_similarity_digits_may_drift_without_failing_the_structural_check(self):
        self.edit_evidence(1, "similarity_score", "0.8123456789012350")
        result = verify.check(self.rebuilt, self.frozen, self.published(structural_only=True))
        self.assertTrue(result["passed"])
        self.assertFalse(result["evidence_manifest.csv"]["byte_identical_to_frozen"])
        # Enough drift to be a different number is reported against a frozen copy.
        self.edit_evidence(1, "similarity_score", "0.812346")
        result = verify.check(self.rebuilt, self.frozen)
        self.assertFalse(result["passed"])
        self.assertEqual(result["evidence_manifest.csv"]["structural_differences"], 1)

    def test_a_cleared_score_on_a_distractor_row_is_a_difference(self):
        self.edit_evidence(1, "similarity_score", "")
        self.assertFalse(verify.check(self.rebuilt, self.frozen)["passed"])

    def test_a_full_file_digest_that_does_not_match_fails_the_check(self):
        self.edit_evidence(1, "similarity_score", "0.8123456789012350")
        result = verify.check(self.rebuilt, None, self.published())
        self.assertFalse(result["passed"])
        self.assertFalse(result["evidence_manifest.csv"]["matches_published_sha256"])
        self.assertTrue(
            result["evidence_manifest.csv"]["matches_published_structural_sha256"]
        )

    def test_a_missing_file_fails_the_check(self):
        (self.rebuilt / "sample_manifest.csv").unlink()
        result = verify.check(self.rebuilt, self.frozen, self.published())
        self.assertFalse(result["passed"])
        self.assertFalse(result["sample_manifest.csv"]["present"])


if __name__ == "__main__":
    unittest.main()
