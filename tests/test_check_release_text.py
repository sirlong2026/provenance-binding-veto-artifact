import json
import tempfile
import unittest
from pathlib import Path

from scripts import check_release_text as release


def write_jsonl(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ReleaseTextCheckTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        data = root / "data"
        data.mkdir()
        write_jsonl(data / "corpus.jsonl", [{
            "doc_id": 7, "title": "A title of the paper",
            "abstract": ["One two three four five six seven eight nine ten.", "Short."],
        }])
        write_jsonl(data / "claims_dev.jsonl", [{
            "id": 1, "claim": "Alpha beta gamma delta epsilon zeta theta iota.",
        }])
        self.corpus, self.claims = release.load_reference(data)
        self.target = root / "out"
        self.target.mkdir()

    def test_a_quoted_corpus_run_is_found_whatever_the_punctuation(self):
        (self.target / "notes.md").write_text(
            'The abstract says "one, two, three, four, five, six, seven, eight" in it.',
            encoding="utf-8",
        )
        report = release.check([self.target], self.corpus, self.claims)
        self.assertEqual(report, {"notes.md": 1})

    def test_fewer_than_eight_corpus_words_in_a_row_pass(self):
        (self.target / "notes.md").write_text(
            "One two three four five six seven is only seven words here.", encoding="utf-8",
        )
        self.assertEqual(release.check([self.target], self.corpus, self.claims), {})

    def test_five_words_of_a_claim_are_found(self):
        # A claim is short, so it takes a shorter run to count as a quotation.
        (self.target / "a.txt").write_text(
            "It says beta gamma delta epsilon zeta and more.", encoding="utf-8",
        )
        (self.target / "b.txt").write_text(
            "It says beta gamma epsilon delta zeta, or only four in a row: alpha beta "
            "gamma delta here.", encoding="utf-8",
        )
        report = release.check([self.target], self.corpus, self.claims)
        self.assertEqual(report, {"a.txt": 1})

    def test_json_csv_and_jsonl_strings_are_read_not_the_raw_bytes(self):
        (self.target / "summary.json").write_text(json.dumps({
            "score": [{"citation_errors": ["One two three four five six seven eight"]}],
        }), encoding="utf-8")
        (self.target / "scores.csv").write_text(
            "id,error\n1,\"One two three four five six seven eight nine\"\n", encoding="utf-8",
        )
        (self.target / "runs.jsonl").write_text(json.dumps({
            "content": "one two three four five six seven eight nine",
        }) + "\n", encoding="utf-8")
        report = release.check([self.target], self.corpus, self.claims)
        self.assertEqual(sorted(report), ["runs.jsonl", "scores.csv", "summary.json"])

    def test_a_clean_file_reports_nothing_and_a_missing_path_is_an_error(self):
        (self.target / "clean.json").write_text('{"grounded_count": 39}', encoding="utf-8")
        self.assertEqual(release.check([self.target], self.corpus, self.claims), {})
        # A path that is not there must not read as a clean file.
        with self.assertRaises(SystemExit):
            release.check([self.target / "absent"], self.corpus, self.claims)


if __name__ == "__main__":
    unittest.main()
