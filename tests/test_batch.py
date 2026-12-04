import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_pilot import run_batch


class FakeClient:
    model = "fake:q4"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def chat(self, messages):
        self.calls += 1
        value = self.outputs.pop(0)
        content = value if isinstance(value, str) else json.dumps(value)
        return {"message": {"content": content},
                "prompt_eval_count": 10, "eval_count": 5}


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {"split": "dev", "claim_id": claim_id, "claim": f"Claim {claim_id}",
             "evidence_pool_ids": "7"}
            for claim_id in (1, 2)
        ]
        self.documents = {7: {"doc_id": 7, "title": "Paper",
                              "abstract": ["A quoted sentence."]}}
        self.output = {
            "ledger": [], "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "A quoted sentence."}],
            "rationale": "Evidence supports the claim.",
        }

    def test_writes_one_serial_record_per_condition_and_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            client = FakeClient([self.output] * 4)
            records = run_batch(self.samples, self.documents, client, ["A", "B"],
                                path)
            self.assertEqual(len(records), 4)
            self.assertEqual(client.calls, 6)
            saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([(row["condition"], row["claim_id"]) for row in saved],
                             [("A", 1), ("A", 2), ("B", 1), ("B", 2)])

    def test_resume_rejects_records_with_missing_model_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            first_client = FakeClient([self.output])
            run_batch(self.samples[:1], self.documents, first_client, ["A"], path)

            second_client = FakeClient([])
            second_client.model_digest = "abc"
            with self.assertRaisesRegex(ValueError, "model digest"):
                run_batch(self.samples[:1], self.documents, second_client, ["A"],
                          path, resume=True)
            self.assertEqual(second_client.calls, 0)

    def test_resume_retries_only_transport_failures_without_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            first_client = FakeClient([self.output, self.output])
            original_chat = first_client.chat

            def flaky_chat(messages):
                if first_client.calls >= 2:
                    raise OSError("connection lost")
                return original_chat(messages)

            first_client.chat = flaky_chat
            run_batch(self.samples, self.documents, first_client, ["A"], path)
            self.assertEqual(len(first_client.outputs), 0)

            second_client = FakeClient([self.output, self.output])
            records = run_batch(self.samples, self.documents, second_client, ["A"],
                                path, resume=True)
            saved = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(second_client.calls, 2)
            self.assertEqual(len(saved), 2)
            self.assertTrue(all(row["json_valid"] for row in saved))
            self.assertEqual(len(records), 2)

    def test_resume_infers_legacy_transport_failures_for_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            first_client = FakeClient([self.output])
            original_chat = first_client.chat

            def flaky_chat(messages):
                if first_client.calls >= 1:
                    raise OSError("connection lost")
                return original_chat(messages)

            first_client.chat = flaky_chat
            run_batch(self.samples[:1], self.documents, first_client, ["A"], path)
            legacy = json.loads(path.read_text(encoding="utf-8"))
            legacy.pop("retryable")
            for call in legacy["calls"]:
                call.pop("retryable")
            path.write_text(json.dumps(legacy) + "\n", encoding="utf-8")

            second_client = FakeClient([self.output, self.output])
            records = run_batch(self.samples[:1], self.documents, second_client, ["A"],
                                path, resume=True)
            self.assertEqual(second_client.calls, 2)
            self.assertTrue(records[0]["json_valid"])

    def test_resume_infers_legacy_model_failures_as_nonretryable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            first_client = FakeClient([self.output, self.output, "not json"])
            run_batch(self.samples, self.documents, first_client, ["A"], path)
            legacy = [json.loads(line) for line in
                      path.read_text(encoding="utf-8").splitlines()]
            for record in legacy:
                record.pop("retryable")
                for call in record["calls"]:
                    call.pop("retryable")
            path.write_text("".join(json.dumps(record) + "\n" for record in legacy),
                            encoding="utf-8")

            second_client = FakeClient([])
            records = run_batch(self.samples, self.documents, second_client, ["A"],
                                path, resume=True)
            self.assertEqual(second_client.calls, 0)
            self.assertTrue(records[0]["json_valid"])
            self.assertFalse(records[1]["json_valid"])
            self.assertIn("Invalid JSON", records[1]["error"])

    def test_resume_preserves_nonretryable_model_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            first_client = FakeClient([self.output, self.output, "not json"])
            run_batch(self.samples, self.documents, first_client, ["A"], path)

            second_client = FakeClient([])
            records = run_batch(self.samples, self.documents, second_client, ["A"],
                                path, resume=True)
            self.assertEqual(second_client.calls, 0)
            self.assertEqual(len(records), 2)
            self.assertTrue(records[0]["json_valid"])
            self.assertFalse(records[1]["json_valid"])
            self.assertIn("Invalid JSON", records[1]["error"])


if __name__ == "__main__":
    unittest.main()
