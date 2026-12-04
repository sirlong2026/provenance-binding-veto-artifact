import copy
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path

from scripts.ac_v2 import load_v2_protocol
from scripts.run_ac_v2 import (
    execute_v2_record,
    run_v2_pilot,
    score_v2_pilot,
)


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.model = "test-model"
        self.model_digest = "test-digest"
        self.url = "http://127.0.0.1:11435/api/chat"

    def chat(self, messages, schema):
        self.calls.append({"messages": messages, "schema": schema})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class AcV2RunnerTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_v2_protocol()
        self.protocol["pilot"]["authorized"] = True
        self.prompts = {"worker": "Frozen worker prompt."}
        self.documents = {
            7: {"doc_id": 7, "abstract": ["Protein levels rise."]},
        }
        self.sample = {
            "claim_id": 1,
            "split": "pilot",
            "claim": "Protein levels rise.",
            "evidence_pool_ids": "7",
        }
        self.worker = {
            "ledger": [{
                "evidence_id": "7:0",
                "quote": "Protein levels rise.",
                "relation": "SUPPORT",
                "verification_status": "verified",
            }],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "The source supports the claim.",
        }
        self.native_record = {
            "claim_id": 1,
            "native_verifier": {
                "approved": True,
                "verdict": "SUPPORT",
                "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
                "rationale": "Independent verification.",
            },
        }

    def response(self, worker=None, content=None):
        return {
            "message": {"content": content if content is not None else json.dumps(worker)},
            "prompt_eval_count": 11,
            "eval_count": 17,
        }

    def test_constrained_worker_call_preserves_prompt_and_reuses_native_verifier(self):
        client = FakeClient([self.response(self.worker)])
        record = execute_v2_record(
            self.sample, self.documents, client, self.prompts, self.protocol,
            self.native_record,
        )
        self.assertEqual(record["worker"], self.worker)
        self.assertEqual(record["native_verifier"], self.native_record["native_verifier"])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["messages"], [
            {"role": "system", "content": "Frozen worker prompt."},
            {"role": "user", "content": json.dumps({
                "claim": "Protein levels rise.",
                "evidence": "[doc_id=7] \n0: Protein levels rise.",
            }, ensure_ascii=False)},
        ])
        schema = client.calls[0]["schema"]
        self.assertEqual(
            schema["properties"]["ledger"]["items"]["oneOf"][0]["properties"]
            ["evidence_id"]["const"],
            "7:0",
        )
        self.assertTrue(record["validation"]["fully_convertible"])
        self.assertEqual(record["input_tokens"], 11)
        self.assertEqual(record["output_tokens"], 17)

    def test_invalid_json_is_preserved_as_nonretryable_model_failure(self):
        client = FakeClient([self.response(content="{")])
        record = execute_v2_record(
            self.sample, self.documents, client, self.prompts, self.protocol,
            self.native_record,
        )
        self.assertIsNone(record["worker"])
        self.assertFalse(record["retryable"])
        self.assertIn("Invalid JSON", record["error"])
        self.assertIsNone(record["calls"][0]["parsed"])

    def test_transport_failure_is_retryable(self):
        client = FakeClient([TimeoutError("transport interrupted")])
        record = execute_v2_record(
            self.sample, self.documents, client, self.prompts, self.protocol,
            self.native_record,
        )
        self.assertIsNone(record["worker"])
        self.assertTrue(record["retryable"])
        self.assertIn("transport interrupted", record["error"])

    def test_http_request_error_is_nonretryable(self):
        error = urllib.error.HTTPError(
            "http://127.0.0.1:11435/api/chat", 400, "Bad Request", {}, None,
        )
        client = FakeClient([error])
        record = execute_v2_record(
            self.sample, self.documents, client, self.prompts, self.protocol,
            self.native_record,
        )
        self.assertFalse(record["retryable"])
        self.assertIn("HTTP Error 400", record["error"])

    def test_schema_invalid_output_is_nonretryable(self):
        invalid = copy.deepcopy(self.worker)
        invalid["ledger"][0]["quote"] = "Not the source sentence."
        client = FakeClient([self.response(invalid)])
        record = execute_v2_record(
            self.sample, self.documents, client, self.prompts, self.protocol,
            self.native_record,
        )
        self.assertEqual(record["worker"], invalid)
        self.assertFalse(record["retryable"])
        self.assertFalse(record["validation"]["fully_convertible"])
        self.assertIn("validation failed", record["error"])

    def test_resume_retries_transport_failure_only(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "canonical.jsonl"
            first = FakeClient([TimeoutError("transport interrupted")])
            run_v2_pilot(
                [self.sample], self.documents, first, self.prompts, self.protocol,
                {1: self.native_record}, output,
            )
            second = FakeClient([self.response(self.worker)])
            records = run_v2_pilot(
                [self.sample], self.documents, second, self.prompts, self.protocol,
                {1: self.native_record}, output, resume=True,
            )
            self.assertEqual(len(second.calls), 1)
            self.assertEqual(records[0]["worker"], self.worker)
            self.assertFalse(records[0]["retryable"])

    def test_resume_never_retries_invalid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "canonical.jsonl"
            first = FakeClient([self.response(content="{")])
            run_v2_pilot(
                [self.sample], self.documents, first, self.prompts, self.protocol,
                {1: self.native_record}, output,
            )
            second = FakeClient([self.response(self.worker)])
            records = run_v2_pilot(
                [self.sample], self.documents, second, self.prompts, self.protocol,
                {1: self.native_record}, output, resume=True,
            )
            self.assertEqual(len(second.calls), 0)
            self.assertIsNone(records[0]["worker"])
            self.assertFalse(records[0]["retryable"])

    def test_unauthorized_pilot_makes_no_model_call(self):
        protocol = load_v2_protocol()
        protocol["pilot"]["authorized"] = False
        client = FakeClient([self.response(self.worker)])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                run_v2_pilot(
                    [self.sample], self.documents, client, self.prompts, protocol,
                    {1: self.native_record}, Path(directory) / "canonical.jsonl",
                )
        self.assertEqual(client.calls, [])

    def test_gate_score_uses_saved_validations_without_model_calls(self):
        client = FakeClient([self.response(self.worker)])
        record = execute_v2_record(
            self.sample, self.documents, client, self.prompts, self.protocol,
            self.native_record,
        )
        protocol = copy.deepcopy(self.protocol)
        protocol["pilot"]["expected_claims"] = 1
        result = score_v2_pilot([record], protocol)
        self.assertTrue(result["passed"])
        self.assertEqual(result["model_calls"], 0)


if __name__ == "__main__":
    unittest.main()
