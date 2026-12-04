import inspect
import json
import unittest
from unittest.mock import MagicMock, patch

import yaml

from scripts.run_pilot import (
    OllamaClient,
    ROOT,
    _model_digest,
    call_roles,
    execute_condition,
    parse_json_content,
)


class FakeOllama:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.requests = []

    def chat(self, messages):
        self.requests.append(messages)
        content = json.dumps(self.outputs.pop(0))
        return {
            "message": {"content": content},
            "prompt_eval_count": 10,
            "eval_count": 5,
            "total_duration": 1_000_000_000,
        }


class RunnerTests(unittest.TestCase):
    def test_model_configuration_matches_client_parameters(self):
        config = yaml.safe_load((ROOT / "configs" / "model.yaml").read_text(encoding="utf-8"))
        parameters = inspect.signature(OllamaClient).parameters
        self.assertLessEqual(set(config), set(parameters))

    def test_model_digest_uses_api_tags_endpoint(self):
        client = OllamaClient()
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "models": [
                {"name": "other", "digest": "wrong"},
                {"name": client.model, "digest": "abc"},
            ]
        }).encode("utf-8")
        with patch("scripts.run_pilot.urllib.request.urlopen", return_value=response) as call:
            _model_digest(client)
        self.assertEqual(call.call_args.args[0].full_url,
                         "http://127.0.0.1:11434/api/tags")
        self.assertEqual(client.model_digest, "abc")

    def test_missing_model_digest_is_rejected(self):
        client = OllamaClient()
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"models":[]}'
        with patch("scripts.run_pilot.urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "digest"):
                _model_digest(client)

    def setUp(self):
        self.sample = {
            "split": "pilot", "claim_id": 42,
            "claim": "Protein levels rise.",
            "evidence_pool_ids": "7,8",
        }
        self.documents = {
            7: {"doc_id": 7, "title": "Protein study",
                "abstract": ["Protein levels rise.", "Cells were measured."]},
            8: {"doc_id": 8, "title": "Cell study",
                "abstract": ["The sample included mice."]},
        }
        self.worker = {
            "ledger": [{"evidence_id": "7:0", "quote": "Protein levels rise.",
                        "relation": "SUPPORT", "verification_status": "verified"}],
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "The abstract reports an increase.",
        }
        self.verifier = {
            "approved": False, "verdict": "REFUTE",
            "citations": [{"doc_id": 8, "quote": "The sample included mice."}],
            "rationale": "Independent review rejects the claim.",
        }
        self.final = {
            "verdict": "REFUTE",
            "citations": [{"doc_id": 8, "quote": "The sample included mice."}],
            "rationale": "Verifier veto applied.",
        }

    def test_call_roles_match_locked_call_counts(self):
        self.assertEqual(call_roles("A"), ["worker_initial", "worker_restart"])
        self.assertEqual(call_roles("C"), ["worker_initial", "worker_restart"])
        for condition in ("B", "D", "E"):
            self.assertEqual(len(call_roles(condition)), 3)

    def test_parses_fenced_json(self):
        self.assertEqual(parse_json_content('```json\n{"verdict":"SUPPORT"}\n```'),
                         {"verdict": "SUPPORT"})

    def test_chat_condition_restarts_without_worker_rationale(self):
        restarted = dict(self.worker, rationale="A different post-restart rationale.")
        client = FakeOllama([self.worker, restarted])
        run = execute_condition("A", self.sample, self.documents, client)
        self.assertEqual(len(run["calls"]), 2)
        self.assertEqual(run["final"], restarted)
        restart_payload = json.loads(client.requests[1][1]["content"])
        self.assertNotIn("The abstract reports an increase.", json.dumps(restart_payload))
        self.assertNotIn("ledger", restart_payload)

    def test_verifier_is_blind_and_finalizer_honors_veto(self):
        client = FakeOllama([self.worker, self.verifier, self.final])
        run = execute_condition("B", self.sample, self.documents, client)
        self.assertEqual([call["role"] for call in run["calls"]],
                         ["worker_initial", "verifier", "finalizer"])
        verifier_payload = json.loads(client.requests[1][1]["content"])
        self.assertNotIn("worker", verifier_payload)
        self.assertNotIn("verdict", verifier_payload)
        self.assertNotIn("The abstract reports an increase.", json.dumps(verifier_payload))
        finalizer_payload = json.loads(client.requests[2][1]["content"])
        self.assertEqual(finalizer_payload["verifier"], self.verifier)
        self.assertEqual(run["final"], self.final)

    def test_verifier_veto_cannot_be_overridden_by_finalizer(self):
        client = FakeOllama([self.worker, self.verifier, self.worker])
        run = execute_condition("B", self.sample, self.documents, client)
        self.assertEqual(run["final"]["verdict"], "REFUTE")
        self.assertEqual(run["final"]["citations"], self.verifier["citations"])

    def test_persistent_verifier_condition_exposes_ledger_only_to_finalizer(self):
        client = FakeOllama([self.worker, self.verifier, self.final])
        run = execute_condition("D", self.sample, self.documents, client)
        self.assertEqual(len(run["calls"]), 3)
        verifier_payload = json.loads(client.requests[1][1]["content"])
        finalizer_payload = json.loads(client.requests[2][1]["content"])
        self.assertNotIn("ledger", verifier_payload)
        self.assertIn("ledger", finalizer_payload)

    def test_critic_returns_advice_and_finalizer_keeps_final_authority(self):
        critic = {"suggestions": ["Check the cited sentence."],
                  "citation_issues": [], "recommended_verdict": "NONE"}
        client = FakeOllama([self.worker, critic, self.final])
        run = execute_condition("E", self.sample, self.documents, client)
        self.assertEqual([call["role"] for call in run["calls"]],
                         ["worker_initial", "critic", "finalizer"])
        self.assertEqual(run["final"], self.final)
        finalizer_payload = json.loads(client.requests[2][1]["content"])
        self.assertIn("suggestions", finalizer_payload["critic"])

    def test_malformed_worker_output_is_recorded_without_extra_call(self):
        client = FakeOllama([])
        client.chat = lambda messages: {
            "message": {"content": "not json"},
            "prompt_eval_count": 10, "eval_count": 5,
            "total_duration": 1_000_000_000,
        }
        run = execute_condition("A", self.sample, self.documents, client)
        self.assertEqual(len(run["calls"]), 1)
        self.assertIsNone(run["final"])
        self.assertFalse(run["json_valid"])
        self.assertIn("JSON", run["error"])

    def test_transport_failure_is_recorded_as_an_attempted_call(self):
        client = FakeOllama([])
        client.chat = lambda messages: (_ for _ in ()).throw(OSError("connection lost"))
        run = execute_condition("A", self.sample, self.documents, client)
        self.assertEqual(len(run["calls"]), 1)
        self.assertEqual(run["calls"][0]["role"], "worker_initial")
        self.assertIsNone(run["calls"][0]["parsed"])
        self.assertIn("connection lost", run["error"])

    def test_non_boolean_verifier_approval_stops_before_finalizer(self):
        verifier = dict(self.verifier, approved="false")
        client = FakeOllama([self.worker, verifier, self.final])
        run = execute_condition("B", self.sample, self.documents, client)
        self.assertEqual(len(run["calls"]), 2)
        self.assertFalse(run["json_valid"])
        self.assertIn("approved", run["error"])

    def test_worker_ledger_must_be_an_array(self):
        worker = dict(self.worker, ledger={"evidence_id": "7:0"})
        client = FakeOllama([worker, self.worker])
        run = execute_condition("C", self.sample, self.documents, client)
        self.assertEqual(len(run["calls"]), 1)
        self.assertFalse(run["json_valid"])
        self.assertIn("ledger", run["error"])


if __name__ == "__main__":
    unittest.main()
