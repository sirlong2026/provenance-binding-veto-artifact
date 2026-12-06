import copy
import hashlib
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path

from scripts import run_ac_v3_control as control
from scripts import score_ac_v3_control as scoring
from scripts.ac_v2 import ROOT, load_v2_protocol
from scripts.run_ac import (
    _native_payload,
    build_provenance_ledger,
    canonical_digest,
    load_ac_prompts,
)

CONTROL_RUNNER_SHA256 = hashlib.sha256(
    Path(control.__file__).read_bytes()
).hexdigest()
BLOCKED_CLAIMS = [179, 971]
# The frozen run records carry SciFact-derived text and are not redistributed,
# so the tests that read them are skipped where the records are absent.
HAS_FROZEN_RUNS = all(
    (ROOT / name).exists() for name in (
        "results/ac_v2/pilot/canonical.jsonl",
        "results/ac_v2/downstream/transport_runs.jsonl",
        "results/ac_v2/downstream/authority_runs.jsonl",
    )
)
needs_frozen_runs = unittest.skipUnless(
    HAS_FROZEN_RUNS, "needs the frozen run records, which are not redistributed",
)


class FakeClient:
    model = "test-model"
    model_digest = "test-digest"
    url = "http://127.0.0.1:11435/api/chat"

    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages):
        self.calls.append(copy.deepcopy(messages))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        content = response if isinstance(response, str) else json.dumps(response)
        return {
            "message": {"content": content},
            "prompt_eval_count": 11,
            "eval_count": 17,
        }


@needs_frozen_runs
class ControlAuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.control = control.load_control_authorization(control.CONTROL_PATH)
        self.prompts = load_ac_prompts()
        self.downstream = control.load_downstream_protocol()
        self.control_prompts = control.load_control_prompts()

    def verify(self, control_config=None, control_prompts=None):
        control.verify_control_authorization(
            control_config or self.control, self.prompts, self.downstream,
            control_prompts or self.control_prompts,
        )

    def test_authorization_matches_the_released_files(self):
        self.verify()

    def test_authorization_is_required_and_cannot_reach_stage2(self):
        for key, value in (("authorized", False), ("stage2_authorized", True),
                           ("post_hoc", False)):
            changed = dict(self.control)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify(control_config=changed)

    def test_control_prompt_must_be_the_frozen_prompt_without_the_worker(self):
        for prompt in (
            self.prompts["finalizer_advisory"],
            self.prompts["finalizer_veto"],
            self.control_prompts[control.PROMPT_KEY] + " Consider the worker output.",
        ):
            with self.subTest(prompt=prompt[-40:]), self.assertRaises(ValueError):
                self.verify(control_prompts={control.PROMPT_KEY: prompt})

    def test_analysis_bands_are_fixed_and_cover_every_count(self):
        plan = self.control["analysis_plan"]
        bands = plan["interpretation_rule"]["bands"]
        covered = sorted(
            count for band in bands
            for count in range(band.get("G_min", 0), band.get("G_max", 60) + 1)
        )
        self.assertEqual(covered, list(range(61)))
        self.assertEqual(plan["reference_counts"], {"VT3_PROV": 33, "AUTH_PL_ADV": 41})
        self.assertTrue(plan["reported_regardless_of_outcome"])

    def test_planned_calls_cover_the_bridge_and_the_runnable_claims(self):
        planned = self.control["planned_new_model_calls"]
        self.assertEqual(planned, {"bridge": 20, "control": 60 - len(BLOCKED_CLAIMS)})
        self.assertLessEqual(
            sum(planned.values()), self.control["maximum_planned_new_model_calls"],
        )


class ControlArmTests(unittest.TestCase):
    def setUp(self):
        self.protocol = load_v2_protocol()
        self.downstream = control.load_downstream_protocol()
        self.control = control.load_control_authorization(control.CONTROL_PATH)
        self.control_prompts = control.load_control_prompts()
        self.sample = {
            "claim_id": 1,
            "split": "pilot",
            "claim": "Protein levels rise.",
            "evidence_pool_ids": "7",
        }
        self.documents = {
            7: {"doc_id": 7, "title": "Paper", "abstract": ["Protein levels rise."]},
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
        self.verifier = {
            "approved": False,
            "verdict": "REFUTE",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Independent abstention.",
        }
        self.finalizer = {
            "verdict": "SUPPORT",
            "citations": [{"doc_id": 7, "quote": "Protein levels rise."}],
            "rationale": "Finalizer disagrees.",
        }
        self.canonical = {
            "split": "pilot",
            "claim_id": 1,
            "worker": self.worker,
            "native_verifier": self.verifier,
            "calls": [],
        }
        self.canonical["canonical_sha256"] = canonical_digest(self.canonical)
        self.provenance = build_provenance_ledger(
            self.worker["ledger"], self.documents,
            self.protocol["evidence_version"], allowed_doc_ids={7},
        )

    def execute(self, client, canonical=None, verifier=None):
        return control.execute_control_arm(
            self.sample, self.documents, client, canonical or self.canonical,
            self.verifier if verifier is None else verifier, self.provenance,
            self.control_prompts, self.protocol, self.downstream, self.control,
        )

    def test_request_is_the_parent_payload_without_the_worker_draft(self):
        client = FakeClient([self.finalizer])
        record = self.execute(client)
        parent = _native_payload(self.sample, self.documents)
        worker_view = {key: value for key, value in self.worker.items() if key != "ledger"}
        parent.update({"worker": worker_view, "verifier": self.verifier})
        parent["ledger"] = self.provenance
        expected = copy.deepcopy(parent)
        del expected["worker"]
        self.assertEqual(sorted(expected), ["claim", "evidence", "ledger", "verifier"])
        system, user = client.calls[0]
        self.assertEqual(system["content"], self.control_prompts[control.PROMPT_KEY])
        self.assertNotIn("worker", system["content"])
        self.assertEqual(user["content"], json.dumps(expected, ensure_ascii=False))
        self.assertTrue(record["json_valid"])
        self.assertEqual(record["final"]["verdict"], "SUPPORT")
        self.assertFalse(record["veto_applied"])
        self.assertEqual(record["condition"], control.CONTROL_CONDITION)
        self.assertEqual(record["runner_sha256"], CONTROL_RUNNER_SHA256)
        self.assertEqual(
            record["parent_runner_sha256"], self.control["base"]["frozen_runner_sha256"],
        )
        self.assertEqual(
            record["control_prompts_sha256"], self.control["control_prompts_sha256"],
        )

    def test_unconvertible_worker_stays_dependency_blocked_without_a_call(self):
        client = FakeClient([])
        record = self.execute(client, canonical={"split": "pilot", "claim_id": 1,
                                                 "worker": None, "calls": []})
        self.assertEqual(client.calls, [])
        self.assertFalse(record["json_valid"])
        self.assertTrue(record["error"].startswith("Canonical"))
        self.assertEqual(record["final"], None)
        self.assertEqual(record["cost"], 0)

    def test_invalid_json_is_a_preserved_model_failure(self):
        record = self.execute(FakeClient(["not json"]))
        self.assertFalse(record["json_valid"])
        self.assertFalse(record["retryable"])
        self.assertEqual(len(record["calls"]), 1)

    def test_transport_failure_is_retryable(self):
        record = self.execute(FakeClient([urllib.error.URLError("connection reset")]))
        self.assertFalse(record["json_valid"])
        self.assertTrue(record["retryable"])
        self.assertIsNone(record["final"])


@needs_frozen_runs
class ControlBatchTests(unittest.TestCase):
    """Runs the batch code on the frozen inputs with a scripted client."""

    @classmethod
    def setUpClass(cls):
        cls.context = control.load_context(
            control._parse_args(["--phase", "control", "--authorize-control"]),
            "0.40.19",
        )
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def frozen_final(self, condition, claim_id):
        return self.context["frozen_by_key"][(condition, claim_id)]["final"]

    def test_context_cross_checks_the_frozen_inputs(self):
        self.assertEqual(len(self.context["samples"]), 60)
        self.assertEqual(len(self.context["transport"]), 300)
        self.assertEqual(len(self.context["authority"]), 240)
        self.assertEqual(len(self.context["frozen_by_key"]), 540)
        blocked = sorted(
            claim_id for claim_id in self.context["samples_by_id"]
            if not self.context["frozen_by_key"][("AUTH_PL_ADV", claim_id)]["json_valid"]
        )
        self.assertEqual(blocked, BLOCKED_CLAIMS)
        self.assertEqual(
            self.context["fingerprints"]["model_digest"],
            self.context["control"]["base"]["model_digest"],
        )

    def test_control_batch_makes_one_draft_free_call_per_convertible_claim(self):
        answers = [
            self.frozen_final("AUTH_PL_ADV", int(sample["claim_id"]))
            for sample in self.context["samples"]
            if int(sample["claim_id"]) not in BLOCKED_CLAIMS
        ]
        client = FakeClient(answers)
        path = Path(self.tmp.name) / "control_runs.jsonl"
        records = control.run_control_batch(self.context, client, path)
        self.assertEqual(len(records), 60)
        self.assertEqual(len(client.calls), 58)
        self.assertEqual(
            sorted(int(record["claim_id"]) for record in records if not record["json_valid"]),
            BLOCKED_CLAIMS,
        )
        for record, answer in zip(
            (record for record in records if record["json_valid"]), answers,
        ):
            self.assertEqual(record["final"], answer)
            system, user = record["calls"][0]["messages"]
            self.assertEqual(
                system["content"], self.context["control_prompts"][control.PROMPT_KEY],
            )
            payload = json.loads(user["content"])
            self.assertEqual(sorted(payload), ["claim", "evidence", "ledger", "verifier"])
            self.assertEqual(
                payload["verifier"], self.frozen_final("VT3_PROV", int(record["claim_id"])),
            )
        self.assertEqual(path.read_text(encoding="utf-8").count("\n"), 60)
        self.assertEqual(
            len(json.loads(path.read_text(encoding="utf-8").splitlines()[-1])["calls"]), 1,
        )

    def test_metadata_counts_calls_against_the_authorized_ceiling(self):
        answers = [{}] * (60 - len(BLOCKED_CLAIMS))
        client = FakeClient(answers)
        records = control.run_control_batch(
            self.context, client, Path(self.tmp.name) / "ceiling_runs.jsonl",
        )
        bridge = dict(self.context["fingerprints"], passed=True, claims=20,
                      new_model_calls=20)
        out = Path(self.tmp.name) / "ceiling"
        metadata = control.write_control_metadata(out, client, self.context, records, bridge)
        self.assertEqual(metadata["new_control_model_calls"], 58)
        self.assertEqual(metadata["dependency_blocked_records"], 2)
        self.assertEqual(metadata["total_new_model_calls"], 78)
        self.assertFalse(metadata["stage2_authorized"])
        self.assertNotIn("control_path_resolved", metadata["authorization"])
        with self.assertRaises(ValueError):
            control.write_control_metadata(out, client, self.context,
                                           records + records, bridge)

    def runnable_answers(self):
        return [
            self.frozen_final("AUTH_PL_ADV", int(sample["claim_id"]))
            for sample in self.context["samples"]
            if int(sample["claim_id"]) not in BLOCKED_CLAIMS
        ]

    def test_a_resume_repeats_only_the_transport_failure_and_keeps_the_rest(self):
        out = Path(self.tmp.name) / "resume"
        out.mkdir()
        path = out / "control_runs.jsonl"
        failing = [TimeoutError("timed out") if index == 19 else answer
                   for index, answer in enumerate(self.runnable_answers())]
        # A resumed file must come from the same runtime, so the client reports it.
        client = FakeFrozenClient(failing)
        control.run_control_batch(self.context, client, path)
        state_before = path.read_bytes()
        before = [json.loads(line) for line in state_before.splitlines()]
        failed_id = next(int(record["claim_id"]) for record in before if record["retryable"])
        self.assertEqual(len(before), 60)

        client = FakeFrozenClient(self.runnable_answers())
        final = control.run_control_batch(self.context, client, path, resume=True)
        # One call again, and the 59 records after and before it are still on disk.
        self.assertEqual(len(client.calls), 1)
        self.assertFalse(any(record.get("retryable") for record in final))
        self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 60)
        self.assertEqual(
            [int(record["claim_id"]) for record in json.loads("[" + ",".join(
                path.read_text(encoding="utf-8").splitlines()) + "]")],
            [int(record["claim_id"]) for record in final],
        )
        snapshot = out / "control_runs_attempt1.jsonl"
        self.assertEqual(snapshot.read_bytes(), state_before)
        earlier = {int(record["claim_id"]): record for record in before}
        for record in final:
            if int(record["claim_id"]) != failed_id:
                self.assertEqual(record, earlier[int(record["claim_id"])])

        # Resuming again neither calls the model nor keeps a second copy.
        idle = FakeFrozenClient([])
        self.assertEqual(control.run_control_batch(self.context, idle, path, resume=True), final)
        self.assertEqual(idle.calls, [])
        self.assertEqual([item.name for item in control.attempt_snapshots(path)],
                         ["control_runs_attempt1.jsonl"])
        bridge = dict(self.context["fingerprints"], passed=True, claims=20, new_model_calls=20)
        metadata = control.write_control_metadata(out, client, self.context, final, bridge)
        self.assertEqual(metadata["new_control_model_calls"], 58)
        self.assertEqual(metadata["transport_calls_repeated"], 1)
        self.assertEqual(metadata["model_requests_issued"], 79)
        # The authorized ceiling counts the request that failed as well.
        tight = dict(self.context, control=dict(
            self.context["control"], maximum_planned_new_model_calls=78,
        ))
        with self.assertRaises(ValueError):
            control.write_control_metadata(out, client, tight, final, bridge)

    def test_bridge_passes_when_frozen_outputs_are_reproduced(self):
        ids = self.context["control"]["bridge"]["claim_ids"]
        client = FakeClient([self.frozen_final("AUTH_PL_ADV", claim_id) for claim_id in ids])
        out = Path(self.tmp.name) / "bridge_ok"
        out.mkdir()
        records = control.run_bridge(
            self.context, client, out / "bridge_runs.jsonl",
        )
        self.assertEqual(len(client.calls), 20)
        self.assertEqual(len(records), 20)
        for record in records:
            # The replay reuses the frozen prompt and the full parent payload.
            system, user = record["calls"][0]["messages"]
            self.assertEqual(system["content"], self.context["prompts"]["finalizer_advisory"])
            self.assertIn("worker", json.loads(user["content"]))
        summary = control.summarize_bridge(records, self.context)
        # The scripted client cannot reproduce the model's raw JSON text, so the
        # raw-content match is informational; the rule does not use it.
        self.assertEqual(
            summary["matches"],
            {"same_input": 20, "valid": 20, "verdict": 20, "citations": 20,
             "rationale": 20, "content": 0},
        )
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["new_model_calls"], 20)
        (out / "bridge_result.json").write_text(json.dumps(summary), encoding="utf-8")
        self.assertTrue(control.require_bridge(out, self.context)["passed"])

    def test_bridge_fails_on_one_changed_verdict(self):
        ids = self.context["control"]["bridge"]["claim_ids"]
        answers = [self.frozen_final("AUTH_PL_ADV", claim_id) for claim_id in ids]
        flipped = "SUPPORT" if answers[0]["verdict"] == "ABSTAIN" else "ABSTAIN"
        answers[0] = dict(answers[0], verdict=flipped)
        records = control.run_bridge(
            self.context, FakeClient(answers), Path(self.tmp.name) / "bridge_bad.jsonl",
        )
        summary = control.summarize_bridge(records, self.context)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["matches"]["verdict"], 19)
        self.assertEqual(summary["matches"]["citations"], 20)

    def test_control_requires_a_passed_bridge_from_the_same_runtime(self):
        self.assertEqual(
            sorted(control.AGREEMENT_KEYS),
            sorted(self.context["fingerprints"]),
        )
        absent = Path(self.tmp.name) / "absent"
        absent.mkdir()
        with self.assertRaises(ValueError):
            control.require_bridge(absent, self.context)
        passed = dict(self.context["fingerprints"], passed=True, claims=20)
        (absent / "bridge_result.json").write_text(json.dumps(passed), encoding="utf-8")
        self.assertTrue(control.require_bridge(absent, self.context)["passed"])
        earlier = dict(self.context, fingerprints=dict(
            self.context["fingerprints"], ollama_version="0.40.18",
        ))
        with self.assertRaises(ValueError):
            control.require_bridge(absent, earlier)
        failed = dict(passed, passed=False)
        (absent / "bridge_result.json").write_text(json.dumps(failed), encoding="utf-8")
        with self.assertRaises(ValueError):
            control.require_bridge(absent, self.context)


class FakeFrozenClient(FakeClient):
    """A scripted client that reports the frozen model, as the scorer requires."""

    model = "qwen2.5:7b-instruct-q4_K_M"
    model_digest = "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"


@needs_frozen_runs
class ControlScoringTests(unittest.TestCase):
    """Scores a scripted control run whose outputs equal the parent arm's."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        out = Path(cls.tmp.name)
        cls.context = control.load_context(
            control._parse_args(["--phase", "control", "--authorize-control"]),
            "0.40.19",
        )
        FakeFrozenClient.model = cls.context["fingerprints"]["model"]
        FakeFrozenClient.model_digest = cls.context["fingerprints"]["model_digest"]

        def frozen_final(condition, claim_id):
            return cls.context["frozen_by_key"][(condition, claim_id)]["final"]

        ids = cls.context["control"]["bridge"]["claim_ids"]
        cls.bridge_records = control.run_bridge(
            cls.context, FakeFrozenClient([frozen_final("AUTH_PL_ADV", i) for i in ids]),
            out / "bridge_runs.jsonl",
        )
        cls.bridge = control.summarize_bridge(cls.bridge_records, cls.context)
        answers = [
            frozen_final("AUTH_PL_ADV", int(sample["claim_id"]))
            for sample in cls.context["samples"]
            if int(sample["claim_id"]) not in BLOCKED_CLAIMS
        ]
        cls.records = control.run_control_batch(
            cls.context, FakeFrozenClient(answers), out / "control_runs.jsonl",
        )
        cls.metadata = control.write_control_metadata(
            out, FakeFrozenClient(), cls.context, cls.records, cls.bridge,
        )
        cls.frozen_summary = json.loads(
            (ROOT / "results" / "ac_v2" / "downstream" / "downstream_summary.json")
            .read_text(encoding="utf-8")
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def score(self, records=None, metadata=None, bridge=None, bridge_records=None):
        summary, _ = scoring.build_summary(
            self.context,
            self.records if records is None else records,
            self.metadata if metadata is None else metadata,
            self.bridge if bridge is None else bridge,
            self.bridge_records if bridge_records is None else bridge_records,
            self.frozen_summary,
        )
        return summary

    def test_frozen_arms_rescore_to_the_released_counts(self):
        summary = self.score()
        self.assertTrue(
            summary["reference_reproduction"]["frozen_arms_rescored_to_released_counts"]
        )
        released = [summary["conditions"][name]["grounded_count"]
                    for name in scoring.REFERENCES]
        self.assertEqual(released, [33, 40, 41])
        self.assertEqual(
            summary["conditions"][control.PARENT_CONDITION]["valid_citation_outputs"], 58,
        )

    def test_outputs_equal_to_the_parent_arm_read_as_the_gain_without_the_draft(self):
        summary = self.score()
        self.assertEqual(
            summary["conditions"][control.CONTROL_CONDITION]["grounded_count"], 41,
        )
        self.assertEqual(summary["reading"]["grounded_correct"], 41)
        self.assertEqual(summary["reading"]["G_min"], 39)
        self.assertEqual(
            summary["transitions"][
                f"{control.CONTROL_CONDITION}_vs_{control.PARENT_CONDITION}"
            ],
            [],
        )
        against_verifier = summary["contrasts"][
            f"{control.CONTROL_CONDITION}_vs_VT3_PROV"
        ]
        self.assertEqual(
            (against_verifier["treatment_only"], against_verifier["control_only"],
             against_verifier["p_value"]),
            (8, 0, 0.0078125),
        )
        self.assertEqual(
            len(summary["transitions"][f"{control.CONTROL_CONDITION}_vs_VT3_PROV"]), 8,
        )
        self.assertEqual(summary["integrity"]["new_control_model_calls"], 58)
        self.assertEqual(summary["integrity"]["dependency_blocked_records"], 2)
        self.assertEqual(summary["call_counts"]["scoring_model_calls"], 0)
        self.assertFalse(summary["stage2_authorized"])

    def test_read_band_boundaries(self):
        bands = self.context["control"]["analysis_plan"]["interpretation_rule"]["bands"]
        self.assertEqual([scoring.read_band(g, bands)["G_max"] for g in (0, 35)], [35, 35])
        self.assertEqual([scoring.read_band(g, bands)["G_max"] for g in (36, 38)], [38, 38])
        self.assertEqual([scoring.read_band(g, bands)["G_min"] for g in (39, 60)], [39, 39])
        with self.assertRaises(ValueError):
            scoring.read_band(-1, bands)

    def test_a_request_carrying_the_worker_draft_is_rejected(self):
        tampered = copy.deepcopy(self.records)
        record = next(item for item in tampered if item["json_valid"])
        system, user = (dict(message) for message in record["calls"][0]["messages"])
        payload = json.loads(user["content"])
        payload["worker"] = {"verdict": "SUPPORT"}
        user["content"] = json.dumps(payload, ensure_ascii=False)
        record["calls"][0]["messages"] = [system, user]
        with self.assertRaises(ValueError):
            self.score(records=tampered)

    def test_records_from_another_runtime_or_arm_are_rejected(self):
        with self.assertRaises(ValueError):
            self.score(metadata=dict(self.metadata, model_digest="another-model"))
        with self.assertRaises(ValueError):
            self.score(bridge=dict(self.bridge, passed=False))
        unblocked = copy.deepcopy(self.records)
        next(item for item in unblocked if not item["json_valid"])["json_valid"] = True
        with self.assertRaises(ValueError):
            self.score(records=unblocked)

    def test_incomplete_or_failed_bridges_are_rejected(self):
        with self.assertRaises(ValueError):
            self.score(bridge_records=self.bridge_records[:19])
        changed = copy.deepcopy(self.bridge_records)
        flipped = "SUPPORT" if changed[0]["final"]["verdict"] == "ABSTAIN" else "ABSTAIN"
        changed[0]["final"] = dict(changed[0]["final"], verdict=flipped)
        with self.assertRaises(ValueError):
            self.score(bridge_records=changed)
        self.assertTrue(
            self.score()["integrity"]["runtime_bridge_recomputed_passed"]
        )

    def test_a_repeated_transport_call_is_counted_and_disclosed(self):
        integrity = self.score()["integrity"]
        self.assertEqual(integrity["transport_repeats"], [])
        self.assertEqual(integrity["model_requests_issued"], 58)
        # The bridge records are the frozen runner's; the control records are not.
        self.assertEqual(integrity["runner_sha256"], {
            hashlib.sha256(
                (ROOT / "scripts" / "run_ac_v2_downstream.py").read_bytes()
            ).hexdigest(): 20,
            CONTROL_RUNNER_SHA256: 60,
        })

        # A first attempt whose twentieth call times out, then a resume.
        out = Path(self.tmp.name) / "repeated"
        out.mkdir()
        path = out / "control_runs.jsonl"
        answers = [
            self.context["frozen_by_key"][("AUTH_PL_ADV", int(sample["claim_id"]))]["final"]
            for sample in self.context["samples"]
            if int(sample["claim_id"]) not in BLOCKED_CLAIMS
        ]
        failing = [TimeoutError("timed out") if index == 19 else answer
                   for index, answer in enumerate(answers)]
        control.run_control_batch(self.context, FakeFrozenClient(failing), path)
        control.run_control_batch(self.context, FakeFrozenClient(answers), path, resume=True)
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        kept = [json.loads(line) for line in
                (out / "control_runs_attempt1.jsonl").read_text(encoding="utf-8").splitlines()]
        failed_id = next(int(record["claim_id"]) for record in kept if record["retryable"])
        metadata = control.write_control_metadata(
            out, FakeFrozenClient(), self.context, records, self.bridge,
        )

        def score_with(runs=records, meta=metadata):
            return scoring.build_summary(
                self.context, runs, meta, self.bridge, self.bridge_records,
                self.frozen_summary, output_dir=out,
            )

        integrity = score_with()[0]["integrity"]
        self.assertEqual(
            [(item["claim_id"], item["error"]) for item in integrity["transport_repeats"]],
            [(failed_id, "timed out")],
        )
        self.assertEqual(integrity["earlier_attempt_snapshots"], ["control_runs_attempt1.jsonl"])
        self.assertEqual(integrity["model_requests_issued"], 59)
        self.assertEqual(integrity["new_control_model_calls"], 58)
        # The runner count in the metadata, the rule that only a transport failure
        # is repeated, and the rule that a record's runner source is at hand.
        with self.assertRaises(ValueError):
            score_with(meta=dict(metadata, transport_calls_repeated=0))
        replaced = copy.deepcopy(kept)
        next(record for record in replaced if record["json_valid"]).update(
            json_valid=False, final=None, error="Invalid JSON",
        )
        (out / "control_runs_attempt1.jsonl").write_text(
            "\n".join(json.dumps(record) for record in replaced) + "\n", encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            score_with()
        with self.assertRaises(ValueError):
            score_with(runs=[dict(records[0], runner_sha256="not-kept")] + records[1:])


if __name__ == "__main__":
    unittest.main()
