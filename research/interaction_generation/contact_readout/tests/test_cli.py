import base64
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from interaction_generation.contact_readout import __main__ as cli
from interaction_generation.contact_readout.backends import Backend, make_backend
from interaction_generation.contact_readout.protocol import normalize

PNG = b"\x89PNG\r\n\x1a\nfixture"
TRANSCRIPT = """pelvis | seat | contact | support | visible | meets the seat
back | unknown | unknown | unknown | occluded | back hidden
left_palm | unknown | ambiguous | unknown | ambiguous | unclear surface
right_palm | right_armrest | clearance | unknown | visible | visible gap
left_sole | bench_top | contact | support | visible | foot on bench | floor=clearance
right_sole | ground | contact | support | visible | heel planted"""


class ContactReadoutCLI(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.image = self.root / "image.png"
        self.image.write_bytes(PNG)
        self.sha = hashlib.sha256(PNG).hexdigest()
        self.manifest = self.root / "images.json"
        self.write(self.manifest, [{"id": "example", "image": "image.png", "image_sha256": self.sha}])
        self.replay = self.root / "transcripts.json"
        self.write(self.replay, {"example": TRANSCRIPT})
        self.refs = self.root / "reference.json"
        edges = [
            dict(part="pelvis", surface="bench_top", state="contact", load="support"),
            dict(part="left_sole", surface="ground", state="clearance", load="unknown"),
            dict(part="right_palm", surface="right_armrest", state="clearance", load="unknown"),
            dict(part="left_palm", surface="left_armrest", state="contact", load="touch"),
        ]
        self.write(self.refs, {"cases": [{"id": "example", "image_sha256": self.sha,
                                        "regions": ["bench_top", "right_armrest", "left_armrest"],
                                        "evaluation_edges": edges, "h_edges": edges}]})

    def write(self, path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    def invoke(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return cli.main([str(arg) for arg in args])

    def test_mock_infer_then_blind_score(self):
        out, score = self.root / "inference", self.root / "score"
        with patch.object(Backend, "send", side_effect=AssertionError("network used")):
            self.assertEqual(self.invoke("infer", "--images", self.manifest, "--out", out,
                                         "--backend", "mock", "--transcripts", self.replay), 0)
        self.assertFalse((out / "summary.json").exists())
        self.assertEqual(self.invoke("score", "--predictions", out / "predictions.json",
                                     "--references", self.refs, "--out", score), 0)
        summary = json.loads((score / "summary.json").read_text())
        self.assertEqual(summary["totals"]["final"]["physical"]["edges"], 4)
        self.assertEqual(summary["totals"]["final"]["physical"]["exact_edges"], 3)
        self.assertEqual(summary["totals"]["final"]["physical"]["clearance_outcomes"], {"exact": 2})
        receipt = json.loads((out / "receipt.json").read_text())
        self.assertEqual(receipt["network_requests"], 0)

    def test_reject_changed_image_before_creating_output(self):
        self.image.write_bytes(PNG + b"changed")
        out = self.root / "inference"
        self.assertNotEqual(self.invoke("infer", "--images", self.manifest, "--out", out,
                                        "--backend", "mock", "--transcripts", self.replay), 0)
        self.assertFalse(out.exists())

    def test_offline_dry_run_does_not_read_credentials_or_score(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "dummy-key"}), \
                patch.object(Backend, "send", side_effect=AssertionError("network used")):
            out = self.root / "dry"
            self.assertEqual(self.invoke("infer", "--images", self.manifest, "--out", out,
                                         "--backend", "openai", "--model", "test-model"), 0)
        receipt = json.loads((out / "receipt.json").read_text())
        self.assertEqual(receipt["mode"], "dry_run")
        self.assertEqual(receipt["network_requests"], 0)
        self.assertNotIn("dummy-key", json.dumps(receipt))
        self.assertFalse((out / "predictions.json").exists())

    def test_endpoint_and_multimodal_provider_payloads(self):
        for name, model, url in (
            ("openai", "unit", "https://api.openai.com/v1/chat/completions"),
            ("openrouter", "vendor/unit", "https://openrouter.ai/api/v1/chat/completions"),
            ("local", "unit", "http://127.0.0.1:11459/v1/chat/completions"),
        ):
            with self.subTest(name=name):
                adapter = make_backend(name, model)
                payload = adapter.payload("fixed", PNG)
                self.assertEqual(adapter.endpoint, url)
                self.assertEqual(payload["messages"][0]["content"][0]["text"], "fixed")
                url = payload["messages"][0]["content"][1]["image_url"]["url"]
                self.assertEqual(base64.b64decode(url.split(",", 1)[1]), PNG)
                self.assertNotIn("response_format", payload)
        gemini = make_backend("gemini", "gemini-unit")
        payload = gemini.payload("fixed", PNG)
        self.assertEqual(gemini.endpoint,
                         "https://generativelanguage.googleapis.com/v1beta/models/gemini-unit:generateContent")
        self.assertEqual(base64.b64decode(payload["contents"][0]["parts"][1]["inlineData"]["data"]), PNG)
        with self.assertRaises(ValueError):
            make_backend("local", "unit", "https://example.com/v1")

    def test_parser_repeated_parts_abstain_and_clearance_remains_independent(self):
        rows = normalize(TRANSCRIPT + "\nright_palm | right_armrest | contact | touch | visible | conflicting")
        self.assertEqual(rows["final"]["right_palm"]["state"], "unknown")
        self.assertEqual(rows["final"]["left_sole_floor"]["state"], "clearance")
        self.assertEqual(rows["final"]["left_palm"]["state"], "unknown")

    def test_provider_responses_use_environment_header_and_exclude_hidden_reasoning(self):
        provider = make_backend("gemini", "unit")
        fixture = {
            "modelVersion": "unit-pinned",
            "candidates": [{"finishReason": "STOP", "content": {"parts": [
                {"thought": True, "text": "private reasoning"},
                {"text": TRANSCRIPT},
            ]}}],
        }
        fixture["echoed_key"] = "fixture-secret"
        response = io.BytesIO(json.dumps(fixture).encode())
        response.status = 200
        response.headers = {"x-request-id": "fixture-id"}
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fixture-secret"}), patch(
            "interaction_generation.contact_readout.backends.build_opener"
        ) as opener:
            opener.return_value.open.return_value = response
            result = provider.send(b"{}", 5)
        request = opener.return_value.open.call_args.args[0]
        self.assertEqual(request.get_header("X-goog-api-key"), "fixture-secret")
        self.assertNotIn("fixture-secret", request.full_url)
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.transcript, TRANSCRIPT)
        self.assertEqual(result.model, "unit-pinned")
        self.assertTrue(result.redacted_response)
        self.assertNotIn(b"fixture-secret", result.response)

    def test_send_does_not_mark_truncated_openai_text_as_complete(self):
        provider = make_backend("openai", "unit")
        fixture = {"choices": [{"finish_reason": "length", "message": {"content": TRANSCRIPT}}]}
        response = io.BytesIO(json.dumps(fixture).encode())
        response.status = 200
        response.headers = {}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fixture-secret"}), patch(
            "interaction_generation.contact_readout.backends.build_opener"
        ) as opener:
            opener.return_value.open.return_value = response
            result = provider.send(b"{}", 5)
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.finish_reason, "length")
