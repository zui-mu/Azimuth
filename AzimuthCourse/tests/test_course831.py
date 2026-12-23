"""Zero-update contract tests. No live permission or optimizer is installed."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from azimuth.bundle import resolve_bundle, ROLES
from azimuth.prediction.unified.runtime import _forward_identity, SDF_SHA
from training.decoder_preparation import freeze, verify_preflight, receipt, validate_data
from training.evaluation.decoder_dev import choose
from training.decoder_reproduction import save, digest
from training.training_budget import require_authorization


class ReleaseContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        env = patch.dict(os.environ, AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING="0")
        env.start()
        self.addCleanup(env.stop)

    def test_last_step_requires_explicit_policy_and_review(self):
        history = [dict(step=n, rank=[n], passed=True) for n in (0,12,30,240)]
        self.assertEqual(choose(history)["step"], 30)
        self.assertEqual(choose(history, True)["step"], 240)
        self.assertIsNone(choose(history[:2], True))
        path = self.d/"acceptance.json"
        payload = dict(step=240, real_updates=240, model="ForwardRailTargets", recipe="forward_rail",
                       mapping_parameter_sha256="m", initializer=SDF_SHA,
                       protocol_sha256="p", dataset_manifest_sha256="d")
        base = dict(schema="course83_review_v1", protocol_sha256="p", dataset_manifest_sha256="d",
                    selected=240, allow_last=True, reload_exact_48=True,
                    artifacts={"240":dict(sha256="x", mapping="m", eligible=True)})
        for change in ({}, {"selected":30}, {"reload_exact_48":False}, {"allow_last":False},
                       {"artifacts":{"240":dict(sha256="x", mapping="m", eligible=False)}}):
            data = json.dumps({**base, **change}).encode()
            os.environ["AZIMUTH_DECODER_RECEIPT_SHA256"] = hashlib.sha256(data).hexdigest()
            path.write_bytes(data)
            if change:
                with self.assertRaises(ValueError):
                    _forward_identity(path, payload, "x", False)
            else:
                self.assertFalse(_forward_identity(path, payload, "x", False)["is_diagnostic"])

    def test_reject_unpinned_incomplete_and_cross_role(self):
        path = self.d/"bundle.json"
        rows = {role:dict(role=role, model_id=name, path="missing.pt") for role,(name,_) in ROLES.items()}
        for models in ({}, {**rows,"local":rows["gate"]}):
            save(path, dict(bundle_id="unit",kind="reproduction",schema_version=1,models=models))
            os.environ["AZIMUTH_MODEL_BUNDLE_SHA256"] = digest(path)
            with self.assertRaises(ValueError):
                resolve_bundle(path)
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError,"Untrusted"):
            resolve_bundle(path)

    def test_no_authorization(self):
        with self.assertRaises(PermissionError):
            require_authorization()
        with self.assertRaises(PermissionError):
            freeze(self.d/"draft.json", {})

    def test_preflight_never_accepts_flag_or_cross_run(self):
        path = self.d/"preflight.json"
        protocol = self.d/"protocol.json"
        spec = {"status":"FROZEN"}
        for fake in (dict(passed=True),dict(run_id="other", passed=True)):
            save(path, fake)
            with patch.dict(os.environ, AZIMUTH_DECODER_PREFLIGHT_SHA256=digest(path)), \
                    patch("training.decoder_preparation.receipt", return_value=dict(run_id="current",passed=True)):
                with self.assertRaises(PermissionError):
                    verify_preflight(protocol,spec,{})
            with self.assertRaises(PermissionError):
                verify_preflight(protocol,{"status":"DRAFT"},{})

    def test_empty_or_replaced_data(self):
        for file in ("scoped.pt","dataset.json"):
            save(self.d/file, dict(files={},overlap={}))
        spec = dict(cache=digest(self.d/"scoped.pt"),dataset_receipt=digest(self.d/"dataset.json"))
        with self.assertRaisesRegex(ValueError,"split"):
            validate_data(self.d,spec)
        save(self.d/"scoped.pt", {})
        with self.assertRaisesRegex(ValueError,"changed"):
            validate_data(self.d,spec)

    def test_probe_and_log_checked_without_training(self):
        save(self.d/"probe.json",dict(loss=0))
        save(self.d/"reference.json",dict(loss=1))
        for log in ("OK","Ran 2 tests in 1s\nFAILED", "Ran 2 tests in 1s\nOK"):
            (self.d/"course_tests.log").write_text(log)
            with patch("training.decoder_preparation.verify_assets",
                       return_value={"reference_probe":self.d/"reference.json"}), \
                    patch("training.decoder_preparation.validate_data"):
                with self.assertRaisesRegex(ValueError,"tests or first gradient"):
                    receipt(self.d/"protocol.json",{"assets":{}},{})
