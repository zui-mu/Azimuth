"""Only inert counters exercise the durable update boundary."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from training.training_budget import attempt, BudgetError


class BudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "outputs/experiments/test-run"
        self.root.mkdir(parents=True)
        self.protocol = self.root / "p.json"
        self.auth = dict(run_id="test-run", authorization_id="unit", model_name="gate",
                         max_real_updates=254)
        (self.root / "authorization.json").write_text(json.dumps(self.auth))
        env = patch.dict(os.environ, AZIMUTH_PROJECT_ROOT=str(self.base),
                         AZIMUTH_COURSE_RUN_ID="test-run", AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING="1")
        env.start()
        self.addCleanup(env.stop)
        self.freeze(1)
        self.fake = Mock()

    def freeze(self, revision):
        self.protocol.write_text(json.dumps(dict(status="FROZEN", revision=revision,
                                                 schedule=dict(max_real_updates=254))))
        os.environ["AZIMUTH_COURSE_PROTOCOL_SHA256"] = hashlib.sha256(self.protocol.read_bytes()).hexdigest()

    def claim(self, n, phase="formal", **kwargs):
        return attempt("gate", self.protocol, self.root / phase, phase, n, **kwargs)

    def consume(self, n, phase="formal"):
        with self.claim(n, phase) as update:
            for _ in range(n):
                update(self.fake)

    def totals(self):
        db = sqlite3.connect(self.root.parent / ".course-updates.sqlite")
        try:
            return db.execute("SELECT sum(committed_updates),sum(reserved_updates) FROM attempts").fetchone()
        finally:
            db.close()

    def test_exact_and_duplicate_recovery(self):
        self.consume(12, "short")
        self.consume(240)
        self.consume(2, "recovery")
        with self.assertRaisesRegex(BudgetError, "BUDGET_EXHAUSTED"):
            self.consume(2, "recovery")
        self.assertEqual((254, 0), self.totals())

    def test_failed_statistics_revision_and_restart(self):
        with self.assertRaises(ArithmeticError):
            with self.claim(12, "short") as update:
                for _ in range(12):
                    update(self.fake)
                raise ArithmeticError
        self.freeze(2)
        with self.assertRaisesRegex(BudgetError, "INSUFFICIENT_AUTHORIZED_BUDGET"):
            self.consume(254)
        with self.assertRaisesRegex(BudgetError, "INSUFFICIENT_AUTHORIZED_BUDGET"):
            with self.claim(12, "short", required=254):
                self.fail()
        self.assertEqual((12, 0), self.totals())
        self.assertEqual(12, self.fake.step.call_count)

    def test_lock_and_interruption(self):
        with self.claim(1) as update:
            with self.assertRaisesRegex(BudgetError, "BUDGET_BUSY"):
                self.consume(1)
            update(self.fake)
        self.fake.step.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.consume(1)
        self.assertEqual((1, 1), self.totals())
        with self.assertRaisesRegex(BudgetError, "INSUFFICIENT"):
            self.consume(253)

    def test_process_death(self):
        script = """import os
from pathlib import Path
from training.training_budget import attempt
class Stub:
    def step(self):
        os._exit(17)
root = Path(os.environ["AZIMUTH_PROJECT_ROOT"]) / "outputs/experiments/test-run"
with attempt("gate", root/"p.json", root/"short", "short", 12) as update:
    update(Stub())
"""
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        child = subprocess.run([sys.executable, "-B", "-c", script], cwd=ROOT, env=env, timeout=30)
        self.assertEqual(17, child.returncode)
        self.consume(2, "recovery")
        self.assertEqual((2, 1), self.totals())

    def test_missing_authorization_and_protocol_drift(self):
        os.environ["AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING"] = "0"
        with self.assertRaises(PermissionError):
            self.consume(1)
        os.environ["AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING"] = "1"
        self.protocol.write_text("{}")
        with self.assertRaises(PermissionError):
            self.consume(1)
        self.fake.step.assert_not_called()

    def test_no_rebinding(self):
        self.consume(1)
        self.auth["authorization_id"] = "other"
        (self.root / "authorization.json").write_text(json.dumps(self.auth))
        with self.assertRaises(PermissionError):
            self.consume(1)
