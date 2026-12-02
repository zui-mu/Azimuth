"""The r2 entry point must require its own six-part admission receipt."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from interaction_generation import p9a_v3a_r2_gpu as gpu


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def registered_run(tmp_path):
    protocol = tmp_path / "protocol.json"
    history = tmp_path / "historical-00-reference.json"
    fixture = tmp_path / "preflight-fixtures.json"
    receipt = tmp_path / "preflight-v3a-r2.json"
    write(history, {"historical_reuse_verified": True})
    write(fixture, {})
    write(protocol, {
        "r2": {"historical_reference_sha256": gpu.sha(history),
               "preflight_fixtures_sha256": gpu.sha(fixture)},
        "code_fingerprints": {},
    })
    record = {"passed": True, "exit_code": 0, "protocol_sha256": gpu.sha(protocol), "source_sha256": {},
              "fixtures_sha256": gpu.sha(fixture)}
    record.update({f"gate_{i}": {"passed": True} for i in range(1, 7)})
    write(receipt, record)
    return protocol, receipt, record


class AdmissionTest(unittest.TestCase):
    def test_each_gate_even_with_positive_summary(self):
        with TemporaryDirectory() as folder:
            protocol, receipt, record = registered_run(Path(folder))
            gpu.require_admission(protocol)
            for index in range(1, 7):
                key = f"gate_{index}"
                write(receipt, {**record, key: {"passed": False}})
                with self.assertRaisesRegex(ValueError, "six"):
                    gpu.require_admission(protocol)

    def test_refuses_another_protocol_or_stopped_run(self):
        with TemporaryDirectory() as folder:
            tmp_path = Path(folder)
            protocol, receipt, record = registered_run(tmp_path)
            write(receipt, {**record, "protocol_sha256": "foreign"})
            with self.assertRaisesRegex(ValueError, "six"):
                gpu.require_admission(protocol)
            write(receipt, record)
            write(tmp_path / "formal-matrix-stop.json", {})
            with self.assertRaisesRegex(ValueError, "stopped"):
                gpu.require_admission(protocol)
