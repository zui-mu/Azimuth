import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from azimuth import deployment


class DeploymentTest(unittest.TestCase):
    def test_pinned_role_mapping(self):
        items = deployment.index()
        self.assertNotEqual(items["B"]["sha256"], items["D300"]["sha256"])
        self.assertEqual(len({x["location"] for x in items.values()}), len(items))

    def test_missing_and_wrong_identity(self):
        with TemporaryDirectory() as folder:
            with patch.object(deployment, "asset_root", return_value=Path(folder)):
                item = deployment.index()["B"]
                with self.assertRaisesRegex(ValueError, "Missing"):
                    deployment.deployed(item["origin"])
                path = Path(folder) / item["location"]
                path.parent.mkdir(parents=True)
                path.write_bytes(b"x" * item["bytes"])
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    deployment.deployed(item["origin"])
