from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from render_pose_expansion import copy_base_image, require_matching_config, write_json


class RenderResumeTests(unittest.TestCase):
    def test_base_image_valid_but_wrong_bytes_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "original.png"
            destination = Path(root) / "copied.png"
            source.write_bytes(b"original PNG")
            destination.write_bytes(b"some other complete PNG")
            with self.assertRaisesRegex(ValueError, "differs"):
                copy_base_image(source, destination, lambda path: path.is_file())
            self.assertEqual(source.read_bytes(), b"original PNG")
            self.assertEqual(destination.read_bytes(), b"some other complete PNG")

    def test_base_image_replaces_incomplete_destination(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "original.png"
            destination = Path(root) / "copied.png"
            source.write_bytes(b"original PNG")
            destination.write_bytes(b"partial")
            copy_base_image(source, destination,
                            lambda path: path.is_file() and path.stat().st_size > 7)
            self.assertEqual(destination.read_bytes(), source.read_bytes())

    def test_resume_does_not_accept_changed_camera_fingerprint(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "manifest.json"
            write_json(path, {"cameras_sha256": "original", "complete": False})
            require_matching_config(path, {"cameras_sha256": "original"})
            with self.assertRaisesRegex(ValueError, "cameras_sha256"):
                require_matching_config(path, {"cameras_sha256": "changed"})


if __name__ == "__main__":
    unittest.main()
