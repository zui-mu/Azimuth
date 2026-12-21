"""The three archive commands share one output boundary ahead of input or model I/O."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from azimuth.adapters.assets import ProjectContext
from azimuth.pipeline import observation_replay, observation_source, reconstruct_observations
from azimuth.pipeline.observation_source import research_output


class ResearchOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        self.context = ProjectContext(root, root, root, None)
        self.enterContext(patch("azimuth.pipeline.research_output.resolve_project_context",
                                       return_value=self.context))
        self.dir = root / "outputs/local_audit/run"
        self.dir.mkdir(parents=True)

    def test_relative_absolute_and_exclusive(self):
        path = self.dir / "job.json"
        self.assertEqual(research_output(self.root, path.relative_to(self.root)), path)
        self.assertEqual(research_output(self.root, path), path)
        dest = self.root / "outputs/runs/fresh"
        self.assertEqual(research_output(self.root, dest, directory=True), dest)
        self.assertFalse(dest.exists())
        path.write_bytes(b"sealed")
        for target in (path, self.dir / "other.json", self.dir, self.dir / "other"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                research_output(self.root, target, directory=not target.suffix)
        self.assertEqual(path.read_bytes(), b"sealed")

    def test_outside_refused_before_reads(self):
        outside = self.root.parent / "external.json"
        for mod, opts in ((observation_source, ["--runtime-sha256", "x"]),
                          (observation_replay, ["--source-sha256", "x", "--profile", "pilot_g1"]),
                          (reconstruct_observations, ["--source-sha256", "x"])):
            argv = ["cmd", "missing", str(outside), "--project-root", str(self.root), *opts]
            with self.subTest(module=mod.__name__), patch.object(sys, "argv", argv), \
                    patch.object(Path, "open", side_effect=AssertionError("premature I/O")), \
                    patch.object(Path, "mkdir", side_effect=AssertionError("premature mkdir")), \
                    self.assertRaisesRegex(ValueError, "ProjectRoot"):
                mod.main()
        with patch.object(reconstruct_observations, "load_raw") as load, self.assertRaises(ValueError):
            reconstruct_observations.run({}, outside, source_sha256="x", project_root=self.root)
        load.assert_not_called()

    def test_restricted_directories(self):
        for target in ("outputs/local_audit/../run/job.json", "outputs/training/run/job.json",
                       "outputs/archive/run/job.json", "src/azimuth/run/job.json",
                       "outputs/runs/run/trace.py", "outputs/runs/run/name:stream.json",
                       "outputs/runs/.. /job.json", "outputs/local_audit/job.json"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                research_output(self.root, target)

    def test_link_like_ancestor(self):
        # Simulate the OS classification without creating links on the host.
        for owner, attr in ((os.path, "isjunction"), (Path, "is_symlink")):
            with self.subTest(attr=attr), patch.object(
                    owner, attr, new=lambda path: Path(path) == self.dir, create=True), \
                    self.assertRaisesRegex(ValueError, "link"):
                research_output(self.root, self.dir / "job.json")
