"""No held-out ranking, no publication, no silent checkpoint fallback."""
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

from azimuth.pipeline.prediction import checked_json, write_once
from experiments.foot_diagnostics import diagnose, state
from azimuth.adapters.assets import ProjectContext
from experiments.replay_selection import replay, checkpoints
from experiments.selection import aggregate, choose_checkpoint, recommend, select_development


def rows(mm):
    return [dict(id="x", action="combined", style=style, initial=dict(foot_heights_mm=[0, 0]),
                 final=dict(joint_error_mm=mm, height_mae_mm=0., collision_free=True, seat_supported=True,
                            lift_matches=1, foot_heights_mm=[9., 0.])) for style in ("plain", "varied")]


def dev():
    return {k: dict(standard=rows(10), devel=rows(e))
            for k, e in (("source", 10), ("control", 9.1), ("expanded", 9))}


class Decisions(unittest.TestCase):
    def test_missing_unselected_checkpoint_fails(self):
        base = {k: dict(whole_mm=10., combined_mm=1.) for k in ("standard", "devel")}
        history = [dict(step=i, **base) for i in (200, 400, 600)]
        history[-1] = dict(step=600, standard=base["standard"], devel=dict(whole_mm=9., combined_mm=1.))
        with (patch("experiments.replay_selection.pinned", side_effect=[base, history, history]),
              patch("experiments.replay_selection.resolve_project_target",
                    side_effect=lambda _, key, **kw: Path(key)),
              patch("experiments.replay_selection.sha256_file", side_effect=FileNotFoundError) as digest):
            with self.assertRaises(FileNotFoundError):
                checkpoints(None)
            self.assertEqual(digest.call_args.args[0].name, "weights_200.pt")

    def test_invalid_history(self):
        base = {k: dict(whole_mm=10., combined_mm=1.) for k in ("standard", "devel")}
        for value in (False, float("inf"), "1.0"):
            bad = dict(step=200, **deepcopy(base))
            bad["standard"]["whole_mm"] = value
            with self.assertRaises(ValueError):
                choose_checkpoint(base, [bad])
        for cases in ([], [dict(r, action="left") for r in rows(1)]):
            with self.assertRaises(ValueError):
                aggregate(cases)

    def test_strict_and_legacy_fallback(self):
        base = {k: dict(whole_mm=10., combined_mm=1.) for k in ("standard", "devel")}
        bad = dict(step=200, **deepcopy(base))
        bad["standard"]["whole_mm"] = 11.01
        self.assertEqual(choose_checkpoint(base, [bad])["status"], "NO_ELIGIBLE_CHECKPOINT")
        self.assertTrue(choose_checkpoint(base, [bad], historical=True)["fallback"])
        good = dict(step=400, **deepcopy(base))
        good["standard"]["whole_mm"] = 11
        good["devel"]["combined_mm"] = 10.
        self.assertEqual(choose_checkpoint(base, [bad, good])["step"], 400)
        with self.assertRaises(ValueError):
            choose_checkpoint(base, [good, good])

    def test_development_and_blind_separation(self):
        result = select_development(dev())
        self.assertEqual(result["selected"], "expanded")
        self.assertTrue(result["gates"]["expanded"]["standard"]["combined"])
        self.assertFalse(result["gates"]["control"]["devel"]["combined"])
        self.assertEqual(recommend("expanded", rows(10), rows(9.1))["recommended"], "source")
        self.assertEqual(recommend("expanded", rows(10), rows(9))["recommended"], "expanded")
        extra = dev()
        extra["source"]["blind"] = rows(1)
        with self.assertRaises(ValueError):
            select_development(extra)

    def test_reject_nonfinite_mispairing_and_duplicates(self):
        with self.assertRaises(ValueError):
            aggregate(rows(float("nan")))
        with self.assertRaises(ValueError):
            aggregate(rows(2) * 2)
        data = dev()
        data["control"]["standard"].pop()
        with self.assertRaises(ValueError):
            select_development(data)

    def test_only_new_children_of_active_selection_audit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            context = ProjectContext(root, root, root, None)
            audit = root / "outputs/local_audit"
            active = audit / "active"
            existing = active / "existing"
            existing.mkdir(parents=True)
            write_once(active / "protocol_selection.json",
                       dict(schema="azimuth.selection.v1", audit_id="active"))
            write_once(existing / "selection.json", {})
            foreign = audit / "foreign"
            foreign.mkdir()
            write_once(foreign / "protocol_other.json", {})
            sealed = audit / "sealed"
            sealed.mkdir()
            write_once(sealed / "protocol_selection.json",
                       dict(schema="azimuth.selection.v1", audit_id="sealed"))
            write_once(sealed / "handoff.json", {})
            with (patch("experiments.replay_selection.resolve_project_context", return_value=context),
                  patch("experiments.replay_selection.checkpoints", side_effect=AssertionError("late guard"))):
                for path in (audit, existing, existing / "nested", active, sealed, sealed / "new",
                             foreign / "new", active / ".." / "escape", root.parent / "outside"):
                    with self.subTest(path=path), self.assertRaises(ValueError):
                        replay(root, path)
                with patch("scripts.replay_safety.is_link_like", side_effect=lambda p: p == active):
                    with self.assertRaises(ValueError):
                        replay(root, active / "redirect")
            self.assertEqual((existing / "selection.json").read_bytes(), b"{}\n")

    def test_diagnostic_failure_cannot_publish_recommendation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            audit = root / "outputs/local_audit/active"
            audit.mkdir(parents=True)
            write_once(audit / "protocol_selection.json",
                       dict(schema="azimuth.selection.v1", audit_id="active"))
            out = audit / "new"
            with (patch("experiments.replay_selection.resolve_project_context",
                        return_value=ProjectContext(root, root, root, None)),
                  patch("experiments.replay_selection.checkpoints", return_value={}),
                  patch("experiments.replay_selection.table", side_effect=[
                      dev(), {"source": {"blind": rows(10)}, "expanded": {"blind": rows(9)}}]),
                  patch("experiments.replay_selection.indices", side_effect=ValueError("missing index"))):
                with self.assertRaisesRegex(ValueError, "missing index"):
                    replay(root, out)
                self.assertTrue((out / "selection.json").exists())
                for name in ("recommendation.json", "complete.json"):
                    self.assertFalse((out / name).exists())
                with self.assertRaises(ValueError):
                    replay(root, out)

    def test_seal_precedes_holdout_and_cannot_be_overwritten(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            directory = root / "outputs/local_audit/audit/run"
            directory.parent.mkdir(parents=True)
            write_once(directory.parent / "protocol_selection.json",
                       dict(schema="azimuth.selection.v1", audit_id="audit"))
            def tables(_, name):
                if name == "development.json":
                    return dev()
                self.assertTrue((directory / "selection.json").is_file())
                return {k: {"blind": rows(e)} for k, e in (("source", 10), ("expanded", 9))}
            with (patch("experiments.replay_selection.resolve_project_context",
                        return_value=ProjectContext(root, root, root, None)),
                  patch("experiments.replay_selection.checkpoints", return_value={}),
                  patch("experiments.replay_selection.indices", return_value={}),
                  patch("experiments.replay_selection.diagnose", return_value={}),
                  patch("experiments.replay_selection.table", side_effect=tables)):
                seal, outcome = replay(tmp, directory)
                self.assertEqual(checked_json(directory / "recommendation.json", outcome)["selection_sha256"], seal)
                self.assertTrue((directory / "complete.json").is_file())
                with self.assertRaises(FileExistsError):
                    write_once(directory / "selection.json", {"selected": "control"})

    def test_paired_appearance_and_state_boundary(self):
        self.assertEqual(state([8, 8.001]), 2)
        table = {"source": {"blind": rows(10)}}
        refs = {"blind": {"x": dict(family="f", action="combined", height_mm=dict(left=0, right=0))}}
        result = diagnose([table], refs)["total"]
        self.assertEqual((result["n"], result["poses"], result["old_pass_wrong"]), (2, 1, 2))
        self.assertEqual(result["confusion"][0][1], 2)
