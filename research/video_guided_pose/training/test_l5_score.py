"""Fixture-only tests for the L5 scoring and reveal boundary."""

import argparse
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ..asset_contract import sha256
from ..assets.roundtrip import read_json, write_json
from ..dataset.l5_contract import digest
from . import l5_score
from .l5_score import add_score_parser, claim_reveal, match_sealed_case, promotion
from .l5 import PROMOTION


def sealed_case(index):
    return {
        "pose_id": f"sofa_{index}", "split": "independent", "furniture_id": "l5_sofa_holdout",
        "pose_fingerprint": f"{index:064x}", "source_family": f"family_{index}",
        "fit_status": "sealed_fit", "source_certificate_status": "sealed_pass",
        "runtime_sha256": "a" * 64, "scoring_sha256": "b" * 64, "cad_sha256": "c" * 64,
        "surface_sha256": "d" * 64, "template_sha256": "e" * 64,
        "source_certificate_sha256": "f" * 64, "seen": False, "parent_pose_id": None,
    }


def private_case(seal):
    return dict(seal, fit_status="fit", source_certificate_status="pass",
                source_certificate="fixture/source.json")


def rows():
    return [
        dict(pose_id=f"sofa_{i}", arm=arm, phase=phase, status="scored",
             pelvis_mm=error, mpjpe55_mm=error,
             physical_status="pass", readback_status="pass")
        for i in range(6)
        for arm, error in (("G1", 10.), ("N1", 8.), ("N2", 9.))
        for phase in ("first", "aftercare")
    ]


class ScoreTests(unittest.TestCase):
    def test_cli_requires_explicit_lock_or_reveal(self):
        parser = argparse.ArgumentParser()
        add_score_parser(parser.add_subparsers(dest="command"))
        args = ["score-l5", "--protocol", "p", "--dataset", "d", "--selection", "s",
                "--independent-manifest", "m", "--independent-manifest-sha256", "1" * 64,
                "--lock", "l"]
        self.assertTrue(parser.parse_args([*args, "--lock-only"]).lock_only)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(args)

    def test_private_case_must_match_all_sealed_fields(self):
        seal = sealed_case(1)
        match_sealed_case(seal, private_case(seal))
        for field in ("pose_fingerprint", "source_family", "runtime_sha256", "scoring_sha256",
                      "source_certificate_sha256", "cad_sha256", "fit_status"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "seal"):
                match_sealed_case(seal, dict(private_case(seal), **{field: "mismatch"}))

    def test_score_contact_alias_preserves_original_cad_and_checks_binding(self):
        from interaction_generation.geometry import OriginalMesh

        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
        registered = OriginalMesh(vertices, faces, {"seat": [0]})
        row = sealed_case(1)
        graph = [{"surface": "seat_back_strip"}]
        asset = {key: row[key] for key in ("cad_sha256", "surface_sha256")}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.json"
            proof = dict(pose_sha256=row["pose_fingerprint"], cad_sha256=row["cad_sha256"],
                         surfaces_sha256=row["surface_sha256"], template_sha256=row["template_sha256"],
                         declared_graph=graph, original_regions={"seat_back_strip": [1, 2]})
            write_json(path, proof)
            case = dict(row, source_certificate=str(path), source_certificate_sha256=sha256(path))
            surface = l5_score._score_surface(case, asset, registered, graph)
            self.assertEqual(surface.sha256, registered.sha256)
            self.assertNotIn("seat_back_strip", registered.regions)
            self.assertEqual(surface.regions["seat_back_strip"], (1, 2))
            with self.assertRaisesRegex(ValueError, "sealed source"):
                l5_score._score_surface(case, asset, registered, [{"surface": "seat"}])
            write_json(path, dict(proof, original_regions={"seat_back_strip": [1, len(faces)]}))
            with self.assertRaisesRegex(ValueError, "finite patch"):
                l5_score._score_surface(dict(case, source_certificate_sha256=sha256(path)), asset, registered, graph)

    def test_reordered_cohort_cannot_be_revealed_from_two_locks(self):
        seals = [sealed_case(index) for index in range(1, 7)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = claim_reveal(root, seals, "1" * 64)
            self.assertTrue(first.is_file())
            with self.assertRaisesRegex(ValueError, "already claimed"):
                claim_reveal(root, list(reversed(seals)), "2" * 64)

    def test_promotion_requires_pair_metrics_and_no_certified_regression(self):
        ids = [f"sofa_{i}" for i in range(6)]
        data = rows()
        self.assertTrue(promotion(data, ids, PROMOTION)["N1"]["pass_gate"])
        row = next(r for r in data if r["arm"] == "N1" and r["phase"] == "aftercare")
        row["physical_status"] = "fail"
        self.assertFalse(promotion(data, ids, PROMOTION)["N1"]["pass_gate"])

    def test_missing_prediction_counts_against_fixed_denominator(self):
        data = rows()
        data.remove(next(r for r in data if r["arm"] == "N1" and r["phase"] == "first"))
        result = promotion(data, [f"sofa_{i}" for i in range(6)], PROMOTION)["N1"]
        self.assertEqual((result["paired_count"], result["registered_count"]), (5, 6))
        self.assertFalse(result["pass_gate"])

    def test_exact_private_manifest_rejects_missing_or_duplicated_cases(self):
        seals = [sealed_case(index) for index in range(1, 7)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "custodian.json"
            entries = []
            for seal in seals:
                folder = root / seal["pose_id"]
                folder.mkdir()
                write_json(folder / "case.json", private_case(seal))
                entries.append({"pose_id": seal["pose_id"], "case_dir": folder.name})
            def record(cases):
                write_json(manifest, dict(schema="azimuth-l5-independent-manifest/1", cases=cases))
                return sha256(manifest)
            matched = l5_score._opened_cases(manifest, record(entries), seals)
            self.assertEqual([case["pose_id"] for case, _ in matched], [row["pose_id"] for row in seals])
            for malformed in (entries[:-1], entries + entries[:1]):
                with self.assertRaisesRegex(ValueError, "exactly"):
                    l5_score._opened_cases(manifest, record(malformed), seals)
            with self.assertRaisesRegex(ValueError, "Hash mismatch"):
                l5_score._opened_cases(manifest, "0" * 64, seals)

    def test_lock_only_leaves_private_manifest_unopened(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = argparse.Namespace(lock_only=True, reveal=False, lock=root / "score-lock.json",
                                      independent_manifest=root / "no-private-files.json")
            public = ({}, None, None, None, [], [], {})
            with (patch.object(l5_score, "_public_inputs", return_value=public),
                  patch.object(l5_score, "_lock_document", return_value={"expected": "digest"}),
                  patch.object(l5_score, "_opened_cases") as reveal):
                self.assertEqual(l5_score.score_l5(args), 0)
                reveal.assert_not_called()
            self.assertEqual(read_json(args.lock), {"expected": "digest"})

    def test_selected_checkpoint_replays_the_engine_binding_and_ranking(self):
        from ..model.residual import ResidualPoseNet
        from . import l5_run
        from .l5 import BASE_TRAIN
        from .test_l5_run import fixture_body

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            template = root / "template.npz"
            body = fixture_body(template)
            args = argparse.Namespace(dataset=root, protocol=root / "protocol.json",
                                      selection=root / "selection-lock.json")
            protocol = dict(backend={}, promotion={}, selection={}, training=BASE_TRAIN,
                            frozen_verifier_sha256="1" * 64, frozen_solver_sha256="2" * 64)
            write_json(args.protocol, protocol)
            write_json(root / "dataset.json", {"catalogue_sha256": "3" * 64})
            public = [dict(pose_id="train", split="train", cad_sha256="4" * 64),
                      *[dict(pose_id=f"dev_{i}", split="validation") for i in range(6)]]
            binding = dict(protocol_sha256=sha256(args.protocol), dataset_sha256=sha256(root / "dataset.json"),
                           catalogue_sha256="3" * 64, template_sha256=sha256(template),
                           **{key: protocol[key] for key in ("backend", "promotion", "selection",
                                                            "frozen_verifier_sha256", "frozen_solver_sha256")},
                           engine_sha256=sha256(Path(l5_run.__file__)),
                           score_engine_sha256=sha256(Path(l5_score.__file__)))
            model = ResidualPoseNet(body.parents)
            validation, selection = {}, {}
            scores = {r["pose_id"]: dict(pelvis_mm=2., mpjpe55_mm=4.) for r in public if r["split"] == "validation"}
            for arm in ("N1", "N2"):
                path = root / f"{arm}.pt"
                l5_run.save_model(path, model, body, template, ["4" * 64], 100, digest(binding), arm)
                selection[arm] = dict(path=path.name, sha256=sha256(path), step=100, score=1.)
                validation[arm] = [dict(selection[arm], scores=dict(baseline=scores, predicted=scores))]
            start = l5_score.time()
            deadline = start + BASE_TRAIN["total_seconds"]
            write_json(root / "training.json", dict(status="selection_locked", common_validation_steps=[100],
                       effective_updates={"N1": 100, "N2": 100}, blind_supervision_opened=False,
                       started_unix=start, scoring_deadline_unix=deadline))
            write_json(root / "validation.json", validation)
            document = dict(schema=l5_run.SELECTION_LOCK, **binding, selected=selection,
                            validation_sha256=sha256(root / "validation.json"),
                            training_sha256=sha256(root / "training.json"), common_effective_updates=100,
                            scoring_deadline_unix=deadline)
            write_json(args.selection, document)
            checkpoints, reference = l5_score._selected(args, public, {"template": template})
            self.assertEqual(reference, deadline)
            self.assertEqual(set(checkpoints), {"N1", "N2"})
            document["selected"]["N1"]["score"] = .99
            write_json(args.selection, document)
            with self.assertRaisesRegex(ValueError, "validation ranking"):
                l5_score._selected(args, public, {"template": template})

    def test_score_only_crop_rebinds_rgb_pixels_intrinsics_and_g1(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = {"scale": .92, "shift_px": [4, -5]}
            rgb = root / "rgb"
            rgb.mkdir()
            k = [[45., 0., 16.], [0., 46., 16.], [0., 0., 1.]]
            cameras, images = [], []
            for i in range(4):
                path = rgb / f"view_{i}.png"
                image = (np.indices((32, 32))[1] * 7).astype(np.uint8)
                self.assertTrue(cv2.imwrite(str(path), image))
                images.append(sha256(path))
                cameras.append(dict(id=path.stem, K=k, R=np.eye(3).tolist(), t=[0., 0., 2.],
                                    width=32, height=32, pixel_from_source=np.eye(3).tolist()))
            points = np.full((4, 133, 2), 10.)
            points[:, 0] = [9., 0.]
            packet = dict(uv_px=points, confidence=np.ones((4, 133)),
                          valid=np.ones((4, 133), dtype=bool))
            doc = dict(cameras=cameras, fit_ids=[row["id"] for row in cameras],
                       rgb_sha256=images, cad_sha256="c" * 64)
            called = []

            def fit(observation, template, output):
                called.append(read_json(observation))
                (output / "coarse_pose.npz").write_bytes(b"fixture-g1")
                write_json(output / "triangulation.json", {})
                return {"status": "fit"}

            with patch.object(l5_score, "fit_arm", side_effect=fit):
                metadata, initial = l5_score._crop_runtime(
                    root, doc, packet, root / "smplx.npz", settings, root / "transform")
            result = read_json(metadata)
            self.assertEqual(result["initial_sha256"], sha256(initial))
            receipt = read_json(root / "transform/crop.json")
            self.assertNotEqual(receipt["rgb_sha256"], images)
            self.assertEqual(result["rgb_sha256"], images)
            transform = np.array([[.92, 0., 4.], [0., .92, -5.], [0., 0., 1.]])
            np.testing.assert_allclose(receipt["cameras"][0]["K"], transform @ k)
            np.testing.assert_allclose(called[0]["cameras"][0]["K"], k)
            with np.load(metadata.with_suffix(".npz"), allow_pickle=False) as saved:
                np.testing.assert_allclose(saved["uv_px"][0, 1], [10., 10.])
                self.assertFalse(saved["valid"][:, 0].any())

    def test_reveal_seals_all_runtime_candidates_before_any_score_side_access(self):
        seals = [sealed_case(index) for index in range(1, 7)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            accepted = dict(training={"scoring_seconds": 7200}, promotion=PROMOTION,
                            augmentation={"evaluation_only": {}})
            inputs = (accepted, None, root / "catalogue.json", None, seals, [], {})
            manifest = root / "fake-manifest.json"
            write_json(manifest, {})
            args = argparse.Namespace(lock_only=False, reveal=True, lock=root / "score-lock.json",
                                      protocol=root / "protocol.json", dataset=root / "dataset",
                                      independent_manifest=manifest, independent_manifest_sha256=sha256(manifest),
                                      output=root / "score")
            doc = dict(deadline_unix=l5_score.time() + 300, selected={})
            write_json(args.lock, doc)
            private = [(private_case(seal), root / seal["pose_id"]) for seal in seals]
            events = []

            def runtime(case, folder, asset, shared, checkpoints, output, deadline, scene, body, crop_settings):
                events.append(("runtime", case["pose_id"]))
                output.mkdir()
                write_json(output / "runtime-pose-seal.json", {})
                return {}

            def score(case, folder, asset, catalogue, shared, output, candidates, deadline, scene):
                self.assertEqual(sum(event[0] == "runtime" for event in events), 6)
                self.assertTrue((args.output / "runtime-lock.json").is_file())
                events.append(("score", case["pose_id"]))
                return [dict(row, pose_id=case["pose_id"]) for row in rows()[:6]]

            with (patch.object(l5_score, "_public_inputs", return_value=inputs),
                  patch.object(l5_score, "_lock_document", return_value=doc),
                  patch.object(l5_score, "verify_protocol", return_value=True),
                  patch.object(l5_score, "LEDGER", root / "ledger"),
                  patch.object(l5_score, "_opened_cases", return_value=private),
                  patch.object(l5_score, "get_catalogue", return_value=({"l5_sofa_holdout": {}},
                                                                       {"template": None})),
                  patch.object(l5_score, "BodyModel"),
                  patch.object(l5_score, "frozen_scene"),
                  patch.object(l5_score, "_runtime_case", side_effect=runtime),
                  patch.object(l5_score, "_score_case", side_effect=score)):
                self.assertEqual(l5_score.score_l5(args), 0)
                self.assertEqual(len(read_json(args.output / "evaluation.json")["rows"]), 36)
                args.output = root / "another-output"
                with self.assertRaisesRegex(ValueError, "already claimed"):
                    l5_score.score_l5(args)


if __name__ == "__main__":
    unittest.main()
