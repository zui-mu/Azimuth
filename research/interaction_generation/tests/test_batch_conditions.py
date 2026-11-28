"""Offline calibration, metric depth, contour and prompt-lock tests."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from interaction_generation.batch_conditions import adapt_batch_receipts, build_prompt_manifest, main, render_conditions


class BatchConditionsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_pinhole_depth_matches_ray_intersection_after_translation(self):
        vertices = np.array([[-.8, -.4, .9], [.9, -.25, 1.22], [.12, .9, .73]])
        faces = np.array([[0, 1, 2]])
        result = render_conditions(vertices, faces, self.root / "original", image_size=(177, 119))
        shifted = vertices + [51., -149., 19.]
        moved = render_conditions(shifted, faces, self.root / "shifted", image_size=(177, 119))
        for rendered, out, verts in ((result, "original", vertices), (moved, "shifted", shifted)):
            manifest = self.root / out / "conditions.json"
            self.assertEqual(rendered, json.loads(manifest.read_text()))
            for view in rendered["views"]:
                k, r, t = (np.asarray(view[key]) for key in ("K", "R", "t"))
                np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(r), 1.)
                view_geometry = verts @ r.T + t
                self.assertTrue(np.all(view_geometry[:, 2] > 0))
                projected = view_geometry @ k.T
                projected = projected[:, :2] / projected[:, 2:]
                self.assertTrue(np.all(projected > 0))
                self.assertTrue(np.all(projected < [177, 119]))
                depth = np.load(self.root / out / view["files"]["depth"]["path"])
                with Image.open(self.root / out / view["files"]["mask"]["path"]) as mask:
                    pixels = np.asarray(mask)
                self.assertEqual(depth.dtype, np.float64)
                np.testing.assert_array_equal(depth > 0, pixels == 255)
                yy, xx = np.nonzero(pixels)
                self.assertGreater(len(xx), 60)
                rays = np.column_stack((xx + .5, yy + .5, np.ones(len(xx)))) @ np.linalg.inv(k).T @ r
                center = -r.T @ t
                normal = np.cross(verts[1] - verts[0], verts[2] - verts[0])
                expected = (verts[0] - center) @ normal / (rays @ normal)
                np.testing.assert_allclose(depth[yy, xx], expected, atol=2e-12)

        for a, b in zip(result["views"], moved["views"], strict=True):
            np.testing.assert_allclose(
                np.load(self.root / "original" / a["files"]["depth"]["path"]),
                np.load(self.root / "shifted" / b["files"]["depth"]["path"]), atol=1e-12,
            )
        geometry = result["geometry"]
        with np.load(self.root / "original" / geometry["path"]) as original:
            np.testing.assert_array_equal(original["vertices"], vertices)
            np.testing.assert_array_equal(original["faces"], faces)
        for view in result["views"]:
            for item in view["files"].values():
                self.assertEqual(hashlib.sha256((self.root / "original" / item["path"]).read_bytes()).hexdigest(),
                                 item["sha256"])

    def test_nearer_original_triangles_occlude_behind(self):
        # Both patches cover the central rays from directly above.
        vertices = np.array([[-1., -1., z] for z in (0., .75)] +
                            [[1., -1., z] for z in (0., .75)] +
                            [[0., 1., z] for z in (0., .75)])
        faces = np.array([[0, 2, 4], [1, 3, 5]])
        out = self.root / "occlusion"
        view = render_conditions(vertices, faces, out, view_directions=[(0, 0, 1)],
                                 image_size=(89, 91), depth_png=True)["views"][0]
        depths = np.load(out / view["files"]["depth"]["path"])
        self.assertGreater(depths[45, 44], 0.)
        self.assertAlmostEqual(depths[45, 44], (-np.asarray(view["R"]).T @ view["t"])[2] - .75, places=11)
        with Image.open(out / view["files"]["depth_png"]["path"]) as image:
            png = np.asarray(image)
        self.assertLessEqual(abs(png[45, 44] * view["depth_png_m_per_code"] - depths[45, 44]),
                             .5 * view["depth_png_m_per_code"] + 1e-12)

    def test_outer_contour_excludes_enclosed_hole(self):
        xy = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.],
                       [-.3, -.3], [.3, -.3], [.3, .3], [-.3, .3]])
        vertices = np.column_stack((xy, np.ones(len(xy))))
        faces = np.array([[i, (i + 1) % 4, (i + 1) % 4 + 4] for i in range(4)] +
                         [[i, (i + 1) % 4 + 4, i + 4] for i in range(4)])
        out = self.root / "ring"
        view = render_conditions(vertices, faces, out, view_directions=[(0, 0, 1)],
                                 image_size=(101, 101))["views"][0]
        with Image.open(out / view["files"]["mask"]["path"]) as image:
            mask = np.asarray(image)
        with Image.open(out / view["files"]["contour"]["path"]) as image:
            contour = np.asarray(image)
        self.assertEqual(mask[50, 50], 0)
        self.assertFalse(np.any(contour[30:72, 30:72]))
        self.assertTrue(np.any(contour))
        self.assertTrue(np.all(mask[contour > 0] == 255))

    def test_prompt_lock_filter_and_single_change(self):
        vertices = np.array([[0., 0., 0.], [1., 0., .1], [0., 1., .2]])
        cdir = self.root / "cad"
        conditions = render_conditions(vertices, np.array([[0, 1, 2]]), cdir)
        support = [{"body_part": "left_sole", "surface": "ground", "role": "support"},
                   {"body_part": "right_sole", "surface": "ground", "role": "support"}]
        card = {"id": "passing", "condition_id": "cad", "status": "pass", "geometry_only": True,
                "sketch": {"record_kind": "cad_bound", "asset_sha256": conditions["mesh_sha256"],
                           "hypotheses": [{"id": "primary", "contacts": [
                               {"body_part": e["body_part"], "region_id": e["surface"], "role": "support"}
                               for e in support]}]},
                "certificate": {"status": "pass",
                                "checks": {"geometry": "pass", "contacts": "pass", "support": "pass"},
                                "contacts": [dict(e, status="pass") for e in support]}}
        bad = {**card, "id": "uncertified", "status": "rejected"}
        render_map = {"cad": cdir / "conditions.json"}
        result = build_prompt_manifest({"cases": [card, bad]}, render_map, self.root / "prompts.json")
        self.assertEqual(len(result["prompts"]), 1)
        prompt = result["prompts"][0]
        self.assertEqual(prompt["case_id"], "passing")
        self.assertEqual(prompt["fixed"]["support"], support)
        self.assertEqual(prompt["fixed"]["mesh_sha256"], conditions["mesh_sha256"])
        self.assertEqual(set(prompt["change"]), {"lighting"})
        self.assertEqual(prompt["fixed"]["condition_ids"], [v["id"] for v in conditions["views"]])
        self.assertEqual(result["skipped"][0]["case_id"], "uncertified")

    def test_invalid_input_leaves_no_output(self):
        out = self.root / "invalid"
        with self.assertRaises(ValueError):
            render_conditions([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 3]], out)
        self.assertFalse(out.exists())

    def test_framing_points_fit_but_do_not_enter_rendered_geometry(self):
        vertices = np.array([[0., 0., .4], [1., 0., .4], [0., 1., .4]])
        faces = np.array([[0, 1, 2]])
        frame = np.array([[0., 0., 2.1], [1.4, -.3, 1.1], [-.5, .6, 1.2]])
        out = self.root / "human_frame"
        manifest = render_conditions(vertices, faces, out, image_size=(189, 141), framing_xyz_m=frame)
        self.assertEqual(manifest["framing"]["point_count"], 3)
        with np.load(out / manifest["geometry"]["path"]) as saved:
            np.testing.assert_array_equal(saved["vertices"], vertices)
            np.testing.assert_array_equal(saved["faces"], faces)
        for view in manifest["views"]:
            k, r, t = (np.asarray(view[key]) for key in ("K", "R", "t"))
            rays = frame @ r.T + t
            projected = rays @ k.T
            uv = projected[:, :2] / projected[:, 2:]
            self.assertTrue(np.all(uv >= [.08 * 189, .08 * 141] - np.array([1e-8, 1e-8])))
            self.assertTrue(np.all(uv <= [.92 * 189, .92 * 141] + np.array([1e-8, 1e-8])))
            camera_center_z = np.asarray(view["camera_center_m"])[2]
            depth = np.load(out / view["files"]["depth"]["path"])
            y, x = np.nonzero(depth)
            p = np.column_stack((x + .5, y + .5, np.ones(len(x)))) @ np.linalg.inv(k).T @ r
            np.testing.assert_allclose(camera_center_z + p[:, 2] * depth[y, x], .4, atol=1e-12)

    def test_native_receipts_lock_original_cad_support_points_and_one_axis(self):
        vertices = np.array([[0., 0., 0.], [1., 0., .1], [0., 1., .2]])
        faces = np.array([[0, 1, 2]])
        conditions = render_conditions(vertices, faces, self.root / "cad")
        run = self.root / "run"
        run.mkdir()

        def write(name, data):
            path = run / name
            path.write_text(json.dumps(data), encoding="utf-8")
            return hashlib.sha256(path.read_bytes()).hexdigest()

        mesh_path = self.root / "cad" / "geometry.npz"
        write("run_input.json", {"method": "structured", "mesh": str(mesh_path),
                                  "mesh_sha256": hashlib.sha256(mesh_path.read_bytes()).hexdigest()})
        write("surfaces.json", {"status": "confirmed", "source_mesh_sha256": conditions["mesh_sha256"],
                                "regions": {}})
        contact = {"body_part": "left_sole", "surface": "ground", "role": "support"}
        points = [[.10, .12, 0.], [.20, .12, 0.], [.201, .141, 0.]]
        proof_contact = {**contact, "points_m": points, "status": "pass"}
        checks = dict(geometry="pass", contacts="pass", support="pass")
        certificate = write("structured-001.json", {"status": "pass", "checks": checks,
                                                    "contacts": [proof_contact]})
        pose = run / "structured-001.npz"
        pose.write_bytes(b"test pose identity")
        write("proposals.json", [{"id": "p1", "category": "sit", "contacts": [contact],
                                  "sketch": {"source": "proposal", "hypotheses": [{"id": "proposal"}]}}])
        write("summary.json", {"method": "structured", "accepted_count": 1,
                               "clusters": [{"representative_id": "structured-001", "cluster_id": "pose_0001"}]})
        row = {"id": "structured-001", "category": "sit", "proposal_id": "p1", "checks": checks,
               "pose": pose.name, "pose_sha256": hashlib.sha256(pose.read_bytes()).hexdigest(),
               "certificate": "structured-001.json", "certificate_sha256": certificate,
               "contacts": [proof_contact], "joints_m": [[.15, .17, .4]] * 55}
        (run / "accepted.jsonl").write_text(json.dumps(row)+"\n", encoding="utf-8")
        data = adapt_batch_receipts(run, conditions, condition_id="cad", include_appearance=True)
        manifest = build_prompt_manifest(data, {"cad": conditions}, self.root / "native_prompts.json")
        self.assertGreaterEqual(len(manifest["prompts"]), 3)
        self.assertEqual({p["scope"] for p in manifest["prompts"]}, {"soft_pose", "appearance"})
        for prompt in manifest["prompts"]:
            self.assertEqual(len(prompt["change"]), 1)
            self.assertEqual(prompt["fixed"]["support"][0]["points_m"], points)
            self.assertEqual(prompt["fixed"]["anchor"]["pose"]["sha256"], row["pose_sha256"])
            self.assertFalse(prompt["variant_verified"])
        mismatched = render_conditions(vertices + [0, 0, 1.], faces, self.root / "another")
        with self.assertRaisesRegex(ValueError, "original CAD"):
            adapt_batch_receipts(run, mismatched)

        framed = self.root / "framed"
        main(["render", "--mesh", str(mesh_path), "--frame-batch", str(run),
              "--image-size", "130", "122", "--output", str(framed)])
        fit = json.loads((framed / "framing_report.json").read_text())
        self.assertTrue(fit["all_in_frame"])
        self.assertEqual(fit["anchor_count"], 1)
        self.assertEqual(len(fit["anchors"][0]["views"]), 2)
        self.assertEqual(fit["accepted"]["sha256"],
                         hashlib.sha256((run / "accepted.jsonl").read_bytes()).hexdigest())
