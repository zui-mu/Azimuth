"""Public detector and reconstruction contracts, independent of licensed assets."""
from copy import deepcopy
from hashlib import sha256
import json
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from azimuth.camera.calibration import camera_from_record, load_calibrated_view_set
from azimuth.perception.observations import RawObservations, digest
from azimuth.perception.upper_body_net import JOINT_NAMES
from azimuth.pipeline.observation_replay import load_raw
from azimuth.reconstruction import calibrator as cp, g1, research_pose
from azimuth.reconstruction.landmarks import BODY, VERSION, mapping
from azimuth.reconstruction.observations import Observations
from azimuth.reconstruction.triangulation import PROFILES, dlt, result_key, triangulate


class ObservationTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.records = []
        for i, name in enumerate("abc"):
            Image.new("RGB", (100, 100)).save(self.root / (name + ".png"))
            self.records.append(dict(id=name, image=name + ".png", width=100, height=100,
                                     K=[[80, 0, 50], [0, 80, 50], [0, 0, 1]],
                                     R=np.eye(3).tolist(), t=[1-i, 0, 0]))
        self.raw = self.build()

    def build(self, count=3):
        views = load_calibrated_view_set(self.root, self.records[:count])
        return RawObservations(
            views=views, camera_ids=tuple(v.camera_id for v in views),
            names=("left_wrist",), source_indices=(9,), detector_version="synthetic/1",
            weights_sha256=(("fixture", digest("test")),), preprocess_sha256=digest("none"),
            mapping_version=VERSION, confidence_min=.3, pixel_space="native",
            pixel_from_source=np.stack([np.eye(3)] * count),
            uv_px=np.array([[[70., 50.]], [[50., 50.]], [[30., 50.]]])[:count],
            raw_confidence=np.ones((count, 1)), valid=np.ones((count, 1), bool),
            reasons=(("",),) * count)

    def solve(self, raw):
        return triangulate(Observations.raw_a(raw), profile="pilot_g1")["points"]["left_wrist"]

    def test_invalid_fields(self):
        r = self.raw
        for key, array in (("uv_px", r.uv_px), ("raw_confidence", r.raw_confidence), ("valid", r.valid)):
            for bad in (array[..., None], array.astype(int), array[:-1]):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "array"):
                    replace(r, **{key: bad})
        for bad in (-r.raw_confidence, r.raw_confidence * np.inf):
            with self.assertRaisesRegex(ValueError, "score"):
                replace(r, raw_confidence=bad)
        with self.assertRaisesRegex(ValueError, "active detection"):
            replace(r, uv_px=r.uv_px * np.nan)
        for w in (np.ones((3, 1, 1)), np.ones((3, 1), int), -r.raw_confidence, r.raw_confidence*np.nan):
            with self.assertRaisesRegex(ValueError, "array|score"):
                replace(Observations.raw_a(r), strategy="test", final_reliability=w)

    def test_zero_weight_and_invalid_slots(self):
        for fill in (0., np.nan):
            uv = self.raw.uv_px.copy()
            uv[0] = fill
            r = replace(self.raw, uv_px=uv, valid=np.array([[False], [True], [True]]),
                        reasons=(("missing",), ("",), ("",)))
            obs = replace(Observations.raw_a(r), strategy="test", final_reliability=np.array([[1.], [0.], [1.]]))
            self.assertEqual(triangulate(obs, profile="geometry")["points"]["left_wrist"]["visible_views"], ["c"])
            with self.assertRaisesRegex(ValueError, "calibrated mask"):
                replace(obs, valid=self.raw.valid)
            np.testing.assert_array_equal(r.uv_px, uv)

    def test_snapshot(self):
        src = self.raw.uv_px.copy()
        raw = replace(self.raw, uv_px=src)
        updated = replace(Observations.raw_a(raw), uv_px=src, strategy="test")
        src[:] = 0
        for r in (raw, updated):
            np.testing.assert_array_equal(r.uv_px, self.raw.uv_px)
            with self.assertRaises(ValueError):
                r.uv_px.setflags(write=True)
        with self.assertRaisesRegex(ValueError, "raw_a"):
            replace(updated, strategy="raw_a", uv_px=src)

    def test_camera_identity(self):
        original = deepcopy(self.records)
        key = self.raw.key
        for field, value in (("K", np.diag([80., 80., 1.]).tolist()),
                             ("R", np.diag([-1., -1., 1.]).tolist()), ("t", [8, 0, 0])):
            self.records = deepcopy(original)
            self.records[0][field] = value
            self.assertNotEqual(self.build().key, key, field)
        self.records = original[::-1]
        self.assertNotEqual(self.build().key, key)
        with self.assertRaisesRegex(ValueError, "order"):
            replace(self.raw, views=self.build().views)
        self.records = original
        Image.new("RGB", (100, 100), "red").save(self.root / "a.png")
        self.assertNotEqual(self.build().key, key)
        self.records[0]["id"] = "b"
        with self.assertRaisesRegex(ValueError, "unique"):
            self.build()

    def test_cache_dependencies(self):
        r = self.raw
        h = r.pixel_from_source.copy()
        h[0, 0, 2] = 2
        variants = [r, replace(r, mapping_version="v2"), replace(r, names=("right_wrist",)),
                    replace(r, source_indices=(10,)), replace(r, pixel_space="work"),
                    replace(r, pixel_space="work", pixel_from_source=h, work_intrinsics=()),
                    replace(r, valid=~r.valid, reasons=(("missing",),)*3),
                    replace(r, weights_sha256=(("fixture", digest("new")),))]
        self.assertEqual(len(set(x.key for x in variants)), len(variants))
        raw = Observations.raw_a(r)
        model = Observations.learned(r, strategy="model", weights_sha256=digest("w"),
                                     parameters_sha256=digest("params"), uv_px=r.uv_px,
                                     valid=r.valid, final_reliability=r.raw_confidence)
        keys = [raw.key, model.key, replace(model, final_reliability=r.raw_confidence*.5).key,
                replace(model, dependencies=(("weights", digest("w2")),)).key,
                replace(model, dependencies=model.dependencies + (("cad", digest("mesh")),)).key]
        self.assertEqual(len(set(keys)), 5)
        self.assertEqual(len({result_key(raw, k) for k in PROFILES}), 4)
        with self.assertRaisesRegex(ValueError, "independent"):
            triangulate(raw, profile="unified_v1")

    def test_mapping(self):
        self.assertEqual(tuple(x.name for x in mapping("expanded")), JOINT_NAMES)
        self.assertEqual(tuple(x.name for x in mapping("pilot")), BODY)
        self.assertEqual([x.native_index for x in mapping("pilot")], [16,17,18,19,20,21,1,2,4,5,7,8])
        self.assertEqual([x.source_index for x in mapping("mediapipe")], [11,12,13,14,15,16,23,24,25,26,27,28])
        self.assertEqual([len(mapping(k)) for k in ("unified", "dwpose", "smplx")], [22,133,55])
        self.assertEqual([x.source_index for x in mapping("unified")],
                         [19,17,22,20,15,16,13,14,11,12,5,6,7,8,9,10,91,112,96,117,108,129])
        self.assertEqual(mapping("dwpose")[9].native_index, 20)
        self.assertIsNone(mapping("dwpose")[91].native_index)
        self.assertEqual(mapping("dwpose")[112].side, "right")
        self.assertTrue(all(x.native_index is None for x in mapping("palm")))

    def test_pair_and_triple(self):
        self.assertEqual(self.solve(self.build(1))["status"], "insufficient_views")
        for n in (2, 3):
            result = self.solve(self.build(n))
            self.assertEqual(result["status"], "observed")
            self.assertEqual(result["support"], list("abc"[:n]))
            np.testing.assert_allclose(result["point_m"], [0., 0., 4.], atol=1e-12)

    def test_outlier(self):
        uv = self.raw.uv_px.copy()
        uv[2, 0, 1] += 45
        result = self.solve(replace(self.raw, uv_px=uv))
        self.assertEqual(result["support"], ["a", "b"])
        self.assertEqual(list(result["reproj_px"]), list("abc"))
        self.assertGreater(result["reproj_px"]["c"], 40)

    def test_degenerate(self):
        self.assertEqual(self.solve(replace(self.raw, uv_px=self.raw.uv_px[::-1]))["status"], "inconsistent_views")
        self.assertEqual(self.solve(replace(self.raw, uv_px=np.full((3,1,2), 50.)))["status"], "low_parallax")
        args = [(camera_from_record(r, strict=False), [50.,50.]) for r in self.records]
        self.assertIsNone(dlt(args))
        for value in (0., -1., True, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "weight"):
                dlt(args, dict.fromkeys("abc", value))

    def test_no_scoring_fields(self):
        job = dict.fromkeys("metadata metadata_sha256 rgb_root rgb rgb_sha256 source masks".split())
        with self.assertRaisesRegex(ValueError, "expected only"):
            load_raw(dict(job, reference_pose="forbidden"), source_sha256=digest("pin"))

    def test_exact_tie_keeps_first_pair(self):
        records = self.records + [dict(self.records[0], id="d")]
        records[2]["t"] = [1, 0, 0]
        records[3]["t"] = [0, 0, 0]
        cameras = [camera_from_record(r, strict=False) for r in records]
        pairs = list(zip(cameras, np.array([[70., 40.], [50., 40.], [70., 60.], [50., 60.]])))
        from azimuth.reconstruction.triangulation import _consensus
        # Symmetric exact solutions isolate ranking from SVD roundoff.
        for order, expected in ((pairs, ["a", "b"]), (pairs[::-1], ["d", "c"])):
            def exact(rows, weights):
                if rows[0][1][1] != rows[1][1][1]:
                    return None
                return np.array([0., (rows[0][1][1]-50)/20, 4.])

            with patch("azimuth.reconstruction.triangulation.dlt", side_effect=exact):
                result = _consensus(order, dict.fromkeys("abcd", 1.), 1., 3.)
            self.assertEqual(result["support"], expected)

    def test_sealed_inputs(self):
        meta = self.root / "observations.json"
        job = dict(metadata=str(meta), metadata_sha256=digest("stale"),
                   rgb_root=str(self.root), rgb=[r["image"] for r in self.records],
                   rgb_sha256=[v.file_sha256 for v in self.raw.views])
        records = [dict(r, pixel_from_source=np.eye(3).tolist()) for r in self.records]
        for record in records:
            del record["image"]
        npz = meta.with_suffix(".npz")
        np.savez(npz, uv_px=np.full((3,12,2), 50.), valid=np.ones((3,12), bool),
                 confidence=np.ones((3,12)), K=[r["K"] for r in records],
                 R=[r["R"] for r in records], t_m=[r["t"] for r in records])
        data = dict(schema_version="e3-body12/1", source="DWPose", cameras=records,
                    frame_ids=list("abc"), point_names=BODY, confidence_min=.30,
                    raw_detector=None, detector_framework="fixture",
                    weights_sha256={k: digest(k) for k in ("dw-ll_ucoco_384.onnx", "yolox_l.onnx")},
                    point_map=[dict(name=p.name, smplx_joint=p.native_index,
                                    dwpose_index=p.source_index, detector_point_kind=p.kind)
                               for p in mapping("pilot")], npz_sha256=sha256(npz.read_bytes()).hexdigest())
        meta.write_text(json.dumps(data))
        source = dict(schema="sealed-body12/1", archive=digest("archive"), views=digest("views"),
                      metadata=sha256(meta.read_bytes()).hexdigest(), rgb=job["rgb_sha256"],
                      native=[{k:v for k,v in r.items() if k != "image"} for r in self.records],
                      H=[np.eye(3).tolist()]*3, slots=[[[[50.,50.],1.,True]]*12]*3, masks=[],
                      included=[], cad=None, surfaces=None, template=None)
        job.update(source=source, masks=[])
        pin = digest(source)
        with self.assertRaisesRegex(ValueError, "unverified"):
            load_raw(job, source_sha256=pin)
        job["metadata_sha256"] = source["metadata"]
        with self.assertRaisesRegex(ValueError, "unverified"):
            load_raw(job)
        with self.assertRaisesRegex(ValueError, "unverified"):
            load_raw(dict(job, rgb_sha256=[]), source_sha256=pin)
        raw = load_raw(job, source_sha256=pin)
        self.assertEqual(raw.valid.sum(), 36)
        self.check_body_consumers(raw)
        with self.assertRaisesRegex(ValueError, "canvas"):
            wrong = dict(source, H=[np.diag([2.,2.,1.]).tolist()]*3)
            load_raw(dict(job, source=wrong), source_sha256=digest(wrong))
        swapped = dict(job, rgb_sha256=[digest("second pose")] * 3, rgb_root="other")
        with self.assertRaisesRegex(ValueError, "cross-pose"):
            load_raw(swapped, source_sha256=pin)
        with self.assertRaisesRegex(ValueError, "camera binding"):
            load_raw(dict(job, rgb=job["rgb"][::-1]), source_sha256=pin)
        other = deepcopy(source)
        other["slots"][0][0][0][0] += 1.
        with self.assertRaisesRegex(ValueError, "detector slots"):
            load_raw(dict(job, source=other), source_sha256=digest(other))
        npz.write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            load_raw(job, source_sha256=pin)
        data["point_map"][0]["dwpose_index"] = 6
        meta.write_text(json.dumps(data))
        source["metadata"] = sha256(meta.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "landmark map"):
            load_raw(dict(job, metadata_sha256=source["metadata"]), source_sha256=digest(source))

    def check_body_consumers(self, raw):
        obs = Observations.raw_a(raw)
        points = {name: {"support": list(raw.camera_ids)} for name in BODY}
        self.assertEqual(len(g1.targets(obs, points, calibrated=False).weights), 36)
        invalid = [replace(raw, source_indices=(100, *raw.source_indices[1:])),
                   replace(raw, sides=("right", *raw.sides[1:])),
                   replace(raw, detector_version="MediaPipe/fixture"),
                   replace(raw, mapping_version="unknown")]
        for part in ("wrist", "hip", "ankle"):
            i, j = (BODY.index(side + "_" + part) for side in ("left", "right"))
            order = list(range(len(BODY)))
            order[i], order[j] = j, i
            invalid.append(replace(raw, **{
                k: tuple(getattr(raw, k)[idx] for idx in order)
                for k in ("names", "source_indices", "sides")}, **{
                k: getattr(raw, k)[:, order] for k in ("uv_px", "valid", "raw_confidence")}, **{
                k: tuple(tuple(row[idx] for idx in order) for row in getattr(raw, k))
                for k in ("visibility", "reasons")}))
        for index, row in enumerate(invalid):
            bad = Observations.raw_a(row)
            for fn, args in [(g1.targets, (bad, points)), (cp.runtime_features, (bad, None, None, {})),
                             (cp.apply_predictions, (bad, [], None)), (cp.leave_one_view_out, (bad, 0, 0, [])),
                             (cp.guarded_triangulation, (obs, bad, {}, {})),
                             (cp.guarded_triangulation, (bad, obs, {}, {})),
                             (research_pose.solve, (bad, None, None, None, {}, self.fail))]:
                opts = {g1.targets: dict(calibrated=False), research_pose.solve: dict(policy="m1", reuse=True),
                        cp.apply_predictions: dict(weight_sha="", parameters="", cad_sha="")}
                with self.subTest(case=index, consumer=fn.__name__), self.assertRaisesRegex(ValueError, "Body12"):
                    fn(*args, **opts.get(fn, {}))
