"""R4-C independent fixtures. Never edit project assets."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from azimuth.furniture.chair import load_chair
from azimuth.furniture.geometry import load_furniture, mesh, rectangles
from azimuth.pipeline.expanded_inference import _runtime


def chair():
    return {
        "coordinate_system": {"origin": "seat top center", "+X": "sitter's right",
                              "+Y": "chair forward", "+Z": "up"},
        "units": "m", "floor_z": -0.5,
        "seat_contact": {"z": 0, "x": [-1, 1], "y": [-1, 1]},
        "collision_boxes": [{"name": "seat", "min": [-1, -1, -0.5], "max": [1, 1, 0]}],
    }


class ContractTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def member(self, role, value):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        p = self.root / role
        p.write_bytes(data)
        return p, hashlib.sha256(data).hexdigest()

    def test_chair(self):
        c = chair()
        self.assertEqual(load_chair(self.member("chair", c)[0]), c)
        for field, value in [
            ("units", "mm"), ("coordinate_system", {}), ("floor_z", False),
            ("floor_z", float("nan")), ("floor_z", float("inf")), ("floor_z", 1),
            ("collision_boxes", []), ("collision_boxes", c["collision_boxes"]*2),
            ("collision_boxes", [{"min": [], "max": []}]), ("seat_contact", None),
        ]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                load_chair(self.member("chair", {**c, field: value})[0])
        for field, value in [("x", [0,0]), ("y", [1,-1]), ("x", [-2,0]),
                             ("component", "missing"), ("z", -1)]:
            data = chair()
            data["seat_contact"][field] = value
            with self.assertRaises(ValueError):
                load_chair(self.member("chair", data)[0])
        for lo in ([0, 0], [0, 1, -0.5], [0, 2, -0.5]):
            data = chair()
            data["collision_boxes"][0]["min"] = lo
            with self.assertRaises(ValueError):
                load_chair(self.member("chair", data)[0])

    def test_regions(self):
        c = chair()
        c['collision_boxes'].append(dict(name='backrest', min=[-1,-1,0], max=[1,0,1]))
        xy = dict(x=[-1,1], y=[-1,1])
        rows = [("seat_top","support","seat",2,0,xy),
                ("backrest_front","back","backrest",1,0,dict(x=[-1,1],z=[0,1])),
                ("backrest_top","back","backrest",2,1,dict(x=[-1,1],y=[-1,0])),
                ("floor","ground",None,2,-.5,None),
                ("lateral_outside","side","seat",0,1,dict(y=[-1,1],z=[0,1]))]
        keys = ("name","role","component","axis","offset","bounds")
        doc = dict(schema="azimuth.chair_regions/1", cad="chair.json", floor_z=-.5,
                   outer_components=[], side_sign=1, regions=[dict(zip(keys,row)) for row in rows])
        faces = rectangles(c,doc)
        self.assertTrue(faces["lateral_outside"].virtual)
        h = faces["seat_top"].query(np.array([1.1,0.,0.]))
        self.assertAlmostEqual(h.distance,.1)
        self.assertEqual(h.gap,0.)
        for field, value in [("axis",1),("offset",.1),("component","missing"),
                             ("bounds",dict(x=[-2,1], y=[-1,1]))]:
            bad = json.loads(json.dumps(doc))
            bad["regions"][0][field] = value
            with self.assertRaises(ValueError):
                rectangles(c,bad)

    def test_legacy_runtime(self):
        from types import SimpleNamespace
        path = self.member("chair", {"units": "cm"})[0]
        for files in (SimpleNamespace(role_id=lambda key: key, digest=lambda key:"hash"),
                      SimpleNamespace(resolve_role=lambda *a,**kw: SimpleNamespace(
                          path=path, ref=SimpleNamespace(sha256="hash")))):
            files.path_role = lambda role: path
            with patch("azimuth.pipeline.expanded_inference.BodyModel") as body:
                with self.assertRaisesRegex(ValueError,"legacy metric"):
                    _runtime(files)
                body.assert_not_called()

    def test_runtime_before_body(self):
        from importlib import import_module
        _minimal_registry = import_module(
            f"{__package__}.test_project_assets_asset3" if __package__ else "test_project_assets_asset3"
        )._minimal_registry
        from azimuth.adapters.assets import AssetResolver
        (self.root / ".git").mkdir()
        for name in ("AGENTS.md", "SPEC.md", "architecture.md"):
            (self.root / name).write_text("fixture")
        doc, path = _minimal_registry(self.root)
        data = b'{"units":"cm"}'
        (self.root / "assets/runtime/chair.bin").write_bytes(data)
        row = next(r for r in doc["assets"] if r["logical_id"] == "asset_chair")
        row.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        path.write_text(json.dumps(doc))
        def resolver():
            return AssetResolver.from_registry_file(path, project_root=self.root,
                                                    asset_root=self.root, source_root=self.root)
        with patch("azimuth.pipeline.expanded_inference.BodyModel") as body:
            with self.assertRaisesRegex(ValueError, "legacy metric"):
                _runtime(resolver())
            body.assert_not_called()
            (self.root / "assets/runtime/chair.bin").write_bytes(b"tamper")
            with self.assertRaisesRegex(ValueError, "hash|SHA|sha256|bytes|size"):
                _runtime(resolver())
            body.assert_not_called()

    def test_partial_overlap_and_flip(self):
        raw = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\nf 1 2 3 4\nf 2 3 5\n"
        cad = self.member("cad_mesh", raw)
        v, f, source, _, normals, closed = mesh(raw, [2])
        self.assertFalse(closed)
        self.assertEqual(source, (0, 0, 1))
        np.testing.assert_array_equal(normals[:, 2], np.ones(3))
        doc = dict(units="m", ground_z_m=0, cad_sha256=cad[1], oriented_flipped_indices=[2],
                   mesh_sha256=hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest(),
                   regions={"one": [0, 1], "two": [0, 2], "part": [1], "other": [2]})
        obj = load_furniture("synthetic", "1", {
            "cad_mesh": cad, "surfaces": self.member("surfaces", doc)})
        self.assertEqual(obj.relation("one", "two"), "overlap")
        self.assertEqual(obj.relation("one", "part"), "contains")
        self.assertEqual(obj.relation("part", "other"), "disjoint")
        self.assertEqual(obj.triangles("one", "two"), (0, 1, 2))
        self.assertGreater(obj.query("two", [.1, .9, 0]).distance, .5)

    def test_finite(self):
        raw = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n"
        cad = self.member("cad_mesh", raw)
        v, f, source, _, _, closed = mesh(raw, [])
        self.assertEqual(source, (0,0))
        self.assertFalse(closed)
        doc = dict(units="m", ground_z_m=-1, cad_sha256=cad[1], oriented_flipped_indices=[],
                   mesh_sha256=hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest(),
                   regions={"top":[0,1], "alias":[1,0], "a":[0], "b":[1]})
        def load(**kwargs):
            return load_furniture("synthetic", "1", {
                "cad_mesh": cad, "surfaces": self.member("surfaces", {**doc, **kwargs})})
        obj = load()
        self.assertEqual(obj.aliases("top"), ("alias", "top"))
        self.assertEqual(obj.triangles("a","top","alias"), (0,1))
        self.assertEqual(obj.query("top",[.5,.5,0]).triangle, 0)
        self.assertEqual(obj.query("top",np.empty((0,3)))[0].status, "no_samples")
        self.assertEqual(obj.query("other",[0,0,0]).status, "no_candidates")
        h, corner = obj.query("top",[[1.1,.5,0],[2,2,-1]])
        self.assertAlmostEqual(h.distance,.1)
        self.assertFalse(h.inside_projection)
        self.assertEqual(h.gap,0.)
        self.assertAlmostEqual(corner.distance,3**.5)
        self.assertEqual(corner.gap,-1)
        for change in [dict(cad_sha256="invalid"), dict(mesh_sha256="invalid"),
                       dict(regions={"x":[2]}), dict(regions={"x":[0,0]}),
                       dict(oriented_flipped_indices=[True]), dict(units="cm")]:
            with self.assertRaises(ValueError):
                load(**change)
        for extra in [b"f 1 2 3",b"f 0 1 2",b"f 2 2 3",b"v 2 0 0\nf 1 2 5"]:
            with self.assertRaises(ValueError):
                mesh(raw+extra, [])

    def surface(self, vertices, faces):
        text = "".join("v %s %s %s\n" % tuple(v) for v in vertices)
        text += "".join("f %d %d %d\n" % tuple(i+1 for i in face) for face in faces)
        raw = text.encode()
        cad = self.member("cad_mesh", raw)
        digest = hashlib.sha256(np.asarray(vertices, '<f8').tobytes()
                                + np.asarray(faces, '<i8').tobytes()).hexdigest()
        doc = dict(units="m", ground_z_m=0, cad_sha256=cad[1], oriented_flipped_indices=[],
                   mesh_sha256=digest, regions={"surface": list(range(len(faces)))})
        return load_furniture("synthetic", "1", {
            "cad_mesh": cad, "surfaces": self.member("surfaces", doc)})

    def test_closed_rectangle_across_diagonals_and_face_orders(self):
        lo, hi = -.292, -.244
        bottom, top = -.225, -.215
        v = [(lo, bottom, .45), (hi, bottom, .45), (hi, top, .45), (lo, top, .45)]
        x, y = (lo+hi)/2, (bottom+top)/2
        for faces in ([(0, 1, 2), (0, 2, 3)], [(0, 1, 3), (1, 2, 3)]):
            for order in (faces, faces[::-1]):
                obj = self.surface(v, order)
                for h in (0., .001, .005, .1, -.1):
                    samples = [(u, w, .45+h) for u, w in
                               [(x, y), (x, y-1e-10), (x, y+1e-10), (lo, bottom),
                                (hi, top), (hi, y), (hi+1e-10, y)]]
                    batch = obj.query("surface", samples)
                    for p, hit in zip(samples, batch):
                        self.assertEqual(hit, obj.query("surface", p))
                        self.assertEqual(hit.inside_projection, p[0] <= hi, (order, p))
                        expected = (min(p[0], hi), p[1], .45)
                        np.testing.assert_allclose(hit.nearest, expected, atol=1e-15, rtol=0)
                        self.assertAlmostEqual(hit.gap, h, places=14)
                        self.assertAlmostEqual(hit.distance, np.linalg.norm(np.subtract(p, expected)),
                                               places=14)

    def test_hole_and_distant_projection(self):
        # Flat square ring and a separate plane below the hole.
        v = [(x*s, y*s, z) for s, z in ((.4, 0), (.1, 0), (.1, -.3))
             for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        faces = []
        for i in range(4):
            j = (i+1) % 4
            faces.extend([(i, j, j+4), (i, j+4, i+4)])
        obj = self.surface(v, faces+[(8, 9, 10), (8, 10, 11)])
        for x in (0., .1-1e-10):
            hit = obj.query("surface", [x, 0, .001])
            self.assertFalse(hit.inside_projection)
            self.assertAlmostEqual(hit.distance, np.hypot(.1-x, .001))
            self.assertEqual(hit.gap, .001)
        self.assertTrue(obj.query("surface", [.1, 0, .001]).inside_projection)

    def test_equidistant_projection_witness_and_fold(self):
        # At x=2 the first triangle ends one metre away. The second has
        # an interior projection at the same distance with a different normal.
        v = [(0, 0, 0), (1, -1, 0), (1, 1, 0), (3, -1, -1), (3, 1, -1), (3, 0, 1)]
        for order in ([(0, 1, 2), (3, 4, 5)], [(3, 4, 5), (0, 1, 2)]):
            obj = self.surface(v, order)
            hit = obj.query("surface", [2, 0, 0])
            self.assertTrue(hit.inside_projection)
            self.assertEqual((hit.nearest, hit.normal, hit.gap), ((3, 0, 0), (1, 0, 0), -1))
            self.assertFalse(obj.query("surface", [2-1e-10, 0, 0]).inside_projection)
        fold = self.surface([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
                            [(0, 1, 2), (0, 2, 3)])
        h = fold.query("surface", [.1, .2, .1])
        self.assertEqual((h.triangle, h.normal, h.nearest), (0, (0, 0, 1), (.1, .2, 0)))
        self.assertFalse(fold.query("surface", [-.1, .2, -.1]).inside_projection)
