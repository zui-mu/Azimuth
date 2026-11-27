"""Fixture-bank contract tests with an independent receipt-only base bank."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import igl
import numpy as np

from interaction_generation.fixture_bank import create_fixture_bank
from interaction_generation.geometry import OriginalMesh, self_crossings
from interaction_generation.sketch import load_sketch


FAMILIES = ("chair", "bench", "table")
VIEW_AXES = [[0, 1, 0], [0, 0, -1]]
TRANSFER = dict(min_torso_lean_deg=15, min_palm_load_each=.06, min_elbow_flex_difference_deg=10)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_source(root):
    """Create a tiny receipt-only input. No body-model or pose asset exists."""
    names = {"chair": "seat", "bench": "bench_top", "table": "table_top"}
    assets = {}
    for family, height in zip(FAMILIES, (.45, .40, 1.10), strict=True):
        v = np.array([(x,y,z) for z in (height-.04,height)
                      for x,y in ((-.4,-.25),(.4,-.25),(.4,.25),(-.4,.25))]).round(9)
        tris = np.array(((3,2,1),(3,1,0),(4,5,6),(4,6,7),(0,1,5),(0,5,4),
                         (1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)))
        filename = f"{family}.obj"
        src = root / filename
        src.write_text("".join("v %.9f %.9f %.9f\n" % tuple(row) for row in v) +
                       "".join("f %d %d %d\n" % tuple(row+1) for row in tris), encoding="ascii")
        parts = {names[family]: [2,3]}
        cad = OriginalMesh(v, tris, parts)
        assets[family] = dict(file=filename,file_sha256=digest(src),mesh_sha256=cad.sha256,
                              vertices=len(v),triangle_count=len(tris),regions=parts,
                              frame="furniture",unit="m",ground_m=0.)
    (root / "inputs.json").write_text(json.dumps({"cad": assets}), encoding="utf-8")
    return assets


def floor_components(vertices, faces):
    ground = faces[np.all(vertices[faces, 2] == 0., axis=1)]
    groups = [set(row) for row in ground]
    merged = []
    while groups:
        current = groups.pop()
        i = 0
        while i < len(groups):
            if groups[i] & current:
                current |= groups.pop(i)
                i = 0
            else:
                i += 1
        merged.append(current)
    return len(merged)


class FixtureBankTests(unittest.TestCase):
    def test_base_byte_identity_raw_geometry_and_weak_transfer_atlas(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "base"
            base.mkdir()
            receipt = make_source(base)
            before = {p.name: p.read_bytes() for p in base.iterdir()}
            out = root / "bank"
            result = create_fixture_bank(base, out)
            self.assertEqual(result, json.loads((out/"fixtures.json").read_text(encoding="utf-8")))
            self.assertEqual(before, {p.name: p.read_bytes() for p in base.iterdir()})
            rows = result["rows"]
            self.assertEqual(Counter(r["group"] for r in rows), {"base":6,"variant":4})
            self.assertEqual(len(rows), len({r["id"] for r in rows}))
            self.assertTrue((out/"fixture_atlas.csv").is_file())
            self.assertTrue((out/"fixture_review.md").is_file())
            self.assertEqual(result["status"], "candidate")
            base_rows = {(r["family"],r["shape"]) for r in rows if r["group"]=="base"}
            self.assertEqual(base_rows, {(f,s) for f in FAMILIES for s in ("neutral","shaped")})
            variants = Counter(r["family"] for r in rows if r["group"]=="variant")
            self.assertEqual(variants, {"chair":1,"bench":1,"table":2})
            table_rows = []
            ambiguous = []
            cached = {}
            for r in rows:
                with self.subTest(case=r["id"]):
                    obj = out/r["asset"]
                    self.assertEqual(digest(obj),r["sha256"])
                    if obj not in cached:
                        v,f = igl.read_triangle_mesh(str(obj))
                        cad = OriginalMesh(v,f,r["regions"])
                        self.assertTrue(cad.closed)
                        self.assertEqual(self_crossings(v,f)["count"],0)
                        cached[obj] = (cad,v,f)
                    cad,v,f = cached[obj]
                    if r["group"]=="base":
                        old=receipt[r["family"]]
                        self.assertEqual(obj.read_bytes(), before[old["file"]])
                        self.assertEqual(r["regions"],old["regions"])
                        self.assertEqual(cad.sha256,old["mesh_sha256"])
                    else:
                        self.assertNotEqual(r["sha256"],receipt[r["family"]]["file_sha256"])
                        self.assertEqual(floor_components(v,f),4)
                        self.assertEqual(v[:,2].min(),0.)
                    self.assertEqual(r["view_axes"], VIEW_AXES)
                    for names in r["semantic_regions"].values():
                        self.assertTrue(names and set(names) <= set(r["regions"])|{"ground"})
                    sketch = load_sketch(out/r["sketch"])
                    self.assertEqual(sketch["record_kind"],"image_observation")
                    for h in sketch["hypotheses"]:
                        for edge in h["contacts"]:
                            self.assertNotIn("target_xyz_m",edge)
                            self.assertTrue(set(edge["surface_candidates"]) <= set(r["semantic_regions"]))
                    if len(sketch["hypotheses"])>1:
                        ambiguous.append(r["id"])
                        a,b = sketch["hypotheses"]
                        self.assertEqual([c for c in a["contacts"] if c["role"]=="support"],
                                         [c for c in b["contacts"] if c["role"]=="support"])
                        self.assertNotEqual(a,b)
                    if r["group"]=="variant" and r["family"]=="table":
                        self.assertEqual(r["criteria"],TRANSFER)
                        table_rows.append((r,sketch))
                    else:
                        self.assertFalse(r.get("criteria"))
            self.assertGreaterEqual(len(ambiguous),1)
            self.assertEqual(sum(r.get("multi_solution",False) for r in rows),1)
            (r1,s1),(r2,s2) = table_rows
            self.assertEqual({r1["shape"],r2["shape"]},{"neutral","shaped"})
            self.assertEqual((r1["asset"],r1["sketch"],s1),(r2["asset"],r2["sketch"],s2))
            self.assertEqual({e["segment"] for e in s1["hypotheses"][0]["pose_observations"]},
                             {"torso","left_forearm","right_forearm"})
            with self.assertRaises(FileExistsError):
                create_fixture_bank(base,out)

    def test_modified_original_obj_fails_before_destination_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            base=root/"base"
            base.mkdir()
            make_source(base)
            (base/"chair.obj").write_bytes((base/"chair.obj").read_bytes()+b"\n")
            out=root/"bank"
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                create_fixture_bank(base,out)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
