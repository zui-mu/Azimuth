"""Declaration consumers, mixed verdicts and separate shell orientations."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from azimuth.interaction.intent import bind
from azimuth.verification import contact as ct, environment as env
from azimuth.verification.cad import oriented_closed


EDGE = dict(body_part="left_heel", target_object="ground", target_surface="ground", role="forbidden")
DOC = dict(schema="azimuth.intent/1", task="stand", policy="static/1", source="user",
           template=ct.TEMPLATE, furniture="table", cad="mesh", surfaces="regions", relations=[EDGE])
IDS = ("table", ct.TEMPLATE, "mesh", "regions")


def pair(doc):
    raw = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
    return raw, sha256(raw).hexdigest()


def request(intent):
    template = env.Binding("neutral", "v1", Path(__file__), ct.TEMPLATE)
    return env.Request(None, template, "table", "1", {"cad_mesh": (None, "mesh"),
                       "surfaces": (None, "regions")}, "cad/1", "body/1", None, "static/1", intent)


class Consumers(unittest.TestCase):
    def test_direct_ordinary_tuple_and_unknown_role(self):
        typo = dict(EDGE, role="forbiden")
        for doc in (DOC, dict(DOC, relations=[typo])):
            with self.assertRaises(ValueError):
                ct.parameters("cad/1", "static/1", pair(doc))
        with self.assertRaises(ValueError):
            ct.measure(None, {}, None, typo)
        self.assertFalse(env.APPROVED_TASKS)

    def test_rehashed_malformed_records_and_stale_bindings(self):
        original = bind(*pair(DOC), *IDS)
        bad = [dict(DOC, **x) for x in (dict(task=False), dict(task=" "), dict(source="fake"),
               dict(policy="bad"), dict(relations=[]), dict(furniture="other"), dict(template="wrong"))]
        bad += [dict(DOC, relations=[dict(EDGE, **x)]) for x in (
            dict(target_surface="table_top"), dict(target_object="table"), dict(role="forbiden"),
            dict(body_part=None), dict(samples=[2]), dict(minimum_load=.1))]
        for value in (False, .009, 2, float("nan"), float("inf"), ".03"):
            bad.append(dict(DOC, relations=[dict(EDGE, role="support", minimum_load=value)]))
        bad += [b'{"task":"foo",'+pair(DOC)[0][1:], dict(DOC, relations=[{}])]
        for doc in bad:
            raw, digest = pair(doc)
            with self.subTest(doc=doc):
                self.assertRaises(ValueError, bind, raw, digest, *IDS)
                forged = original._replace(raw=raw, digest=digest)
                self.assertRaises(ValueError, ct.parameters, "cad/1", "static/1", forged)
        self.assertRaises(ValueError, ct.parameters, "cad/1", "static/1",
                          original._replace(raw=pair(dict(DOC, task="changed"))[0]))
        self.assertRaises(ValueError, ct.parameters, "cad/1", "stand", original)

    def test_reject_before_pose_and_mesh(self):
        pin = bind(*pair(DOC), *IDS)
        req = request(pin)
        with patch.object(env, "decode") as decode, patch.object(env, "BodyModel") as model:
            for r in (replace(req, intent=pair(DOC)), replace(req, furniture_id="other"),
                      replace(req, template=replace(req.template, digest="other")),
                      replace(req, members=dict(req.members, surfaces=(None, "changed")))):
                self.assertRaises(ValueError, env.verify, r)
            decode.assert_not_called()
            model.assert_not_called()

    def test_mixed_status_and_bad_normals(self):
        body = SimpleNamespace(template_sha256=ct.TEMPLATE)
        cad = SimpleNamespace(logical_id="table", member_hashes={"surfaces": "regions"},
                              cad_sha256="mesh", oriented_closed=False, ground_z=0., regions={})
        for z, expected in ((.001, "FAIL"), (.02, "NOT_CHECKED")):
            edges = [EDGE, dict(EDGE, role="unknown"), dict(EDGE, target_object="body",
                                                             target_surface="left_heel", role="load")]
            pin = bind(*pair(dict(DOC, relations=edges)), *IDS)
            config = ct.parameters("cad/1", "static/1", pin)
            with patch.object(ct, "skin_sites", return_value={"left_heel": [0]}):
                result = ct.evaluate(config, body, np.array([[0., 0., z]]), None, cad, None, {}, intent=pin)
                self.assertEqual(result["contact"]["status"], expected)
                config["declaration"]["relations"][0]["role"] = "touch"
                self.assertRaises(ValueError, ct.evaluate, config, body, None, None, cad, None, {}, intent=pin)
        self.assertEqual(ct.support_sets([dict(role="load", status="UNCERTAIN")], None)[0]["status"],
                         "UNCERTAIN")

    def test_vertex_only_contact_does_not_hide_inverted_shell(self):
        vertices = np.array([[0., 0, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0],
                             [0, 0, -.5], [-.5, 0, 0], [0, -.5, 0]])
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3],
                          [0, 5, 4], [0, 4, 6], [0, 6, 5], [4, 5, 6]])
        self.assertTrue(oriented_closed(faces))
        cad = SimpleNamespace(vertices=vertices, faces=faces, oriented_closed=True)
        self.assertFalse(ct.outward(cad))
        faces[4:] = faces[4:, ::-1]
        self.assertTrue(ct.outward(cad))

    def test_static_site_and_finite_surface_identity(self):
        cad = SimpleNamespace(logical_id="table", member_hashes={"surfaces": "regions"},
                              cad_sha256="mesh", regions={"top": (0,)})
        edge = dict(EDGE, target_object="table", target_surface="other")
        self.assertRaises(ValueError, ct.check_geometry, dict(DOC, relations=[edge]), cad)
        self.assertRaises(ValueError, ct.check_sites, DOC, {"right_heel": [0]})
        self.assertRaises(ValueError, ct.measure, None, {}, cad, dict(edge, target_object="chair"))

    def test_conflicting_contact_and_forbidden_cannot_cancel(self):
        cad = SimpleNamespace(logical_id="table", member_hashes={"surfaces": "regions"},
                              cad_sha256="mesh", ground_z=0., regions={})
        for edges in ([EDGE, dict(EDGE, role="touch")], [dict(EDGE, role="touch"), EDGE]):
            pin = bind(*pair(dict(DOC, relations=edges)), *IDS)
            config = ct.parameters("cad/1", "static/1", pin)
            with patch.object(ct, "skin_sites", return_value={"left_heel": [0]}), \
                    patch.object(ct, "outward", return_value=True):
                result = ct.evaluate(config, SimpleNamespace(template_sha256=ct.TEMPLATE),
                                     np.array([[0., 0., .01]]), np.zeros((55, 3)), cad, None, {}, intent=pin)
            self.assertEqual(result["contact"]["status"], "FAIL")
