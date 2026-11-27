"""Exercise the analytical seeds using geometry and contact inputs only."""

import os
import unittest

import numpy as np
import torch

from interaction_generation.body import ShapeBodyModel
from interaction_generation.geometry import OriginalMesh
from interaction_generation.seeds import initial_poses


def rectangle(x, y, z):
    vertices = [[x0, y0, z] for x0, y0 in ((x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1]))]
    return OriginalMesh(vertices, [[0, 1, 2], [0, 2, 3]], {"top": [0, 1]})


class SparseOnlyBody:
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, q, t, *, mesh=True, vertex_indices=None):
        if mesh and vertex_indices is None:
            raise AssertionError("Initial seeds must use sparse or joints-only evaluation")
        return self.model(q, t, mesh=mesh, vertex_indices=vertex_indices)


class SeedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.environ.get("AZIMUTH_SMPLX_PATH")
        if not path:
            raise unittest.SkipTest("Set AZIMUTH_SMPLX_PATH to the official local template")
        cls.model = ShapeBodyModel(path, [1.5, -1., .5, 0, 0, 0, 0, 0, 0, 0])
        cls.body = SparseOnlyBody(cls.model)
        chair = (cls.model.template @ cls.model.model_to_chair.T).numpy()
        weights = cls.model.weights.numpy()
        cls.samples = {}
        for i, side in enumerate(("left", "right")):
            sole = np.flatnonzero(weights[:, [7+i, 10+i]].sum(axis=1) > .65)
            cls.samples[f"{side}_sole"] = sole[np.argsort(chair[sole, 2])[:10]].tolist()
            palm = np.flatnonzero(weights[:, 20+i] > .70)
            cls.samples[f"{side}_palm"] = palm[np.argsort(chair[palm, 2])[:10]].tolist()
        pelvis = np.flatnonzero(weights[:, 0] > .6)
        cls.samples["pelvis"] = pelvis[np.argsort(chair[pelvis, 2])[:10]].tolist()
        trunk = np.flatnonzero(weights[:, [6, 9, 12, 13, 14]].sum(axis=1) > .6)
        cls.samples["back"] = trunk[np.argsort(chair[trunk, 1])[:20]].tolist()

    def contact(self, part, surface, role="support"):
        return {"body_part": part, "surface": surface, "role": role, "samples": self.samples[part]}

    def observe(self, pose, part):
        q, t = map(torch.from_numpy, pose)
        with torch.inference_mode():
            return tuple(x.numpy() for x in self.body(q, t, vertex_indices=self.samples[part]))

    def feet(self, surfaces=("ground", "ground")):
        return [self.contact(f"{side}_sole", surface) for side, surface in zip(("left", "right"), surfaces, strict=True)]

    def test_ground_seeds_are_deterministic_distinct_and_keep_free_arms_down(self):
        cad = rectangle((-.32, .32), (.3, .7), .75)
        contacts = self.feet()
        first = initial_poses(self.body, cad, contacts, [], max_starts=2)
        second = initial_poses(self.body, cad, list(reversed(contacts)), [], max_starts=2)
        self.assertEqual(len(first), 2)
        self.assertGreater(np.linalg.norm(first[0][1] - first[1][1]), .025)
        for a, b in zip(first, second, strict=True):
            self.assertEqual(a[0].shape, (55, 3))
            self.assertEqual(a[1].shape, (3,))
            for got, repeat in zip(a, b, strict=True):
                self.assertEqual(got.dtype, np.float32)
                self.assertTrue(np.isfinite(got).all())
                np.testing.assert_array_equal(got, repeat)
        for side in ("left", "right"):
            vertices, joints = self.observe(first[0], f"{side}_sole")
            self.assertLess(abs(np.median(vertices[:, 2])), .015)
        for shoulder, elbow, wrist in ((16, 18, 20), (17, 19, 21)):
            upper = joints[elbow] - joints[shoulder]
            angle = np.degrees(np.arccos(np.clip(-upper[2] / np.linalg.norm(upper), -1., 1.)))
            self.assertTrue(20 <= angle <= 35)
            self.assertGreater(float(joints[wrist, 1] - joints[elbow, 1]), .045)

    def test_pelvis_support_and_mixed_floor_heights_use_the_surface(self):
        cad = rectangle((-.35, .35), (-.20, .21), .48)
        contact = self.contact("pelvis", "top")
        poses = initial_poses(self.body, cad, self.feet() + [contact], [], max_starts=2)
        for pose in poses:
            pelvis, _ = self.observe(pose, "pelvis")
            self.assertLess(float(np.median(cad.nearest(pelvis, "top").distance_m)), .045)
            for side in ("left", "right"):
                sole, _ = self.observe(pose, f"{side}_sole")
                self.assertLess(abs(np.median(sole[:, 2])), .018)

        ledge = rectangle((-.27, .27), (-.14, .20), .18)
        high, = initial_poses(self.body, ledge, self.feet(("top", "ground")), [], max_starts=1)
        left, _ = self.observe(high, "left_sole")
        right, _ = self.observe(high, "right_sole")
        self.assertLess(float(np.median(ledge.nearest(left, "top").distance_m)), .018)
        self.assertLess(abs(np.median(right[:, 2])), .018)

        crouched, = initial_poses(self.body, ledge, self.feet(("top", "top")), [], max_starts=1)
        sole, joints = self.observe(crouched, "left_sole")
        direction = joints[12] - joints[0]
        self.assertGreater(float(direction[1] / np.linalg.norm(direction)), .20)
        self.assertLess(float(np.median(ledge.nearest(sole, "top").distance_m)), .018)

    def test_two_palm_contacts_reach_finite_top_with_forward_lean(self):
        cad = rectangle((-.38, .38), (.18, .68), .76)
        contacts = self.feet() + [self.contact(f"{side}_palm", "top") for side in ("left", "right")]
        direction = [{"segment": "torso", "direction_xy": [-.60, -.80], "visibility": "visible"}]
        seed, = initial_poses(self.body, cad, contacts, direction, max_starts=1)
        peaks = []
        for side in ("left", "right"):
            palm, joints = self.observe(seed, f"{side}_palm")
            peaks.append(float(np.median(cad.nearest(palm, "top").distance_m)))
        self.assertLess(max(peaks), .035)
        torso = joints[12] - joints[0]
        self.assertGreater(float(torso[1] / np.linalg.norm(torso)), .29)
        self.assertLess(float(joints[0, 1]), .18)
        self.assertGreater(float(joints[17, 0] - joints[16, 0]), .14)

    def test_starts_are_bounded_and_clearance_is_not_treated_as_support(self):
        cad = rectangle((-.25, .25), (-.20, .25), .40)
        contacts = self.feet() + [self.contact("pelvis", "top", "clearance")]
        self.assertEqual(initial_poses(self.body, cad, contacts, [], max_starts=0), [])
        starts = initial_poses(self.body, cad, contacts, [], max_starts=15)
        self.assertEqual(len(starts), 8)
        _, joints = self.observe(starts[0], "left_sole")
        self.assertGreater(float(joints[0, 2]), .72)

    def test_reachable_palm_support_keeps_soft_knees_and_hinges_forward(self):
        cad = rectangle((-.38, .38), (.18, .68), 1.02)
        contacts = self.feet() + [self.contact(f"{side}_palm", "top") for side in ("left", "right")]
        direction = [{"segment": "torso", "direction_xy": [.36, -.933], "visibility": "visible"}]
        seed, = initial_poses(self.body, cad, contacts, direction, max_starts=1)
        knees = np.rad2deg(seed[0][[4, 5]])
        np.testing.assert_array_equal(knees[:, 1:], np.zeros((2, 2)))
        self.assertTrue(((10 <= knees[:, 0]) & (knees[:, 0] <= 30)).all(), knees)
        self.assertGreater(float(seed[0][0, 0]), np.deg2rad(10.))
        for side in ("left", "right"):
            palm, joints = self.observe(seed, f"{side}_palm")
            self.assertLess(float(np.median(cad.nearest(palm, "top").distance_m)), .025)
        for hip, knee, ankle, sign in ((1, 4, 7, -1), (2, 5, 8, 1)):
            ratio = (joints[knee, 2] - joints[hip, 2]) / (joints[ankle, 2] - joints[hip, 2])
            neutral_x = joints[hip, 0] + ratio * (joints[ankle, 0] - joints[hip, 0])
            self.assertGreater(sign * (joints[knee, 0] - neutral_x), -.012)
        torso = joints[12] - joints[0]
        self.assertGreater(float(torso[1] / np.linalg.norm(torso)), .29)

    def test_unilateral_palm_keeps_torso_sagittal(self):
        cad = rectangle((-.33, -.15), (.18, .38), 1.01)
        contacts = self.feet() + [self.contact("left_palm", "top")]
        seed, = initial_poses(self.body, cad, contacts, [], max_starts=1)
        palm, joints = self.observe(seed, "left_palm")
        self.assertLess(float(np.median(cad.nearest(palm, "top").distance_m)), .025)
        torso = joints[12] - joints[0]
        self.assertLess(abs(float(torso[0] / np.linalg.norm(torso))), .06)
        self.assertLess(abs(float(joints[17, 1] - joints[16, 1])), .035)

    def test_high_support_allows_elbow_room_without_deepening_knees(self):
        cad = rectangle((-.38, .38), (.18, .68), 1.10)
        contacts = self.feet() + [self.contact(f"{side}_palm", "top") for side in ("left", "right")]
        direction = [{"segment": "torso", "direction_xy": [.36, -.933], "visibility": "visible"}]
        seeds = initial_poses(self.body, cad, contacts, direction, max_starts=3)
        extensions = []
        for seed in seeds:
            paired = []
            for side, (shoulder, elbow, wrist) in zip(("left", "right"), ((16, 18, 20), (17, 19, 21)), strict=True):
                palm, joints = self.observe(seed, f"{side}_palm")
                self.assertLess(float(np.median(cad.nearest(palm, "top").distance_m)), .025)
                chain = np.linalg.norm(joints[elbow] - joints[shoulder]) + np.linalg.norm(joints[wrist] - joints[elbow])
                paired.append(np.linalg.norm(joints[wrist] - joints[shoulder]) / chain)
                self.assertGreater(joints[wrist, 1], joints[elbow, 1])
            self.assertLessEqual(float(np.rad2deg(seed[0][[4, 5], 0]).max()), 30.)
            extensions.append(min(paired))
        self.assertGreater(extensions[0], .67)
        self.assertGreater(max(extensions[1:]), .71)

    def test_seated_lumbar_bend_is_distributed(self):
        cad = rectangle((-.35, .35), (-.20, .21), .48)
        contacts = self.feet() + [self.contact("pelvis", "top")]
        seed, = initial_poses(self.body, cad, contacts, [], max_starts=1)
        flex = np.abs(seed[0][[3, 6, 9], 0])
        self.assertGreater(float(flex.sum()), 0.)
        self.assertLess(float(flex.max() / flex.sum()), .46)

    def test_back_patch_above_reach_does_not_push_the_pelvis_off_target(self):
        cad = rectangle((-.35, .35), (-.20, .21), .48)
        back = [[-.34, -.28, 1.8], [-.34, -.28, 1.9], [.34, -.28, 1.9], [.34, -.28, 1.8]]
        combined = OriginalMesh(np.vstack((cad.vertices, back)), np.vstack((cad.faces, [[4, 5, 6], [4, 6, 7]])),
                                {"top": [0, 1], "back": [2, 3]})
        contacts = self.feet() + [self.contact("pelvis", "top")]
        alone, = initial_poses(self.body, combined, contacts, [], max_starts=1)
        with_back, = initial_poses(self.body, combined, contacts + [self.contact("back", "back")], [], max_starts=1)
        _, base_joints = self.observe(alone, "pelvis")
        pelvis, joints = self.observe(with_back, "pelvis")
        self.assertLess(float(np.linalg.norm(joints[0, :2] - base_joints[0, :2])), .025)
        hits = combined.nearest(pelvis, "top")
        self.assertLess(float(np.max(np.linalg.norm((pelvis - hits.closest_m)[:, :2], axis=1))), .012)
