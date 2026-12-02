"""CPU tests for observational parity with the frozen v2 optimizer."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from interaction_generation import p9a_v2_gpu as v2
from interaction_generation import p9a_v3a_r3_telemetry as telemetry
from interaction_generation.acceptance import joint_prior
from interaction_generation.body import load_shape_pose


SEEDS = tuple(f"seed_{i}" for i in range(4)) + ("seed_warm_p8a_fixed",)


class TinyBody:
    model_to_chair = torch.eye(3)

    def __init__(self):
        self.inputs = []

    def __call__(self, q, t):
        self.inputs.append((q.detach().numpy().copy(), t.detach().numpy().copy()))
        return q[:3] + t, q


def tiny_energy(q, vertices, joints, increment):
    target = q.new_tensor([[.35, -.08, .16], [-.15, .18, .27]])
    value = (joints[[4, 5]] - target).square().sum() + vertices.square().mean()
    return (
        torch.cat((value.reshape(1), q.new_zeros(len(v2.LOSS) - 1))),
        q.new_zeros(len(v2.METRICS)),
        q.new_zeros((1, len(v2.SITE_METRICS))),
        q.new_zeros((1, len(v2.PROXY_FIELDS))),
    )


def config():
    return dict(
        optimization=dict(root_box_m=[.3, .2, .15], pose_update_cap_deg=75., adam_betas=[.9, .999],
                          adam_eps=1e-8, steps=4, stage_switch_step=2, gradient_clip=5.),
        v2=dict(schedule=dict(lr_high=.01, lr_low=.0005)),
        weights=dict(stage1={key: .8 for key in v2.LOSS}, stage2={key: 1.2 for key in v2.LOSS}),
        trace=dict(stride=3),
    )


def seed(index):
    q = torch.zeros((55, 3))
    q[0, 2] = 3.6
    q[4] = torch.tensor([-.2 - .03*index, .11, .22])
    q[5] = torch.tensor([.1, .12, -.14 - .02*index])
    t = torch.tensor([.025*index, -.04, .011])
    return SEEDS[index], q, t, torch.zeros(3), {}


class R3TelemetryTest(unittest.TestCase):
    def test_knee_angle_uses_frozen_signed_local_definition(self):
        q = np.zeros((3, 55, 3), dtype=np.float32)
        q[0, [4, 5], 0] = np.deg2rad([-18.82, -4.29])
        q[1, [4, 5]] = [[.12, -.41, .91], [-.44, .31, .17]]
        q[2, [4, 5], 0] = np.deg2rad([155., -8.])
        expected = [joint_prior(pose)["knee_flexion_deg"] for pose in q]
        actual = telemetry.knee_flexion_deg(q[:, [4, 5], :])
        np.testing.assert_array_equal(actual, expected)

    def test_six_payload_bytes_and_exact_internal_steps_match_v2(self):
        betas = np.zeros(10, dtype=np.float32)
        reference = {}
        with tempfile.TemporaryDirectory() as tmp, patch.object(v2.torch.cuda, "synchronize"):
            root = Path(tmp)
            for folder_name, optimizer in (("v2", v2._optimize), ("r3a", telemetry.optimize),
                                           ("r3b", telemetry.optimize)):
                folder = root/folder_name
                folder.mkdir()
                all_curves = {}
                for i, name in enumerate(SEEDS):
                    model = TinyBody()
                    history, row = optimizer(model, tiny_energy, seed(i), config(), folder/f"{name}.npz", betas)
                    for suffix, values in zip(("", "_sites", "_self"), history, strict=True):
                        all_curves[name+suffix] = values
                    if folder_name == "v2":
                        reference[name] = (model.inputs, {k: v for k, v in row.items() if k != "timing"})
                        continue
                    old_inputs, old_row = reference[name]
                    self.assertEqual({k: row[k] for k in old_row}, old_row)
                    for exact, recorded in zip(old_inputs, model.inputs, strict=True):
                        for old, new in zip(exact, recorded, strict=True):
                            np.testing.assert_array_equal(old, new)
                    step0_path = folder/row["step0"]["file"]
                    q0, t0, betas0 = load_shape_pose(step0_path)
                    self.assertFalse(np.array_equal(q0, seed(i)[1].numpy()))
                    np.testing.assert_array_equal(q0, old_inputs[0][0])
                    np.testing.assert_array_equal(t0, old_inputs[0][1])
                    np.testing.assert_array_equal(betas0, betas)
                    self.assertEqual(v2._sha(step0_path), row["step0"]["sha256"])
                    self.assertEqual(v2._pose_hash(q0, t0), row["step0"]["pose_sha256"])
                    knee_path = folder/row["knees"]["file"]
                    self.assertEqual(v2._sha(knee_path), row["knees"]["sha256"])
                    with np.load(knee_path, allow_pickle=False) as knees:
                        np.testing.assert_array_equal(knees["columns"], telemetry.KNEE_COLUMNS)
                        np.testing.assert_array_equal(knees["values"][:, 0], np.arange(5))
                        np.testing.assert_array_equal(knees["rotvec_rad"], [q[[4, 5]] for q, t in old_inputs])
                        np.testing.assert_array_equal(knees["values"][:, 1:],
                                                      [joint_prior(q)["knee_flexion_deg"] for q, t in old_inputs])
                np.savez(folder/"trace.npz", columns=np.asarray(v2.READOUT), **all_curves)
            original = ["trace.npz", *(f"{name}.npz" for name in SEEDS)]
            for name in original:
                self.assertEqual((root/"v2"/name).read_bytes(), (root/"r3a"/name).read_bytes())
                self.assertEqual((root/"v2"/name).read_bytes(), (root/"r3b"/name).read_bytes())
            for name in SEEDS:
                for suffix in ("_step0.npz", "_knees.npz"):
                    self.assertEqual((root/"r3a"/(name+suffix)).read_bytes(),
                                     (root/"r3b"/(name+suffix)).read_bytes())


if __name__ == "__main__":
    unittest.main()
