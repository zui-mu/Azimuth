"""Build a small calibrated-render pilot from new SMPL-X seated parameters."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .body import BodyModel, JOINT_INDEX, load_pose, save_pose
from .case import read_json, write_json
from .collision import _body_regions, assess_mesh


# Lean, seat shift, left and right foot shifts, and leg spread changes.
# Values use degrees for angles and millimetres for shifts.
PILOT_CHANGES = (
    ( 4,   0, -18,  16,  0),
    ( 8,   5,  35, -18,  1),
    (12,  10, -23,  28,  2),
    (16,   0,  22, -30,  2),
    ( 6,  12,  -9, -25,  3),
    ( 3,  20,  28,  15,  1),
    (10,   8, -35,  14, -1),
    ( 5,  -4,  26, -20,  3),
    (14,  18,  20,  32, -1),
    ( 7,  12, -28, -18,  2),
    (11,  -6,  12,  35,  0),
    (18,  15,  32, -12,  1),
)
# Shoulder pitch keeps the hands out of the thighs as the torso changes.
ARM_PITCH_DEG = (4, 8, 14, 18, 6, 4, 10, 6, 16, 8, 12, 0)
ROTATION_AXES = ((0, 2), (1, 0), (2, 0), (4, 0), (5, 0), (7, 0), (8, 0))
ANKLES = [JOINT_INDEX["left_ankle"], JOINT_INDEX["right_ankle"]]
MAX_GAP_MM = 5.0
TARGET_GAP_MM = 0.9


class PilotBuilder:
    """Make new poses while preserving buttock and bilateral foot contact."""

    def __init__(self, model, pose, translation, chair):
        self.model = model
        self.pose = pose
        self.translation = translation
        self.chair = chair
        self.regions = _body_regions(model.template)
        seat = self.chair["seat_contact"]
        self.seat_min = np.array([seat["x"][0], seat["y"][0]])
        self.seat_max = np.array([seat["x"][1], seat["y"][1]])
        self.pose_index = tuple(zip(*ROTATION_AXES))
        _, reference_joints = self.forward(pose, translation)
        self.ankle_depth = 1000 * reference_joints[ANKLES, 1]

    def forward(self, pose, translation):
        with torch.no_grad():
            vertices, joints = self.model(torch.from_numpy(pose), torch.from_numpy(translation))
        return vertices.numpy(), joints.numpy()

    def candidate(self, pose, translation, changes):
        pose, translation = pose.copy(), translation.copy()
        pose[self.pose_index] += np.deg2rad(changes[:7])
        translation[1] += changes[7] / 1000
        v, j = self.forward(pose, translation)
        return v, j, pose, translation

    def support_gaps(self, vertices):
        gaps = []
        seat = self.chair["seat_contact"]["z"]
        floor = self.chair["floor_z"]
        for regions in self.regions.values():
            points = vertices[regions["seat"]]
            in_seat = ((points[:, :2] >= self.seat_min) & (points[:, :2] <= self.seat_max)).all(axis=1)
            if not in_seat.any():
                return None
            gaps.append(points[in_seat, 2].min() - seat)
            gaps.extend(vertices[regions[name], 2].min() - floor for name in ("heel", "forefoot"))
        return np.array(gaps) * 1000

    def build(self, degrees, pelvis_mm, left_foot_mm, right_foot_mm, spread_deg, arm_pitch):
        pose, transl = self.pose.copy(), self.translation.copy()
        pose[[3, 6, 9], 0] += np.deg2rad(np.array([0.40, 0.35, 0.25]) * degrees)
        pose[[1, 2], 2] += np.deg2rad([spread_deg, -spread_deg])
        pose[[16, 17], 0] -= np.deg2rad(arm_pitch)
        transl[2] += pelvis_mm / 1000
        targets = np.r_[np.full(6, TARGET_GAP_MM),
                        self.ankle_depth + [left_foot_mm, right_foot_mm]]

        def residual(delta):
            v, j, _, _ = self.candidate(pose, transl, delta)
            gaps = self.support_gaps(v)
            if gaps is None:
                return np.full(8, 1000.)
            return np.r_[gaps, 1000 * j[ANKLES, 1]] - targets

        # Local damped least squares in degrees and millimetres. FD keeps the
        # contact definition identical to the measured gaps, including min changes.
        delta = np.zeros(8)
        increments = np.diag([0.04] * 7 + [0.08])
        for _ in range(28):
            errors = residual(delta)
            if np.abs(errors).max() < 0.08:
                break
            columns = np.stack([(residual(delta + step) - errors) / value
                                for step, value in zip(increments, increments.diagonal())], axis=1)
            update, *_ = np.linalg.lstsq(np.vstack([columns, 0.05 * np.eye(8)]),
                                        np.r_[-errors, np.zeros(8)], rcond=None)
            for scale in (1., 0.5, 0.25, 0.125):
                next_delta = delta + scale * np.clip(update, -5., 5.)
                if np.linalg.norm(residual(next_delta)) < np.linalg.norm(errors):
                    delta = next_delta
                    break
            else:
                break
        v, j, pose, transl = self.candidate(pose, transl, delta)
        report = assess_mesh(v, self.model.faces, self.chair, self.model.template)
        return v, j, pose, transl, report

    def validate(self, report):
        gaps = (*report["seat_gap_mm"].values(),
                *(gap for foot in report["feet_gap_mm"].values() for gap in foot.values()))
        return (
            all(gap is not None and 0 <= gap <= MAX_GAP_MM for gap in gaps)
            and not any(report["intersecting_triangles_by_component"].values())
            and not report["components_enclosed_by_human_mesh"]
            and report["maximum_sampled_penetration_mm"] <= 0.1
            and report["ground_penetration_mm"] <= 0.1
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = BodyModel(args.model_dir / "smplx" / "SMPLX_NEUTRAL.npz")
    pose, translation = load_pose(args.model_dir / "seated_pose.npz")
    chair = read_json(args.model_dir / "chair.json")
    builder = PilotBuilder(model, pose, translation, chair)
    args.output.mkdir(parents=True, exist_ok=True)
    poses = []
    for index, changes in enumerate(PILOT_CHANGES, 1):
        pose_id = f"pilot_{index:03d}"
        geometry = args.output / f"{pose_id}.npz"
        pose_path = args.output / f"{pose_id}_pose.npz"
        if geometry.exists() or pose_path.exists():
            raise FileExistsError(f"Expected a fresh pilot output directory: {geometry}")
        for scale in (1., 0.85, 0.65, 0.45):
            applied = [float(scale * change) for change in changes]
            v, j, fitted_pose, fitted_t, report = builder.build(*applied, ARM_PITCH_DEG[index - 1])
            if builder.validate(report):
                break
        else:
            raise RuntimeError(f"{pose_id} failed the geometric checks: {report}")
        save_pose(pose_path, fitted_pose, fitted_t)
        pending = geometry.with_suffix(".tmp.npz")
        np.savez_compressed(pending, vertices=v, faces=model.faces, joints_m=j,
                            pose_native=fitted_pose, translation_native_m=fitted_t)
        pending.replace(geometry)
        poses.append({
            "pose_id": pose_id,
            "perturbations": dict(zip(("lean_deg", "pelvis_mm", "left_foot_mm",
                                       "right_foot_mm", "spread_deg"), applied)),
            "shoulder_pitch_adjustment_deg": -ARM_PITCH_DEG[index - 1],
            "geometry": report,
        })
        print(f"{pose_id}: seat gaps {report['seat_gap_mm']}, floor gap "
              f"{report['floor_minimum_gap_mm']:.3f} mm", flush=True)
    write_json(args.output / "manifest.json", {"cases": poses})


if __name__ == "__main__":
    main()
