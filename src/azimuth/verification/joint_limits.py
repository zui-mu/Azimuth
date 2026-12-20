"""Frozen component ranges for Placement and the distinct StaticVerifier prior."""
from hashlib import sha256
import json

import numpy as np

from azimuth.human.skeleton import JOINT_NAMES, SKELETON_PARENT_INDICES


TEMPLATE = "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992"
TABLE = "ba099c8a158629266929a8131e91fd573d980336db0006bd4ba1bd1816c59d08"
ASSET = "character.smplx_neutral.joint_limits.joint_limits"
MARGIN_DEG = 5.
AXES = "xyz"


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate limit definition")
    return result


def _validate(bounds):
    if bounds.shape != (55, 3, 2) or not np.isfinite(bounds).all():
        raise ValueError("Expected finite XYZ bounds for each joint")
    span = bounds[..., 1] - bounds[..., 0]
    if np.any((span != 0) & (span < 2*MARGIN_DEG)):
        raise ValueError("Reversed or empty effective interval")


def parse(content):
    data = json.loads(content, object_pairs_hook=_unique)
    names = [name.replace(".L", "").replace(".R", "") for name in JOINT_NAMES[:25]]
    for index, name in enumerate(JOINT_NAMES[:25]):
        if name.endswith((".L", ".R")):
            names[index] = ("left_" if name.endswith(".L") else "right_") + names[index]
    groups = {"0": "global_orient", "1-21": "body_pose", "22": "jaw_pose",
              "23-24": "eye_pose", "25-39": "left_hand_pose (15 fingers)",
              "40-54": "right_hand_pose (15 fingers)"}
    if (data["schema"] != "azimuth.joint_limits/1" or data["index_groups"] != groups
            or data["joint_names"] != names + ["left_hand", "right_hand"]
            or data["template"] != "smplx/SMPLX_NEUTRAL.npz"
            or data["value_kind"] != "axis-angle component bounds"
            or data["axes"] != "native SMPL-X axis-angle per joint, XYZ order, radians"):
        raise ValueError("Wrong limit convention or skeleton")
    rows = np.full((55, 3, 2), np.nan)
    for key, item in data["component_limits_deg"].items():
        indices = key.split("-")
        if len(indices) > 2 or not all(s.isdecimal() for s in indices):
            raise ValueError("Invalid joint range")
        first, last = int(indices[0]), int(indices[-1])
        if not 0 <= first <= last < 55 or np.isfinite(rows[first:last+1]).any():
            raise ValueError("Out of range or duplicate joint")
        if set(item) - {"note"} != set(AXES):
            raise ValueError("Expected three component bounds")
        row = np.asarray([item[k] for k in AXES])
        if (row.shape != (3, 2) or row.dtype.kind not in "iuf" or not np.isfinite(row).all()
                or any(type(x) not in (int, float) for k in AXES for x in item[k])):
            raise ValueError("Invalid joint bounds")
        rows[first:last+1] = row
    _validate(rows)
    fixed = {f"{j}.{AXES[k]}": a for j, row in enumerate(rows)
             for k, (a, b) in enumerate(row) if a == b}
    if fixed != {k: v for k, v in data["fixed_components"].items() if k != "reason"}:
        raise ValueError("Fixed component mismatch")
    return rows


def load(binding, body):
    if body.template_sha256 != TEMPLATE or tuple(body.parents) != SKELETON_PARENT_INDICES:
        raise ValueError("Unregistered template or joint order")
    if (binding.logical_id, binding.version, binding.digest) != (ASSET, "v1", TABLE):
        raise ValueError("Unregistered limit binding")
    raw = binding.path.read_bytes()
    if sha256(raw).hexdigest() != TABLE:
        raise ValueError("Joint table content changed")
    return parse(raw)


def _pose(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (55, 3) or not np.isfinite(q).all():
        raise ValueError("Expected finite native axis-angle radians")
    return q


def placement(q, bounds):
    _validate(bounds)
    degrees = np.degrees(_pose(q))
    violations = []
    for j, row in enumerate(bounds):
        for axis, (lo, hi) in enumerate(row):
            x = degrees[j, axis]
            if lo == hi or lo + MARGIN_DEG <= x <= hi - MARGIN_DEG:
                continue
            violations.append(dict(joint=j, axis=AXES[axis], value=round(float(x), 3),
                                   bound=[float(lo), float(hi)], side="below" if x < lo + MARGIN_DEG else "above"))
    return dict(status="FAIL" if violations else "PASS", violations=violations,
                raw_deg=degrees.tolist(), margin_deg=MARGIN_DEG, fixed="excluded search coordinates",
                decision="unrounded degrees inside closed inward bounds", root="task only")


def prior(q):
    """StaticVerifier.joint_prior, efec0aeb. No global orientation veto."""
    from scipy.spatial.transform import Rotation

    q = _pose(q)
    lower = Rotation.from_rotvec(q[[4, 5, 12, 15]]).as_matrix()
    knees = np.rad2deg(np.arctan2(lower[:2, 2, 1], lower[:2, 1, 1]))
    head = lower[2] @ lower[3]
    yaw = np.rad2deg(np.arctan2(head[0, 2], head[2, 2]))
    wrists = Rotation.from_rotvec(q[[20, 21]]).as_quat()
    twist = np.rad2deg(2 * np.arctan2(np.abs(wrists[:, 0]), np.abs(wrists[:, 3])))
    names = ("left_knee_bend", "right_knee_bend", "head_axial_rotation",
             "left_wrist_axial_rotation", "right_wrist_axial_rotation")
    raw = dict(zip(names, map(float, [*knees, yaw, *twist]), strict=True))
    limits = dict(zip(names, [[-8, 155]]*2 + [[-85, 85]] + [[0, 90]]*2, strict=True))
    bad = [k for k, x in raw.items() if not limits[k][0] <= x <= limits[k][1]]
    return dict(status="FAIL" if bad else "PASS", raw_deg=raw, bounds_deg=limits,
                display_deg={k: round(x, 3) for k, x in raw.items()}, violations=bad,
                decision="closed bounds on unrounded degrees")
