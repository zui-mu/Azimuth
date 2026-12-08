"""Unified observation contract shared by triangulation and the 2-D fit.

Every (view, joint) slot carries exactly four fields:

- ``uv_px``: pixel coordinates (u right, v down), view-order preserved;
- ``valid``: detector accepted the point;
- ``raw_confidence``: detector score, never modified;
- ``final_reliability``: the single weight read by both consumers.

Triangulation uses ``final_reliability`` as its observation weight and the G1
2-D term uses it as its joint weight, so a reliability change reaches both in
one place. The hip factor (0.12) stays inside ``azimuth.fit.image_targets`` and
is applied exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from azimuth.fit import FittingInputs
from video_guided_pose.geometry.coarse import MAPPING
from video_guided_pose.observations.keypoints import POINT_NAMES

ZERO_RELIABILITY_POLICY = "a slot with reliability <= 0 is treated as not observed"


@dataclass(frozen=True)
class ObservationContract:
    cameras: tuple
    uv_px: np.ndarray            # (views, joints, 2)
    valid: np.ndarray            # (views, joints) bool
    raw_confidence: np.ndarray   # (views, joints)
    final_reliability: np.ndarray  # (views, joints)

    def __post_init__(self):
        views, joints = self.valid.shape
        if len(self.cameras) != views:
            raise ValueError("camera count does not match observation views")
        if joints != len(POINT_NAMES):
            raise ValueError(f"expected {len(POINT_NAMES)} joints, got {joints}")
        for name, array in (("uv_px", self.uv_px), ("raw_confidence", self.raw_confidence),
                            ("final_reliability", self.final_reliability)):
            if array.shape[:2] != (views, joints):
                raise ValueError(f"{name} shape mismatch")
        if not (np.isfinite(self.uv_px[self.valid]).all()
                and np.isfinite(self.raw_confidence).all()
                and np.isfinite(self.final_reliability).all()):
            raise ValueError("non-finite observation values")
        if (self.final_reliability < 0).any() or (self.raw_confidence < 0).any():
            raise ValueError("confidences and reliabilities must be non-negative")

    # ---- constructors -------------------------------------------------
    @classmethod
    def identity(cls, cameras, xy, confidence, valid):
        """Round-1 contract: reliability equals the raw detector confidence."""
        xy = np.asarray(xy, dtype=float)
        confidence = np.asarray(confidence, dtype=float)
        valid = np.asarray(valid, dtype=bool)
        return cls(tuple(cameras), xy, valid, confidence, confidence.copy())

    def with_reliability(self, reliability):
        reliability = np.asarray(reliability, dtype=float)
        if reliability.shape != self.valid.shape:
            raise ValueError("reliability shape mismatch")
        return replace(self, final_reliability=reliability.copy())

    # ---- derived views ------------------------------------------------
    def effective_valid(self):
        """Detector-valid slots that also carry positive reliability."""
        return self.valid & (self.final_reliability > 0)

    def observation_weights(self, view_index):
        """Weights handed to ``reconstruct_joint`` for one view."""
        weights = {}
        for index, camera in enumerate(self.cameras):
            if index != view_index:
                continue
            for joint, name in enumerate(POINT_NAMES):
                if self.effective_valid()[index, joint]:
                    weights[name] = float(self.final_reliability[index, joint])
        return weights

    def joint_weights(self):
        """Per-joint, per-camera weights for the G1 2-D term."""
        effective = self.effective_valid()
        out = {}
        for joint, name in enumerate(POINT_NAMES):
            per_view = {}
            for index, camera in enumerate(self.cameras):
                if effective[index, joint]:
                    per_view[camera.id] = float(self.final_reliability[index, joint])
            out[name] = per_view
        return out

    def fitting_targets(self, results):
        """Build the G1 inputs using the same reliability as triangulation."""
        effective = self.effective_valid()
        views = {}
        for index, camera in enumerate(self.cameras):
            slots = {}
            for joint, name in enumerate(POINT_NAMES):
                usable = bool(effective[index, joint]) and camera.id in results[name]["support"]
                slots[name] = {
                    "valid": usable,
                    "pixel": self.uv_px[index, joint].tolist() if usable else None,
                    "visibility": float(self.raw_confidence[index, joint]),
                }
            views[camera.id] = slots
        return FittingInputs.from_observations(
            list(self.cameras), {"views": views}, results, MAPPING,
            joint_weights=self.joint_weights(),
        )

    def receipt(self):
        """Auditable summary of the contract's reliability state."""
        effective = self.effective_valid()
        return {
            "views": [camera.id for camera in self.cameras],
            "slots": int(self.valid.size),
            "valid_slots": int(self.valid.sum()),
            "zero_reliability_valid_slots": int((self.valid & ~effective).sum()),
            "policy": ZERO_RELIABILITY_POLICY,
            "raw_confidence_sum": float(self.raw_confidence.sum()),
            "reliability_sum": float(self.final_reliability.sum()),
        }
