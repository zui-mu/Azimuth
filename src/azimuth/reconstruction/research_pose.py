"""Single-case G1 and CP2 M1. No fitting state or cache survives the call."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from time import perf_counter

import cv2
import numpy as np
import torch

from azimuth.perception.observations import digest
from azimuth.reconstruction import calibrator as cp2
from azimuth.reconstruction.g1 import initial_pose, optimize, targets
from azimuth.reconstruction.landmarks import require_body12
from azimuth.reconstruction.triangulation import triangulate, result_key


class CaseMemo:
    def __init__(self, enabled):
        self.enabled = enabled
        self.entries = {}
        self.trace = []

    def get(self, stage, key, compute):
        start = perf_counter()
        slot = stage, key
        hit = self.enabled and slot in self.entries
        if hit:
            value = deepcopy(self.entries[slot])
        else:
            value = compute()
            if self.enabled:
                self.entries[slot] = deepcopy(value)
        self.trace.append(dict(stage=stage, key=key, hit=hit, seconds=perf_counter()-start))
        return value


def choose(anchor, candidate):
    if candidate > anchor + 1e-6:
        return "a2_t1", None
    return "raw_a", "iou_tie" if abs(candidate-anchor) < 1e-6 else "iou_lower"


def geometry(body, pose):
    q, t = pose
    with torch.inference_mode():
        v, j = body(torch.from_numpy(q), torch.from_numpy(t))
    return dict(vertices=v.numpy().astype(float), joints=j.numpy().astype(float),
                faces=body.faces, q_native=q, t_native_m=t)


def solve(obs, body, cad, fitter, source, load_weights, *, policy, reuse):
    require_body12(obs)
    memo = CaseMemo(reuse)
    receipt = dict(policy=policy, selected_branch="raw_a", fallback_reason=None,
                   iou_r0=None, iou_calib=None, calls=memo.trace, model_forwards=0)
    arrays = {}
    env = (torch.__version__, np.__version__, cv2.__version__, cv2.getNumThreads(), torch.get_num_threads(), str(torch.get_default_dtype()))

    def raw_points():
        return memo.get("raw_tri", result_key(obs, "pilot_g1"),
                        lambda: triangulate(obs, profile="pilot_g1")["points"])

    def fit(data, points, calibrated, contour):
        branch = "candidate" if calibrated else "raw"
        init_key = digest("init/5a0d358", env, points, source["template"], "neutral-beta0")
        q, t = memo.get(branch+"_init", init_key, lambda: initial_pose(body, points))
        if q is None:
            return None
        target = memo.get(branch+"_constraints", digest("targets/1", data.key, points, calibrated),
                          lambda: targets(data, points, calibrated=calibrated))
        key = digest("g1/5a0d358", env, data.key, points, source["template"], "neutral-beta0",
                     q, t, (30, 80, .7, 7., 35.), "hip-unbound" if calibrated else "hip-.12")
        pose = memo.get(branch+"_image", key,
                        lambda: optimize(body, target, torch.from_numpy(q), torch.from_numpy(t)))
        if contour and fitter is not None:
            key = digest("visible/1", key, pose, source["masks"], source["included"],
                         source["cad"], source["surfaces"], 320, 4, 25, 1.)
            pose = memo.get(branch+"_contour", key, lambda: optimize(
                body, target, torch.from_numpy(pose[0]), torch.from_numpy(pose[1]), silhouette=fitter))
        return pose

    raw = raw_points()
    receipt["raw"] = raw
    coarse = fit(obs, raw, False, False)
    if coarse is None:
        raise ValueError("Not enough calibrated G1 evidence")
    anchor = fit(obs, raw_points(), False, True) if fitter is not None else coarse
    arrays.update(raw_q=anchor[0], raw_t=anchor[1])
    if fitter is None or policy == "raw_a":
        if policy == "m1":
            receipt["fallback_reason"] = "no_mask"
        return coarse, anchor, receipt, arrays

    receipt["iou_r0"] = fitter.iou(geometry(body, anchor)["vertices"])
    payload = load_weights()
    model = cp2.SharedCalibrator()
    model.load_state_dict(torch.load(BytesIO(payload), map_location="cpu", weights_only=True))
    model.eval()
    features, frames, _ = cp2.runtime_features(obs, *cad, raw_points())
    with torch.inference_mode():
        pred = model(torch.from_numpy(features.reshape(-1, 26))).numpy().reshape(*features.shape[:2], 3)
    sha = sha256(payload).hexdigest()
    receipt.update(model_forwards=1, weights_sha256=sha, parameters=sum(p.numel() for p in model.parameters()))
    updated = cp2.apply_predictions(obs, frames, pred, weight_sha=sha, cad_sha=source["cad"],
                                    parameters=digest("cp2-tier1/1", env, features))
    arrays.update(features=features, prediction=pred, uv=updated.uv_px,
                  valid=updated.valid, reliability=updated.final_reliability)
    full = triangulate(updated, profile="pilot_g1")
    points, decisions = cp2.guarded_triangulation(obs, updated, raw_points(), full["points"])
    receipt.update(revote=full, guarded=points, decisions=decisions)
    candidate = fit(updated, points, True, True)
    if candidate is None:
        receipt["fallback_reason"] = "candidate_failed"
        return coarse, anchor, receipt, arrays
    arrays.update(candidate_q=candidate[0], candidate_t=candidate[1])
    receipt["iou_calib"] = fitter.iou(geometry(body, candidate)["vertices"])
    branch, reason = choose(receipt["iou_r0"], receipt["iou_calib"])
    receipt.update(selected_branch=branch, fallback_reason=reason)
    return coarse, candidate if branch == "a2_t1" else anchor, receipt, arrays
