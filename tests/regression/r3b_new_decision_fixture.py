"""New-runtime synthetic decision fixture used by R3-B regression tests (no assets)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch


def main():
    src = Path(sys.argv[1]).resolve() / "src"
    sys.path.insert(0, str(src))
    import azimuth.refinement.refiner as mod
    from azimuth.verification.rules import build_checks, clear, foot_heights, seat_gap, within_motion_budget

    def make_check(ok, lh=20.0, rh=20.0, sl=1.0, sr=1.0):
        return {
            "triangle_inset_tolerance_mm": 0.1,
            "intersecting_triangles_by_component": {"seat": 0},
            "components_enclosed_by_human_mesh": [],
            "sampled_penetration_mm_by_component": {"seat": 0.0},
            "maximum_sampled_penetration_mm": 0.0 if ok else 1.0,
            "seat_gap_mm": {"left": sl, "right": sr},
            "feet_gap_mm": {"left": {"heel": lh, "forefoot": lh}, "right": {"heel": rh, "forefoot": rh}},
            "floor_minimum_gap_mm": 0.0,
            "ground_penetration_mm": 0.0 if ok else 1.0,
        }

    def make_joints(drift=0.0, mean_px=0.0, robust=1.0):
        j = torch.zeros(55, 3)
        j[:22, 0] = drift / 1000.0
        j[30, 1] = mean_px
        j[30, 2] = robust
        return j

    mod.image_evidence = lambda tokens, joints: [SimpleNamespace(weights=torch.tensor([1.0, 0.0, 1.0]), ids=(16, 17, 18, 19, 20, 21), camera=torch.zeros(3, 16), pixels=torch.zeros(3, 6, 2))]
    mod.image_scores = lambda obs, fitted: (torch.tensor(float(fitted[30, 2])), torch.tensor(float(fitted[30, 1])))
    verification = SimpleNamespace(assess_mesh=None, clear=clear, foot_heights=foot_heights, seat_gap=seat_gap,
                                   within_motion_budget=within_motion_budget, build_checks=build_checks)
    body = SimpleNamespace(model_to_chair=torch.tensor([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))

    def scenario(initial, vert, img):
        calls = {"optimize": 0, "order": []}
        def measure(pose, translation):
            local = abs(float(pose[0, 0])) > 1e-9
            init = abs(float(translation[1])) < 1e-9
            if init:
                calls["order"].append("initial")
                return initial, make_joints(0, 0, 1), torch.zeros(2, 3)
            if local:
                calls["order"].append("image")
                return img[0], make_joints(*img[1]), torch.zeros(2, 3)
            calls["order"].append("vertical")
            return vert[0], make_joints(*vert[1]), torch.zeros(2, 3)
        def optimize(q, t, moved, joints, obs, before):
            calls["optimize"] += 1
            calls["order"].append("optimize")
            p = q.clone(); p[0, 0] += 1.0
            return p, moved + torch.tensor([0.0, 0.25, 0.0])
        r = mod.Refiner(body=body, chair={}, locator=None, mesh=None, model=None, normal=None, mode="geometry", verification=verification)
        r.measure = measure
        r.optimize = optimize
        pose, trans, checks = r.refine(torch.zeros(55, 3), torch.zeros(3), torch.zeros(3, 2384))
        return {"method": checks["method"], "collision_free": bool(checks["collision_free"]),
                "seat_supported": bool(checks["seat_supported"]), "optimize_calls": calls["optimize"],
                "order": calls["order"], "joint_drift_mm": checks["joint_drift_mm"]}

    results = {
        "unchanged": scenario(make_check(True), (make_check(True), (0, 0, 1)), (make_check(True), (0, 0, 1))),
        "vertical_clearance": scenario(make_check(False), (make_check(True), (1.0, 0.5, 1.0)), (make_check(True), (2.0, 0.5, 5.0))),
        "image_geometry_fit": scenario(make_check(False), (make_check(True), (5.5, 0.5, 1.0)), (make_check(True), (1.0, 0.5, 1.0))),
        "unresolved": scenario(make_check(False), (make_check(False), (1.0, 0, 1)), (make_check(False), (1.0, 0, 1))),
        "tie_keeps_vertical": scenario(make_check(False), (make_check(True), (1.0, 0.5, 1.0)), (make_check(True), (1.0, 0.5, 1.0))),
        "seat_false_collision_true": scenario(make_check(True, 20, 20, 6.0, 10.0), (make_check(True), (0, 0, 1)), (make_check(True), (0, 0, 1))),
        "boundary_joint5": bool(within_motion_budget(make_check(True, 10, 10), make_check(True, 10, 10), 5.0, 1.5)),
        "boundary_joint_over5": bool(within_motion_budget(make_check(True, 10, 10), make_check(True, 10, 10), 5.0001, 1.5)),
        "boundary_image_over1p5": bool(within_motion_budget(make_check(True, 10, 10), make_check(True, 10, 10), 5.0, 1.5001)),
    }
    print(json.dumps(results))


if __name__ == "__main__":
    main()
