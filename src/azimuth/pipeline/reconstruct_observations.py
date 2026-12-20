"""Research only. Fit sealed body observations without running a detector."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from azimuth.adapters.replay_assets import cad_inputs, research_weight, resolver
from azimuth.furniture.geometry import mesh, valid_ids
from azimuth.human.body import BodyModel, save_pose
from azimuth.pipeline.observation_replay import load_raw
from azimuth.pipeline.observation_source import _read, research_output
from azimuth.reconstruction.contour import SilhouetteFitter
from azimuth.reconstruction.observations import Observations
from azimuth.reconstruction.research_pose import geometry, solve


def resolve_policy(policy, contour):
    if policy is None:
        policy = (os.getenv("AZIMUTH_POSE_POLICY") or "m1") if contour else "raw_a"
    if policy not in ("raw_a", "m1") or (policy == "m1" and not contour):
        raise ValueError("expected raw_a or m1 (m1 requires contour)")
    return policy


def _fitter(job, obs, cad, body):
    masks, domains = {}, {}
    source = job["source"]
    cameras = []
    for cam, native, h, path, sha, include in zip(
            obs.cameras, obs.raw.views, obs.raw.pixel_from_source, job["masks"],
            source["masks"], source["included"], strict=True):
        with Image.open(BytesIO(_read(path, sha))) as image:
            if image.size != (cam.width, cam.height) or image.mode != "L" or type(include) is not bool:
                raise ValueError("invalid mask binding")
            if include:
                masks[cam.camera_id] = np.asarray(image) > 0
                cameras.append(cam)
                if obs.raw.pixel_space == "work":
                    domains[cam.camera_id] = native, h
    return SilhouetteFitter(cameras, masks, body.faces, cad_mesh=cad, domains=domains) if masks else None


def run(job, output, *, source_sha256, project_root, policy=None, historical_cad=None,
        weights=None, contour=True, reuse=True):
    output = research_output(project_root, output, directory=True)
    start = perf_counter()
    policy = resolve_policy(policy, contour)
    obs = Observations.raw_a(load_raw(job, source_sha256=source_sha256))
    source = job["source"]
    registry = resolver(project_root)
    template = registry.path("smplx_neutral_template", expected_kind="human_template")
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    body = BodyModel(template, expected_sha256=source["template"])
    cad_bytes, doc_bytes = cad_inputs(registry, source, historical_cad)
    cad = mesh(cad_bytes, [])[:2]
    doc = json.loads(doc_bytes)
    if (doc["cad_sha256"] != source["cad"] or doc["units"] != "m" or doc["ground_z_m"] != 0
            or not doc["regions"] or not all(valid_ids(ids, len(cad[1])) for ids in doc["regions"].values())):
        raise ValueError("invalid surface binding")
    fitter = _fitter(job, obs, cad, body) if contour else None
    coarse, pose, receipt, arrays = solve(obs, body, cad, fitter, source,
                                         lambda: research_weight(weights), policy=policy, reuse=reuse)
    output = research_output(project_root, output, directory=True)
    output.mkdir(parents=True, exist_ok=False)
    for name, filename, state in (("coarse_pose", "coarse_geometry", coarse),
                                  ("baseline", "baseline-mesh", pose)):
        save_pose(output / (name+".npz"), *state)
        np.savez_compressed(output / (filename+".npz"), **geometry(body, state))
    np.savez_compressed(output / "intermediate.npz", **arrays)
    receipt.update(input_sha256=source_sha256, observations=obs.key, profile="pilot_g1",
                   seconds=perf_counter()-start, valid=int(obs.active.sum()), reuse=reuse)
    (output / "receipt.json").write_text(json.dumps(receipt, allow_nan=False), encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--historical-cad", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--policy", choices=("m1", "raw_a"))
    parser.add_argument("--image-only", action="store_true")
    parser.add_argument("--no-reuse", action="store_true")
    args = parser.parse_args()
    output = research_output(args.project_root, args.output, directory=True)
    run(json.loads(args.job.read_bytes()), output, source_sha256=args.source_sha256,
        project_root=args.project_root, policy=args.policy, weights=args.weights,
        historical_cad=args.historical_cad, contour=not args.image_only, reuse=not args.no_reuse)


if __name__ == "__main__":
    main()
