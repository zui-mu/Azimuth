"""Build the single-table v1.1 dataset from certified paired pose sources."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from .anchor_perception import PARTS
from .anchor_perception_data import (
    OPTIONS, StaticVerifier, aimed_arm, camera_rows, decode, furniture_layers, part_labels,
    render, self_check, table_inputs,
)
from .anchor_perception_train import read, sha, write
from .camera_registration import project
from .p5c_batch_yield import load_body


SPLITS = ("train", "validation", "blind")
QUOTAS = dict(brace=(5, 2, 3), reach=(5, 2, 3), no_hand=(4, 2, 2))
SLOTS = ("original", "appearance", "image_reframe", "legal_slide",
         "garment_edge", "arm_pose", "sleeve_occlusion", "combined")
BODY_SHAPE = np.array([-1.25, -1.05, -.35] + [0.] * 7, dtype=np.float32)


def validate_inventory(groups):
    families, sources, strata = Counter(), set(), {}
    pose_sha = set()
    for group in groups:
        split, family, lineage = (group[key] for key in ("split", "family", "lineage"))
        if family not in QUOTAS or split not in SPLITS:
            raise ValueError(f"Unknown table stratum: {family}/{split}")
        if group["id"] in sources or strata.setdefault(lineage, split) != split:
            raise ValueError(f"Duplicate source or crossed lineage: {lineage}")
        sources.add(group["id"])
        if len(group["states"]) != 2:
            raise ValueError("A source requires two checked states")
        for state in group["states"]:
            if state["sha256"] in pose_sha:
                raise ValueError("Exact duplicate pose files")
            pose_sha.add(state["sha256"])
        families[family, split] += 1
    complete = all(families[family, split] == n for family, quotas in QUOTAS.items()
                   for split, n in zip(SPLITS, quotas, strict=True))
    return complete, {family: {s: families[family, s] for s in SPLITS} for family in QUOTAS}


def perturb_camera(camera, pixels):
    camera = dict(camera)
    k = np.asarray(camera["K"], dtype=float)
    k[:2, 2] += pixels
    camera["K"] = k.tolist()
    return camera


def frame(camera):
    r, t = (np.asarray(camera[key]) for key in ("R", "t"))
    center = -r.T @ t
    return np.asarray(camera["K"]), r, t, center, 0., center


def describe_parts(cad, atlas, vertices, contacts, camera, depth, mask, skin_mask):
    parts = part_labels(cad, atlas, vertices, contacts, camera, depth, mask, skin_mask)
    for item in parts:
        points = vertices[atlas[item["part"]]]
        surface = item["target_surface"]
        closest = cad.nearest(points, surface).closest_m if surface in cad.regions else points.copy()
        if surface == "ground":
            closest[:, 2] = 0.
        offset = points - closest
        close = (np.linalg.norm(offset, axis=1) <= .010) & (offset[:, 2] >= -1.e-7)
        if item["actual"] != "touch":
            close[:] = False
        if item["observed"] == 0 and not np.any(close):
            # A point designated by the contact graph still needs actual skin evidence.
            item.update(observed=2, localizable=False, heat_supervised=False, skin_uv=[], target_m=[])
        low = np.argsort(points[:, 2])[:max(1, len(points) // 5)]
        # v1's raster-visible projected skin samples and its legacy supervision are kept distinct.
        item["visible_skin_uv"] = item["skin_uv"]
        item["visible_surface_samples_m"] = item["target_m"]
        item["contact_surface_samples_m"] = closest[close].tolist()
        item["contact_skin_samples_m"] = points[close].tolist()
        item["backend_body_point_m"] = points[low].mean(axis=0).tolist()
        item["certified_contact_region"] = surface if item["actual"] == "touch" else None
    return parts


def candidate_pose(group, slot, q, t, graph, body, cad, atlas, verifier, random):
    if slot not in (3, 5):
        return q, t, None
    if slot == 3:
        dx = float(random.choice([-1, 1]) * random.uniform(.022, .042))
        move = (np.array([dx, 0, 0]) @ body.model_to_chair.numpy()).astype(np.float32)
        trials = [(q, t + scale * move) for scale in (1., .5, -.5)]
    else:
        v, j = decode(body, q, t)
        side = group["side"] if group["side"] is not None else 0
        trials = [(aimed_arm(body, q, j, side, np.array([dx, 0, dz]), roll), t)
                  for dx, dz, roll in ((.012, 0, 7), (-.012, 0, -7), (0, .004, 4))]
    for qp, tp in trials:
        if qp is None:
            continue
        cert = verifier.evaluate(qp, tp, cad, graph)
        if cert["status"] == "pass":
            return qp, tp, cert
    return q, t, False


def prepare(inventory, root, *, pilot=False, group_limit=None):
    started = perf_counter()
    groups = read(inventory)
    complete, counts = validate_inventory(groups)
    if not complete and not pilot:
        raise ValueError(f"Quotas incomplete: {counts}. Explicit pilot required.")
    if pilot:
        groups = [g for g in groups if g["split"] != "blind"]
    if group_limit is not None:
        if not pilot or group_limit < 1:
            raise ValueError("A one-pair timing run requires pilot mode.")
        groups = groups[:group_limit]
    model, cad, metadata = table_inputs()
    body, atlas = load_body(model, "short_slender")
    verifier = StaticVerifier(body, **OPTIONS)
    runtime, scores = root / "runtime", root / "score"
    for path in (runtime, scores):
        path.mkdir(parents=True, exist_ok=True)
    rows, failures, times, hashes = [], [], [], {}
    labels = {split: [] for split in SPLITS}
    array_digests = set()
    geometry = self_check({"table": (cad, "table_top")})
    joints = body.rest_joints.numpy() @ body.model_to_chair.numpy().T
    if not (joints[20, 0] < joints[21, 0] and joints[7, 0] < joints[8, 0]):
        raise ValueError("Anatomical side mapping changed")
    write(root / "geometry-check.json", geometry)
    for index, group in enumerate(groups):
        pair_start = perf_counter()
        certification_s, render_s = 0., 0.
        for state, design in enumerate(group["states"]):
            origin = inventory.parent / design["file"]
            if sha(origin) != design["sha256"]:
                raise ValueError("Certified source changed")
            with np.load(origin, allow_pickle=False) as input_pose:
                q, t, betas = (input_pose[key] for key in ("q","t","betas"))
            if not np.array_equal(betas, BODY_SHAPE):
                raise ValueError("Source changed fixed shape")
            array_digest = sha256(np.r_[q.ravel(),t,betas].astype("<f4").tobytes()).hexdigest()
            if array_digest in array_digests:
                raise ValueError("Exact duplicate native pose arrays")
            array_digests.add(array_digest)
            graph = design["contacts"]
            start = perf_counter()
            cert = verifier.evaluate(q, t, cad, graph)
            certification_s += perf_counter() - start
            if cert["status"] != "pass":
                raise ValueError(f"{origin} no longer verifies")
            edits = {}
            for slot in (3, 5):
                start = perf_counter()
                edits[slot] = candidate_pose(group, slot, q, t, graph, body, cad, atlas, verifier,
                                              np.random.default_rng(1701+100*index+slot))
                certification_s += perf_counter() - start
            for view, camera, _ in camera_rows(cad, "table"):
                for slot, label in enumerate(SLOTS):
                    key = f"{index:02}-{state}-{view}-{slot}"
                    seed = 1701 + index * 1000 + state * 100 + view * 10 + slot
                    rng = np.random.default_rng(seed)
                    true_cam = camera
                    if slot in (2, 7):
                        true_cam = perturb_camera(camera, rng.uniform(-10.,10.,2))
                        k = np.asarray(true_cam["K"])
                        k[0, 0] *= 1.04
                        k[1, 1] *= 1.04
                        true_cam = dict(true_cam, K=k.tolist())
                    strength = (0.,2.,4.,8.)[(view + slot + index + state) % 4]
                    theta = rng.uniform(0, 2*np.pi)
                    input_cam = perturb_camera(true_cam, strength * np.array([np.cos(theta), np.sin(theta)]))
                    qp, tp, edited = edits.get(slot, (q, t, None))
                    row = dict(id=key,source=group["id"],kind="table",family=group["family"],
                               view=view,slot=slot,seed=seed,camera=true_cam,cad_camera=input_cam,
                               split=group["split"],target_betas=betas.tolist(),cad_sha256=cad.sha256)
                    label_row = dict(id=key,contacts=graph,active_side=group["side"],misregistration_px=strength,
                                     state=state,edit=label,failed_edit=edited is False)
                    begin = perf_counter()
                    if edited is False:
                        failures.append(dict(id=key,reason="uncertified_pose_edit"))
                        continue
                    rgb_path = runtime / f"{key}.png"
                    rgba_path = runtime / f"{key}.npz"
                    try:
                        verts, _ = decode(body, qp, tp)
                        mode = 1 if slot in (1, 7) else 3 if slot in (4, 6) else 0
                        true_layers = furniture_layers(cad,true_cam,frame(true_cam))
                        rgb, dep, mask, skin = render(body,verts,frame(true_cam),true_layers,mode,seed,True)
                        if slot == 4:
                            rgb = cv2.GaussianBlur(rgb, (3,3), .7)
                        parts = describe_parts(cad,atlas,verts,graph,true_cam,dep,mask,skin)
                        layers = true_layers if strength == 0 else furniture_layers(cad,input_cam,frame(input_cam))
                        if not cv2.imwrite(str(rgb_path),rgb[:,:,::-1]):
                            raise OSError("Unable to save RGB")
                        np.savez_compressed(rgba_path,depth=layers["depth"].astype(np.float32),
                                            surface=layers["surface"],normal=layers["normals"],face=layers["face"])
                        score_path = scores / f"{key}.npz"
                        np.savez_compressed(score_path,q=qp,t=tp)
                    except (ValueError, OSError) as error:
                        failures.append(dict(id=key,reason=str(error)))
                        continue
                    render_s += perf_counter()-begin
                    row.update(rgb_sha256=sha(rgb_path),cad_layers_sha256=sha(rgba_path))
                    label_row.update(parts=parts,pose_sha256=sha(score_path))
                    hashes[key] = dict(rgb=row["rgb_sha256"],cad_layers=row["cad_layers_sha256"],
                                       pose=label_row["pose_sha256"])
                    rows.append(row)
                    labels[group["split"]].append(label_row)
        times.append(dict(group=group["id"],certification_s=certification_s,render_s=render_s,
                          total_s=perf_counter()-pair_start))
        print(times[-1],flush=True)
    write(runtime / "manifest.json", dict(model=str(model),rows=rows,complete=complete and not pilot))
    for split, table in labels.items():
        write(scores / f"labels-{split}.json", table)
    write(root / "split-manifest.json", dict(complete=complete and not pilot, census=counts,
          rendered=dict(Counter(row["split"] for row in rows)), failures=failures,
          sources=[{key:v for key,v in g.items() if key!="states"} for g in groups],
          input_sha256=sha(inventory),asset_hashes=metadata,hashes=hashes,profile=times,
          seconds=perf_counter()-started))
    if complete and not pilot and failures:
        raise RuntimeError("Full certification quota was reached, but some inputs failed to render.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--group-limit",type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    prepare(args.inventory,args.root,pilot=args.pilot,group_limit=args.group_limit)


if __name__ == "__main__":
    main()
