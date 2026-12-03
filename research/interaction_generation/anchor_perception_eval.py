"""Replay a locked anchor checkpoint against deterministic and ideal observations."""

import argparse
from pathlib import Path
import shutil
from time import perf_counter

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .acceptance import StaticVerifier, contact_measurement
from .anchor_perception import AnchorHead, GRID, PARTS, finite_hits, placement
from .anchor_perception_data import SURFACES, chair_inputs, edge, furniture_layers, on_surface, render
from .anchor_perception_train import example, heads, read, sha, write
from .body import ShapeBodyModel
from .boundary_funnel import decode
from .camera_registration import project
from .p0_benchmark import Inputs
from .p4_stage2_pilot import AUDIT, _physical_metrics, _write
from .p5b_inputs import _historical
from .p5c_batch_yield import OPTIONS
from .p5c_proposals import macro_check
from .p6b_kit import table_inputs
from .solver_core import SparseSkin, sample_atlas


def frame_of(camera):
    k, r, t = (np.asarray(camera[key]) for key in ("K", "R", "t"))
    center = -r.T @ t
    return k, r, t, center, 0., center


def prepare_real(root):
    """Copy only runtime RGB/camera/CAD; keep legacy evaluation fields outside inference."""
    runtime = root / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    model, table, _ = table_inputs()
    base = AUDIT / "p6d-real-ai-workspace-20261202T000804Z/set_01"
    camera = read(AUDIT / "p6f-real-ai-backend-20261202T011454Z-run/set_01/slice/short_slender/A_single/effective-cameras.json")[0]
    examples = [("set_01", base / "rgb/01_main.png", camera, table, "table")]
    sources = Inputs()
    for scene in _historical(sources):
        if scene.id in ("fresh_lap", "fresh_rest"):
            examples.append((scene.id, scene.images[0], scene.cameras[0], scene.cad, "chair"))
    rows = []
    for name, path, camera, cad, kind in examples:
        copy = runtime / (name + ".png")
        shutil.copyfile(path, copy)
        layers = furniture_layers(cad, camera, frame_of(camera))
        np.savez_compressed(runtime / (name + ".npz"), depth=layers["depth"],
                            surface=layers["surface"], normal=layers["normals"], face=layers["face"])
        np.savez_compressed(runtime / (name + "-cad.npz"), vertices=cad.vertices, faces=cad.faces)
        rows.append(dict(id=name, kind=kind, source=str(path), camera=camera, cad_sha256=cad.sha256,
                         rgb_sha256=sha(copy), regions={key: list(value) for key, value in cad.regions.items()}))
    sources.verify_unchanged()
    write(runtime / "manifest.json", dict(model=str(model), rows=rows))


def initial(body, camera, prediction):
    q = np.asarray(prediction["pose_native"], dtype=np.float32)
    r, t = (np.asarray(camera[key]) for key in ("R", "t"))
    basis = body.model_to_chair.numpy()
    q[0] = Rotation.from_matrix(basis.T @ r.T @ Rotation.from_rotvec(q[0]).as_matrix()).as_rotvec()
    _, j = decode(body, q, np.zeros(3, np.float32))
    pelvis = r.T @ (np.asarray(prediction["root_translation_camera_m"]) - t)
    return q, (basis.T @ (pelvis - j[0])).astype(np.float32)


def perception_scores(details, label):
    rows = []
    for predicted, target in zip(details, label["parts"], strict=True):
        row = dict(part=target["part"], observed=target["observed"], accepted=predicted["accepted"],
                   classified_touch=int(np.argmax(predicted["relation"])) == 0,
                   matching_surface=predicted["matched_surface"] == target["target_surface"])
        if target["localizable"] and predicted["pixels"]:
            observed_pixels = np.asarray(target["skin_uv"])
            selected = predicted.get("finite_pixels", predicted["pixels"])[0]
            row["pixel_error"] = float(np.linalg.norm(observed_pixels - selected, axis=1).min())
            if predicted.get("finite_points_m") and row["matching_surface"]:
                reference = np.asarray(target["target_m"])
                squared = np.sum((reference - predicted["finite_points_m"][0]) ** 2, axis=1)
                row["surface_error_mm"] = float(1000 * np.sqrt(squared.min()))
        rows.append(row)
    return rows


def hit_choices(cad, camera, surface, pixels):
    hits = finite_hits(camera, pixels, on_surface(cad, surface))
    finite = np.isfinite(hits).all(axis=1)
    return hits[finite], np.asarray(pixels)[finite]


def automatic(model, data, cad, camera, threshold):
    batch = {key: torch.as_tensor(data[key]) for key in ("local", "context")}
    with torch.inference_mode():
        result = heads(model, batch)
    relation = result["relation"].softmax(-1).numpy()
    surface = result["surface"].softmax(-1).numpy()
    visibility = result["visibility"].softmax(-1).numpy()
    heat = result["heat"].sigmoid().numpy()
    evidence, detail = {}, []
    for part, name in enumerate(PARTS):
        match = int(np.where(data["candidates"][part], surface[part], -1).argmax())
        region = SURFACES[match]
        xy = np.argwhere(heat[part] == cv2.dilate(heat[part], np.ones((3, 3), np.uint8)))
        if len(xy):
            order = np.argsort(heat[part, xy[:, 0], xy[:, 1]])[::-1][:3]
            xy = xy[order]
        pixels = data["crop_origin"][part] + ((xy[:, ::-1] + .5) / GRID) * data["crop_size"][part]
        record = dict(part=name, relation=relation[part].tolist(), visibility=visibility[part].tolist(),
                      matched_surface=region, surface_confidence=float(surface[part, match]),
                      pixels=pixels.tolist(), accepted=False, heat=heat[part].tolist(),
                      crop_origin=data["crop_origin"][part].tolist(), crop_size=float(data["crop_size"][part]))
        if (match and relation[part].argmax() == 0 and relation[part, 0] >= threshold
                and visibility[part].argmax() != 2 and (region == "ground" or region in cad.regions)
                and len(pixels)):
            points, valid_pixels = hit_choices(cad, camera, region, pixels)
            if len(points):
                perturb = valid_pixels[0] + [[-5, 0], [5, 0], [0, -5], [0, 5]]
                nearby, _ = hit_choices(cad, camera, region, perturb)
                sigma = max(.015, np.max(np.linalg.norm(nearby - points[0], axis=1)) if len(nearby) else .16)
                evidence[name] = (region, points, float(relation[part, 0]) / sigma)
                record.update(accepted=True, finite_points_m=points.tolist(), finite_pixels=valid_pixels.tolist(),
                              sensitivity_mm=float(sigma * 1000))
        detail.append(record)
    return evidence, detail


def geometric(cad, camera, detection):
    """Conservative no-learning baseline; 2D joints do not become skin labels."""
    xy, confidence, box = (np.asarray(value) for value in detection)
    out = {}
    foot_height = max(3., .025 * (box[3] - box[1]))
    for side, index in enumerate((15, 16)):
        if confidence[index] < .25:
            continue
        foot_pixels = xy[index] + [.5, foot_height]
        points, _ = hit_choices(cad, camera, "ground", foot_pixels[None])
        if len(points):
            out[PARTS[2 + side]] = ("ground", points, 4.)
    return out


def oracle(row):
    return {p["part"]: (SURFACES[p["surface"]], np.asarray(p["target_m"]), 35.)
            for p in row["parts"] if p["localizable"] and p["target_m"]}


def choose_points(body, atlas, q, t, camera, evidence):
    vertices, _ = decode(body, q, t)
    roots, targets, weights, selected = [], [], [], []
    for part, (surface, choices, weight) in evidence.items():
        patch = vertices[atlas[part]]
        lowest = np.argsort(patch[:, 2])[:max(1, len(patch) // 5)]
        point = patch[lowest].mean(axis=0)
        # Choose a peak independently for this geometry. Never average disconnected peaks.
        target = choices[np.argmin(np.linalg.norm(choices - point, axis=1))]
        roots.append(point)
        targets.append(target + [0., 0., .003])
        weights.append(weight)
        selected.append((part, surface, atlas[part], targets[-1], weight))
    return np.asarray(roots), np.asarray(targets), np.asarray(weights), selected


def adapt(body, atlas, cad, camera, q, t, detection, evidence):
    points, targets, weights, anchors = choose_points(body, atlas, q, t, camera, evidence)
    if not anchors:
        return q, t, q, t, dict(status="no_usable_anchor")
    basis = body.model_to_chair.numpy()
    stages = []
    for use_yaw in (False, True):
        shift, yaw = placement(points, targets, weights, use_yaw)
        rotation = Rotation.from_rotvec([0., 0., yaw])
        # SMPL-X rotates about its own pelvis, not the furniture origin.
        _, rest = decode(body, q, np.zeros(3, np.float32))
        pivot = rest[0]
        adjusted = q.copy()
        adjusted[0] = (Rotation.from_rotvec(yaw * basis[2]) * Rotation.from_rotvec(q[0])).as_rotvec()
        translated = ((rotation.apply(pivot + t @ basis.T) + shift - pivot) @ basis).astype(np.float32)
        stages.append((adjusted, translated, yaw))
    q4, t4, yaw = stages[1]
    observation, scores, box = (np.asarray(x) for x in detection)
    keypoints = np.array([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
    joint_ids = np.array([16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8])
    fit_joints = scores[keypoints] >= .25
    active = np.array([3, 6, 9, 16, 17, 18, 19, 20, 21])
    indices = np.unique(np.concatenate([ids for _, _, ids, _, _ in anchors]))
    skin = SparseSkin(body, indices)
    anchor_indices = [np.searchsorted(indices, ids) for _, _, ids, _, _ in anchors]

    def unpack(x):
        new_q = q4.copy()
        new_q[active] += x[3:].reshape(-1, 3)
        return new_q, (t4 + x[:3] @ basis).astype(np.float32)

    def residual(x):
        new_q, new_t = unpack(x)
        v, j = skin.evaluate(new_q[None], new_t[None])
        posed = j[0, joint_ids[fit_joints]]
        uv, z = project(posed, camera)
        img = np.nan_to_num((uv - observation[keypoints[fit_joints]] - .5)
                            / max(60., box[3] - box[1]), nan=100.)
        joint = []
        for idx, (_, _, _, target, w) in zip(anchor_indices, anchors, strict=True):
            patch = v[0, idx]
            choose = np.argsort(patch[:, 2])[:max(1, len(patch) // 5)]
            joint.extend((patch[choose].mean(axis=0) - target) * min(2., .2 * np.sqrt(w)))
        return np.r_[joint, img.ravel() * .4, np.minimum(z, 0), x[3:] * .025, x[:3] * .15]

    boundary = np.r_[[.06]*3, [.20] * (3 * len(active))]
    differences = np.eye(len(boundary)) * 1.e-4

    def jacobian(x):
        return np.stack([(residual(x + delta) - residual(x - delta)) / 2.e-4
                         for delta in differences], axis=1)

    fit = least_squares(residual, np.zeros(len(boundary)), jac=jacobian,
                       bounds=(-boundary, boundary), max_nfev=24, loss="soft_l1", f_scale=.023)
    q_end, t_end = unpack(fit.x)
    return stages[0][0], stages[0][1], q_end, t_end, dict(
        status="fitted", yaw_deg=float(np.rad2deg(yaw)), nfev=fit.nfev,
        four_dof_q=q4.tolist(), four_dof_t=t4.tolist(),
        anchor_residual_in_mm=(np.linalg.norm(points - targets, axis=1)*1000).tolist())


def physical(body, verifier, cad, atlas, q, t, contacts):
    result = verifier.evaluate(q, t, cad, contacts)
    vertices, joints = decode(body, q, t)
    parts = {}
    for part in PARTS:
        if part.endswith("sole"):
            surface = "ground"
        elif part == "pelvis":
            surface = "seat"
        else:
            surface = "table_top" if "table_top" in cad.regions else part.split("_")[0] + "_armrest"
        if surface == "ground" or surface in cad.regions:
            measurement = contact_measurement(vertices, cad, edge(atlas, part, surface, "touch"))
            parts[part] = {key: measurement[key] for key in ("min_distance_mm", "min_signed_normal_mm", "close_count")}
    return joints, dict(_physical_metrics(result), strict=result["status"], parts=parts,
                        signed_ground_min_mm=result["ground_min_mm"], full=result)


def errors(joints, reference, contacts):
    delta = joints - reference
    arms = sorted({20 + int(e["body_part"] == "right_palm") for e in contacts
                   if e["body_part"].endswith("palm")})
    if not arms:
        arms = [20, 21]
    current_lean = macro_check("sit", joints)[1]["forward_lean_deg"]
    reference_lean = macro_check("sit", reference)[1]["forward_lean_deg"]
    return dict(root_xyz_mm=(delta[0]*1000).tolist(),
                pelvis_mm=float(np.linalg.norm(delta[0])*1000),
                interaction_wrist_mm=float(np.linalg.norm(delta[arms], axis=1).mean()*1000),
                forward_lean_deg=current_lean, reference_lean_deg=reference_lean,
                lean_error_deg=abs(current_lean-reference_lean))


def board(root, key, body, cad, camera, q, t, details):
    path = root / "runtime" / (key + ".png")
    rgb = cv2.imread(str(path))
    left = rgb.copy()
    for row, color in zip(details, ((0, 145, 250), (225, 140, 50), (90, 170, 10),
                                    (110, 130, 220), (125, 170, 130)), strict=True):
        start = np.rint(row["crop_origin"]).astype(int)
        size = max(1, int(row["crop_size"]))
        resized = cv2.resize(np.array(row["heat"], dtype=np.float32), (size, size))
        x0, y0 = np.maximum(start, 0)
        x1, y1 = np.minimum(start + size, [rgb.shape[1], rgb.shape[0]])
        if x1 > x0 and y1 > y0:
            alpha = .45 * resized[y0-start[1]:y1-start[1], x0-start[0]:x1-start[0], None]
            left[y0:y1, x0:x1] = np.uint8(left[y0:y1, x0:x1]*(1-alpha) + np.array(color)*alpha)
        for px, py in row.get("finite_pixels", [])[:1]:
            cv2.circle(left, (round(px), round(py)), 5, color, 2)
    frame = frame_of(camera)
    layer = furniture_layers(cad, camera, frame)
    v, _ = decode(body, q, t)
    right = rgb.copy()
    try:
        rendered, _, visible, _ = render(body, v, frame, layer)
        right[visible] = (right[visible] * .35 + rendered[:, :, ::-1][visible] * .65).astype(np.uint8)
    except ValueError as error:
        if "No triangle covers a pixel" not in str(error):
            raise
        cv2.putText(right, "Mesh outside view", (16, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (0, 0, 190), 1, cv2.LINE_AA)
    blank = np.full((160, rgb.shape[1]*2, 3), 248, np.uint8)
    cv2.putText(blank, f"{key}   contact maps / registered CAD reconstruction", (12, 23),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
    for i, row in enumerate(details):
        state = ("touch", "clear", "unknown")[int(np.argmax(row["relation"]))]
        msg = f"{row['part']} {state} {max(row['relation']):.2f}  {row['matched_surface']}   anchor {row['accepted']}"
        cv2.putText(blank, msg, (12, 48 + 20*i), cv2.FONT_HERSHEY_SIMPLEX, .49, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.imwrite(str(root / ("board-" + key + ".png")), np.vstack((np.hstack((left, right)), blank)))


def evaluate(root, checkpoint, real):
    manifest = read(root / "runtime/manifest.json")
    detections = read(root / "detections.json")
    weight = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = AnchorHead(**weight["config"]).eval()
    model.load_state_dict(weight["model"])
    model_path, table, _ = table_inputs()
    chair, _, _ = chair_inputs()
    target_labels = {} if real else {row["id"]: row for row in read(root / "score/labels.json")}
    shapes, results = {}, []
    for row in manifest["rows"]:
        if not real and row["split"] != "blind":
            continue
        elapsed = perf_counter()
        key = row["id"]
        camera, kind = row["camera"], row["kind"]
        pred = read(root / "frozen" / (key + ".json"))
        detection = detections[key]["detection"]
        if pred["status"] != "ok" or detection is None:
            results.append(dict(id=key, kind=kind, status="front_end_missing"))
            _write(root / "evaluation.json", results)
            continue
        if real:
            from .geometry import OriginalMesh
            with np.load(root / "runtime" / (key + "-cad.npz"), allow_pickle=False) as data:
                cad = OriginalMesh(data["vertices"], data["faces"], row["regions"])
            betas = (-1.25, -1.05, -.35, *([0.] * 7)) if kind == "table" else (0.,)*10
        else:
            cad = table if kind == "table" else chair
            if "target_betas" in row:
                betas = tuple(row["target_betas"])
            elif not manifest["complete"] and "q" not in row:
                # Compatibility with the first saved development-only corpus.
                with np.load(root / "score" / (row["pose_id"] + ".npz"), allow_pickle=False) as data:
                    betas = tuple(data["betas"])
            else:
                raise ValueError("The runtime manifest needs a declared target body.")
        if betas not in shapes:
            body = ShapeBodyModel(model_path, betas)
            shapes[betas] = body, sample_atlas(body), StaticVerifier(body, **OPTIONS)
        body, atlas, verifier = shapes[betas]
        q, t = initial(body, camera, pred)
        data = example(root, row, detection)
        observed, details = automatic(model, data, cad, camera, weight["threshold"])
        modes = dict(raw=None, rule=geometric(cad, camera, detection), learned=observed)
        if real:
            # Declared contacts for the real replay are hypotheses derived from model/geometry.
            contacts = [edge(atlas, PARTS[i], "ground") for i in (2, 3)]
            if kind == "chair" and "seat" in cad.regions:
                contacts.append(edge(atlas, "pelvis", "seat"))
            contacts.extend(edge(atlas, part, surface, "touch") for part, (surface, _, _) in observed.items()
                            if part.endswith("palm"))
            reference = None
        else:
            with np.load(root / "score" / (row["pose_id"] + ".npz"), allow_pickle=False) as data:
                reference = decode(body, data["q"], data["t"])[1]
            label = target_labels[key]
            contacts = label["contacts"]
            modes["oracle"] = oracle(label)
        outcome = dict(id=key, kind=kind, source=row["source"], status="scored", predictions=details, arms={})
        if not real:
            outcome["perception"] = perception_scores(details, label)
        for name, evidence in modes.items():
            tic = perf_counter()
            if evidence is None:
                new_q, new_t, fitting = q, t, dict(status="raw")
            else:
                q3, t3, new_q, new_t, fitting = adapt(body, atlas, cad, camera, q, t, detection, evidence)
                if reference is not None:
                    fitting["three_dof_metrics"] = errors(decode(body, q3, t3)[1], reference, contacts)
                    if fitting["status"] == "fitted":
                        fitting["four_dof_metrics"] = errors(decode(body, fitting["four_dof_q"],
                                                              fitting["four_dof_t"])[1], reference, contacts)
            joints, metrics = physical(body, verifier, cad, atlas, new_q, new_t, contacts)
            view = dict(metrics, fit=fitting, seconds=perf_counter() - tic)
            if reference is not None:
                view.update(errors(joints, reference, contacts))
                expected_hover = {(e["body_part"], e["surface"]) for e in contacts if e["role"] == "clearance"}
                measurements = {(item["body_part"], item["surface"]): item["status"]
                                for item in metrics["full"]["contacts"] if item["role"] == "clearance"}
                view["hover_preserved"] = all(measurements[key] == "pass" for key in expected_hover) if expected_hover else None
            outcome["arms"][name] = view
            if name == "learned" and real:
                board(root, key, body, cad, camera, new_q, new_t, details)
        outcome["cached_eval_wall_s"] = perf_counter() - elapsed
        outcome["hmr_latency_ms"] = pred["latency_ms"]
        results.append(outcome)
        _write(root / "evaluation.json", results)
        print(key, kind, {name: values["strict"] for name, values in outcome["arms"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare-real", "synthetic", "real"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.step == "prepare-real":
        prepare_real(args.root)
    else:
        if args.checkpoint is None:
            parser.error("--checkpoint is required for evaluation.")
        evaluate(args.root, args.checkpoint, args.step == "real")


if __name__ == "__main__":
    main()
