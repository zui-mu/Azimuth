"""Development fixtures and depth-buffered supervision for single-image contacts."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .acceptance import StaticVerifier
from .anchor_perception import PARTS, finite_hits
from .batch_conditions import _camera, _raster, _rgb
from .body import ShapeBodyModel, load_shape_pose
from .boundary_funnel import decode
from .camera_registration import project
from .geometry import OriginalMesh
from .node_b import read_triangular_obj
from .p4_stage2_pilot import AUDIT, _read, _sha, _write
from .p5c_batch_yield import OPTIONS
from .p6b_kit import table_inputs
from .solver_core import sample_atlas


CHAIR_INPUT = AUDIT / "interaction-task3-round1-20261127T160852-0600/six-inputs/s2_box_armchair_hand_02_near_hover.json"
P5D = AUDIT / "p5d-autopsy-speedup-yield-20261201T042414140Z/batch"
P6C = AUDIT / "p6c-table-brace-closure-20261201T150227Z"
SURFACES = ("none", "ground", "table_top", "seat", "left_armrest", "right_armrest")
SIZE = (768, 576)


def chair_inputs():
    source = _read(CHAIR_INPUT)
    cad = OriginalMesh(*read_triangular_obj(Path(source["cad"])), source["regions"])
    if not cad.closed or cad.sha256 != source["cad_array_sha256"]:
        raise ValueError("Chair CAD identity changed.")
    dataset = Path(source["camera_source"]).parents[3]
    return cad, dataset, np.asarray(source["rebase_translation_xyz_m"])


def edge(atlas, part, surface, role="support"):
    return dict(body_part=part, surface=surface, role=role, samples=atlas[part].tolist())


def aimed_arm(body, q, joints, side, delta, roll=0):
    """Two-bone wrist placement with preserved wrist frame."""
    arm = [16 + side, 18 + side, 20 + side]
    s, e, w = joints[arm].astype(float)
    target = w + delta
    a, b = np.linalg.norm(e - s), np.linalg.norm(w - e)
    length = np.linalg.norm(target - s)
    if not abs(a - b) + 1e-6 < length < a + b - 1e-6:
        return None
    direction = (target - s) / length
    pole = e - s - ((e - s) @ direction) * direction
    if np.linalg.norm(pole) < 1e-6:
        return None
    pole = Rotation.from_rotvec(direction * np.deg2rad(roll)).apply(pole)
    advance = (a * a - b * b + length * length) / (2 * length)
    elbow = s + advance * direction + np.sqrt(a * a - advance * advance) * pole / np.linalg.norm(pole)
    basis = body.model_to_chair.numpy().astype(float)
    local = Rotation.from_rotvec(q).as_matrix()
    world = [local[0]]
    for joint, parent in enumerate(body.parents, 1):
        world.append(world[parent] @ local[joint])
    world = basis @ np.asarray(world) @ basis.T
    shoulder, middle, wrist = arm
    upper = Rotation.align_vectors([elbow - s], [e - s])[0].as_matrix() @ world[shoulder]
    lower = Rotation.align_vectors([target - elbow], [w - e])[0].as_matrix() @ world[middle]
    adjusted = q.copy()
    rotations = np.stack((world[body.parents[shoulder - 1]].T @ upper,
                          upper.T @ lower, lower.T @ world[wrist]))
    adjusted[arm] = Rotation.from_matrix(basis.T @ rotations @ basis).as_rotvec()
    return adjusted


def on_surface(cad, surface):
    if surface == "ground":
        corners = np.array([[-5, -5, 0], [5, -5, 0], [5, 5, 0], [-5, 5, 0]])
        return corners[[[0, 1, 2], [0, 2, 3]]]
    return cad.triangles[list(cad.regions[surface])]


def camera_rows(cad, kind):
    bounds = np.r_[cad.vertices, [[-.52, -.72, 0], [.52, -.72, 1.85]]]
    directions = ((.56, -.9, .52), (-1., -.27, .58), (.36, .84, .48))
    if kind == "chair":
        directions = ((.55, .9, .45), (-1., .27, .55), (.45, -.84, .52))
    for index, frame in enumerate(_camera(bounds, np.asarray(directions), SIZE, 47., .08)):
        yield index, dict(K=frame[0].tolist(), R=frame[1].tolist(), t=frame[2].tolist(),
                          width=SIZE[0], height=SIZE[1]), frame


def self_check(cads):
    start = perf_counter()
    rows = []
    for kind, (cad, surface) in cads.items():
        _, camera, frame = next(camera_rows(cad, kind))
        ground = on_surface(cad, "ground")
        faces, depth, mask = _raster(cad.vertices, cad.faces, SIZE, frame)
        if not mask.any() or not np.all(depth[mask] > 0) or faces[mask].max() >= len(cad.faces):
            raise AssertionError("Invalid CAD face ID or depth.")
        for name, triangles in ((surface, on_surface(cad, surface)), ("ground", ground)):
            vertices = triangles.reshape(-1, 3)
            center = (vertices.min(axis=0) + vertices.max(axis=0)) * .5
            center[2] = triangles[0, :, 2].mean()
            if name == "ground":
                center = np.array([0., -.25, 0.])
            uv, _ = project(center[None], camera)
            delta = np.array([[0, 0], [-5, 0], [5, 0], [0, -5], [0, 5]])
            hits = finite_hits(camera, uv + delta, triangles)
            if not np.allclose(hits[0], center, atol=1e-8):
                raise AssertionError("Projection and finite ray intersection disagree.")
            ppm = np.linalg.norm(hits - center, axis=1) * 1000
            rows.append(dict(cad=kind, surface=name, pixel=uv[0].tolist(),
                             minus_plus_uv_mm=[float(x) if np.isfinite(x) else None for x in ppm[1:]]))
        triangle = on_surface(cad, surface)[0]
        cam_center = -np.asarray(camera["R"]).T @ np.asarray(camera["t"])
        stacked = np.stack([triangle, cam_center + .9 * (triangle - cam_center)]).reshape(6, 3)
        indices, _, seen = _raster(stacked, np.array([[0, 1, 2], [3, 4, 5]]), SIZE, frame)
        if not np.all(indices[seen] == 1):
            raise AssertionError("Depth occlusion did not preserve foreground.")
    elapsed = perf_counter() - start
    if elapsed > 30:
        raise TimeoutError("Embedded geometry check exceeded 30 seconds.")
    return dict(seconds=elapsed, sensitivity=rows)


def source_groups(dataset):
    """Yield distinct archived constructions and new certified pairs by action."""
    for number in range(1, 5):
        root = dataset / "references" / f"s2_box_armchair_hand_{number:02}"
        yield "chair", "armrest", root.name, [
            next(root.glob(f"*_{state}/pose.npz")) for state in ("hand_contact", "near_hover")]
    for number in range(1, 5):
        root = dataset / "references" / f"s2_box_armchair_foot_{number:02}"
        yield "chair", "lap", root.name, [next(root.glob("*_planted/pose.npz"))]
    for path in sorted((P5D / "poses").glob("table*brace_double*.npz")):
        yield "table", "brace", path.stem, [path]
    yield "table", "brace", "p6c-coupled", [
        P6C / "short_slender/A_clean_multi/coupled_palm_foot_reach-final.npz"]
    for path in sorted((P5D / "poses").glob("table*brace_single*.npz")):
        yield "table", "reach", path.stem, [path]


def graphs(kind, family, atlas, side):
    active = PARTS[side]
    common = [edge(atlas, part, "ground") for part in PARTS[2:4]]
    if kind == "chair":
        common.append(edge(atlas, "pelvis", "seat"))
    if family == "lap":
        return [common + [edge(atlas, PARTS[s], ("left_thigh", "right_thigh")[s], "touch")
                          for s in sides] for sides in ((0, 1), (1 - side,))]
    surface = "table_top" if kind == "table" else ("left_armrest", "right_armrest")[side]
    shared = common + ([edge(atlas, PARTS[1 - side], surface)] if family == "brace" else [])
    role = "support" if family == "brace" else "touch"
    return [shared + [edge(atlas, active, surface, role)],
            shared + [edge(atlas, active, surface, "clearance")]]


def lap_pose(body, cad, atlas, q, t):
    """Aim both hands at their own thigh surfaces, keeping the seated support."""
    for side in range(2):
        vertices, joints = decode(body, q, t)
        labels = body.weights.numpy().argmax(axis=1)
        thigh = vertices[(labels == 1 + side) | (labels == 4 + side)]
        ylo, yhi = np.quantile(thigh[:, 1], [.45, .71])
        middle = thigh[(thigh[:, 1] >= ylo) & (thigh[:, 1] <= yhi)]
        target = middle[middle[:, 2].argmax()] + [0, 0, .006]
        palm = vertices[atlas[PARTS[side]]]
        q = aimed_arm(body, q, joints, side, target - palm[np.argmin(palm[:, 2])])
        if q is None:
            return None
    return q


def trial_pair(kind, family, paths, body, atlas, verifier, cad, shift, *, prepared=False):
    archives = [load_shape_pose(path) for path in paths]
    q, t, shape = archives[0]
    if any(not np.array_equal(other, shape) for _, _, other in archives[1:]):
        raise ValueError("Paired poses must use the same target shape.")
    t = (t + body.model_to_chair.numpy().T @ shift).astype(np.float32)
    vertices, joints = decode(body, q, t)
    if family == "armrest":
        side = min(range(2), key=lambda s: cad.nearest(
            vertices[atlas[PARTS[s]]], ("left_armrest", "right_armrest")[s]).distance_m.min())
    else:
        side = min(range(2), key=lambda s: cad.nearest(vertices[atlas[PARTS[s]]], "table_top").distance_m.min()) if family == "reach" else 1
    graph, hover_graph = graphs(kind, family, atlas, side)
    if family == "lap" and not prepared:
        q = lap_pose(body, cad, atlas, q, t)
        if q is None:
            return None, "lap_unreachable"
        vertices, joints = decode(body, q, t)
    proof = verifier.evaluate(q, t, cad, graph)
    if proof["status"] != "pass":
        return None, dict(state="contact", checks=proof["checks"], contacts=proof["contacts"],
                          min_ground=proof["ground_min_mm"],
                          cad=proof["cad"]["status"], self_pairs=proof["self_intersection"]["new_label_pairs"])
    attempts = []
    if len(archives) == 2:
        old_q, old_t, _ = archives[1]
        attempts.append((old_q, (old_t + body.model_to_chair.numpy().T @ shift).astype(np.float32)))
    for dz in (() if prepared else (.060, .035, .085)):
        for roll in (0, 22, -22):
            new = aimed_arm(body, q, joints, side, np.array([0., 0., dz]), roll)
            if new is not None:
                attempts.append((new, t))
    for new, new_t in attempts:
        second = verifier.evaluate(new, new_t, cad, hover_graph)
        if second["status"] == "pass":
            return ((q, t, graph, proof), (new, new_t, hover_graph, second)), None
    return None, dict(state="hover", attempts=len(attempts))


def furniture_layers(cad, camera, frame):
    size = (camera["width"], camera["height"])
    face, depth, valid = _raster(cad.vertices, cad.faces, size, frame)
    rgb = _rgb(cad.vertices, cad.faces, face, valid)
    lookup = np.zeros(len(cad.faces), np.uint8)
    for index, surface in enumerate(SURFACES[2:], 2):
        lookup[list(cad.regions.get(surface, ()))] = index
    surface = np.zeros_like(face, dtype=np.uint8)
    surface[valid] = lookup[face[valid]]
    triangle = cad.triangles
    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-10)
    normals = np.zeros((*face.shape, 3), np.float32)
    normals[valid] = normal[face[valid]]
    k, r, t = [np.asarray(camera[key]) for key in ("K", "R", "t")]
    xx, yy = np.meshgrid(np.arange(size[0]) + .5, np.arange(size[1]) + .5)
    slope = ((xx - k[0, 2]) / k[0, 0] * r[0, 2]
             + (yy - k[1, 2]) / k[1, 1] * r[1, 2] + r[2, 2])
    center = -r.T @ t
    ground = ~valid & (slope < -.025)
    depth[ground] = -center[2] / slope[ground]
    surface[ground] = 1
    normals[ground, 2] = 1
    return dict(rgb=rgb, depth=depth, surface=surface, normals=normals, face=face)


def variant(camera, frame, vertices, contacts, atlas, slot, seed):
    rng = np.random.default_rng(seed)
    if slot != 2:
        return camera, frame, vertices
    ids = next((atlas[e["body_part"]] for e in contacts
                if e["surface"] != "ground" and e["role"] != "clearance"), atlas["left_sole"])
    anchor = vertices[ids].mean(axis=0)
    edited = anchor + (vertices - anchor) * (1 + rng.choice([-1., 1.]) * rng.uniform(.08, .12))
    new_k = np.asarray(camera["K"]).copy()
    zoom = rng.uniform(.96, 1.04)
    new_k[0, 0] *= zoom
    new_k[1, 1] *= zoom
    new_k[:2, 2] += rng.uniform(-12., 12., 2)
    return dict(camera, K=new_k.tolist()), (new_k, *frame[1:]), edited


def render(body, vertices, frame, layers, slot=0, seed=0, occlusion_ids=None):
    indices, depth, valid = _raster(vertices, body.faces, layers["depth"].shape[::-1], frame)
    foreground = valid & ((layers["depth"] == 0) | (depth < layers["depth"] + .0003))
    labels = body.weights.numpy().argmax(axis=1)[body.faces[:, 0]]
    palette = np.array([[210, 158, 131], [157, 49, 68], [62, 87, 114], [39, 45, 51.]])
    rng = np.random.default_rng(seed)
    rgb = layers["rgb"].copy()
    if slot == 1:
        palette = palette * rng.uniform(.60, 1.30, palette.shape)
        rgb[layers["face"] < 0] = rng.integers(166, 250, 3)
    triangles = vertices[body.faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-9)
    light = np.array([.34, .47, .81]) if slot == 0 else rng.normal(size=3)
    light /= np.linalg.norm(light)
    lighting = .56 + .44 * np.abs(normals @ light)
    categories = np.zeros(len(labels), dtype=int)
    categories[np.isin(labels, [3, 6, 9, 12, 13, 14, 16, 17])] = 1
    categories[np.isin(labels, [0, 1, 2, 4, 5, 7, 8])] = 2
    categories[np.isin(labels, [10, 11])] = 3
    if slot == 3:
        categories[np.isin(labels, (18, 19))] = 1
        if occlusion_ids is not None and seed % 3 != 0:
            # The rendered sleeve covers the forearm and, at maximum extent, the wrist.
            covered = np.isin(labels, (20, 21))
            if seed % 3 == 2:
                covered |= np.isin(labels, np.r_[25:55])
            categories[covered] = 1
    rgb[foreground] = np.clip((palette[categories] * lighting[:, None])[indices[foreground]], 0, 255)
    skin_visible = foreground.copy()
    if slot == 3 and seed % 3 != 0:
        skin_visible[foreground] &= categories[indices[foreground]] != 1
    return rgb, depth, foreground, skin_visible


def part_labels(cad, atlas, vertices, contacts, camera, depth, foreground, skin_visible):
    by_part = {e["body_part"]: e for e in contacts if e["surface"] in SURFACES}
    labels = []
    for part in PARTS:
        ids = atlas[part]
        points = vertices[ids]
        uv, z = project(points, camera)
        xy = np.floor(uv).astype(int)
        valid = (xy >= 0).all(axis=1) & (xy < SIZE).all(axis=1)
        x, y = xy.clip(0, np.array(SIZE) - 1).T
        visible = valid & foreground[y, x] & (np.abs(depth[y, x] - z) < .018)
        fraction = visible.mean()
        skin = visible & skin_visible[y, x]
        vis = 0 if fraction >= .55 else 1 if fraction >= .12 else 2
        item = by_part.get(part)
        surface = item["surface"] if item else "seat" if part == "pelvis" and "seat" in cad.regions else "ground" if "sole" in part else "table_top" if "table_top" in cad.regions else ("left_armrest" if part.startswith("left") else "right_armrest")
        true_touch = item is not None and item["role"] != "clearance"
        target = points.copy()
        if surface == "ground":
            target[:, 2] = 0.
        else:
            target = cad.nearest(points, surface).closest_m
        gap = np.linalg.norm(points - target, axis=1)
        near = (gap <= .010) & skin
        relation = 2
        match = 0
        if true_touch and near.any():
            relation, match = 0, SURFACES.index(surface)
        elif true_touch and part == "pelvis" and item["surface"] == "seat" and np.min(gap) <= .010:
            match = SURFACES.index("seat")
        elif not true_touch and fraction >= .20 and np.min(gap) > .014:
            near_uv, _ = project(target, camera)
            if np.any(skin & (np.linalg.norm(near_uv - uv, axis=1) >= 2.)):
                relation = 1
        signals = uv[near]
        labels.append(dict(part=part, actual="touch" if true_touch else "clearance",
                           observed=relation, visibility=vis, surface=match,
                           localizable=relation == 0, heat_supervised=relation != 2,
                           target_surface=surface, skin_uv=signals.tolist(),
                           target_m=target[near].tolist(), visible_ratio=float(fraction),
                           input_gap_mm=float(gap.min() * 1000)))
    return labels


def prepared_sources(manifest, cads):
    if manifest is None:
        return
    for datum in _read(manifest):
        kind, family = datum["cad"], datum["family"]
        if (kind, family) not in {("table", "brace"), ("table", "reach"),
                                  ("chair", "armrest"), ("chair", "lap")}:
            raise ValueError(f"Unregistered action family: {kind}/{family}")
        if cads[kind][0].sha256 != datum["cad_sha256"]:
            raise ValueError("Additional source uses a different registered CAD.")
        clean, free = [(manifest.parent / file).resolve(strict=True) for file in datum["poses"]]
        yield kind, family, datum["source"], [clean, free]


def prepare(out, *, allow_probe=False, pose_pairs=None):
    out.mkdir(parents=True, exist_ok=True)
    model, table, _ = table_inputs()
    chair, dataset, shift = chair_inputs()
    cads = dict(table=(table, "table_top"), chair=(chair, "right_armrest"))
    _write(out / "geometry-self-check.json", self_check(cads))
    passed, counts, ledger = [], Counter(), []
    bodies = {}
    sources = [(False, row) for row in source_groups(dataset)]
    sources.extend((True, row) for row in prepared_sources(pose_pairs, cads))
    if len({row[2] for _, row in sources}) != len(sources):
        raise ValueError("Each source must have one independent group identifier.")
    for prepared, (kind, family, name, paths) in sources:
        cad = cads[kind][0]
        if counts[kind, family] == 4:
            continue
        betas = tuple(load_shape_pose(paths[0])[2])
        if betas not in bodies:
            body = ShapeBodyModel(model, betas)
            atlas = sample_atlas(body)
            axes = body.model_to_chair.numpy()
            joints = body.rest_joints.numpy() @ axes.T
            if not (joints[1, 0] < joints[2, 0] and joints[20, 0] < joints[21, 0]):
                raise AssertionError("SMPL-X left/right anatomy disagrees with CAD +X.")
            bodies[betas] = body, atlas, StaticVerifier(body, **OPTIONS)
        body, atlas, verifier = bodies[betas]
        pair, error = trial_pair(kind, family, paths, body, atlas, verifier, cad,
                                 np.zeros(3) if kind == "table" or prepared else shift,
                                 prepared=prepared)
        ledger.append(dict(source=name, family=family, cad=kind, ok=pair is not None,
                           error=error, assets={str(p): _sha(p) for p in paths}))
        _write(out / "source-ledger.json", ledger)
        print(kind, family, name, "pass" if pair else "failed", flush=True)
        if pair:
            split = ("train", "train", "validation", "blind")[counts[kind, family]]
            counts[kind, family] += 1
            passed.append((kind, family, name, betas, pair, split))
    complete = len(passed) == 16
    if not complete and not allow_probe:
        raise RuntimeError(f"Certified pair quota unmet: {dict(counts)}. See source-ledger.json.")
    runtime, score = out / "runtime", out / "score"
    runtime.mkdir(exist_ok=True)
    score.mkdir(exist_ok=True)
    manifest, targets = [], []
    for ix, (kind, family, name, betas, pair, split) in enumerate(passed):
        cad = cads[kind][0]
        body, atlas, _ = bodies[betas]
        for state, (q, t, graph, proof) in enumerate(pair):
            vertices, _ = decode(body, q, t)
            poseid = f"{ix:02}-{state}"
            np.savez_compressed(score / f"{poseid}.npz", q=q, t=t, betas=betas)
            for view, camera, frame in camera_rows(cad, kind):
                for slot in range(4):
                    key = f"{poseid}-{view}-{slot}"
                    seed = 1701 + 100 * ix + 10 * view + state
                    used_camera, used_frame, edited = variant(camera, frame, vertices, graph, atlas, slot, seed)
                    layers = furniture_layers(cad, used_camera, used_frame)
                    rgb, depth, visible, skin = render(body, edited, used_frame, layers, slot, seed, True)
                    np.savez_compressed(runtime / f"{key}.npz", depth=layers["depth"].astype(np.float32),
                                        surface=layers["surface"], normal=layers["normals"],
                                        face=layers["face"].astype(np.int32))
                    rgb_path = runtime / f"{key}.png"
                    cv2.imwrite(str(rgb_path), rgb[:, :, ::-1])
                    parts = part_labels(cad, atlas, edited, graph, used_camera, depth, visible, skin)
                    manifest.append(dict(id=key, pose_id=poseid, kind=kind, family=family, source=name,
                                         split=split, view=view, slot=slot, seed=seed, camera=used_camera,
                                         target_betas=list(betas),
                                         rgb_sha256=_sha(rgb_path), cad_sha256=cad.sha256))
                    targets.append(dict(id=key, parts=parts, contacts=graph, strict=proof["status"]))
        print(f"rendered {ix + 1}/{len(passed)}", flush=True)
    _write(runtime / "manifest.json", dict(rows=manifest, complete=complete, model=str(model)))
    _write(score / "labels.json", targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", action="store_true", help="Allow an explicitly incomplete development inventory.")
    parser.add_argument("--pose-pairs", type=Path,
                        help="Additional independent registered pose pairs. Each receives the same exact verifier.")
    args = parser.parse_args()
    prepare(args.output, allow_probe=args.probe, pose_pairs=args.pose_pairs)


if __name__ == "__main__":
    main()
