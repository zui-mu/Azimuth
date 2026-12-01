"""Offline RGB coarse baselines for P5B, in the registered original CAD frame."""

from collections.abc import Mapping
from hashlib import file_digest, sha256
from itertools import combinations
from pathlib import Path
import json
import os
import subprocess
import tempfile

import numpy as np


_ROOT = Path(__file__).resolve().parents[2]
_P2E = _ROOT / 'outputs/local_audit/p2e-pretrained-baselines-20261129T114837Z'
_COMMIT = '018a05c1d3a8d2a0d7e0d6daaa71633086054530'
_CONDA = Path('E:/Applications/Develop/conda/miniforge/envs')
_ASSETS = Path('E:/Coding/personal/Azimuth-assets/multi_hmr')
_HMR_WORKER = 'p2e_multihmr_worker.py'
_HMR_SHA = 'd0818f38d8ac6bc079060bfdbaf553a69f445f83ed62d8cb243bea3756dddd82'
_CHECKPOINT_SHA = '60124549867146ae460045f68f5ae9bb9d1f0cfac3aa5261d69c3db1d2247b5b'
_MANIFEST_SHA = '0cbd38eff68df37eb2d4db9dcd5ad6270b02486fd5f28b831a08f6c86a2a2a3c'
_ARCHIVED_PREDICTIONS_SHA = '3c2c701a95eefcbdea190139bcd009c662896e66f4458abb3951e431789cd021'
_VPOSER_LOCK_SHA = 'bac6ea435525b03c7da4360651a85a4909939480d4b77e7fde9aa0243a5e5189'
_PLACEMENT_JOINTS = [0, 1, 2, 3, 6, 9, 12, 13, 14, 16, 17]


def _digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def _finite(value, shape, name):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'Expected finite {name} with shape {shape}.')
    return result


def _cameras(rows):
    result = []
    for row in rows:
        camera = dict(row)
        name = camera['id']
        if (not isinstance(name, str) or name in ('', '.', '..') or '/' in name or '\\' in name
                or any(type(camera[key]) is not int or camera[key] <= 0 for key in ('width', 'height'))):
            raise ValueError('Expected camera IDs and positive native pixel dimensions.')
        rotation = _finite(camera['R'], (3, 3), 'CAD-to-camera R')
        intrinsics = _finite(camera['K'], (3, 3), 'K')
        distortion = _finite(camera.get('distortion', [0.] * 5), (5,), 'distortion')
        if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
                or np.linalg.det(rotation) <= 0 or np.any(distortion)
                or min(intrinsics[0, 0], intrinsics[1, 1]) <= 0
                or not np.allclose(intrinsics[2], [0, 0, 1], atol=1e-12, rtol=0)
                or abs(intrinsics[0, 1]) > 1e-6 or abs(intrinsics[1, 0]) > 1e-8):
            raise ValueError(f'Expected an undistorted registered pinhole camera: {name}.')
        camera.update(R=rotation.tolist(), K=intrinsics.tolist(), distortion=distortion.tolist(),
                      t=_finite(camera['t'], (3,), 'CAD-to-camera t').tolist())
        result.append(camera)
    if len(result) != 3 or len({camera['id'] for camera in result}) != 3:
        raise ValueError('Expected exactly three ordered, unique cameras.')
    return result


def _paths(images, cameras):
    if isinstance(images, Mapping):
        if set(images) != {camera['id'] for camera in cameras}:
            raise ValueError('RGB mapping must match the registered triplet.')
        images = [images[camera['id']] for camera in cameras]
    paths = [Path(path).resolve(strict=True) for path in images]
    if len(paths) != 3:
        raise ValueError('Expected three ordered RGB paths.')
    return paths


def _frame_keys(rgb_sha, intrinsics, box):
    rgb_k = bytes.fromhex(rgb_sha) + np.asarray(intrinsics, dtype='<f8').tobytes()
    stamp = b'no-detection' if box is None else np.asarray(box, dtype='<f4').tobytes()
    return sha256(rgb_k).hexdigest(), sha256(rgb_k + stamp).hexdigest()


def _stage(target, relative, expected=None):
    data = subprocess.check_output(['git', 'show', f'{_COMMIT}:{relative}'], cwd=_ROOT)
    if expected and sha256(data).hexdigest() != expected:
        data = data.replace(b'\n', b'\r\n')
        if sha256(data).hexdigest() != expected:
            raise ValueError(f'Pinned P2E source differs from its receipt: {relative}.')
    path = target / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _offline_env(python, overlay):
    env = os.environ.copy()
    for key in ('PYTHONHOME', 'PYTHONUSERBASE', 'PYTHONSTARTUP'):
        env.pop(key, None)
    prefix = python.parent
    env.update(PYTHONPATH=os.pathsep.join(str(overlay / part) for part in ('code', 'research')),
               PYTHONNOUSERSITE='1', CONDA_PREFIX=str(prefix), OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', PATH=os.pathsep.join(map(str, (
                   prefix, prefix / 'Library/bin', prefix / 'DLLs', prefix / 'Scripts', env.get('PATH', '')))))
    return env


def _seat_bounds(cad, seat_region):
    if isinstance(seat_region, Mapping):
        ids = seat_region['face_ids']
        if 'id' in seat_region and tuple(ids) != tuple(cad.regions.get(seat_region['id'], ())):
            raise ValueError('Seat patch must be bound to the original CAD.')
    else:
        ids = cad.regions[seat_region] if isinstance(seat_region, str) else seat_region
    ids = np.asarray(ids)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu'
            or np.any(ids < 0) or np.any(ids >= len(cad.faces)) or len(np.unique(ids)) != len(ids)):
        raise ValueError('Seat region must name finite original CAD faces.')
    triangles = np.asarray(cad.vertices)[np.asarray(cad.faces)[ids]]
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if high[2] - low[2] > .003 or np.any(normals[:, 2] <= 0) or np.any(high[:2] <= low[:2]):
        raise ValueError('Unified v1 requires an upward, near-horizontal seat patch.')
    return low, high


def _component_boxes(cad, origin):
    """Keep axis-aligned box components without boxing empty composite space."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    vertices, inverse = np.unique(cad.vertices, axis=0, return_inverse=True)
    faces = inverse[np.asarray(cad.faces)]
    adjacency = coo_matrix((np.ones(faces.size), (faces.ravel(), np.roll(faces, 1, axis=1).ravel())),
                           shape=(len(vertices), len(vertices)))
    _, labels = connected_components(adjacency, directed=False)
    face_labels = labels[faces[:, 0]]
    for group in np.unique(face_labels):
        triangles = vertices[faces[face_labels == group]]
        low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
        extent = high - low
        on_boundary = np.all(np.isclose(triangles, low, atol=1e-6, rtol=0), axis=1) | np.all(
            np.isclose(triangles, high, atol=1e-6, rtol=0), axis=1)
        area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                      triangles[:, 2] - triangles[:, 0]), axis=1).sum() / 2
        box_area = 2 * (extent @ np.roll(extent, 1))
        if np.all(extent > 1e-6) and np.all(on_boundary.any(axis=1)) and np.isclose(area, box_area):
            yield dict(name=f'component_{group}', min=(low - origin).tolist(), max=(high - origin).tolist())


def _chair_binding(cad, seat_region, legacy_asset):
    low, high = _seat_bounds(cad, seat_region)
    center = (low + high) / 2
    ground = min(0., float(np.min(cad.vertices[:, 2])))
    if legacy_asset is None:
        origin = center
        start, end = low - origin, high - origin
        boxes = list(_component_boxes(cad, origin))
        if not any(np.allclose(box['max'][2], 0., atol=.003)
                   and np.allclose(box['min'][:2], start[:2], atol=.003)
                   and np.allclose(box['max'][:2], end[:2], atol=.003) for box in boxes):
            boxes.insert(0, dict(name='seat', min=[*start[:2].tolist(), -.02], max=[*end[:2].tolist(), 0.]))
        asset = dict(units='m', floor_z=float(ground - origin[2]),
                     seat_contact=dict(x=[float(start[0]), float(end[0])],
                                       y=[float(start[1]), float(end[1])], z=0.),
                     collision_boxes=boxes)
        return asset, origin, 'hard_chair', 'original_seat_proxy'

    asset = dict(legacy_asset) if isinstance(legacy_asset, Mapping) else _json(Path(legacy_asset))
    seat = asset['seat_contact']
    bounds = np.asarray([seat['x'], seat['y']], dtype=float)
    origin = center - np.r_[bounds.mean(axis=1), seat['z']]
    if (not np.allclose(np.diff(bounds).ravel(), high[:2] - low[:2], atol=.003, rtol=0)
            or not np.isclose(asset['floor_z'] + origin[2], ground, atol=.003, rtol=0)):
        raise ValueError('Legacy descriptor and CAD seat/floor disagree in the registered frame.')
    kind = ' '.join(str(asset.get(key, '')) for key in ('id', 'kind')).lower()
    bank = next((name for name in ('armchair', 'bench', 'bed') if name in kind),
                'armchair' if asset.get('armrests') else 'hard_chair')
    return asset, origin, bank, 'legacy_asset'


def _rotation_group(rotations, scores, *, minimum=1):
    from scipy.spatial.transform import Rotation

    distances = Rotation.from_matrix((rotations[:, None].transpose(0, 1, 3, 2)
                                      @ rotations[None]).reshape(-1, 3, 3)).magnitude()
    compatible = distances.reshape(len(scores), -1) <= np.deg2rad(50.)
    for count in range(len(scores), minimum - 1, -1):
        groups = [group for group in combinations(range(len(scores)), count)
                  if all(compatible[i, j] for i, j in combinations(group, 2))]
        if groups:
            return list(max(groups, key=lambda group: sum(scores[i] for i in group)))
    return []


def _fuse_pose(matrices, scores, anchor):
    from scipy.spatial.transform import Rotation

    pose = anchor.copy()
    withheld = []
    for joint in range(len(pose)):
        group = _rotation_group(matrices[:, joint], scores, minimum=2)
        if group:
            pose[joint] = Rotation.from_matrix(matrices[group, joint]).mean(weights=scores[group]).as_rotvec()
        else:
            withheld.append(joint)
    return pose, withheld


def _joints(rest, parents, rotations):
    points, compound = [rest[0]], [rotations[0]]
    for joint, parent in enumerate(parents, 1):
        points.append(points[parent] + compound[parent] @ (rest[joint] - rest[parent]))
        compound.append(compound[parent] @ rotations[joint])
    return np.asarray(points)[_PLACEMENT_JOINTS]


def _fit_translation(observations, joints, anchor):
    """Fit one CAD translation to multi-view metric rays and a weak anchor."""
    from scipy.optimize import least_squares

    for count in range(len(observations), 1, -1):
        candidates = []
        for views in combinations(observations, count):
            directions = np.stack([view['rays'][0] for view in views])
            angle = np.rad2deg(np.arccos(np.clip(np.abs(directions @ directions.T), 0., 1.))).max()
            if angle < 5.:
                continue
            centers = np.stack([view['center'] for view in views])
            rays = np.stack([view['rays'] for view in views])
            projector = np.eye(3) - rays[..., :, None] * rays[..., None, :]
            offsets = joints[None] - centers[:, None]
            weights = np.sqrt([view['score'] for view in views])[:, None, None]
            # Weight the measured pelvis ray more than rotations-derived joint rays.
            weights = weights * np.r_[3., np.ones(len(joints) - 1)][None, :, None]

            def residual(delta):
                error = projector @ (offsets + delta)[..., None]
                return np.r_[(weights * error[..., 0]).ravel(), .15 * (delta - anchor)]

            fit = least_squares(residual, anchor, loss='soft_l1', f_scale=.04)
            separation = joints[None] + fit.x - centers[:, None]
            distances = np.linalg.norm((projector @ separation[..., None])[..., 0], axis=2)
            depths = (separation * rays).sum(axis=2)
            if fit.success and np.all(depths > .05) and np.max(distances[:, 0]) <= .10:
                candidates.append((float(np.mean(distances[:, 0])), fit.x, dict(
                    views=[view['id'] for view in views], max_ray_angle_deg=float(angle),
                    pelvis_ray_residual_mm=(distances[:, 0] * 1000).tolist(),
                    joint_ray_rms_mm=float(np.sqrt(np.mean(distances ** 2)) * 1000))))
        if candidates:
            _, translation, notes = min(candidates, key=lambda item: item[0])
            return translation, dict(status='multiview_joint_fit', **notes)
    return anchor, dict(status='anchor_fallback', views=[], reason='insufficient_consistent_ray_geometry')


class RouteB:
    """Use one lazy Unified v1 CPU model and launch isolated P2E workers on demand."""

    def __init__(self, model_path, output_dir):
        self.model_path = Path(model_path).resolve()
        self.output_dir = Path(output_dir).resolve()
        self._unified = None
        self._model_sha = None
        self._archive = None
        self._predictions = None

    def _model_digest(self):
        if self._model_sha is None:
            self._model_sha = _digest(self.model_path)
        return self._model_sha

    def predict_chair(self, case_id, camera_rows, image_paths, cad, seat_region, *, legacy_asset=None):
        """Predict neutral native q/t from RGB and original-frame registered cameras."""
        from unified_v1 import UnifiedV1
        from unified_v1._core.contact_data import RegisteredTriplet, load_inputs
        from unified_v1.cad_contract import validate_cad
        from unified_v1.evidence_contract import evidence_digest, input_identity
        from unified_v1.frontend import Frontend
        from unified_v1.manifest import PACKAGE, verify_manifest

        rows = _cameras(camera_rows)
        images = _paths(image_paths, rows)
        asset, origin, bank, binding = _chair_binding(cad, seat_region, legacy_asset)
        validate_cad(asset)
        records = tuple({**{key: row[key] for key in ('id', 'width', 'height', 'K', 'R', 't', 'distortion')},
                         'image': f"images/{row['id']}.png"} for row in rows)
        world = np.eye(4)
        world[:3, 3] = origin
        triplet = RegisteredTriplet(self.output_dir, asset, tuple(row['id'] for row in rows), records,
                                    world, tuple(path.read_bytes() for path in images), bank)
        pixels, cameras = load_inputs(triplet)
        if self._unified is None:
            verify_manifest(smplx_path=self.model_path)
            model = UnifiedV1(smplx_path=self.model_path)
            model.frontend = Frontend(PACKAGE / 'assets', model.config['keypoint_confidence_min'])
            self._unified = model
        evidence, _ = self._unified.frontend.read(triplet)
        answer = self._unified.predict_tensors(pixels, cameras, asset, evidence)
        basis = _finite(self._unified.body.model_to_chair, (3, 3), 'model-to-chair basis')
        q = _finite(answer['pose'], (55, 3), 'Unified pose')
        t = _finite(answer['translation'], (3,), 'Unified translation') + basis.T @ origin
        return q.astype(np.float32), t.astype(np.float32), dict(
            case_id=case_id, status='ok', method='unified_v1', source_betas=[0.] * 10,
            cad_sha256=cad.sha256, binding=binding, proxy_origin_in_cad_m=origin.tolist(),
            input_identity=input_identity(triplet), evidence_sha256=evidence_digest(evidence))

    def _read_hmr(self, requests, predictions):
        payload = _json(predictions)
        source_sha = _digest(requests)
        runtime = payload['runtime']
        if (payload['schema'] != 'p2e-multihmr-views-v1' or payload['input_manifest_sha256'] != source_sha
                or runtime['source_manifest_sha256'] != source_sha or runtime['worker_sha256'] != _HMR_SHA
                or runtime['checkpoint_sha256'] != _CHECKPOINT_SHA or runtime['precision'] != 'fp32'
                or runtime['smplx_sha256'] != self._model_digest()):
            raise ValueError(f'Multi-HMR cache has a different manifest or runtime: {predictions}.')
        expected = {row['frame_id']: row for row in _json(requests)['frames']}
        result = {}
        for row in payload['rows']:
            key = row['frame_id']
            original = expected[key]
            _, exact = _frame_keys(row['rgb_sha256'], row['K'], row['bbox_xyxy'])
            if (key in result or key != exact or row['cache_key'] != key
                    or row['source_size'] != [original['width'], original['height']]
                    or any(row[field] != original[field] for field in ('rgb_sha256', 'K', 'bbox_xyxy'))):
                raise ValueError(f'Multi-HMR cache frame differs from its request: {key}.')
            result[key] = dict(row, prediction_file=str(predictions))
        if result.keys() != expected.keys():
            raise ValueError(f'Incomplete Multi-HMR batch: {predictions}.')
        return result

    def _archived_hmr(self):
        manifest = _P2E / 'bench/corpus/manifest.json'
        predictions = _P2E / 'multihmr/predictions.json'
        if not manifest.is_file() or not predictions.is_file():
            return {}, {}
        if _digest(manifest) != _MANIFEST_SHA or _digest(predictions) != _ARCHIVED_PREDICTIONS_SHA:
            raise ValueError('Archived P2E RGB manifest or predictions differ from the frozen receipt.')
        archived_runtime = _json(predictions)['runtime']
        if archived_runtime['smplx_sha256'] != self._model_digest():
            return {}, {}
        cache = self._read_hmr(manifest, predictions)
        boxes = {}
        for row in cache.values():
            identity, key = _frame_keys(row['rgb_sha256'], row['K'], row['bbox_xyxy'])
            boxes.setdefault(identity, set()).add(key)
        return cache, {identity: cache[next(iter(keys))]['bbox_xyxy'] for identity, keys in boxes.items()
                       if len(keys) == 1}

    def _local_hmr(self):
        result = {}
        for folder in sorted((self.output_dir / 'multihmr').glob('run-*')):
            try:
                result.update(self._read_hmr(folder / 'requests.json', folder / 'predictions.json'))
            except (OSError, ValueError, KeyError, TypeError):
                # A failed, interrupted or foreign batch is not an inference hit.
                continue
        return result

    def _new_output(self, name):
        root = self.output_dir / name
        if root.resolve().is_relative_to(_P2E):
            raise ValueError('The P2E audit directory is read-only.')
        root.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix='run-', dir=root))

    def _produce_hmr(self, requests):
        folder = self._new_output('multihmr')
        worker = _stage(folder, f'research/interaction_generation/{_HMR_WORKER}', _HMR_SHA)
        manifest, output = folder / 'requests.json', folder / 'predictions.json'
        _write_json(manifest, dict(frames=list(requests.values())))
        python = _CONDA / 'azimuth-multihmr/python.exe'
        command = [str(python), '-B', '-s', str(worker), '--requests', str(manifest), '--output', str(output),
                   '--assets', str(_ASSETS), '--smplx', str(self.model_path), '--precision', 'fp32']
        result = subprocess.run(command, cwd=folder, env=_offline_env(python, folder),
                                capture_output=True, encoding='utf-8', errors='replace', timeout=600)
        (folder / 'worker.log').write_text(result.stdout + result.stderr, encoding='utf-8')
        if result.returncode:
            raise RuntimeError(f'Offline Multi-HMR failed (exit {result.returncode}). See {folder / "worker.log"}.')
        return self._read_hmr(manifest, output)

    def run_multihmr(self, rows):
        """Return {case_id: {view_id: prediction}}, deduplicated by RGB/K/box SHA-256."""
        if self._archive is None:
            self._archive, self._historical_boxes = self._archived_hmr()
        if self._predictions is None:
            self._predictions = self._local_hmr()
        requests, cases = {}, {}
        for case_id, camera_rows, image_paths in rows:
            if case_id in cases:
                raise ValueError(f'Duplicate Multi-HMR case ID: {case_id}.')
            cameras = _cameras(camera_rows)
            paths = _paths(image_paths, cameras)
            cases[case_id] = {}
            for camera, path in zip(cameras, paths, strict=True):
                sha = _digest(path)
                rgb_k, _ = _frame_keys(sha, camera['K'], None)
                box = camera.get('bbox_xyxy', self._historical_boxes.get(rgb_k))
                if box is not None:
                    box = _finite(box, (4,), 'person bbox').astype(np.float32).tolist()
                    if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                        raise ValueError('Person bbox must have positive extent in float32 pixels.')
                _, key = _frame_keys(sha, camera['K'], box)
                cases[case_id][camera['id']] = key
                cached = self._archive.get(key) or self._predictions.get(key) or requests.get(key)
                if cached is None:
                    requests[key] = dict(frame_id=key, rgb_path=str(path), rgb_sha256=sha, K=camera['K'],
                                         width=camera['width'], height=camera['height'], bbox_xyxy=box)
                    continue
                size = cached.get('source_size', [cached.get('width'), cached.get('height')])
                if size != [camera['width'], camera['height']]:
                    raise ValueError(f'RGB dimensions conflict for {case_id}/{camera["id"]}.')
        if requests:
            self._predictions.update(self._produce_hmr(requests))
        return {case: {view: dict((self._archive if key in self._archive else self._predictions)[key],
                                  cache_source='p2e_archive' if key in self._archive else
                                  'fresh_worker' if key in requests else 'route_b_cache')
                       for view, key in views.items()} for case, views in cases.items()}

    def predict_hmr(self, case_id, camera_rows, image_paths, source_body, anchor_pose):
        """Return neutral q/t, fitting translation from compatible multi-view joint rays.

        anchor_pose is a native (q, t) pair in the original CAD frame, such as
        the first two values returned by predict_chair. The fit uses a weak
        translation prior and explicitly reports any fallback to the anchor.
        """
        from scipy.spatial.transform import Rotation

        cameras = _cameras(camera_rows)
        predictions = self.run_multihmr([(case_id, cameras, image_paths)])[case_id]
        anchor_q, anchor_t = anchor_pose[:2]
        anchor_q = _finite(anchor_q, (55, 3), 'anchor pose')
        anchor_t = _finite(anchor_t, (3,), 'anchor translation')
        info = dict(case_id=case_id, method='multi_hmr_672_s', source_betas=[0.] * 10,
                    views={name: {field: row.get(field) for field in ('status', 'frame_id', 'cache_source',
                            'prediction_file', 'score')} for name, row in predictions.items()})
        views = [(camera, predictions[camera['id']]) for camera in cameras
                 if predictions.get(camera['id'], {}).get('status') == 'ok']
        if len(views) < 2:
            return anchor_q.astype(np.float32), anchor_t.astype(np.float32), dict(
                info, status='anchor_fallback', orientation_views=[], translation=dict(
                    status='anchor_fallback', views=[], reason='fewer_than_two_hmr_views'))
        if np.any(_finite(getattr(source_body, 'betas', np.zeros(10)), (10,), 'source betas')):
            raise ValueError('Route B source body must use neutral betas.')
        basis = _finite(source_body.model_to_chair, (3, 3), 'model-to-chair basis')
        rest = _finite(source_body.rest_joints, (55, 3), 'neutral rest joints')
        parents = source_body.parents
        observed, native, scores = [], [], []
        for camera, row in views:
            rotation, offset = np.asarray(camera['R']), np.asarray(camera['t'])
            rotvec = _finite(row['axis_angle'], (53, 3), 'camera axis-angle')
            pose = np.vstack((rotvec[:22], rotvec[52], np.zeros((2, 3)), rotvec[22:52]))
            local = Rotation.from_rotvec(pose).as_matrix()
            pelvis = _finite(row['root_translation_camera_m'], (3,), 'camera pelvis')
            score = float(row['score'])
            points = _joints(rest, parents, local)
            points += pelvis - points[0]
            if np.min(points[:, 2]) <= .05 or not 0. < score <= 1.:
                continue
            rays = points @ rotation
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            local[0] = basis.T @ rotation.T @ local[0]
            native.append(local)
            scores.append(score)
            observed.append(dict(id=camera['id'], center=-rotation.T @ offset, rays=rays, score=score))
        group = _rotation_group(np.stack(native)[:, 0], scores, minimum=2) if len(native) >= 2 else []
        if not group:
            return anchor_q.astype(np.float32), anchor_t.astype(np.float32), dict(
                info, status='anchor_fallback', orientation_views=[], translation=dict(
                    status='anchor_fallback', views=[], reason='no_compatible_hmr_root_group'))
        matrices, confidence = np.stack(native)[group], np.asarray(scores)[group]
        selected = [observed[i] for i in group]
        while True:
            q, withheld = _fuse_pose(matrices, confidence, anchor_q)
            joints = _joints(rest, parents, Rotation.from_rotvec(q).as_matrix()) @ basis.T
            displacement, translation = _fit_translation(selected, joints, basis @ anchor_t)
            kept = [i for i, view in enumerate(selected) if view['id'] in translation['views']]
            if not kept or len(kept) == len(selected):
                break
            selected = [selected[i] for i in kept]
            matrices, confidence = matrices[kept], confidence[kept]
        if translation['status'] == 'anchor_fallback':
            q = anchor_q
        return q.astype(np.float32), (basis.T @ displacement).astype(np.float32), dict(
            info, status='ok' if translation['status'] == 'multiview_joint_fit' else 'anchor_fallback',
            orientation_views=[view['id'] for view in selected], anchor_joint_rows=withheld,
            translation=translation)

    def fit_vposer(self, q, t, camera_rows, raw, *, anchored=False, use_distal=True, prior_weight=None):
        """Explicitly run the isolated P2E VPoser fit with frozen DWPose rows and neutral shape."""
        lock_path = _P2E / 'vposer/runtime.lock.json'
        if _digest(lock_path) != _VPOSER_LOCK_SHA:
            raise ValueError('The P2E VPoser runtime lock differs from the frozen receipt.')
        lock = _json(lock_path)
        weight = float(lock['prior_weight'] if prior_weight is None else prior_weight)
        if weight not in (0., float(lock['prior_weight'])):
            raise ValueError('Use the locked VPoser weight or the zero-weight control.')
        cameras = _cameras(camera_rows)
        q = _finite(q, (55, 3), 'native pose').astype(np.float32)
        t = _finite(t, (3,), 'native translation').astype(np.float32)
        detections = {}
        for camera in cameras:
            view = camera['id']
            data = raw[view]
            detections[view] = None if data is None else [
                _finite(value, shape, f'{view} DWPose row').tolist()
                for value, shape in zip(data, ((133, 2), (133,), (4,)), strict=True)]
        folder = self._new_output('vposer')
        source_hashes = {}
        for name, expected in lock['source_sha256'].items():
            parts = Path(name).parts
            relative = Path(*parts[-3:]).as_posix()
            if relative.endswith('/pretrained_vposer.py'):
                continue  # Route B sends the worker's JSON directly.
            staged = _stage(folder, relative, expected)
            source_hashes[str(staged)] = expected
        _stage(folder, 'code/azimuth/__init__.py')
        lock['source_sha256'] = source_hashes
        runtime = folder / 'runtime.lock.json'
        _write_json(runtime, lock)
        request = dict(operation='fit', model_path=str(self.model_path), q=q.tolist(), t=t.tolist(),
                       betas=[0.] * 10, cameras=[{key: row[key] for key in ('id', 'width', 'height', 'K', 'R', 't',
                                                                          'distortion')} for row in cameras],
                       raw=detections, anchored=anchored, use_distal=use_distal, prior_weight=weight)
        python = Path(lock['python'])
        result = subprocess.run([str(python), '-B', '-s', '-m', 'interaction_generation.p2e_vposer_worker',
                                 str(runtime)], input=json.dumps(request, allow_nan=False), cwd=folder,
                                env=_offline_env(python, folder), capture_output=True, encoding='utf-8',
                                errors='replace', timeout=180)
        if result.returncode:
            raise RuntimeError(f'Offline VPoser failed (exit {result.returncode}): {result.stderr.strip()}')
        answer = json.loads(result.stdout)
        pose = _finite(answer['q'], (55, 3), 'VPoser pose').astype(np.float32)
        if not np.array_equal(pose[22:], q[22:]):
            raise ValueError('VPoser changed the fixed jaw, eye or finger rotations.')
        return pose, _finite(answer['t'], (3,), 'VPoser translation').astype(np.float32), answer['diagnostics']
