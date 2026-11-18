"""Frozen RGB initializer versus image, collision and gated-contact refinement."""
import argparse
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import numpy as np
import torch

from azimuth.body import BodyModel, JOINT_INDEX, load_pose, save_pose
from azimuth.case import load_cameras, read_json
from azimuth.collision import ChairConstraints, _body_regions, assess_mesh
from azimuth.detect import JOINT_NAMES, LANDMARK_INDICES, detect_case
from azimuth.fit import FittingInputs, optimize
from azimuth.head import HEAD_LANDMARK_INDICES, head_direction_error_deg
from azimuth.pose_evidence import HeadTargets
from azimuth.reconstruct import triangulate_observations
from azimuth.training.pose_data import load_example
from azimuth.training.pose_train import checkpoint_image_size, predict_example, read_checkpoint
from azimuth.training.train_views import atomic_json
from azimuth.training.view_manifest import safe_id

VARIANTS = ('raw', 'image_only', 'collision', 'contact')
PROTOCOL = {'format_version': 2, 'contact_gate_m': .03, 'min_visibility': .5,
            'optimization': 'existing fit.optimize schedule and weights',
            'refinement_failure': 'raw fallback, included in all-case mean',
            'head': 'existing landmarks; at least4 observations of2 distinct points',
            'threads': 4, 'network_updates': 0}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require_identity(expected, actual):
    if expected != actual:
        raise ValueError('Experiment identity changed; use a new output directory')


def verify_files(root, hashes):
    root = Path(root).resolve()
    for relative, expected in hashes.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
            raise ValueError(f'Artifact changed or leaves root: {relative}')


def ensure_positive_depth(cameras, points):
    points = np.asarray(points)
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite projected geometry')
    for camera in cameras:
        depths = points @ camera.R[2] + camera.t[2]
        if (depths <= 0).any():
            raise ValueError(f'Geometry is behind input camera {camera.id}')


def validate_plan(plan):
    if not plan['pose_ids'] or len(set(plan['pose_ids'])) != len(plan['pose_ids']):
        raise ValueError('Expected distinct poses')
    if not all(safe_id(name) for name in plan['pose_ids']):
        raise ValueError('Unsafe pose identifier')
    previous = set()
    for role in ('validation', 'assessment', 'regression'):
        group = plan[role]; ids = set(group['camera_ids'])
        if (not ids or len(ids) != len(group['camera_ids']) or previous & ids
                or not all(safe_id(c) for c in ids)):
            raise ValueError('Camera roles must be disjoint, safe and unique')
        triples = group['triplets']
        if (not triples or any(len(t) != 3 or len(set(t)) != 3 or not set(t) <= ids for t in triples)
                or set(c for t in triples for c in t) != ids):
            raise ValueError('Triples must cover the declared camera IDs')
        previous |= ids


def joint_metrics(predicted, actual):
    indices = [JOINT_INDEX[name] for name in (*JOINT_NAMES, 'pelvis')]
    errors = 1000 * np.linalg.norm(np.asarray(predicted)[indices] - np.asarray(actual)[indices], axis=1)
    if not np.isfinite(errors).all():
        raise ValueError('Nonfinite joint metrics')
    return {'mean_13_joint_mm': float(errors.mean()), 'mean_12_limb_mm': float(errors[:-1].mean()),
            'pelvis_error_mm': float(errors[-1]),
            'joint_error_by_name_mm': dict(zip((*JOINT_NAMES, 'pelvis'), errors.tolist()))}


def contact_gate(vertices, joints, chair, template, triangulated, threshold=.03):
    vertices = np.asarray(vertices); joints = np.asarray(joints)
    seat = chair['seat_contact']; floor = chair['floor_z']; result = {}
    for side, regions in _body_regions(template).items():
        points = vertices[regions['seat']]
        in_seat = ((points[:, 0] >= seat['x'][0]) & (points[:, 0] <= seat['x'][1])
                   & (points[:, 1] >= seat['y'][0]) & (points[:, 1] <= seat['y'][1]))
        result[side] = {'seat': bool(in_seat.any() and np.abs(points[in_seat, 2] - seat['z']).min() <= threshold)}
        observed = triangulated.get(f'{side}_ankle', {})
        valid = (observed.get('status') == 'observed' and len(observed.get('support', [])) >= 2
                 and observed.get('point_m') is not None and np.isfinite(observed['point_m']).all())
        for region in ('heel', 'forefoot'):
            minimum = float(vertices[regions[region], 2].min())
            offset = float(joints[JOINT_INDEX[f'{side}_ankle'], 2] - minimum)
            result[side][region] = bool(abs(minimum - floor) <= threshold and valid
                and abs(observed['point_m'][2] - offset - floor) <= threshold)
    return result


class GatedContacts(ChairConstraints):
    """Retain collision/ground terms; freeze conservative per-region contact gates."""
    def __init__(self, chair, template, gates):
        super().__init__(chair, template)
        self.gates = json.loads(json.dumps(gates))

    def losses(self, vertices):
        original = super().losses(vertices)
        constants = self._constants(vertices); contact = []; floor = []
        for side, regions in constants['regions'].items():
            points = vertices.index_select(0, regions['seat'])
            miss = (constants['seat_min'] - points[:, :2]).relu() + (points[:, :2] - constants['seat_max']).relu()
            dist2 = miss.square().sum(1) + (points[:, 2] - self.seat_z - .0005).square()
            contact.append(torch.topk(dist2, min(3, len(dist2)), largest=False).values.mean()
                           * float(self.gates[side]['seat']))
            for region in ('heel', 'forefoot'):
                minimum = vertices.index_select(0, regions[region])[:, 2].amin()
                floor.append((minimum - self.floor_z - .0005).square() * float(self.gates[side][region]))
        return {**original, 'contact': torch.stack(contact).mean(), 'floor': torch.stack(floor).mean()}


def aggregate_rows(rows):
    def means(selected):
        keys = sorted({key for r in selected for key, value in r['metrics'].items()
                       if isinstance(value, (int, float)) and not isinstance(value, bool)})
        return {key: float(np.mean([r['metrics'][key] for r in selected
                                   if isinstance(r['metrics'].get(key), (int, float))])) for key in keys}
    successful = [r for r in rows if r['status'] == 'ok']
    keys = sorted({key for r in rows for key,value in r['metrics'].items()
                   if value is None or isinstance(value,(int,float))})
    return {'planned_count': len(rows), 'success_count': len(successful),
            'fallback_count': len(rows) - len(successful),
            'all_case_mean': means(rows), 'successful_mean': means(successful),
            'failed_case_ids': [r['case_id'] for r in rows if r['status'] != 'ok'],
            'metric_available_counts': {k: sum(isinstance(r['metrics'].get(k),(int,float)) for r in rows) for k in keys},
            'mean_seconds': float(np.mean([r.get('seconds',0) for r in rows])) if rows else None}


def prepare_case(dataset, destination, pose, ids, table):
    (destination / 'images').mkdir(parents=True, exist_ok=True)
    for camera in ids:
        source = dataset / 'views' / pose / f'{camera}.png'
        target = destination / 'images' / f'{camera}.png'
        if not target.exists():
            shutil.copy2(source, target)
        if digest(target) != digest(source):
            raise ValueError('Cached input differs from source')
    atomic_json(destination / 'cameras.json', [table[c] for c in ids])


def fit_targets(cameras, detections):
    body_views = {c.id: {n: detections['views'][c.id][n] for n in JOINT_NAMES} for c in cameras}
    observations = {**detections, 'views': body_views}
    triangulated = triangulate_observations(cameras, observations)
    targets = FittingInputs.from_observations(cameras, observations, triangulated, JOINT_INDEX)
    head_views = {c.id: {n: detections['views'][c.id][n] for n in HEAD_LANDMARK_INDICES} for c in cameras}
    seen = [n for view in head_views.values() for n, item in view.items() if item['valid']]
    head = HeadTargets(cameras, {'views': head_views}) if len(seen) >= 4 and len(set(seen)) >= 2 else None
    return targets, triangulated, head


def mesh(body, pose):
    with torch.no_grad():
        vertices, joints = body(*pose)
    if not torch.isfinite(vertices).all() or not torch.isfinite(joints).all():
        raise ValueError('Nonfinite body output')
    return vertices.numpy(), joints.numpy()


def export(body, pose, destination, cameras=None):
    destination.mkdir(parents=True, exist_ok=True)
    vertices, joints = mesh(body, pose)
    if cameras is not None:
        ensure_positive_depth(cameras, np.concatenate((vertices,joints)))
    save_pose(destination / 'pose.npz', pose[0].detach().numpy(), pose[1].detach().numpy())
    np.savez_compressed(destination / 'mesh.npz', vertices=vertices, faces=body.faces, joints_m=joints)
    return vertices, joints


def metrics(body, chair, cameras, predicted, reference, targets):
    vertices, joints = predicted; actual_vertices, actual_joints = reference
    result = joint_metrics(joints, actual_joints)
    result['mesh_mpvpe_mm'] = float(1000 * np.linalg.norm(vertices - actual_vertices, axis=1).mean())
    result['head_direction_error_deg'] = float(head_direction_error_deg(vertices, actual_vertices))
    projections = []
    for camera in cameras:
        for name in JOINT_NAMES:
            index = JOINT_INDEX[name]
            p, d = camera.project(joints[index]); a, ad = camera.project(actual_joints[index])
            if min(d, ad) > 0:
                projections.append(float(np.linalg.norm(p - a)))
    result['reference_reprojection_px'] = float(np.mean(projections)) if projections else None
    result['reference_reprojection_count'] = len(projections)
    result['detector_reprojection_px'] = None
    if targets is not None:
        with torch.no_grad():
            residual, _ = targets.residuals(torch.as_tensor(joints))
        result['detector_reprojection_px'] = float(torch.linalg.vector_norm(residual, dim=-1).mean())
    contact = assess_mesh(vertices, body.faces, chair, body.template)
    result.update(ground_penetration_mm=contact['ground_penetration_mm'],
                  chair_penetration_mm=contact['maximum_sampled_penetration_mm'],
                  chair_intersecting_triangles=sum(contact['intersecting_triangles_by_component'].values()),
                  enclosed_chair_components_count=len(contact['components_enclosed_by_human_mesh']),
                  contact=contact)
    return result


def process_case(project, dataset, output, pose_id, triplet_index, ids, table, model, checkpoint, body, chair, manifest):
    case_id = f'{pose_id}__{triplet_index:02d}'
    directory = output / case_id
    if (directory / 'result.json').is_file():
        cached = read_json(directory / 'result.json')
        if cached['pose_id'] != pose_id or cached['camera_ids'] != ids or cached['case_id'] != case_id:
            raise ValueError('Cached case identifiers changed')
        verify_files(directory, cached['artifact_hashes'])
        return cached
    start = perf_counter(); inputs = directory / 'input'
    prepare_case(dataset, inputs, pose_id, ids, table)
    cameras = load_cameras(inputs)
    initial = predict_example(load_example(inputs, image_size=checkpoint_image_size(checkpoint)), model, checkpoint)
    initial = tuple(p.detach().clone() for p in initial)
    meshes = {'raw': export(body, initial, directory / 'raw', cameras)}
    result = {'case_id': case_id, 'pose_id': pose_id, 'camera_ids': ids, 'variants': {
        'raw': {'status': 'ok', 'seconds': perf_counter() - start}}}
    targets = head = None; triangulated = {}; detection_error = None
    try:
        detection_path = directory / 'observations.json'
        if detection_path.is_file():
            detections = read_json(detection_path)
        else:
            detections = detect_case(inputs, project / 'model/pose_landmarker_lite.task',
                                     landmark_indices={**LANDMARK_INDICES, **HEAD_LANDMARK_INDICES})
            atomic_json(detection_path, detections)
        targets, triangulated, head = fit_targets(cameras, detections)
        atomic_json(directory / 'triangulated.json', triangulated)
    except (ValueError, RuntimeError) as error:
        detection_error = f'{type(error).__name__}: {error}'
    gates = contact_gate(*meshes['raw'], chair, body.template, triangulated)
    result.update(detection_error=detection_error, contact_gates=gates,
                  head_used=head is not None,
                  fitting_observations=0 if targets is None else len(targets.weights))
    constraints = ChairConstraints(chair, body.template)
    gated = GatedContacts(chair, body.template, gates)
    for mode in VARIANTS[1:]:
        start = perf_counter(); status = 'ok'; error = None
        try:
            if targets is None:
                raise ValueError(detection_error or 'No fitting observations')
            fitted = optimize(body, targets, *[p.clone() for p in initial],
                              gated if mode == 'contact' else constraints, mode, head=head)
            meshes[mode] = export(body, fitted, directory / mode, cameras)
        except (ValueError, RuntimeError) as failure:
            status = 'fallback'; error = f'{type(failure).__name__}: {failure}'
            meshes[mode] = export(body, initial, directory / mode, cameras)
        result['variants'][mode] = {'status': status, 'error': error, 'seconds': perf_counter() - start}
    # All inference and all four output poses precede any reference-label read.
    label_path = (project / manifest['pose_files'][pose_id]['label']).resolve()
    if not label_path.is_relative_to(project.resolve()):
        raise ValueError('Label path leaves project')
    reference = mesh(body, tuple(torch.from_numpy(p) for p in load_pose(label_path)))
    for mode in VARIANTS:
        row = result['variants'][mode]
        row['metrics'] = metrics(body, chair, cameras, meshes[mode], reference, targets)
        atomic_json(directory / mode / 'metrics.json', row)
    result['reference_contact'] = assess_mesh(reference[0], body.faces, chair, body.template)
    result['artifact_hashes'] = {str(p.relative_to(directory)).replace('\\','/'):digest(p)
                               for p in directory.rglob('*') if p.is_file() and p.name != 'result.json'}
    atomic_json(directory / 'result.json', result)
    return result


def summarize(results):
    summary = {mode: aggregate_rows([{'case_id': row['case_id'], **row['variants'][mode]} for row in results])
               for mode in VARIANTS}
    for mode in VARIANTS:
        summary[mode]['by_pose'] = {
            pose: aggregate_rows([{'case_id': r['case_id'], **r['variants'][mode]}
                                  for r in results if r['pose_id'] == pose])
            for pose in sorted({r['pose_id'] for r in results})}
        summary[mode]['cases_better_than_raw_13_joint'] = sum(
            r['variants'][mode]['metrics']['mean_13_joint_mm'] < r['variants']['raw']['metrics']['mean_13_joint_mm']
            for r in results)
        summary[mode]['paired_mean_delta_vs_raw'] = {
            key:float(np.mean([r['variants'][mode]['metrics'][key] - r['variants']['raw']['metrics'][key]
                               for r in results])) for key in ('mean_13_joint_mm','mesh_mpvpe_mm',
                                                               'ground_penetration_mm','chair_penetration_mm')}
    return summary


def run(args):
    torch.set_num_threads(4)
    project = args.project.resolve(); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    dataset = project / 'data/training/multiview_poses_v1'
    plan = read_json(args.plan); validate_plan(plan)
    for source in plan['provenance']['source_files'].values():
        if digest(project / source['path']) != source['sha256']:
            raise ValueError(f"Source changed: {source['path']}")
    for relative, expected in plan['provenance']['image_sha256'].items():
        if digest(project / relative) != expected:
            raise ValueError(f'Image changed: {relative}')
    verify_files(project, plan['provenance']['pose_label_hashes'])
    verify_files(project, plan['provenance']['geometry_source_hashes'])
    weights = project / plan['provenance']['source_files']['weights']['path']
    import mediapipe
    identity = {'plan_sha256': digest(args.plan), 'weights_sha256': digest(weights),
                'module_sha256': digest(Path(__file__)), 'protocol': PROTOCOL,
                'source_code_sha256': {str(p.relative_to(project)).replace('\\','/'):digest(p)
                   for p in sorted((project/'code/azimuth').rglob('*.py')) if p.name != 'refinement_study.py'},
                'dependencies': {name: importlib.metadata.version(name) for name in ('torch','numpy','Pillow','mediapipe')}}
    identity_path = output / 'identity.json'
    if identity_path.exists(): require_identity(read_json(identity_path), identity)
    else: atomic_json(identity_path, identity)
    if args.role != 'validation':
        lock = read_json(output / 'validation_lock.json')
        require_identity(lock['identity'], identity)
        if lock['validation_summary_sha256'] != digest(output / 'validation/summary.json'):
            raise ValueError('Validation summary changed after lock')
    model, checkpoint = read_checkpoint(weights)
    if checkpoint['epoch'] != 4600 or checkpoint['camera_only']:
        raise ValueError('Expected the validation-selected direct RGB model at4600')
    body = BodyModel(project / 'model/smplx/SMPLX_NEUTRAL.npz')
    chair = read_json(project / 'model/chair.json')
    manifest = read_json(dataset / 'manifest.json')
    table = {r['id']: r for r in read_json(dataset / 'cameras.json')}
    rows = []; role_output = output / args.role
    for index, ids in enumerate(plan[args.role]['triplets']):
        for pose in plan['pose_ids']:
            row = process_case(project, dataset, role_output, pose, index, ids, table, model, checkpoint, body, chair, manifest)
            rows.append(row)
            print(args.role, len(rows), row['case_id'],
                  {m: round(row['variants'][m]['metrics']['mean_13_joint_mm'], 2) for m in VARIANTS}, flush=True)
    report = {'complete': True, 'role': args.role, 'case_count': len(rows), 'identity': identity,
              'aggregates': summarize(rows), 'cases': rows}
    atomic_json(role_output / 'summary.json', report)
    if args.role == 'validation':
        atomic_json(output / 'validation_lock.json', {'identity': identity,
            'validation_summary_sha256': digest(role_output / 'summary.json'),
            'decision': 'Keep all four predeclared variants unchanged for assessment; no automatic promotion.'})
    print('COMPLETE', args.role, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--role', choices=('validation','assessment','regression'), required=True)
    parser.add_argument('--extra-deps', type=Path)
    args = parser.parse_args()
    if args.extra_deps: sys.path.append(str(args.extra_deps.resolve()))
    run(args)


if __name__ == '__main__': main()
