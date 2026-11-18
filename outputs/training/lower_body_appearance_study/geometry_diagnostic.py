"""Audit frozen seated-lift geometry using predicted and projected landmarks."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


STUDY = Path(__file__).resolve().parent
PROJECT = STUDY.parents[2]
PREVIOUS = STUDY.parent / 'lower_body_lift_study'
sys.path[:0] = [str(PROJECT / 'code'), str(PREVIOUS)]

import lift_study as s
from azimuth.training.geometry_labels import _box_occlusion


NAMES = ['left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'left_foot', 'right_foot',
         'left_heel', 'left_forefoot', 'right_heel', 'right_forefoot']
TARGET_LEGS = (0, 1, 0, 1, 0, 1, 0, 0, 1, 1)


def read_json(file):
    return json.loads(file.read_text(encoding='utf-8'))


def verify(directory, hashes):
    for path, expected in hashes.items():
        if s.digest(directory / path) != expected:
            raise ValueError(f'Frozen diagnostic input changed: {directory / path}')


def reference_points(path, foot_indices, floor):
    with np.load(path) as mesh:
        vertices = mesh['vertices']
        regions = [vertices[ids] for ids in foot_indices]
        stations = [region[np.argsort(region[:, 2])[:6]].mean(0) for region in regions]
        xyz = np.concatenate((mesh['joints_m'][list(s.JOINTS)], stations))
        soles = np.array([region[:, 2].min() - floor for region in regions])
    return torch.as_tensor(xyz), torch.as_tensor(soles.reshape(2, 2).min(1)), vertices


def clear_to_leg(origin, target, triangles, part_weights):
    """Treat an early surface from another limb or the torso as an occluder."""
    vector = target - origin
    length = np.linalg.norm(vector)
    if length <= .005:
        return True
    ray = vector / length
    a, b, c = triangles.transpose(1, 0, 2)
    first_edge, second_edge = b - a, c - a
    cross = np.cross(ray, second_edge)
    determinant = np.einsum('ij,ij->i', first_edge, cross)
    valid = np.abs(determinant) > 1e-10
    scale = np.divide(1., determinant, out=np.zeros_like(determinant), where=valid)
    offset = origin - a
    u = np.einsum('ij,ij->i', offset, cross) * scale
    transverse = np.cross(offset, first_edge)
    v = np.einsum('j,ij->i', ray, transverse) * scale
    distance = np.einsum('ij,ij->i', second_edge, transverse) * scale
    hits = valid & (u >= 0.) & (v >= 0.) & (u + v <= 1.) & (distance > 0.) & (distance < length - .005)
    if not hits.any():
        return True
    nearest = np.where(hits, distance, np.inf).argmin()
    return bool(part_weights[nearest] >= .5)


def measure_case(views, mesh, context, holdout):
    records = read_json(views / 'cameras.json')
    records = [camera for camera in records if not holdout or camera['split'] == 'holdout']
    if len(records) != 3:
        raise ValueError(f'Expected three views: {views}')
    full, cropped, cameras, crop_cameras = (x[None] for x in s.observations(views, records))
    true, height, vertices = reference_points(mesh, context['foot_indices'], context['chair']['floor_z'])
    true = true[None].float()
    uv_raw, raw_depth = s.project_joints(true, cameras)
    uv_true, depth = s.project_joints(true, crop_cameras)
    source_frame = (raw_depth > .01) & ((uv_raw >= 0) & (uv_raw < 1)).all(-1)
    framed = (depth > .01) & ((uv_true >= 0) & (uv_true < 1)).all(-1)
    rotations = crop_cameras[..., :9].unflatten(-1, (3, 3))
    origins = -torch.einsum('bvji,bvj->bvi', rotations, crop_cameras[..., 9:12])[:, :, None]
    chair_clear = framed & ~_box_occlusion(origins, true[:, None] - origins, context['boxes'])
    triangles = vertices[context['faces']]
    leg_clear = chair_clear.clone()
    for v, point in chair_clear[0].nonzero().tolist():
        leg_clear[0, v, point] = clear_to_leg(origins[0, v, 0].numpy(), true[0, point].numpy(), triangles,
                                               context['face_leg_weights'][:, TARGET_LEGS[point]])
    uv_pred, confidence = s.infer_landmarks(context['lower'], s.normalize(cropped))
    usable = (confidence >= .20) & ((uv_pred >= 0) & (uv_pred < 1)).all(-1)
    bounds = [s.crop_for_camera(camera) for camera in records]
    sizes = torch.tensor([[r-l, b-t] for l, t, r, b in bounds])[None, :, None]
    pixels = ((uv_pred - uv_true) * sizes).norm(dim=-1)
    arm_uv, arm_conf = s.infer_landmarks(context['upper'], s.normalize(full))
    arm = context['base'].evidence(arm_uv, arm_conf, cameras)['features'].flatten(1)
    label = 0 if height.max().item() <= .005 else height.argmax().item() + 1

    def variant(uv, weights):
        points, solved = s.triangulate_joints(uv, crop_cameras, weights.square())
        leg, ankle, good = s.lower_geometry(uv, weights, crop_cameras, context['prior'])
        logits, estimate = context['head'](arm, leg)
        height_mm = estimate[0].clamp(0, 2) * s.HEIGHT_SCALE * 1000
        return {
            'triangulated_errors_mm': [float(err) if valid else None for err, valid in
                                       zip((points - true)[0].norm(dim=-1) * 1000, solved[0])],
            'reliable_ankle_errors_mm': [float(err) if valid else None for err, valid in
                                         zip((ankle - true[:, 2:4])[0].norm(dim=-1) * 1000, good[0])],
            'state': s.STATES[logits.argmax(1).item()],
            'height_estimate_mm': height_mm.tolist(),
        }

    return {
        'state': s.STATES[label], 'true_heights_mm': (height * 1000).tolist(),
        'views': [{'id': r['id'], 'source_frame': source_frame[0, v].tolist(),
                   'model_frame': framed[0, v].tolist(), 'chair_clear': chair_clear[0, v].tolist(),
                   'leg_clear': leg_clear[0, v].tolist(),
                   'model_usable': usable[0, v].tolist(),
                   'error_px': [float(err) if flag else None for err, flag in zip(pixels[0, v], framed[0, v])]}
                  for v, r in enumerate(records)],
        'frozen_model': variant(uv_pred, confidence * usable),
        'oracle_in_frame': variant(uv_true, framed.float()),
        'oracle_chair_clear': variant(uv_true, chair_clear.float()),
        'oracle_leg_clear': variant(uv_true, leg_clear.float()),
    }


def summarize(cases):
    views = [view for case in cases.values() for view in case['views']]
    totals = {name: sum(sum(v[name][6:]) for v in views)
              for name in ('source_frame', 'model_frame', 'chair_clear', 'leg_clear', 'model_usable')}
    totals['possible_foot_projections'] = 4 * len(views)
    for name, offset in (('all', 0), ('sole', 6)):
        errors = [value for v in views for value in v['error_px'][offset:] if value is not None]
        totals[f'{name}_mean_2d_error_px'] = float(np.mean(errors)) if errors else None
    results = {}
    for variant in ('frozen_model', 'oracle_in_frame', 'oracle_chair_clear', 'oracle_leg_clear'):
        rows = [case[variant] for case in cases.values()]
        all_3d = [e for row in rows for e in row['triangulated_errors_mm'] if e is not None]
        ankle = [e for row in rows for e in row['reliable_ankle_errors_mm'] if e is not None]
        raised = [case for case in cases.values() if case['state'] != 'ground']
        lift_errors = [abs(case['true_heights_mm'][side] - case[variant]['height_estimate_mm'][side])
                       for case in raised for side in [s.SIDES.index(case['state'])]]
        results[variant] = {
            'triangulated_points': len(all_3d), 'possible_points': 10 * len(rows),
            'mean_3d_error_mm': float(np.mean(all_3d)) if all_3d else None,
            'reliable_ankles': len(ankle), 'possible_ankles': 2 * len(rows),
            'reliable_ankle_error_mm': float(np.mean(ankle)) if ankle else None,
            'correct_states': sum(case[variant]['state'] == case['state'] for case in cases.values()),
            'cases': len(rows), 'false_lifts': sum(case['state'] == 'ground' and case[variant]['state'] != 'ground'
                                                  for case in cases.values()),
            'raised_height_mae_mm': float(np.mean(lift_errors)) if lift_errors else None,
        }
    return {'foot_visibility_and_2d_error': totals, 'variants': results, 'cases': cases}


@torch.no_grad()
def run(output):
    torch.set_num_threads(4)
    results = PREVIOUS / 'results'
    saved, lower, heads = s.read_models(argparse.Namespace(project=PROJECT, output=results))
    seal = results / 'dataset_sha256.json'
    if s.digest(seal) != saved['data_sha256']:
        raise ValueError('Previous dataset seal does not match the frozen model')
    dataset = PREVIOUS / 'dataset'
    verify(dataset, read_json(seal))
    eevee = PREVIOUS / 'render_shift'
    alternate = read_json(eevee / 'render_report.json')
    verify(eevee, {'capture_plan.json': alternate['capture_plan_sha256'], **alternate['images_sha256']})
    capture = read_json(eevee / 'capture_plan.json')
    for case_id, sha in capture['reference_mesh_sha256'].items():
        reference = f'cases/{case_id}/reference/mesh.npz'
        verify(dataset, {reference: sha})
        if read_json(eevee / f'cases/{case_id}/views/cameras.json') != read_json(dataset / f'cases/{case_id}/views/cameras.json'):
            raise ValueError(f'Unmatched render camera calibration: {case_id}')
    blind = PROJECT / s.BLIND
    old = read_json(blind / 'sealed_manifest.json')['poses']
    verify(blind, {p: sha for row in old for p, sha in row['input_hashes'].items()})
    body, chair, upper, base, _ = s.setup(PROJECT)
    regions = s._body_regions(body.template)
    legs = ((1, 4, 7, 10), (2, 5, 8, 11))
    vertex_leg_weights = np.stack([body.weights[:, leg].sum(-1).numpy() for leg in legs], axis=1)
    context = {'upper': upper, 'lower': lower, 'base': base, 'prior': saved['prior'],
               'head': heads['arm_and_leg'], 'chair': chair,
               'faces': body.faces, 'face_leg_weights': vertex_leg_weights[body.faces].mean(1),
               'boxes': [(box['min'], box['max']) for box in chair['collision_boxes']],
               'foot_indices': [regions[side][part] for side in s.SIDES for part in ('heel', 'forefoot')]}
    test_ids = [r['id'] for r in s.examples(dataset) if r['split'] == 'test']
    if set(test_ids) != capture['reference_mesh_sha256'].keys():
        raise ValueError('Eevee comparison must match all frozen held-out cases')
    report = {'frozen_weights_sha256': s.digest(results / 'weights.pt'), 'landmarks': NAMES,
              'thresholds': {'predicted_confidence': .20, 'parallax_deg': 2., 'front_depth_m': .02,
                             'ankle_reprojection_normalized': .022, 'lift_height_mm': 5.,
                             'ray_hit_min_distance_from_landmark_m': .005, 'own_leg_face_weight': .5},
              'scope': {'oracle': 'True image projections through the same crop and calibration, followed by the frozen head. '
                                  'This bypasses image localization and is an idealized geometry check.',
                        'chair_clear': 'Frustum and geometric chair collision boxes.',
                        'leg_clear': 'Also checks exact body-triangle ray hits. The first surface of the same leg may legitimately '
                                     'cover an embedded joint. This proxy does not distinguish same-leg self-occlusion or low contrast.',
                        'triangulation': '3D errors use direct two-ray solver before the deployable head. Reliable ankles use its robust consistency pass.',
                        'error_px': 'Euclidean lower keypoint error in the original image pixel scale.'}, 'groups': {}}
    for name, images, references, ids, folder, holdout in (
        ('workbench', dataset, dataset, test_ids, 'views', True),
        ('eevee', eevee, dataset, test_ids, 'views', True),
        ('blind_full', blind, blind, [r['id'] for r in old], 'full', False),
        ('blind_crop', blind, blind, [r['id'] for r in old], 'crop', False),
    ):
        rows = {case: measure_case(images / 'cases' / case / folder,
                                   references / 'cases' / case / 'reference/mesh.npz', context, holdout) for case in ids}
        report['groups'][name] = summarize(rows)
        print(name, report['groups'][name]['variants'])
    s.write_json(output, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=STUDY / 'geometry_diagnostic.json')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(STUDY):
        parser.error('Output must stay inside the Azimuth appearance experiment.')
    run(args.output)
