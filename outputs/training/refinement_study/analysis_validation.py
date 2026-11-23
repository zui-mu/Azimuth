"""Post-hoc validation diagnostics. Read cached fits; never detect, fit, or train."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from azimuth.body import JOINT_INDEX
from azimuth.case import BONES, load_cameras
from azimuth.detect import JOINT_NAMES

STAGE = Path(__file__).resolve().parent
PROJECT = Path('E:/Coding/personal/Azimuth')
ROLE = STAGE / 'results/validation'
MODES = ('raw', 'image_only', 'collision', 'contact')
SELECTION_RULE = ('Post-hoc diagnostic only: largest increase in mean_13_joint_mm relative to raw '
                  'over all 24 validation cases and image_only/collision/contact; tie by case_id then variant name. '
                  'This rule was declared before inspecting validation metrics. This is not the representative demo.')
hashes = {}


def record(path):
    path = Path(path)
    hashes[path.as_posix()] = sha256(path.read_bytes()).hexdigest()
    return path


def read(path):
    return json.loads(record(path).read_text(encoding='utf-8'))


def joints(path):
    with np.load(record(path), allow_pickle=False) as archive:
        return archive['joints_m'].copy()


def stats(values):
    a = np.asarray(values, dtype=float)
    return {'count': len(a), 'mean': float(a.mean()) if len(a) else None,
            'median': float(np.median(a)) if len(a) else None,
            'p90': float(np.percentile(a, 90)) if len(a) else None,
            'max': float(a.max()) if len(a) else None,
            'min': float(a.min()) if len(a) else None}


summary = read(ROLE / 'summary.json')
assert summary['complete'] and summary['role'] == 'validation' and summary['case_count'] == 24
manifest = read(PROJECT / 'data/training/multiview_poses_v1/manifest.json')
plan = read(STAGE / 'camera_plan.json')
assert hashes[(STAGE / 'camera_plan.json').as_posix()] == summary['identity']['plan_sha256']
reference = {}
for pose_id in plan['pose_ids']:
    relative = manifest['pose_files'][pose_id]['geometry']
    reference[pose_id] = joints(PROJECT / relative)
    assert hashes[(PROJECT / relative).as_posix()] == plan['provenance']['geometry_source_hashes'][relative]

cases, observations, triangulation_rows = [], [], []
cached = {}
indices = [JOINT_INDEX[n] for n in (*JOINT_NAMES, 'pelvis')]
max_metric_readback_difference = 0.0
for case_id in sorted(r['case_id'] for r in summary['cases']):
    folder = ROLE / case_id
    result = read(folder / 'result.json')
    assert next(r for r in summary['cases'] if r['case_id'] == case_id) == result
    detector = read(folder / 'observations.json')
    tri = read(folder / 'triangulated.json')
    record(folder / 'input/cameras.json')
    cameras = load_cameras(folder / 'input')
    for camera in cameras:
        record(folder / 'input/images' / f'{camera.id}.png')
    gt = reference[result['pose_id']]
    predicted = {mode: joints(folder / mode / 'mesh.npz') for mode in MODES}
    all_errors, used_errors = [], []
    residuals = {mode: [] for mode in MODES}
    for camera in cameras:
        for name in JOINT_NAMES:
            item = detector['views'][camera.id][name]
            support = tri.get(name, {}).get('support', [])
            fitting_used = bool(item['valid'] and (not support or camera.id in support)
                                and item['visibility'] > 0)
            target, depth = camera.project(gt[JOINT_INDEX[name]])
            assert depth > 0
            discrepancy = None
            if item['valid']:
                discrepancy = float(np.linalg.norm(np.asarray(item['pixel']) - target))
                all_errors.append(discrepancy)
                if fitting_used:
                    used_errors.append(discrepancy)
                    for mode in MODES:
                        xy, depth = camera.project(predicted[mode][JOINT_INDEX[name]])
                        assert depth > 0
                        residuals[mode].append(float(np.linalg.norm(xy - item['pixel'])))
            observations.append({'case_id': case_id, 'pose_id': result['pose_id'], 'camera_id': camera.id,
                                 'joint': name, 'valid': item['valid'], 'fitting_used': fitting_used,
                                 'visibility': item['visibility'], 'detector_pixel': item['pixel'],
                                 'gt_internal_joint_pixel': target.tolist(),
                                 'detector_vs_gt_internal_joint_px': discrepancy})
    tri_errors = []
    for name in JOINT_NAMES:
        item = tri[name]
        available = item['status'] == 'observed' and item.get('point_m') is not None
        error = float(1000 * np.linalg.norm(np.asarray(item['point_m']) - gt[JOINT_INDEX[name]])) if available else None
        if available:
            tri_errors.append(error)
        triangulation_rows.append({'case_id': case_id, 'joint': name, 'status': item['status'],
                                   'available': available, 'support': item.get('support', []),
                                   'valid_view_count': item['valid_view_count'],
                                   'reprojection_rmse_px': item.get('rmse_px'),
                                   'triangulated_vs_gt_internal_joint_mm': error})
    mode_metrics = {}
    for mode in MODES:
        m = result['variants'][mode]['metrics']
        j13 = float(1000 * np.linalg.norm(predicted[mode][indices] - gt[indices], axis=1).mean())
        residual = float(np.mean(residuals[mode]))
        discrepancy = max(abs(j13 - m['mean_13_joint_mm']), abs(residual - m['detector_reprojection_px']))
        max_metric_readback_difference = max(max_metric_readback_difference, discrepancy)
        assert discrepancy < 0.001, (case_id, mode, discrepancy)
        mode_metrics[mode] = {'status': result['variants'][mode]['status'],
                              'gt_13_joint_mm': m['mean_13_joint_mm'],
                              'input_detector_residual_px': m['detector_reprojection_px'],
                              'gt_12_joint_reprojection_px': m['reference_reprojection_px'],
                              'gt_13_joint_delta_vs_raw_mm': m['mean_13_joint_mm'] - result['variants']['raw']['metrics']['mean_13_joint_mm'],
                              'input_detector_residual_delta_vs_raw_px': m['detector_reprojection_px'] - result['variants']['raw']['metrics']['detector_reprojection_px']}
    cases.append({'case_id': case_id, 'pose_id': result['pose_id'], 'camera_ids': result['camera_ids'],
                  'accepted_body_observations': len(all_errors), 'fitting_body_observations': len(used_errors),
                  'possible_body_observations': 36, 'triangulated_joint_count': len(tri_errors),
                  'detector_gt_discrepancy_all_accepted_px': stats(all_errors),
                  'detector_gt_discrepancy_fitting_used_px': stats(used_errors),
                  'triangulated_gt_discrepancy_mm': stats(tri_errors), 'variants': mode_metrics})
    cached[case_id] = (cameras, detector, tri, gt, predicted)

mode_aggregates = {}
for mode in MODES:
    rows = [r['variants'][mode] for r in cases]
    mode_aggregates[mode] = {
        'case_count': len(rows), 'status_counts': dict(Counter(r['status'] for r in rows)),
        'mean_gt_13_joint_mm': float(np.mean([r['gt_13_joint_mm'] for r in rows])),
        'mean_input_detector_residual_px': float(np.mean([r['input_detector_residual_px'] for r in rows])),
        'mean_gt_12_joint_reprojection_px': float(np.mean([r['gt_12_joint_reprojection_px'] for r in rows])),
        'mean_gt_13_joint_delta_vs_raw_mm': float(np.mean([r['gt_13_joint_delta_vs_raw_mm'] for r in rows])),
        'mean_input_detector_residual_delta_vs_raw_px': float(np.mean([r['input_detector_residual_delta_vs_raw_px'] for r in rows])),
        'cases_detector_residual_decreased': sum(r['input_detector_residual_delta_vs_raw_px'] < 0 for r in rows),
        'cases_gt_13_joint_worsened': sum(r['gt_13_joint_delta_vs_raw_mm'] > 0 for r in rows),
        'cases_residual_decreased_and_gt_worsened': sum(r['input_detector_residual_delta_vs_raw_px'] < 0 and r['gt_13_joint_delta_vs_raw_mm'] > 0 for r in rows),
    }

worst_case, worst_mode = sorted(((r, mode) for r in cases for mode in MODES[1:]),
    key=lambda pair: (-pair[0]['variants'][pair[1]]['gt_13_joint_delta_vs_raw_mm'], pair[0]['case_id'], pair[1]))[0]
accepted = [r for r in observations if r['valid']]
fitting = [r for r in observations if r['fitting_used']]
observed = [r for r in triangulation_rows if r['available']]
diagnostic = {
    'format_version': 1, 'scope': 'post-hoc validation only; no assessment or regression data read',
    'completed_fitting_required': True, 'validation_cases': len(cases), 'selection_rule': SELECTION_RULE,
    'definitions': {
        'detector_gt_discrepancy': 'Euclidean pixel distance between valid MediaPipe body landmark and calibrated projection of the matching named SMPL-X internal joint; 12 landmarks, excluding pelvis.',
        'anatomical_caveat': 'These are different anatomical landmark definitions, especially hips. Values combine landmark-definition mismatch and detector localization error; they are not pure detector error or evidence of a specific failure cause.',
        'fitting_subset': 'Valid observations with positive visibility, further excluding a camera when the triangulated joint has a nonempty support set that omits it; reproduces fit.image_targets.',
        'input_detector_residual': 'Unweighted mean pixel residual on fitting-subset body observations, from cached result metrics and independently recomputed. The optimizer uses a visibility-weighted robust loss (hip weight 0.12), plus priors, head targets when available, and mode-specific constraints; this scalar is not its whole objective.',
        'aggregation': 'Detector discrepancy pools accepted landmark observations. Per-mode residuals and GT13 scores average the 24 cases equally. All images are 256 by 192 pixels.',
        'gt_joint_score': 'Mean Euclidean world-space error across 12 limb joints plus pelvis, millimetres, with no alignment.',
    },
    'body_observations': {
        'possible': len(observations), 'valid': len(accepted), 'invalid': len(observations) - len(accepted),
        'used_for_fitting': len(fitting), 'valid_excluded_by_triangulation_support': len(accepted) - len(fitting),
        'accepted_per_case': stats([r['accepted_body_observations'] for r in cases]),
        'fitting_used_per_case': stats([r['fitting_body_observations'] for r in cases]),
        'detector_gt_discrepancy_all_accepted_px': stats([r['detector_vs_gt_internal_joint_px'] for r in accepted]),
        'detector_gt_discrepancy_fitting_used_px': stats([r['detector_vs_gt_internal_joint_px'] for r in fitting]),
        'by_joint': {n: stats([r['detector_vs_gt_internal_joint_px'] for r in accepted if r['joint'] == n]) for n in JOINT_NAMES},
    },
    'triangulation': {'possible_joint_cases': len(triangulation_rows), 'available_joint_cases': len(observed),
                      'status_counts': dict(Counter(r['status'] for r in triangulation_rows)),
                      'available_per_case': stats([r['triangulated_joint_count'] for r in cases]),
                      'gt_internal_joint_discrepancy_mm': stats([r['triangulated_vs_gt_internal_joint_mm'] for r in observed]),
                      'support_view_count': dict(Counter(len(r['support']) for r in observed)),
                      'cases_with_all_12_available': sum(r['triangulated_joint_count'] == 12 for r in cases)},
    'variants': mode_aggregates,
    'worst_validation_diagnostic': {'case_id': worst_case['case_id'], 'variant': worst_mode,
                                   'is_representative_demo': False, 'selection': 'post-hoc maximum GT13 deterioration',
                                   'metrics': worst_case, 'overlay_file': 'validation_diagnostic.png'},
    'interpretation': [
        'The paired measurements test whether fitting better matches its image targets while moving farther from synthetic internal-joint truth.',
        'Detector-to-internal-joint discrepancy and incomplete triangulation are descriptive evidence of imperfect fitting targets, not an isolated causal test.',
        'Attributing the degradation specifically to occlusion, landmark semantics, optimization, contact constraints, or a particular view would require controlled counterfactual fits, which this analysis does not perform.',
        'The selected overlay intentionally emphasizes the largest validation deterioration; it cannot establish frequency or represent the preregistered assessment demo.'
    ],
    'max_cached_metric_recomputation_absolute_difference': max_metric_readback_difference,
    'cases': cases, 'observation_rows': observations, 'triangulation_rows': triangulation_rows,
    'provenance': {'input_sha256': hashes, 'analysis_script_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
                    'validation_identity': summary['identity']},
}

# Exact scientific overlay from cached coordinates, not generative imagery.
font_path = Path('C:/Windows/Fonts/arial.ttf')
font = lambda size: ImageFont.truetype(str(font_path), size) if font_path.exists() else ImageFont.load_default()
W, H = 1584, 1134
canvas = Image.new('RGB', (W, H), '#14202b')
draw = ImageDraw.Draw(canvas)
draw.text((24, 18), 'POST-HOC WORST VALIDATION DIAGNOSTIC', font=font(28), fill='white')
draw.text((24, 56), f'{worst_case["case_id"]} | {worst_mode} | selected by maximum GT13 deterioration; NOT the representative demo', font=font(20), fill='#ffcf79')
raw = worst_case['variants']['raw']; refined = worst_case['variants'][worst_mode]
draw.text((24, 90), f'GT13: {raw["gt_13_joint_mm"]:.1f} -> {refined["gt_13_joint_mm"]:.1f} mm  (+{refined["gt_13_joint_delta_vs_raw_mm"]:.1f})'
          f'     Input detector residual: {raw["input_detector_residual_px"]:.2f} -> {refined["input_detector_residual_px"]:.2f} px', font=font(21), fill='white')
draw.text((24, 124), 'Green: GT internal joints   Cyan: raw   Orange: refined   Magenta x: fitting detections   Gray x: valid excluded detections', font=font(19), fill='#dce5eb')
cameras, detector, tri, gt, predicted = cached[worst_case['case_id']]
scale = 2
colors = {'gt': '#5cff75', 'raw': '#3ce2ff', worst_mode: '#ffb248'}
for row, mode in enumerate(('raw', worst_mode)):
    row_y = 170 + row * 432
    for col, camera in enumerate(cameras):
        x, y = 16 + col * 524, row_y + 32
        draw.text((x, row_y), f'{camera.id} | {"RAW" if mode == "raw" else mode.upper()}', font=font(20), fill='white')
        with Image.open(ROLE / worst_case['case_id'] / 'input/images' / f'{camera.id}.png') as im:
            panel = im.convert('RGB').resize((512, 384), Image.Resampling.NEAREST)
        pd = ImageDraw.Draw(panel)
        def projected(points):
            return {name: tuple(camera.project(points[JOINT_INDEX[name]])[0] * scale) for name in JOINT_NAMES}
        pg, pp = projected(gt), projected(predicted[mode])
        for positions, color in ((pg, colors['gt']), (pp, colors[mode])):
            for a, b in BONES:
                pd.line((positions[a], positions[b]), fill=color, width=3)
            for px, py in positions.values():
                pd.ellipse((px-3, py-3, px+3, py+3), fill=color, outline='#12202a')
        for name in JOINT_NAMES:
            item = detector['views'][camera.id][name]
            if item['valid']:
                support = tri[name].get('support', [])
                used = not support or camera.id in support
                color = '#ff43db' if used else '#a1aab6'
                px, py = np.asarray(item['pixel']) * scale
                pd.line((px-5, py-5, px+5, py+5), fill='#182932', width=5)
                pd.line((px-5, py+5, px+5, py-5), fill='#182932', width=5)
                pd.line((px-5, py-5, px+5, py+5), fill=color, width=3)
                pd.line((px-5, py+5, px+5, py-5), fill=color, width=3)
        canvas.paste(panel, (x, y))
draw.text((24, 1041), 'Landmark discrepancy includes anatomical-definition mismatch (especially hips) plus localization error.', font=font(21), fill='#dce5eb')
draw.text((24, 1074), 'This association does not identify the cause. No detections or fits were rerun; all projected poses are cached outputs.', font=font(21), fill='#dce5eb')
canvas.save(STAGE / 'validation_diagnostic.png')
diagnostic['overlay_sha256'] = sha256((STAGE / 'validation_diagnostic.png').read_bytes()).hexdigest()
(STAGE / 'validation_diagnostic.json').write_text(json.dumps(diagnostic, indent=2, allow_nan=False) + '\n', encoding='utf-8')
print(json.dumps({k: diagnostic[k] for k in ('body_observations', 'triangulation', 'variants')}, indent=2))
print(json.dumps({'worst_case': worst_case['case_id'], 'worst_variant': worst_mode,
                  'raw': raw, 'refined': refined, 'max_readback_difference': max_metric_readback_difference}, indent=2))
