"""Freeze metadata-only camera roles; never load predictions or fit a model."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import csv
import json
from pathlib import Path

from PIL import Image

PROJECT = Path('E:/Coding/personal/Azimuth')
STAGE = Path(__file__).resolve().parent
PRIOR = PROJECT / 'outputs/training/camera_expansion_study'
DATASET = PROJECT / 'data/training/multiview_poses_v1'
EXPECTED_WEIGHT_SHA256 = '9aef87f7c0d7721336774c7563f685adee9e9ac10aac5dd3475741360434f5cc'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def circular_gap(a, b):
    return abs((a - b + 180) % 360 - 180)


prior = load(PRIOR / 'camera_plan.json')
feasibility = load(PRIOR / 'camera_feasibility.json')
manifest = load(DATASET / 'manifest.json')
poses = prior['pose_ids']
assert poses == feasibility['pose_ids'] and len(poses) == 6
quality = {row['camera_id']: row for row in feasibility['all_camera_quality']}
eligible = {c for c, row in quality.items() if row['eligible']}
assert len(eligible) == feasibility['eligible_count'] == 343
training = set(next(s['camera_ids'] for s in prior['stages'] if s['name'] == 'wide144'))
assert len(training) == 144
previous_validation = set(prior['validation']['camera_ids'])
previous_assessment = set(prior['assessment']['camera_ids'])
assert len(previous_validation) == len(previous_assessment) == 24
base = set(prior['base_camera_ids'])
previous_probe = {c for t in feasibility['previous_probe_triplets'] for c in t}
excluded = training | previous_validation | previous_assessment | base | previous_probe
fresh_pool = eligible - excluded


def pick(pool, sector, offset, already=()):
    candidates = [c for c in pool if quality[c]['sector_30deg'] == sector and c not in already]
    assert candidates, (sector, offset)
    return min(candidates, key=lambda c: (circular_gap(quality[c]['azimuth_deg'], sector * 30 + offset), c))


validation_ids = [pick(previous_validation, s, 15) for s in range(12)]
assessment_rounds = []
for offset in (7.5, 22.5):
    already = {c for row in assessment_rounds for c in row}
    assessment_rounds.append([pick(fresh_pool, s, offset, already) for s in range(12)])
assessment_ids = [c for row in assessment_rounds for c in row]
validation_triplets = [[validation_ids[s] for s in (start, start + 4, start + 8)] for start in range(4)]
assessment_triplets = [[row[s] for s in (start, start + 4, start + 8)] for row in assessment_rounds for start in range(4)]
regression_triplets = prior['assessment']['triplets'][:2]
regression_ids = list(dict.fromkeys(c for triple in regression_triplets for c in triple))
roles = {
    'validation': {'camera_ids': validation_ids, 'triplets': validation_triplets},
    'assessment': {'camera_ids': assessment_ids, 'triplets': assessment_triplets},
    'regression': {'camera_ids': regression_ids, 'triplets': regression_triplets},
}
assert len(validation_ids) == len(set(validation_ids)) == 12
assert len(assessment_ids) == len(set(assessment_ids)) == 24
assert set(validation_ids) <= previous_validation
assert set(assessment_ids) <= fresh_pool and not (set(assessment_ids) & excluded)
assert all(Counter(quality[c]['sector_30deg'] for c in role['camera_ids']) == Counter({s: n for s in range(12)})
           for role, n in ((roles['validation'], 1), (roles['assessment'], 2)))
assert all(not (set(roles[a]['camera_ids']) & set(roles[b]['camera_ids'])) for a, b in combinations(roles, 2))
used = {c for role in roles.values() for c in role['camera_ids']}
assert used <= eligible and used <= set(manifest['camera_splits']['train'])
pair_gaps = {}
for name, role in roles.items():
    gaps = [[circular_gap(quality[a]['azimuth_deg'], quality[b]['azimuth_deg']) for a, b in combinations(t, 2)] for t in role['triplets']]
    assert all(gap >= 25 for triple_gaps in gaps for gap in triple_gaps)
    role.update({'camera_count': len(role['camera_ids']), 'triplet_count': len(role['triplets']),
                 'case_count': len(poses) * len(role['triplets']),
                 'by_30deg_azimuth_sector': dict(sorted(Counter(quality[c]['sector_30deg'] for c in role['camera_ids']).items())),
                 'triplet_pair_azimuth_gaps_deg': gaps,
                 'minimum_pair_azimuth_gap_deg': min(gap for triple_gaps in gaps for gap in triple_gaps)})
    pair_gaps[name] = role['minimum_pair_azimuth_gap_deg']

source_paths = {
    'previous_camera_plan': PRIOR / 'camera_plan.json',
    'previous_camera_feasibility': PRIOR / 'camera_feasibility.json',
    'dataset_manifest': DATASET / 'manifest.json',
    'camera_table': DATASET / 'cameras.json',
    'body_model': PROJECT / 'model/smplx/SMPLX_NEUTRAL.npz',
    'chair_metadata': PROJECT / 'model/chair.json',
    'chair_mesh': PROJECT / 'model/chair.obj',
    'chair_blend': PROJECT / 'model/chair.blend',
    'detector_model': PROJECT / 'model/pose_landmarker_lite.task',
    'seated_pose': PROJECT / 'model/seated_pose.npz',
    'weights': PRIOR / 'results/direct/weights.pt',
    'historical_selection_metadata': PROJECT / 'outputs/training/image_learning_diagnostic/selection.json',
}
source_files = {name: {'path': p.relative_to(PROJECT).as_posix(), 'sha256': digest(p), 'size_bytes': p.stat().st_size}
                for name, p in source_paths.items()}
assert source_files['weights']['sha256'] == EXPECTED_WEIGHT_SHA256
assert source_files['dataset_manifest']['sha256'] == feasibility['dataset_manifest_sha256']
assert source_files['camera_table']['sha256'] == feasibility['camera_table_file_sha256']
assert source_files['historical_selection_metadata']['sha256'] == feasibility['selection_source_sha256']
geometry_hashes = {}
label_hashes = {}
for pose in poses:
    geometry_relative = manifest['pose_files'][pose]['geometry']
    geometry_hashes[geometry_relative] = digest(PROJECT / geometry_relative)
    assert geometry_hashes[geometry_relative] == feasibility['geometry_source_hashes'][geometry_relative]
    label_relative = manifest['pose_files'][pose]['label']
    label_hashes[label_relative] = digest(PROJECT / label_relative)

image_hashes = {}
image_audit = []
historical_image_hash_matches = 0
for pose in poses:
    for camera in sorted(used):
        path = DATASET / 'views' / pose / (camera + '.png')
        assert path.is_file(), str(path)
        with Image.open(path) as im:
            im.load()
            assert im.mode == 'RGB' and im.size == (256, 192) and im.format == 'PNG', str(path)
        relative = path.relative_to(PROJECT).as_posix()
        image_hashes[relative] = digest(path)
        previous_hash = prior['provenance']['image_sha256'].get(relative)
        if previous_hash is not None:
            assert previous_hash == image_hashes[relative], relative
            historical_image_hash_matches += 1
        image_audit.append({'pose_id': pose, 'camera_id': camera, 'path': relative,
                            'sha256': image_hashes[relative], 'width': 256, 'height': 192,
                            'mode': 'RGB', 'format': 'PNG', 'decoded': True})

plan = {
    'format_version': 1,
    'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
    'pose_ids': poses,
    **roles,
    'demo': {'pose_id': 'seated_016', 'camera_ids': assessment_triplets[0], 'source': 'assessment.triplets[0]',
             'preregistered_before_predictions': True},
    'frozen_model': {'name': 'direct4600', 'weights_path': source_files['weights']['path'],
                     'weights_sha256': EXPECTED_WEIGHT_SHA256, 'training_step': 4600},
    'minimum_pair_azimuth_gap_deg': 25,
    'camera_azimuth_deg': {c: quality[c]['azimuth_deg'] for c in sorted(used)},
    'quality_by_camera': {c: quality[c] for c in sorted(used)},
    'quality_filter': prior['quality_filter'],
    'method': {
        'selection_input': 'Previous feasibility camera metadata and prior camera role IDs only. No predictions, detections, reconstruction results, or image-content scores read.',
        'validation': 'From the previous 24 validation camera IDs, choose the ID nearest each 30-degree sector midpoint (15 degrees within sector), breaking ties by camera ID. Form four nonoverlapping triples from sector groups (0,4,8), (1,5,9), (2,6,10), (3,7,11).',
        'assessment': 'From 343 previously eligible IDs, exclude prior 144 training, 24 validation, 24 assessment, base 3, and every camera in feasibility.previous_probe_triplets. For each sector select nearest to 7.5 degrees in round 1, then nearest unused to 22.5 degrees in round 2; tie by camera ID. Each round forms four triples with sectors (0,4,8), (1,5,9), (2,6,10), (3,7,11).',
        'regression': 'Preserve the exact first two old assessment triples and their ordering. These share view_267; nonoverlap requirement applies to newly constructed validation and assessment triples.',
        'minimum_gap': 'All three pairwise circular azimuth gaps in every triple must be at least 25 degrees. Sector grouping aims for approximately 120-degree separation.',
        'frame_audit': 'Selection frozen from metadata before frame bytes are opened; selected frames then fully decoded and hashed. Fail rather than reselect on missing or invalid frames.',
    },
    'selection_pools': {'previous_eligible_count': len(eligible), 'fresh_eligible_count_after_exclusions': len(fresh_pool),
                         'fresh_eligible_by_30deg_sector': dict(sorted(Counter(quality[c]['sector_30deg'] for c in fresh_pool).items())),
                         'excluded_camera_ids': sorted(excluded), 'previous_training_camera_ids': sorted(training),
                         'previous_validation_camera_ids': sorted(previous_validation), 'previous_assessment_camera_ids': sorted(previous_assessment),
                         'base_camera_ids': sorted(base), 'previous_probe_camera_ids': sorted(previous_probe),
                         'previous_probe_triplets': feasibility['previous_probe_triplets']},
    'counts': {'poses': len(poses), 'validation_cases': 24, 'assessment_cases': 48, 'regression_cases': 12,
               'total_cases': 84, 'case_image_slots': 252, 'unique_camera_ids': len(used), 'unique_input_images': len(image_hashes),
               'demo_is_existing_assessment_case': True},
    'provenance': {'project_root': PROJECT.as_posix(), 'source_files': source_files,
                    'dataset_manifest_sha256': source_files['dataset_manifest']['sha256'],
                    'camera_table_file_sha256': source_files['camera_table']['sha256'],
                    'source_camera_plan_sha256': source_files['previous_camera_plan']['sha256'],
                    'source_camera_feasibility_sha256': source_files['previous_camera_feasibility']['sha256'],
                    'geometry_source_hashes': geometry_hashes, 'pose_label_hashes': label_hashes,
                    'image_sha256': image_hashes,
                    'selection_helper_sha256': digest(Path(__file__))},
    'checks': {'validation_subset_of_previous_validation': True, 'validation_nonoverlapping_triples': True,
               'assessment_nonoverlapping_triples': True, 'assessment_excludes_all_previous_roles_and_probes': True,
               'all_three_roles_camera_disjoint': True, 'all_cameras_previously_eligible': True,
               'validation_one_per_sector': True, 'assessment_two_per_sector': True,
               'all_triplet_pairs_at_least_25_deg': True, 'all_selected_frames_present_and_decoded': len(image_hashes),
               'historical_selected_frame_hash_matches': historical_image_hash_matches,
               'weight_hash_matches_required_frozen_model': True, 'predictions_read_for_selection': False},
    'limits': ['The six poses are unchanged historical training poses; fresh assessment refers to camera IDs for this refinement study.',
               'The source corpus has been inspected historically and is not a never-inspected blind dataset.',
               'Regression deliberately reuses old assessment cases and is not a fresh assessment estimate.',
               'Geometry eligibility does not guarantee body landmarks are unoccluded by the chair.'],
}
assert len(image_hashes) == 246
assert sum(role['case_count'] for role in roles.values()) == 84
STAGE.mkdir(parents=True, exist_ok=True)
with (STAGE / 'camera_plan.json').open('x', encoding='utf-8') as stream:
    stream.write(json.dumps(plan, indent=2) + '\n')
plan_hash = digest(STAGE / 'camera_plan.json')
with (STAGE / 'camera_frame_audit.json').open('x', encoding='utf-8') as stream:
    stream.write(json.dumps({'camera_plan_sha256': plan_hash, 'frames': image_audit}, indent=2) + '\n')
with (STAGE / 'camera_selection.csv').open('x', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=['role', 'triplet_index', 'camera_id', 'sector_30deg', 'azimuth_deg', 'elevation_deg', 'distance_m', 'lens_mm', 'roll_deg'])
    writer.writeheader()
    for name, role in roles.items():
        for i, triple in enumerate(role['triplets']):
            for camera in triple:
                row = quality[camera]
                writer.writerow({'role': name, 'triplet_index': i, 'camera_id': camera,
                                 **{k: row[k] for k in writer.fieldnames[3:]}})
summary = {'camera_plan_sha256': plan_hash, 'counts': plan['counts'], 'minimum_pair_gaps_deg': pair_gaps,
           'demo': plan['demo'], 'fresh_pool_count': len(fresh_pool), 'checks': plan['checks']}
(STAGE / 'camera_selection_verification.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
lines = ['# Frozen refinement camera selection', '', f'Camera plan SHA-256: `{plan_hash}`.', '',
         'Metadata-only selection; no predictions, detection, rendering, training, or pose optimization performed.', '',
         'Six poses × (4 validation + 8 fresh assessment + 2 regression triples) = **84 cases**. '
         'There are **252 image slots and 246 unique decoded PNG frames**. The demo is already one assessment case, not an additional case.', '',
         f'Frozen direct4600 weights SHA-256: `{EXPECTED_WEIGHT_SHA256}`.', '',
         f'Fresh eligible pool after all exclusions: **{len(fresh_pool)} cameras**.', '',
         '| Role | Triple | Camera IDs | Minimum pair gap |', '| --- | ---: | --- | ---: |']
for name, role in roles.items():
    for i, triple in enumerate(role['triplets']):
        lines.append(f'| {name} | {i} | {", ".join(triple)} | {min(role["triplet_pair_azimuth_gaps_deg"][i]):.3f}° |')
lines += ['', 'Validation has one camera per 30° sector; fresh assessment has two. Within each of those roles every camera occurs in exactly one triple.',
          'Regression preserves the first two previous assessment triples exactly; those two triples share view_267.', '',
          f'Preregistered demo: seated_016 with {", ".join(plan["demo"]["camera_ids"])}.', '',
          'Source plan, feasibility, dataset manifest, cameras, six pose geometry and label files, body model, chair assets, detector model, weights, and all selected frames are SHA-256 recorded in camera_plan.json. All historical source hashes and 102 available prior selected-frame hashes matched.', '',
          'The source corpus and six poses have been used historically; the assessment is fresh with respect to the specified camera-role and probe exclusions.']
(STAGE / 'camera_selection_overview.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps(summary, indent=2))
