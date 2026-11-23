"""Freeze nested training pools and fresh held-out camera triples from geometry only."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT = Path('E:/Coding/personal/Azimuth')
STAGE = Path(__file__).resolve().parent
DATASET = PROJECT / 'data/training/multiview_poses_v1'
load = lambda p: json.loads(p.read_text(encoding='utf-8'))
feasibility = load(STAGE / 'camera_feasibility.json')
manifest = load(DATASET / 'manifest.json')
assert sha256((DATASET / 'manifest.json').read_bytes()).hexdigest() == feasibility['dataset_manifest_sha256']
assert sha256((DATASET / 'cameras.json').read_bytes()).hexdigest() == feasibility['camera_table_file_sha256']
quality = {r['camera_id']: r for r in feasibility['all_camera_quality'] if r['eligible']}
poses, anchors = feasibility['pose_ids'], feasibility['anchors']
excluded = set(anchors + [camera for triple in feasibility['previous_probe_triplets'] for camera in triple])
by_sector = {sector: sorted(name for name, row in quality.items() if row['sector_30deg'] == sector) for sector in range(12)}
rng = Random(20261115)
validation, assessment = [], []
for sector in range(12):
    available = [name for name in by_sector[sector] if name not in excluded]
    chosen = rng.sample(available, 4)
    validation.extend(chosen[:2])
    assessment.extend(chosen[2:])
heldout = set(validation + assessment)
train_candidates = {sector: [name for name in by_sector[sector] if name not in heldout] for sector in range(12)}


def angular_gap(a, b):
    gap = abs(quality[a]['azimuth_deg'] - quality[b]['azimuth_deg']) % 360
    return min(gap, 360 - gap)


def geometric_distance(a, b):
    first, second = quality[a], quality[b]
    return math.sqrt((angular_gap(a, b) / 15) ** 2
                     + ((first['elevation_deg'] - second['elevation_deg']) / 15) ** 2
                     + (math.log(first['distance_m'] / second['distance_m']) / .4) ** 2
                     + (math.log(first['lens_mm'] / second['lens_mm']) / .4) ** 2
                     + ((first['roll_deg'] - second['roll_deg']) / 5) ** 2)


near = list(anchors)
for anchor in anchors:
    sector = quality[anchor]['sector_30deg']
    neighbors = sorted((c for c in train_candidates[sector] if c not in near),
                       key=lambda camera: (geometric_distance(anchor, camera), camera))
    near.extend(neighbors[:3])
assert len(near) == 12 and max(Counter(quality[c]['sector_30deg'] for c in near).values()) <= 4


def fill_balanced(previous, per_sector):
    selected = list(previous)
    for sector in range(12):
        while sum(quality[c]['sector_30deg'] == sector for c in selected) < per_sector:
            candidates = [c for c in train_candidates[sector] if c not in selected]
            # Farthest-point sampling spreads elevation/radius/focal/roll as well as azimuth.
            chosen = max(candidates, key=lambda camera: (min(geometric_distance(camera, kept) for kept in selected), camera))
            selected.append(chosen)
    return selected


wide48 = fill_balanced(near, 4)
wide144 = fill_balanced(wide48, 12)


def valid_triple(triple):
    return min(angular_gap(triple[i], triple[j]) for i, j in ((0,1),(0,2),(1,2))) >= 25


def evaluation_triplets(ids, seed):
    stream = Random(seed)
    for attempt in range(1000):
        triples = []
        seen = set()
        for _ in range(10000):
            candidate = tuple(sorted(stream.sample(ids, 3)))
            if candidate not in seen and valid_triple(candidate):
                triples.append(list(candidate))
                seen.add(candidate)
            if len(triples) == 24:
                break
        if len(triples) == 24 and set(c for triple in triples for c in triple) == set(ids):
            return triples, attempt + 1
    raise RuntimeError('Could not construct fully covering camera triples')


validation_triples, validation_attempts = evaluation_triplets(validation, 20261116)
assessment_triples, assessment_attempts = evaluation_triplets(assessment, 20261117)
stages = [{'name': name, 'camera_count': len(ids), 'camera_ids': ids}
          for name, ids in [('near12', near), ('wide48', wide48), ('wide144', wide144)]]
for first, second in zip([anchors, near, wide48], [near, wide48, wide144]):
    assert set(first) <= set(second)
assert len(set(wide144)) == 144 and not set(wide144) & heldout
assert not set(validation) & set(assessment)
assert not heldout & excluded
assert set(wide144) | heldout <= set(manifest['camera_splits']['train'])
assert all(Counter(quality[c]['sector_30deg'] for c in ids) == {i:per for i in range(12)}
           for ids, per in [(wide48,4),(wide144,12),(validation,2),(assessment,2)])
used = set(wide144) | heldout
hashes = {}
for pose in poses:
    for camera in sorted(used):
        image_path = DATASET / 'views' / pose / f'{camera}.png'
        with Image.open(image_path) as image:
            image.load()
            assert image.mode == 'RGB' and image.size == (256,192) and image.format == 'PNG'
        hashes[image_path.relative_to(PROJECT).as_posix()] = sha256(image_path.read_bytes()).hexdigest()


def distribution(ids):
    keys = ['azimuth_deg','elevation_deg','distance_m','lens_mm','roll_deg','min_margin_px','min_body_height_px']
    return {'camera_count': len(ids),
            'by_30deg_azimuth_sector': dict(sorted(Counter(quality[c]['sector_30deg'] for c in ids).items())),
            'ranges': {key:[min(quality[c][key] for c in ids),max(quality[c][key] for c in ids)] for key in keys}}


plan = {
    'format_version': 1, 'pose_ids': poses, 'base_camera_ids': anchors, 'stages': stages,
    'validation': {'camera_ids': validation, 'triplets': validation_triples},
    'assessment': {'camera_ids': assessment, 'triplets': assessment_triples},
    'minimum_pair_azimuth_gap_deg': 25,
    'camera_azimuth_deg': {camera:quality[camera]['azimuth_deg'] for camera in sorted(used)},
    'demo': {'pose_id':'seated_016','camera_ids':assessment_triples[0]},
    'quality_filter': {'all_six_poses_full_mesh_minimum_margin_px':2,
                       'all_six_poses_minimum_body_height_px':80,'maximum_abs_roll_deg':8,
                       'elevation_range_deg':[-10,55],'positive_all_vertex_depth_required':True,
                       'unoccluded_not_guaranteed':True},
    'method': 'Geometry only. Reserve validation and assessment first: seeded20261115 four fresh IDs per30degree azimuth sector, first2 validation/last2 assessment. Exclude fixed anchors and previous8probe camera triples from both heldouts. near12 adds3 nearest same-sector geometric neighbors peranchor. wide48 fills eachsector to4 IDs; wide144 fills eachsector to12 IDs using deterministic farthest-point geometric sampling. Distance is Euclidean over circularazimuth/15deg,elevation/15deg,logdistance/.4,loglens/.4,roll/5deg. No network outputs read.',
    'evaluation_triplet_method': 'Seeds20261116(validation)/20261117(assessment);24 unique unordered triples sampled with minimum pair circularazimuth gap25deg; regenerate full list until all24IDs covered.',
    'triplet_sampling_attempts': {'validation':validation_attempts,'assessment':assessment_attempts},
    'heldout_excluded_previous_probe_camera_ids': sorted(excluded),
    'previous_probe_triplets': feasibility['previous_probe_triplets'],
    'original_dataset_training_camera_count':len(manifest['camera_splits']['train']),
    'eligible_camera_count':feasibility['eligible_count'],
    'distributions': {name: distribution(ids) for name,ids in [('base3',anchors),('near12',near),('wide48',wide48),('wide144',wide144),('validation',validation),('assessment',assessment)]},
    'quality_by_camera': {camera:quality[camera] for camera in sorted(used)},
    'provenance': {'dataset_manifest_sha256':feasibility['dataset_manifest_sha256'],
                   'camera_table_file_sha256':feasibility['camera_table_file_sha256'],
                   'selection_source_sha256':feasibility['selection_source_sha256'],
                   'geometry_source_hashes':feasibility['geometry_source_hashes'],
                   'image_sha256':hashes},
    'checks': {'nested_training_pools':True,'training_validation_assessment_camera_ids_disjoint':True,
               'all_cameras_in_original_train_split':True,'heldouts_exclude_prior_probe_ids':True,
               'evaluation_triples_cover_all_heldout_ids':True,'all_used_images_decoded':len(hashes)},
    'limits': ['Held-out camera IDs for this experiment, not unseen poses or real photographs.',
               'Geometry filtering retains full-body views; cropped views are not tested here.',
               'The source corpus has been used in historical experiments; not a never-inspected final blind dataset.',
               'near12 neighbors may differ in elevation,distance,focal length,roll as well asazimuth.']}
path = STAGE / 'camera_plan.json'
with path.open('x',encoding='utf-8') as stream:
    stream.write(json.dumps(plan, indent=2) + '\n')
print(json.dumps({'plan_sha256':sha256(path.read_bytes()).hexdigest(), 'counts':{name:row['camera_count'] for name,row in plan['distributions'].items()},'demo':plan['demo'],'images_decoded':len(hashes)}))

# Representative heldout evidence: one validation and one assessment camera per90degree quadrant,
# two poses. This is visual QA only; it does not alter the frozen plan.
picked = []
for role, ids in [('validation',validation),('assessment',assessment)]:
    for quadrant in range(4):
        candidates = [c for c in ids if int(quality[c]['azimuth_deg']//90) == quadrant]
        picked.append((role,min(candidates,key=lambda c:(abs(quality[c]['azimuth_deg'] - (quadrant*90+45)),c))))
font_path = Path('C:/Windows/Fonts/arial.ttf')
font = ImageFont.truetype(str(font_path),16) if font_path.exists() else ImageFont.load_default()
sheet = Image.new('RGB',(1024,4*222+60),(24,28,34))
draw = ImageDraw.Draw(sheet)
draw.text((12,10),'Heldout camera QA | metadata/geometry selection only | two training poses',font=font,fill='white')
for row,pose in enumerate([poses[0],poses[1]]):
    for index,(role,camera) in enumerate(picked):
        x=(index%4)*256
        y=60+(row*2+index//4)*222
        with Image.open(DATASET/'views'/pose/f'{camera}.png') as image:
            sheet.paste(image,(x,y+30))
        draw.text((x+5,y+3),f'{pose} {role[:3]} {camera}',font=font,fill='white')
sheet.save(STAGE/'heldout_overview.png')
