"""Compare unrefined and refined poses against independently generated references."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch

from refine import HERE, Refiner, base, clear, foot_heights, seat_gap


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def project(joints, records):
    cameras = torch.stack([base.shared.lift.camera_vector(r) for r in records])
    image, depth = base.shared.project_joints(joints[None,:22],cameras[None])
    return image[0], depth[0]


def metrics(fitted, check, joints, heights, projection, visible, image_size, records):
    pixels,_ = project(fitted,records)
    residual = ((pixels-projection)*image_size).norm(dim=-1)[visible].mean().item()
    feet = foot_heights(check)
    gap = seat_gap(check)
    return dict(joint_error_mm=(fitted[:22]-joints[:22]).norm(dim=-1).mean().item()*1000,
                reference_projection_px=residual, height_mae_mm=(feet-heights).abs().mean().item(),
                lift_matches=int(((feet>8)==(heights>8)).sum()),
                chair_hit=bool(any(check['intersecting_triangles_by_component'].values()) or
                               check['components_enclosed_by_human_mesh'] or check['maximum_sampled_penetration_mm']>.1),
                floor_hit=check['ground_penetration_mm']>.1, collision_free=clear(check),
                seat_supported=gap is not None and -.1<=gap<=5., seat_gap_mm=gap,
                foot_heights_mm=feet.tolist())


def verify_fresh():
    manifest = HERE/'references/examples.json'
    old = base.rows('train')+base.rows('val')+base.rows('test')
    rows = base.read(manifest)['examples']
    assert len(rows)==24 and len({row['family'] for row in rows})==4
    assert {row['family'] for row in rows}.isdisjoint({row['family'] for row in old})
    assert {row['reference_sha256']['pose.npz'] for row in rows}.isdisjoint({row['reference_sha256']['pose.npz'] for row in old})
    cams = []
    for role in ('train','val','test'):
        example = base.rows(role)[0]['id']
        path = base.S/'captures/plain/cases'/example/'views/cameras.json'
        cams.extend(base.read(path))
    hashes = {digest(manifest)}
    for row in rows:
        for name, stamp in row['reference_sha256'].items():
            assert digest(HERE/'references/cases'/row['id']/'reference'/name)==stamp
            hashes.add(stamp)
    for style in base.STYLES:
        path = HERE/'captures'/style
        report = base.read(path/'fresh_report.json')
        assert report['image_count']==72 and report['complete'] and report['chair_preserved']
        assert report['capture_plan_sha256']==digest(path/'fresh_plan.json')
        records = base.read(path/'fresh_plan.json')['camera_records']
        for r in records:
            assert all((r['K'],r['R'],r['t']) != (known['K'],known['R'],known['t']) for known in cams)
        assert len(records)==3
        for row in rows:
            assert base.read(path/'cases'/row['id']/'views/cameras.json')==records
        for name, stamp in report['images_sha256'].items():
            assert digest(path/name)==stamp
            with Image.open(path/name) as image:
                assert image.size==(256,192)
                image.verify()
    return dict(poses=24, shared_views=3, checked_reference_files=72, checked_images=144)


def evaluate(refiner, source, rows):
    results = []
    for style in base.STYLES:
        for row in rows:
            case_id = row['id']
            folder = source/'captures'/style/'cases'/case_id/'views'
            records = sorted(base.read(folder/'cameras.json'),key=lambda item:item['id'])
            tokens = refiner.tokens(folder,records)
            with torch.no_grad():
                q,t,_ = base.decode(refiner.model,tokens[None],refiner.normal)
            refined_q, refined_t, checks = refiner.refine(q[0],t[0],tokens)
            ref_dir = source/'references/cases'/case_id/'reference'
            with np.load(ref_dir/'mesh.npz') as mesh:
                expected = torch.tensor(mesh['joints_m'])
            expected_height = torch.tensor([row['height_mm'][side] for side in ('left','right')])
            projection,depth = project(expected,records)
            visible = (depth>0) & ((projection>=0) & (projection<=1)).all(-1)
            image_size = torch.tensor([[r['width'],r['height']] for r in records])[:,None,:]
            with torch.no_grad():
                old = refiner.body(q[0],t[0],mesh=False)[1]
                new = refiner.body(refined_q,refined_t,mesh=False)[1]
            values = expected,expected_height,projection,visible,image_size,records
            results.append(dict(id=case_id,style=style,action=row['action'],method=checks['method'],
                initial=metrics(old,checks['initial'],*values),final=metrics(new,checks['final'],*values),
                joint_drift_mm=checks['joint_drift_mm'],
                image_landmark_change_px=checks['image_error_px_after']-checks['image_error_px_before'],
                image_observations=checks['image_observations']))
        print(source.name,style,len(results),flush=True)
    return results


def summarize(rows):
    n = len(rows)
    results = dict(outputs=n,methods=dict(Counter(row['method'] for row in rows)),
        max_joint_drift_mm=max(row['joint_drift_mm'] for row in rows),
        max_landmark_change_px=max(row['image_landmark_change_px'] for row in rows),
        repaired=sum(not row['initial']['collision_free'] and row['final']['collision_free'] for row in rows))
    for key in ('initial','final'):
        items = [row[key] for row in rows]
        mean = {k:sum(i[k] for i in items)/n for k in ('joint_error_mm','reference_projection_px','height_mae_mm')}
        count = {k:sum(i[k] for i in items) for k in ('chair_hit','floor_hit','collision_free','seat_supported')}
        results[key] = dict(**mean,**count,lift_accuracy=sum(i['lift_matches'] for i in items)/(2*n))
    return results


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    verified = verify_fresh()
    refiner = Refiner()
    output = {}
    for name,folder,rows in [('regression',base.S,base.rows('test')),
            ('fresh',HERE,base.read(HERE/'references/examples.json')['examples'])]:
        cases = evaluate(refiner,folder,rows)
        summary = summarize(cases)
        output[name] = dict(summary=summary,cases=cases)
        print(name,json.dumps(summary),flush=True)
    base.write(HERE/'evaluation.json',dict(verified=verified,**output))


if __name__ == '__main__':
    main()
