"""Compare single-scene and mixed-scene upper-body localization."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from azimuth.training.geometry_labels import joint_visibility
from azimuth.training.geometry_pose_net import project_joints
from azimuth.training.upper_body_net import decode_pixels
from azimuth.training.upper_body_study import POINT_IDS, POINT_NAMES, VIS_IDS, loss_components


STUDY = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY.with_name('lower_body_lift_study')))
import lift_study as lift


APPEARANCES = ('plain', 'varied')
ACTIONS = {'ground', 'left', 'right', 'reach'}
SEED = 20261123
BATCH_SIZE = 8


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def paired_styles(batch, rng):
    return (torch.arange(batch) % 2)[torch.randperm(batch, generator=rng)]


def shared_rig(records):
    keys = ('id', 'K', 'R', 't', 'width', 'height', 'distortion', 'split')
    return [tuple(record.get(key) for key in keys) for record in records]


def select_families(reference, role, count):
    rows = [r for r in read(reference / 'examples.json')['examples'] if r['split'] == role]
    families = {r['family'] for r in rows}
    if len(rows) != len(ACTIONS) * count or len(families) != count:
        raise ValueError(f'Expected {count} complete {role} families')
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'Duplicated case in {role} rows')
    for family in families:
        actions = {r['action'] for r in rows if r['family'] == family}
        if actions != ACTIONS:
            raise ValueError(f'Unexpected actions in {family}')
    return rows


def capture(study, reference, chair, rows, role, appearances):
    pixels, visible, framed, paths = [], [], [], []
    images = {s: [] for s in appearances}
    calibration = None
    for row in rows:
        relative = Path('cases') / row['id']
        mesh_file = reference / relative / 'reference/mesh.npz'
        with np.load(mesh_file) as mesh:
            joints = torch.from_numpy(mesh['joints_m'].astype(np.float32))[None]
        paths.append(mesh_file)
        for style in appearances:
            folder = study / 'captures' / style / relative / 'views'
            manifest = folder / 'cameras.json'
            records = sorted(read(manifest), key=lambda r: r['id'])
            ids = {r['id'] for r in records}
            if len(records) != 5 or len(ids) != 5 or any(r['split'] != role for r in records):
                raise ValueError(f'Invalid five-view {role} camera roster at {folder}')
            if calibration is None:
                calibration = shared_rig(records)
                cameras = torch.stack([lift.camera_vector(record) for record in records])[None]
            if shared_rig(records) != calibration:
                raise ValueError(f'Changed geometry or ordering between matched cases at {folder}')
            for record in records:
                path = folder / record['image']
                with Image.open(path) as frame:
                    if frame.size != (record['width'], record['height']) or np.any(record.get('distortion', 0)):
                        raise ValueError(f'Image and pinhole calibration disagree at {path}')
                    images[style].append(lift.image_tensor(frame.convert('RGB')))
                paths.append(path)
            paths.append(manifest)
        target, depth = project_joints(joints[:, POINT_IDS], cameras)
        in_frame = (depth > .01) & ((target >= 0.) & (target < 1.)).all(-1)
        usable = joint_visibility(joints, cameras, chair)[..., VIS_IDS]
        pixels.append(target[0])
        framed.append(in_frame[0])
        visible.append((in_frame & usable)[0])
    return SimpleNamespace(full={s: torch.stack(v) for s, v in images.items()},
                           pixels=torch.cat(pixels), framed=torch.cat(framed), visible=torch.cat(visible),
                           cameras=cameras, paths=paths)


def objective(logits, confidence, pixels, visible, framed):
    heatmap, visibility = loss_components(logits, confidence, pixels, visible, framed)
    return heatmap + .20 * visibility


@torch.no_grad()
def validate(model, data):
    result = {}
    for style, images in data.full.items():
        indices = torch.arange(len(images)).split(BATCH_SIZE)
        losses, points = [], []
        for rows in indices:
            logits, confidence = model(lift.normalize(images[rows]))
            losses.append(objective(logits, confidence, data.pixels[rows], data.visible[rows], data.framed[rows]))
            points.append(decode_pixels(logits))
        error = ((torch.cat(points) - data.pixels) * torch.tensor(lift.IMAGE_SIZE)).norm(dim=-1)
        result[style] = {'loss': torch.stack(losses).mean().item(),
                         'visible_keypoint_px': error[data.visible].mean().item(),
                         'visible_wrist_px': error[:, -2:][data.visible[:, -2:]].mean().item(),
                         'visible_points': int(data.visible.sum())}
    selection = sum(v['visible_keypoint_px'] for v in result.values()) / len(result)
    return selection, result


def train(args):
    torch.manual_seed(SEED)
    ref = STUDY / 'references'
    train_rows = select_families(ref, 'train', 8)
    val_rows = select_families(ref, 'val', 4)
    if {r['family'] for r in train_rows} & {r['family'] for r in val_rows}:
        raise ValueError('Upper-body training families overlap validation')
    chair = read(args.project / lift.CHAIR)
    styles = APPEARANCES if args.mode == 'varied' else APPEARANCES[:1]
    train_data = capture(STUDY, ref, chair, train_rows, 'train', styles)
    val_data = capture(STUDY, ref, chair, val_rows, 'val', APPEARANCES)
    a, b = train_data.cameras[0, :, :12], val_data.cameras[0, :, :12]
    if torch.isclose(a[:, None], b[None], atol=1e-5, rtol=0.).all(-1).any():
        raise ValueError('Upper-body training cameras overlap validation')
    out = STUDY / 'results/upper' / args.mode
    out.mkdir(parents=True, exist_ok=False)
    seal = {p.relative_to(args.project).as_posix(): lift.digest(p)
            for p in sorted(set(train_data.paths + val_data.paths))}
    lift.write_json(out / 'development_sha256.json', seal)
    source = args.project / lift.LOCATOR
    model = lift.load_locator(source, 'cpu')
    model.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045)
    frames = torch.stack([train_data.full[s] for s in styles])
    sample_rng = torch.Generator().manual_seed(SEED + 1)
    style_rng = torch.Generator().manual_seed(SEED + 2)
    best_score, selected, log = float('inf'), None, []
    for step in range(1, args.steps + 1):
        model.train()
        ix = torch.randint(frames.shape[1], (BATCH_SIZE,), generator=sample_rng)
        appearance = paired_styles(len(ix), style_rng)
        if args.mode == 'single':
            appearance.zero_()
        logits, conf = model(lift.normalize(frames[appearance, ix]))
        loss = objective(logits, conf, train_data.pixels[ix], train_data.visible[ix], train_data.framed[ix])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        optimizer.step()
        if step % 75 == 0 or step == args.steps:
            model.eval()
            score, metrics = validate(model, val_data)
            entry = dict(step=step, train_loss=loss.item(), objective_px=score, validation=metrics)
            log.append(entry)
            print(args.mode, 'upper locator', entry, flush=True)
            if score < best_score:
                selected = {k: v.clone() for k, v in model.state_dict().items()}
                best_score = score
    weights = out / 'weights.pt'
    torch.save({'model_state': selected, 'image_size': list(lift.IMAGE_SIZE),
                'joint_names': list(POINT_NAMES), 'steps': args.steps}, weights)
    lift.write_json(out / 'training.json', dict(mode=args.mode, seed=SEED, batch_size=BATCH_SIZE,
                    steps=args.steps, selected=min(log, key=lambda item: item['objective_px']), history=log,
                    shared_pose_count=len(train_rows), validation_pose_count=len(val_rows),
                    initialization_sha256=lift.digest(source), weights_sha256=lift.digest(weights),
                    development_sha256=lift.digest(out / 'development_sha256.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=STUDY.parents[2])
    parser.add_argument('--mode', required=True, choices=('single', 'varied'))
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    args.project = args.project.resolve()
    if args.steps < 1 or args.threads < 1:
        parser.error('The steps and threads must be positive')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    train(args)


if __name__ == '__main__':
    main()
