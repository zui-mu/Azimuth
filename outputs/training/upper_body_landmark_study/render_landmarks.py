"""Draw the same-camera arm landmark comparison for a completed validation run."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


BACKGROUND = '#f4f6f8'
INK = '#1b2c3c'
SUBDUED = '#4e6072'
REFERENCE = '#48d9eb'
PREDICTION = '#ff6b61'
MEAN = '#ffda58'
OUTLINE = '#18252d'
IMAGE_SIZE = np.array([192, 144])
JOINTS = ('left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
          'left_wrist', 'right_wrist')
ARM_SEGMENTS = ((0, 2), (2, 4), (1, 3), (3, 5))


def load_predictions(results):
    with np.load(results / 'predictions.npz', allow_pickle=False) as archive:
        data = {key: archive[key] for key in (
            'pose_ids', 'camera_ids', 'joints_names', 'reference', 'predicted',
            'camera_mean', 'visible', 'confidence')}
    poses, cameras = len(data['pose_ids']), len(data['camera_ids'])
    if tuple(data['joints_names']) != JOINTS:
        raise ValueError('Expected left/right shoulders, elbows and wrists in order')
    point_shape = (poses, cameras, len(JOINTS), 2)
    for key in ('reference', 'predicted', 'camera_mean'):
        if data[key].shape != point_shape:
            raise ValueError(f'{key} must have shape {point_shape}')
    for key in ('visible', 'confidence'):
        if data[key].shape != point_shape[:-1]:
            raise ValueError(f'{key} must have shape {point_shape[:-1]}')
    data['visible'] = data['visible'].astype(bool)
    return data


def choose_example(reference, visibility):
    """Choose a clear same-camera comparison using only the reference arrays."""
    candidates = []
    for first, second in combinations(range(len(reference)), 2):
        for camera in range(reference.shape[1]):
            common = visibility[first, camera] & visibility[second, camera]
            if common.sum() < 3 or not common[2:].any():
                continue
            change = ((reference[first, camera, common] - reference[second, camera, common])
                      * IMAGE_SIZE)
            score = float(np.linalg.norm(change, axis=-1).mean())
            if np.isfinite(score):
                candidates.append((score, int(common.sum()), first, second, camera))
    if not candidates:
        raise ValueError('No pose pair shares three visible upper-body points at one camera')
    # max() preserves the first occurrence when score and shared support are tied.
    return max(candidates, key=lambda item: (item[0], item[1]))


def comparison_cameras(project, camera_ids, selected):
    plan_file = project / 'outputs/training/geometry_fusion_pilot/pilot_protocol.json'
    plan = json.loads(plan_file.read_text(encoding='utf-8'))
    primary = camera_ids[selected]
    for triplet in plan['validation_triplets']:
        if primary in triplet:
            by_id = {name: index for index, name in enumerate(camera_ids)}
            return [selected, *(by_id[name] for name in triplet if name != primary)]
    raise ValueError(f'Validation camera {primary} has no calibrated triplet in {plan_file}')


def joint_marker(draw, point, color, kind):
    x, y = point
    if kind == 'reference':
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color, outline=OUTLINE, width=2)
    elif kind == 'predicted':
        diamond = [(x, y - 7), (x + 7, y), (x, y + 7), (x - 7, y)]
        draw.polygon(diamond, outline=OUTLINE, width=4)
        draw.polygon(diamond, outline=color, width=2)
    else:
        draw.line((x - 5, y, x + 5, y), fill=OUTLINE, width=5)
        draw.line((x, y - 5, x, y + 5), fill=OUTLINE, width=5)
        draw.line((x - 5, y, x + 5, y), fill=color, width=2)
        draw.line((x, y - 5, x, y + 5), fill=color, width=2)


def view_panel(source, points, common, size):
    with Image.open(source) as image:
        panel = image.convert('RGB').resize(size, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(panel)
    xy = {key: value * np.array(size) for key, value in points.items()}
    inside = {key: common & np.isfinite(value).all(-1) & ((value >= 0) & (value < size)).all(-1)
              for key, value in xy.items()}
    for key, color in (('reference', REFERENCE), ('predicted', PREDICTION)):
        for i, j in ARM_SEGMENTS:
            if inside[key][i] and inside[key][j]:
                segment = [tuple(xy[key][i]), tuple(xy[key][j])]
                draw.line(segment, fill=OUTLINE, width=5)
                draw.line(segment, fill=color, width=2)
    for key, color in (('camera_mean', MEAN), ('reference', REFERENCE), ('predicted', PREDICTION)):
        for point in xy[key][inside[key]]:
            joint_marker(draw, point, color, key)
    return panel, int(common.sum() - inside['predicted'].sum())


def format_error(points, reference, common):
    errors = np.linalg.norm((points[common] - reference[common]) * IMAGE_SIZE, axis=-1)
    return f'{errors.mean():.2f}' if len(errors) and np.isfinite(errors).all() else '—'


def render(project, results, font_file):
    data = load_predictions(results)
    score, support, first, second, primary = choose_example(data['reference'], data['visible'])
    camera_indices = comparison_cameras(project, data['camera_ids'], primary)
    dataset = project / 'data/training/multiview_poses_v1/views'

    sheet = Image.new('RGB', (1440, 1086), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    fonts = {size: ImageFont.truetype(str(font_file), size) for size in (16, 18, 20, 22, 28, 36)}

    def caption(x, y, text, size=20, color=INK):
        draw.text((x, y), text, fill=color, font=fonts[size])

    caption(48, 30, '同一机位，两种坐姿', 36)
    caption(48, 87, '两行是不同动作。每列使用同一台相机，观察肩、肘和腕的预测位置如何变化。', 22, SUBDUED)
    for x, color, kind, text in (
        (62, REFERENCE, 'reference', 'Blender 参考点'),
        (271, PREDICTION, 'predicted', '图像模型预测'),
        (476, MEAN, 'camera_mean', '训练集平均坐姿投影'),
    ):
        joint_marker(draw, (x, 145), color, kind)
        caption(x + 16, 131, text)

    selected_poses = [str(data['pose_ids'][pose]) for pose in (first, second)]
    columns = (48, 504, 960)
    selection = {'pose_ids': selected_poses,
                 'primary_camera_id': str(data['camera_ids'][primary]),
                 'camera_ids': [str(data['camera_ids'][index]) for index in camera_indices],
                 'primary_common_visible_points': support,
                 'primary_mean_reference_displacement_px': score,
                 'selection_rule': 'Maximum mean reference displacement among pose/camera pairs with at least three common visibility flags, including an elbow or wrist. Ties prefer more common flags, then first occurrence. Auxiliary views come from the same frozen camera triplet.',
                 'panels': []}
    for column, (x, camera) in enumerate(zip(columns, camera_indices)):
        name = str(data['camera_ids'][camera])
        common = data['visible'][first, camera] & data['visible'][second, camera]
        caption(x, 185, f'{"主机位" if column == 0 else "补充机位"}  {name}', 22)
        caption(x, 217, f'两种坐姿共同可见 {common.sum()}/6 点', 16, SUBDUED)
        for row, pose in enumerate((first, second)):
            y = (249, 630)[row]
            pose_id = str(data['pose_ids'][pose])
            points = {key: data[key][pose, camera] for key in ('reference', 'predicted', 'camera_mean')}
            panel, outside = view_panel(dataset / pose_id / f'{name}.png', points, common, (432, 324))
            predicted_error = format_error(points['predicted'], points['reference'], common)
            mean_error = format_error(points['camera_mean'], points['reference'], common)
            confidence = data['confidence'][pose, camera, common]
            confidence_value = float(confidence.mean()) if len(confidence) and np.isfinite(confidence).all() else None
            caption(x, y, pose_id, 20)
            caption(x + 143, y + 3, f'预测 {predicted_error} px   均值 {mean_error} px', 16, SUBDUED)
            sheet.paste(panel, (x, y + 32))
            confidence_text = f'{confidence_value:.2f}' if confidence_value is not None else '—'
            detail = f'点的平均可见置信度 {confidence_text}'
            if outside:
                detail += f'   画面外预测 {outside} 点'
            caption(x, y + 359, detail, 16, SUBDUED)
            selection['panels'].append({'pose_id': pose_id, 'camera_id': name,
                                        'predicted_mean_pixel_error': None if predicted_error == '—' else float(predicted_error),
                                        'training_pose_mean_pixel_error': None if mean_error == '—' else float(mean_error),
                                        'mean_predicted_visibility': confidence_value,
                                        'predicted_points_outside_frame': outside})
    caption(48, 1030, f'按参考点位移选主机位与动作，平均移动 {score:.1f} px。每列仅绘制两种坐姿共同可见的点。', 18, SUBDUED)
    caption(48, 1057, '误差按 192×144 输入图计。可见性由椅子遮挡和骨骼几何近似得到。', 16, SUBDUED)
    sheet.save(results / 'landmark_comparison.png')
    (results / 'landmark_comparison_selection.json').write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(results / 'landmark_comparison.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    args = parser.parse_args()
    render(args.project, args.results, args.font)


if __name__ == '__main__':
    main()
