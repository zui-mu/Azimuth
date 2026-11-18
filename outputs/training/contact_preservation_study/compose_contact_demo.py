"""Compose the fixed Azimuth contact example from matched Blender renders."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


VARIANTS = (
    ('reference', '参考姿态'),
    ('frozen', '原姿态预测'),
    ('previous_contact', '上轮接触训练'),
    ('bounded_contact', '局部接触训练'),
    ('hip_clearance', '加入髋部修正'),
)
PAPER = '#f3f5f8'
INK = '#142536'
SUBTLE = '#485d71'
ACCENT = '#145d66'


def load_render(path, size):
    with Image.open(path) as image:
        return ImageOps.contain(image.convert('RGB'), size, Image.Resampling.LANCZOS)


def compose(results, regular_font, bold_font):
    demo = results / 'demo'
    report = json.loads((results / 'evaluation.json').read_text(encoding='utf-8'))
    selection = json.loads((demo / 'selection.json').read_text(encoding='utf-8'))
    inputs = json.loads((demo / 'input' / 'cameras.json').read_text(encoding='utf-8'))
    regression = report['assessment']['regression']
    models = regression['models']
    extra = json.loads((results / 'hip_clearance' / 'evaluation.json').read_text(encoding='utf-8'))
    models['hip_clearance'] = extra['assessment']['regression']['model']
    pose_id, cameras, row = selection['pose_id'], selection['camera_ids'], selection['row']
    if [record['id'] for record in inputs] != cameras:
        raise ValueError('Demo images and calibration use different camera orders')
    triplet_index, pose_index = divmod(row, len(regression['pose_ids']))
    if (regression['pose_ids'][pose_index] != pose_id or regression['triplets'][triplet_index] != cameras):
        raise ValueError('Demo sample does not match the saved evaluation')

    figure = Image.new('RGB', (1540, 1004), PAPER)
    draw = ImageDraw.Draw(figure)

    def caption(x, y, value, size=20, *, strong=False, fill=INK):
        font = ImageFont.truetype(str(bold_font if strong else regular_font), size)
        draw.text((x, y), value, font=font, fill=fill, anchor='lt')

    caption(32, 26, '同一组三张照片的脚底接触对照', 35, strong=True)
    caption(33, 76, f'固定回归示例 {pose_id} · 上排正面，下排侧面', 20, fill=SUBTLE)
    caption(33, 138, '三张输入照片', 22, strong=True)
    for index, camera in enumerate(cameras):
        x = 260 + index * 253
        image = load_render(demo / 'input' / 'images' / f'{camera}.png', (172, 120))
        figure.paste(image, (x, 111))
        caption(x + 176, 145, camera, 16, fill=SUBTLE)

    for column, (key, label) in enumerate(VARIANTS):
        x = 32 + column * 299
        highlighted = key == 'hip_clearance'
        if highlighted:
            draw.rounded_rectangle((x - 8, 248, x + 291, 944), radius=8, fill='#e2f0f0')
        caption(x, 256, label, 23, strong=True, fill=ACCENT if highlighted else INK)
        if key == 'reference':
            caption(x, 292, 'Blender 合成参考', 17, fill=SUBTLE)
            caption(x, 319, '提供姿态和接触评分标签', 16, fill=SUBTLE)
        else:
            model = models[key]
            geometry = model['geometry']['cases'][row]
            if (geometry['pose_id'], geometry['camera_ids']) != (pose_id, cameras):
                raise ValueError(f'Demo inputs differ for {key}')
            joints = model['pose']['by_triplet'][triplet_index]['correct']['per_pose_13_joint_mm'][pose_index]
            ground = geometry['predicted_mesh']['ground_penetration_mm']
            contact = geometry['contact']['feet']
            sites = f"{contact['predicted_contact_count']}/{contact['true_contact_count']}"
            chair = '椅子相交' if geometry['chair_intersection'] else '椅子未检出相交'
            caption(x, 292, f'关节 {joints:.2f} mm　穿地 {ground:.3f} mm', 17, fill=SUBTLE)
            caption(x, 319, f'{chair}　脚底接触 {sites}', 16, fill=SUBTLE)

        for top, view in ((354, 'front'), (645, 'side')):
            image = load_render(demo / f'{key}_{view}.png', (282, 282))
            figure.paste(image, (x, top))

    draw.line((32, 953, 1507, 953), fill='#c8d2dc', width=1)
    caption(32, 966, '脚底接触按参考应接触部位计数。各项数值对应图中这组三张照片。', 18, fill=SUBTLE)
    path = demo / 'comparison.png'
    figure.save(path)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path(__file__).resolve().parent / 'results')
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    parser.add_argument('--bold-font', type=Path, default=Path('C:/Windows/Fonts/msyhbd.ttc'))
    args = parser.parse_args()
    print(compose(args.results, args.font, args.bold_font))
