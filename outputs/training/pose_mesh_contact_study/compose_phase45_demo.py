"""Compose a Chinese-labeled single-case Azimuth comparison from saved renders."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


VARIANTS = (
    ('reference', '参考姿态'),
    ('stage4', '第 4 步模型'),
    ('pose_only', '姿态监督'),
    ('mesh', '姿态与网格监督'),
    ('mesh_contact', '加入接触约束'),
)
PAPER = '#f3f5f8'
INK = '#142536'
SUBTLE = '#485d71'


def load_render(path, size):
    with Image.open(path) as image:
        return ImageOps.contain(image.convert('RGB'), size, Image.Resampling.LANCZOS)


def compose(results, regular_font, bold_font):
    demo = results / 'demo'
    report = json.loads((results / 'evaluation.json').read_text(encoding='utf-8'))
    variants = report['variants']
    first_case = variants['stage4']['geometry']['cases'][0]
    pose_id, cameras = first_case['pose_id'], first_case['camera_ids']
    figure = Image.new('RGB', (1540, 988), PAPER)
    draw = ImageDraw.Draw(figure)

    def caption(x, y, value, size=20, *, strong=False, fill=INK):
        font = ImageFont.truetype(str(bold_font if strong else regular_font), size)
        draw.text((x, y), value, font=font, fill=fill, anchor='lt')

    caption(32, 26, '同一组三张照片的姿态与接触对照', 35, strong=True)
    caption(33, 75, f'留出示例 {pose_id} · 上排正面，下排侧面', 20, fill=SUBTLE)
    caption(33, 135, '三张输入照片', 22, strong=True)
    for index, camera in enumerate(cameras):
        x = 260 + index * 253
        image = load_render(demo / 'input' / 'images' / f'{camera}.png', (172, 120))
        figure.paste(image, (x, 109))
        caption(x + 176, 143, camera, 16, fill=SUBTLE)

    for column, (key, label) in enumerate(VARIANTS):
        x = 32 + column * 299
        caption(x, 258, label, 23, strong=True)
        if key == 'reference':
            caption(x, 291, 'Blender 合成参考', 17, fill=SUBTLE)
            caption(x, 315, '提供姿态与接触评分标签', 16, fill=SUBTLE)
        else:
            variant = variants[key]
            geometry = variant['geometry']['cases'][0]
            if (geometry['pose_id'], geometry['camera_ids']) != (pose_id, cameras):
                raise ValueError(f'Demo inputs differ for {key}')
            joints = variant['pose']['by_triplet'][0]['correct']['per_pose_13_joint_mm'][0]
            mesh = geometry['mesh_mpvpe_mm']
            ground = geometry['predicted_mesh']['ground_penetration_mm']
            chair = '检出椅子相交' if geometry['chair_intersection'] else '椅子未检出相交'
            caption(x, 291, f'关节 {joints:.1f} mm　顶点 {mesh:.1f} mm', 17, fill=SUBTLE)
            caption(x, 315, f'{chair}　穿地 {ground:.2f} mm', 16, fill=SUBTLE)

        for top, view in ((345, 'front'), (636, 'side')):
            image = load_render(demo / f'{key}_{view}.png', (282, 282))
            figure.paste(image, (x, top))

    draw.line((32, 940, 1507, 940), fill='#c8d2dc', width=1)
    caption(32, 951, '图中误差和接触状态仅对应这个示例。完整汇总覆盖预先固定的全部留出输入。', 18, fill=SUBTLE)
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
