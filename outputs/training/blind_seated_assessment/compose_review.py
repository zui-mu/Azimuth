"""Compose legible contact sheets from the measured synthetic inputs and renders."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

import json


BG = '#f3f5f7'
INK = '#15293c'
SUB = '#496275'
ACCENT = '#11676b'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def caption(drawing, location, text, size, color=INK, bold=False):
    font = ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',size)
    drawing.text(location,text,font=font,fill=color,anchor='lt')


def paste(canvas, path, x, y, width, height):
    with Image.open(path) as file:
        img=ImageOps.contain(file.convert('RGB'),(width,height),Image.Resampling.LANCZOS)
    canvas.paste(img,(x+(width-img.width)//2,y+(height-img.height)//2))


def references(stage):
    poses=read(stage/'reference_checks.json')['poses']
    image=Image.new('RGB',(1470,990),BG)
    pen=ImageDraw.Draw(image)
    caption(pen,(26,24),'独立验收的 12 个参考姿态',36,bold=True)
    caption(pen,(26,73),'每格左为正面，右为斜视图。行序为双脚着地、前倾伸取、单脚抬起。',20,SUB)
    for index,row in enumerate(poses):
        group,slot=divmod(index,4)
        x,y=26+slot*360,122+group*284
        caption(pen,(x,y),row['id'],22,bold=True)
        hint=row['reference_lift_min_mm']
        detail=f"抬起 {'左脚' if row['raised_side']=='left' else '右脚'} {hint:.1f} mm" if hint is not None else '双脚着地'
        caption(pen,(x,y+31),detail,18,ACCENT)
        full=stage/'cases'/row['id']/'full'
        views=[record['id'] for record in read(full/'cameras.json')]
        for k,view in enumerate(views[:2]):
            paste(image,full/'images'/f'{view}.png',x+k*174,y+66,164,180)
    destination=stage/'reference_contact_sheet.png'
    image.save(destination)
    print(destination)


def demo(stage):
    report=read(stage/'results/evaluation.json')
    pose=report['demo_pose']
    reference=read(stage/'cases'/pose/'reference/quality.json')
    sealed=next(row for row in read(stage/'sealed_manifest.json')['poses'] if row['id']==pose)
    renders=stage/'results/demo'
    figure=Image.new('RGB',(1328,1004),BG)
    pen=ImageDraw.Draw(figure)
    caption(pen,(27,27),'抬脚样本的三视角重建',38,bold=True)
    side='左' if reference['raised_side']=='left' else '右'
    caption(pen,(28,80),f"预选 {pose}  · 参考{side}脚最小离地 {reference['reference_lift_min_mm']:.1f} mm",22,SUB)
    for j,camera in enumerate(sealed['camera_ids']):
        x=195+j*300
        paste(figure,stage/'cases'/pose/'full'/'images'/f'{camera}.png',x,121,150,114)
        caption(pen,(x+158,167),camera,15,SUB)
    caption(pen,(28,164),'三张完整输入',20,bold=True)
    crop=sealed['crop']['camera']
    paste(figure,stage/'cases'/pose/'crop'/'images'/f'{crop}.png',195,244,150,114)
    caption(pen,(28,281),'只裁这一张',20,bold=True)
    caption(pen,(353,282),f'{crop} · 其余两张不变',17,SUB)
    choices=(('reference','参考姿态',None,None),('full_base','完整图 · 姿态模型','full','base'),
             ('full_contact','完整图 · 接触优化','full','contact'),('crop_contact','单张裁切 · 接触优化','crop','contact'))
    for i,(key,title,condition,model) in enumerate(choices):
        x=26+i*326
        caption(pen,(x,375),title,23,bold=True)
        if condition is None:
            label=f"参考最小离地 {reference['reference_lift_min_mm']:.1f} mm"
        else:
            row=next(row for row in report['conditions'][condition][model]['cases'] if row['id']==pose)
            label=f"预测抬脚 {row['predicted_lift_mm']:.1f} mm · 关节误差 {row['joint_mm']:.1f} mm"
        caption(pen,(x,411),label,17,ACCENT)
        for k,view in enumerate(('front','side')):
            paste(figure,renders/f'{key}_{view}.png',x,447+k*263,305,254)
    caption(pen,(28,974),'数值对应图中单个样本。完整结果包含 12 个姿态和两种输入条件。',18,SUB)
    figure.save(renders/'comparison.png')
    print(renders/'comparison.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=('references','demo'))
    parser.add_argument('--stage',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    {'references':references,'demo':demo}[args.kind](args.stage)
