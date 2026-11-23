"""Build matched three-view overlays and exact meshes from the stored results."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from assess_conditions import FACTORS, HERE, feet, folder_for, read, write

LINKS = ((0,1),(0,2),(0,3),(1,4),(2,5),(4,7),(5,8),(7,10),(8,11),(3,6),(6,9),(9,12),
         (12,15),(9,13),(9,14),(13,16),(14,17),(16,18),(17,19),(18,20),(19,21))


def projection(image, camera, reference, prediction):
    draw = ImageDraw.Draw(image)
    R = np.asarray(camera['R']).T
    K = np.asarray(camera['K']).T
    for joints,color in ((reference,(15,215,240)),(prediction,(250,112,43))):
        uv = (np.asarray(joints)@R+np.asarray(camera['t']))@K
        xy = (uv[:,:2]/uv[:,2:]).tolist()
        for a,b in LINKS:
            draw.line((*xy[a],*xy[b]),fill=color,width=2)
        for x,y in xy:
            draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
    return image


def overlay(destination, reference, variant):
    canvas = Image.new('RGB',(1536,850),(22,30,37))
    draw = ImageDraw.Draw(canvas)
    label = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',17)
    draw.text((12,11),'Reference joints', font=label,fill=(15,215,240))
    draw.text((170,11),'Reconstructed joints', font=label,fill=(250,112,43))
    for i,row in enumerate((reference,variant)):
        origin = 39+i*405
        name = row['condition']
        draw.text((12,origin),f'{name}  |  {row["id"]}', font=label, fill=(245,246,245))
        path = folder_for(row,name)
        for j,camera in enumerate(read(path/'cameras.json')):
            with Image.open(path/camera['image']) as original:
                img = projection(original.convert('RGB'),camera,row['actual_joint_positions'],row['reconstructed_joints'])
                canvas.paste(img,(j*512,origin+22))
    canvas.save(destination)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    runtime = feet.previous.Runtime()
    evaluation = read(HERE/'results/evaluation.json')
    baseline = {x['id']:x for x in evaluation['cases'] if x['condition']=='base'}
    result = {}
    for factor, conditions in FACTORS.items():
        candidates = [x for x in evaluation['cases'] if x['condition'] in conditions]

        def priority(row):
            original = baseline[row['id']]
            delta = np.asarray(row['reconstructed_joints'])-np.asarray(original['reconstructed_joints'])
            return (original['success'] and not row['success'],
                    float(np.linalg.norm(delta,axis=1).mean()))

        picked = max(candidates,key=priority)
        original = baseline[picked['id']]
        target = HERE/'demo'/factor
        target.mkdir(parents=True,exist_ok=True)
        for name,row in (('baseline',original),('variation',picked)):
            destination = target/name
            feet.base.shared.lift.export(destination,runtime.body,torch.tensor(row['pose']),torch.tensor(row['translation']))
        overlay(target/'projection.png',original,picked)
        result[factor] = dict(id=picked['id'],furniture=picked['furniture'],condition=picked['condition'],
                            baseline_passed=original['success'],changed_passed=picked['success'],
                            paired_joint_difference_mm=float(priority(picked)[1]*1000))
    write(HERE/'demo/examples.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
