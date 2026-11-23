"""Select illustrative matched inputs and export the A/B/C meshes and overlays."""
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from direct_model import HERE,RESULTS,read,write
from predict_direct import predict
from demo_evidence import projection


def materialize(name,rows):
    first=rows['A']
    folder=HERE/'captures'/first['look']/'cases'/first['id']/'views'
    place=HERE/'demo'/name
    model=HERE/'furniture'/first['asset']
    reference=HERE/'references/cases'/first['id']/'reference/mesh.npz'
    cameras=read(folder/'cameras.json')
    with np.load(reference,allow_pickle=False) as data:
        gold=data['joints_m'][:22].copy()
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',18)
    canvas=Image.new('RGB',(1536,1700),(23,31,39))
    draw=ImageDraw.Draw(canvas)
    draw.text((12,9),'Reference joints',font=font,fill=(15,215,240))
    draw.text((176,9),'Reconstructed joints',font=font,fill=(250,112,43))
    captions=(('input','Input images'),('A','A  Current fusion'),('B','B  Calibrated 3D arm evidence'),
              ('C','C  Calibrated 3D arm evidence and contact loss'))
    for n,(key,label) in enumerate(captions):
        top=33+416*n
        draw.text((12,top+2),label,font=font,fill=(248,248,248))
        for i,record in enumerate(cameras):
            with Image.open(folder/record['image']) as source:
                panel=source.convert('RGB')
                if key!='input':
                    panel=projection(panel,record,gold,rows[key]['joints'])
                canvas.paste(panel,(512*i,top+28))
    for arm in ('A','B','C'):
        if not (place/arm/'checks.json').is_file():
            actual=predict(folder,model,place/arm,arm)
        else:
            actual=read(place/arm/'checks.json')['passed']
        assert actual==(rows[arm]['collision_free'] and rows[arm]['seat_supported'])
        np.testing.assert_allclose(read(place/arm/'checks.json')['raw_69'],rows[arm]['raw_69'],atol=3e-6,rtol=0)
    canvas.save(place/'projection.png')
    meta=dict(id=first['id'],look=first['look'],asset=first['asset'],
              groups={key:{field:row[field] for field in ('collision_free','seat_supported','complete','projection_px','metrics',
                                                          'intersecting_triangles','floor_hit')} for key,row in rows.items()})
    print(name,first['id'],first['look'],{key:row['complete'] for key,row in rows.items()},flush=True)
    return meta


def wrist(row):
    return row['metrics']['wrist_mm'][int(row['metrics']['active_side']=='right')]


def main():
    import torch
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    data=read(RESULTS/'blind.json')['models']
    choices=[dict(zip(('A','B','C'),entries,strict=True)) for entries in
             zip(*(data[x]['cases'] for x in ('A','B','C')),strict=True)]
    arm=max((row for row in choices if row['A']['metrics']['active_side'] is not None),
            key=lambda row:(not row['A']['metrics']['good'] and row['B']['metrics']['good'],
                            wrist(row['A'])-wrist(row['B'])))
    contact=max((row for row in choices if row['A']['id']!=arm['A']['id']),
                key=lambda row:(row['C']['complete'] and not row['B']['complete'],
                                row['C']['collision_free'] and not row['B']['collision_free'],
                                row['B']['floor_hit']-row['C']['floor_hit']))
    write(HERE/'demo/choices.json',dict(arm=materialize('arm',arm),contact=materialize('contact',contact)))


if __name__=='__main__':
    main()
