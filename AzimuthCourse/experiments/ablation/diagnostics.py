"""Detailed post-seal diagnostic evidence for all rows."""
import numpy as np
import torch
from .scoring import (make_context, measure_palms, evaluate_thigh_contact, read, D, Z, R, table, setup, deserialize_entries, SIDES, UnifiedV1)
from azimuth.solver.refiner.visual_fidelity import _foot_stations


def pitch(a,b):
    d=np.asarray(b)-np.asarray(a)
    return np.degrees(np.arctan2(d[2],np.linalg.norm(d[:2])))


def main():
    setup()
    results=read(D/'results.json')
    rows=[]
    obs=[]
    ob=[]
    hands=[]
    model=UnifiedV1().eval()
    context=make_context(model.body,model.regions)
    reference_hands=[]
    dev=deserialize_entries(torch.load(Z/'scoped.pt',weights_only=True)['validation'])
    for i,e in enumerate(dev):
        item=e['item']
        r=item['row']
        floor=read(R/r.furniture)['floor_z']
        with np.load(R/r.mesh) as m:
            v=m['vertices']
            j=m['joints_m']
        if r.hand_state=='thigh':
            asset=read(R/r.furniture)
            h=context.hand_measure.score(v,asset,measure_palms(v,asset,context.regions))[r.hand_side]
            reference_hands.append(dict(index=i,**evaluate_thigh_contact(h)))
        ref=_foot_stations(v,model.body.template)
        for a in range(10):
            rec=read(D/f'A{a}/{i:03}.json')
            s=rec['solver']
            for side in SIDES:
                x=rec['gate'][side]
                hands.append(dict(arm=a,index=i,side=side,**{k:x[k] for k in
                    ['state','probabilities','features','boundaries_m','temperature','valid']},
                    abstention=s['rail_abstentions_considered'],route=s['applied_route']))
            for p in s['proposals']:
                if not p.get('upper'):
                    continue
                u=p['upper']
                for m in u['moves']:
                    side=m['side']
                    if not m.get('obstacle_aware_candidates_generated'):
                        continue
                    h=u['before']['hands'][side]
                    ob.append(dict(arm=a,index=i,side=side,branch=p['stage'],rejected=p.get('rejected'),
                        before=h.get('furniture_triangle_counts'),after=u['after']['hands'][side].get('furniture_triangle_counts'),
                        detail=m.get('obstacle_aware_detail'),generated=m['obstacle_aware_candidates_generated'],
                        checked=m['obstacle_aware_checked'],accepted=m['obstacle_aware_accepted'],chosen=s['chosen']))
            if a<=2:
                points=rec['local']['foot_m']
                for n,(k,gt) in enumerate(ref.items()):
                    pt=points[n]
                    if not rec['local']['foot_valid'][n]:
                        continue
                    obs.append(dict(arm=a,index=i,side=k[0],part=k[1],point=pt,ref=gt.tolist(),
                        height_mm=(pt[2]-floor)*1000,ref_height_mm=(gt[2]-floor)*1000,
                        station_error_mm=np.linalg.norm(np.array(pt)-gt)*1000))
            for stage in ['pre','post']:
                x=next(b for b in results if b['arm']==f'A{a}' and b['index']==i and b['stage']==stage)
                with np.load(D/f'A{a}/{i:03}.npz') as z:
                    stations=_foot_stations(z[stage+'_vertices'],model.body.template)
                rows.append(dict(arm=a,index=i,stage=stage,root_m=x['root'],ref_root_m=item['translation'].tolist(),
                    ankle_rad=x['right_ankle_rot'],ref_ankle_rad=item['pose'][8].tolist(),
                    knee_m=x['right_knee_xyz'],ref_knee_m=j[5].tolist(),
                    pitch_deg=pitch(stations['right','heel'],stations['right','forefoot']),
                    ref_pitch_deg=pitch(ref['right','heel'],ref['right','forefoot']),
                    pixel=rec['visual'][stage]['per_point_px'],
                    lower_before=s['lower'].get('before'),choice=x['chosen']))
    for name,data in [('reference_thigh',reference_hands),('gate_details',hands),('obstacle_branches',ob),('foot_stations',obs),('kinematics',rows)]:
        table(name,data)


if __name__=='__main__':
    main()
