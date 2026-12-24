"""Inventory and public-only zero-update checks."""
from .manifest import *
from .dataset import open_split,features,targets,load_reference_pose
from training.datasets.local_correction_dataset import load_rows,validate_split_identity
from azimuth.prediction.unified._core.keypoint_observation import observation
import torch

def summary(values):
    return np.round(np.percentile(values,[0,50,100]),4).tolist() if len(values) else []

def geometry(rows):
    bases={}
    meta={g['spec']['family']:g['meta'] for g in families() if g['spec']['split']!='sealed_holdout'}
    for x in rows:
        if not x['lift_side']:
            bases[x['family_id'],x['hand_state']]=np.load(R/x['mesh'])['joints_m']
    for x in rows:
        if x['appearance']!='plain':continue
        j=np.load(R/x['mesh'])['joints_m']
        c=read(R/x['geometry_checks'])
        g=c['official_score']['geometry']
        cad=read(R/x['furniture'])
        s=x['hand_side']
        mode=x['hand_state']
        lift=x['lift_side']
        i=0 if lift=='left' else 1
        fam=x['family_id']
        side_gaps=g['seat_gap_mm']
        fg=g['feet_gap_mm']
        rail=cad['armrests'][s]
        joint=7+i
        q,t=load_reference_pose(R/x['pose'])
        yield dict(id=x['parent_id'],family=fam,split=x['split'],role=x['access_role'],hand=mode,side=s,
            foot=x['foot_state'],origin='new' if fam in meta else 'old',
            lift_mm=min(fg[lift].values()) if lift else None,
            dy_mm=float((j[joint,1]-bases[fam,mode][joint,1])*1000) if lift else None,
            proposed_mm=meta[fam]['proposal_mm'][i] if lift and fam in meta else None,
            seat=''.join(k[0] for k in a.SIDES if side_gaps[k] is not None and -.1<=side_gaps[k]<=5),
            seat_left=side_gaps['left'],seat_right=side_gaps['right'],cad_mm=g['maximum_sampled_penetration_mm'],
            ground_mm=g['ground_penetration_mm'],floor_min_mm=g['floor_minimum_gap_mm'],
            rail_z_mm=rail['z']*1000,width_mm=np.ptp(rail['x'])*1000,
            palm2_mm=sorted(c['palms'][s]['region_gap_mm'].values())[1] if mode=='rail' else None,
            **{k+'_'+part:fg[k][part] for k in a.SIDES for part in ('heel','forefoot')},
            **{k+'_ankle_x_deg':float(np.rad2deg(q[7+n,0].item())) for n,k in enumerate(a.SIDES)})

def main():
    torch.set_num_threads(1)
    prot=read(D/'protocol_course9d.json')
    assert all(sha(Path(k))==h for k,h in prot['source'].items())
    assert all(sha(R/k)==h for k,h in prot['identities'].items())
    assert all(sha(Path(k))==h for k,h in read(Path(os.environ['OLD'])/'handoff.json')['source'].items())
    assert sha(D/'protocol_course9d.json')==(D/'protocol_course9d.sha256').read_text()
    body=a.BodyModel(T)
    palms=a.palm_regions(body)
    manifest=D/'manifests'
    obs=[]
    public=[]
    splits=[]
    charts={}
    counts={}
    for split in ('train','development'):
        active=open_split(split)
        rows=read(manifest/('inventory_'+split+'.json'))['rows']
        public.extend(rows)
        local=[]
        for x in rows:
            rec=read(R/x['observation'])
            assert rec['weights']==prot['detector'] and len(rec['observations'])==3
            for v in rec['observations']:
                if v['box'] is not None:
                    assert np.shape(v['xy'])==(133,2) and len(v['valid'])==133
                for pt in v['points'].values():
                    assert pt==observation(v.get('xy'),v.get('scores'),pt['model_index'],dict(width=512,height=384),rec['threshold'])
                obs.append(dict(sample=x['sample_id'],split=split,source=x['source_identity'],view=v['camera_id'],
                    found=int(v['box'] is not None),used=sum(p['valid'] for p in v['points'].values()),
                    points133=sum(v.get('valid') or []),seconds=v['seconds'],error=v.get('error')))
        for x in active:
            line,img,cam,cad,context=features(x)
            labels,q,t=targets(x,body,palms)
            assert list(img.shape)==[3,3,120,160] and torch.isfinite(cam).all()
            line.update(labels,family=x['family_id'],numeric_pose_sha256=x['pose_sha256'],pose_anchor=x['parent_id'],
                        images=[dict(sha256=h) for h in x['image_sha256'].values()])
            local.append(line)
        p=manifest/('local_'+split+'.json')
        save(p,dict(rows=local))
        splits.append(load_rows(p))
        counts[split]=dict(groups=len(rows),active=len(active),poses=len(active)//2,
            families=len(active)//18,combos=Counter(x['hand_state']+'_'+x['foot_state'] for x in active),
            hands=Counter(x['hand_side'] for x in active),appearance=Counter(x['appearance_version'] for x in active),
            valid3d=summary([sum(z[0] for z in l['quality']) for l in local]))
    validate_split_identity(*splits)
    sealed=read(manifest/'sealed_holdout_manifest.json')['rows']
    assert all(x['observation'] is None for x in sealed)
    grid=defaultdict(set)
    for x in public+sealed:
        grid[x['family_id']].add((x['hand_state'],x['foot_state'],x['appearance']))
    assert all(len(c)==18 for c in grid.values())
    fam=families()
    errs=[]
    for g in fam:
        assert all(sha(R/k)==h for k,h in g['hashes'].items())
        for n,reason in enumerate(g['failures']):
            errs.append(dict(family=g['spec']['family'] if g['spec']['split']!='sealed_holdout' else 'sealed',attempt=n,
                             reason=reason if g['spec']['split']!='sealed_holdout' else 'geometry rejected'))
    table('generation_failures',errs)
    table('generated_families',[dict(**g['spec'],failed_attempts=len(g['failures']),seconds=g['seconds']) for g in fam if g['spec']['split']!='sealed_holdout'])
    table('generated_samples',[x for x in public if x['source_identity']!='original'],
          ['sample_id','parent_id','family_id','split','access_role','appearance_version','pose_sha256','mesh_sha256','observation_sha256'])
    geo=list(geometry(public))
    table('geometry_quality',geo)
    table('observation_quality',obs)
    for name,subset in [('old',[r for r in geo if r['origin']=='old']),('new',[r for r in geo if r['origin']=='new']),
                        ('clean',[r for r in geo if r['role']!='quarantine'])]:
        lifted=[r for r in subset if r['lift_mm']]
        charts[name]=dict(seat=Counter(r['seat'] for r in subset),lift=summary([r['lift_mm'] for r in lifted]),
            same=summary([abs(r['dy_mm']) for r in lifted if r['side']==r['foot']]),
            opposite=summary([abs(r['dy_mm']) for r in lifted if r['side']!=r['foot']]),
            signed=summary([r['dy_mm'] for r in lifted]),palm2=summary([r['palm2_mm'] for r in subset if r['hand']=='rail']),
            direction=Counter(r['side']+'_'+r['foot']+('_forward' if r['dy_mm']>0 else '_back') for r in lifted))
    qc={}
    for s in ['original','supp','train','development']:
        vv=[r for r in obs if r['source']==s]
        qc[s]=dict(images=len(vv),detected=sum(r['found'] for r in vv),valid22=sum(r['used'] for r in vv),
                   valid133=sum(r['points133'] for r in vv),errors=sum(bool(r['error']) for r in vv))
    save(D/'dataset_summary.json',dict(public=counts,geometry=charts,observations=qc,sealed_groups=len(sealed),
          attempted=len(errs)+len(fam),rejected=len(errs),completed=len(fam),new_groups=len(public)+len(sealed)-144))
    print(counts,qc)

if __name__=='__main__':
    main()
