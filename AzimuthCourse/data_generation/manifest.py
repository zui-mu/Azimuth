"""Bind geometry, pixels and observations. No evaluation of sealed rows."""
from .generate import *
from .dataset import _pose_signature,load_reference_pose
from collections import Counter,defaultdict
from PIL import Image
import csv

def table(name,rows,keys=None):
    with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=keys or list(rows[0]),extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)

def families():
    return [read(D/'quality'/f'd9_{i:02}.json') for i in range(16)]

def source(stage):
    if stage=='original':
        for x in old():
            yield x,x['id'],x['views'],x['appearance'],x['image_sha256']
    else:
        for t,x in zip(read(D/(stage+'.json')),read(D/(stage+'_rows.json')),strict=True):
            rec=read(R/t['views']/'render.json')
            assert rec['task']==t and sha(R/x['mesh'])==t['mesh_sha'] and x['mesh']==t['mesh']
            assert all(err<.001 and margin>0 for err,margin,cad in rec['qc'])
            yield x,t['key'],t['views'],t['appearance'],rec['images']

def compile_row(stage,x,key,views,style,images,require=True):
    split='development' if x['split']=='validation' else x['split']
    hidden=split=='sealed_holdout'
    ref=R/x['pose']
    cad=R/x['furniture']
    obj=cad.parent/read(cad)['mesh']
    folder=R/views
    assert sha(folder/'cameras.json')==read(D/'protocol_course9d.json')['historical'][0]['cameras_sha256']
    assert read(folder/'registration.json')['furniture']==x['furniture_id']
    assert _pose_signature(ref)==x['pose_sha256']
    for name,h in images.items():
        assert sha(folder/name)==h
        with Image.open(folder/name) as im:
            assert im.size==(512,384) and im.format=='PNG'
            im.verify()
    obs=D/'observations'/stage/(key+'.json')
    if hidden:
        assert not obs.exists()
    elif require:
        assert sha(obs)==obs.with_suffix('.sha').read_text()
    is_new=stage not in ('original','supp')
    checks=read(R/x['checks'])
    assert checks['passed'] and all(checks['gates'].values())
    if not is_new:
        assert all(sha(R/item['path'])==item['sha256'] for item in x['receipts'])
    return dict(sample_id=key,family_id=x['family'],parent_id=x.get('case',x['id']),split=split,
        pose_sha256=x['pose_sha256'],pose_file_sha256=sha(ref),mesh_sha256=sha(R/x['mesh']),
        furniture_id=x['furniture_id'],geometry_identity=sha(obj),cad_sha256=sha(cad),
        hand_state=x['hand_state'],hand_side=x['hand_side'],foot_state=x['foot_mode'],lift_side=x['lift_side'],
        rail_contact=[x['hand_state']=='rail' and s==x['hand_side'] for s in a.SIDES],
        thigh_contact=[x['hand_state']=='thigh' and s==x['hand_side'] for s in a.SIDES],
        support_feet=[s for s in a.SIDES if s!=x['lift_side']],appearance=style,
        appearance_version=('legacy' if stage=='original' else 'workbench_523')+'_'+style,
        camera_ids=[c['id'] for c in read(folder/'cameras.json')],image_sha256=images,
        cameras_sha256=sha(folder/'cameras.json'),registration_sha256=sha(folder/'registration.json'),
        observation=None if hidden else rel(obs),observation_sha256=sha(obs) if obs.exists() else None,
        reference_pose=x['pose'],reference_mesh=x['mesh'],geometry_checks=x['checks'],checks_sha256=sha(R/x['checks']),
        generation_seed=design(int(x['family'][-2:]))['seed'] if is_new else None,
        source_identity=stage,version='course9d_v1',access_role='sealed_once_after_freeze' if hidden else split,
        views=views,pose=x['pose'],mesh=x['mesh'],furniture=x['furniture'])

def isolation(rows,quarantine):
    bypose=defaultdict(list)
    scopes=defaultdict(dict)
    for x in rows:
        bypose[x['pose_sha256']].append(x)
        for k in ('family_id','parent_id','mesh_sha256','pose_sha256','geometry_identity'):
            assert scopes[k].setdefault(x[k],x['split'])==x['split'],k
        for h in x['image_sha256'].values():
            assert h not in scopes['rgb'],'same RGB'
            scopes['rgb'][h]=x['split']
    for pair in bypose.values():
        assert sorted(v['appearance'] for v in pair)==['plain','varied']
        for k in ('parent_id','mesh_sha256','cad_sha256','cameras_sha256','family_id','split','pose_file_sha256'):
            assert pair[0][k]==pair[1][k]
    assert len(scopes['mesh_sha256'])==len(bypose)
    single=[v[0] for v in bypose.values()]
    pts=np.stack([np.load(R/x['mesh'])['joints_m'][:22] for x in single])*1000.
    pts-=pts[:,:1].copy()
    swaps=[0,2,1,3,5,4,6,8,7,9,11,10,12,14,13,15,17,16,19,18,21,20]
    split=np.array([x['split'] for x in single])
    fam=np.array([x['family_id'] for x in single])
    result=dict(counts={k:len(v) for k,v in scopes.items()},poses=len(single))
    for k,v in [('direct',pts),('mirror',pts[:,swaps]*[-1,1,1])]:
        errors=np.array([np.linalg.norm(v-point,axis=2).mean(1) for point in pts])
        cross=errors[split[:,None]!=split]
        rank={'train':0,'development':1,'sealed_holdout':2}
        for i,j in zip(*np.where((errors<5)&(split[:,None]!=split))):
            if rank[split[i]]<rank[split[j]]:
                quarantine.add(str(fam[i]))
        result[k]=dict(min_cross_mm=float(cross.min()),cross_lt5=int((cross<5).sum()//2),
            separate_families_lt5=int((errors[fam[:,None]!=fam]<5).sum()//2))
    result['quarantined_families']=sorted(quarantine)
    return result

def assemble(require=True):
    allrows=[compile_row(stage,*args,require=require) for stage in ('original','supp','train','development','sealed_holdout') for args in source(stage)]
    blocked=set()
    raw=isolation(allrows,blocked)
    for x in allrows:
        if x['family_id'] in blocked:
            x['access_role']='quarantine'
    res=isolation([x for x in allrows if x['access_role']!='quarantine'],set())
    save(D/'duplicate_check.json',dict(before=raw,after=res,priority='sealed > development > train; exclude entire lower priority family, no reassignment'))
    print(res)
    assert all(res[k]['cross_lt5']==0 for k in ('direct','mirror'))
    if not require:return
    outputs={}
    def emit(name,rows):
        p=D/'manifests'/(name+'.json')
        save(p,dict(version='course9d_v1',rows=rows))
        outputs[p.name]=sha(p)
    for split in ('train','development'):
        rows=[x for x in allrows if x['split']==split]
        emit('combined_'+split+'_v2',[x for x in rows if x['access_role']==split])
        emit('inventory_'+split,rows)
        emit('new_'+split,[x for x in rows if x['source_identity']==split])
        emit('original_'+('train' if split=='train' else 'dev')+'_supplement',[x for x in rows if x['source_identity']=='supp'])
    emit('sealed_holdout_manifest',[x for x in allrows if x['split']=='sealed_holdout'])
    emit('hard_negatives',[])
    save(D/'split_isolation.json',dict(manifest_hashes=outputs,checks=res,hidden_legacy='not accessed or compared',sealed='no detection; single evaluation requires frozen selection and separate authorization'))

if __name__=='__main__':
    assemble()
