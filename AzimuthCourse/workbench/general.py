"""General-mode integration for Studio. Only operator-registered jobs and owned results."""
import base64
import json
from pathlib import Path
import os
import threading
import sys
import uuid
import time
import subprocess
import numpy as np
from .data import ROOT,read,digest

def catalog(directory):
    if not directory:return {}
    directory=Path(directory).resolve()
    paths=[directory] if (directory/'job.json').is_file() else sorted(p.parent for p in directory.glob('*/job.json'))
    return {p.name:p for p in paths if p.resolve().is_relative_to(directory)}

def packet(case,out=None):
    import igl,cv2
    from .measurement import LOW, checked_final, measurements, selected_evidence
    from azimuth.general.consistency import EDGES
    from azimuth.general.pipeline import prepare
    job,off,floor,views,cams,mesh=prepare(case,True)
    data=dict(verts=(mesh.vertices-off).tolist(),faces=mesh.faces.tolist(),floor=float(floor-off[2]),cameras=[],photos=[],edges=EDGES)
    def uri(im):
        return 'data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',im)[1]).decode()
    for i,v in enumerate(views):
        raw=v.native
        im=cv2.imdecode(np.fromfile(job['rgb'][i],np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        if im is None or im.shape[:2]!=(raw['height'],raw['width']):raise ValueError('标定画幅不匹配')
        data['cameras'].append(dict(raw,t=(np.array(raw['t'])+np.array(raw['R'])@off).tolist(),rgb=uri(im)))
        if out:
            obs=np.load(out/'observations/body12_raw.npz')
            ok=obs['valid'][i];xy=np.nan_to_num(obs['uv_px'][i]).round().astype(int)
            for a,b in EDGES:
                if ok[a] and ok[b]:cv2.line(im,tuple(xy[a]),tuple(xy[b]),(60,195,250),2,cv2.LINE_AA)
            for j,p in enumerate(xy):
                if ok[j]:cv2.circle(im,tuple(p),4,(110,232,38) if j%2==0 else (255,125,30),-1)
            data['photos'].append(uri(im))
    if out:
        state=read(out/'run.json')
        if state['job_sha256']!=digest(case/'job.json'):raise ValueError('案例输入已改变')
        rec=out/'reconstruction';choice=read(rec/'candidate_selection.json')
        joints,vertices,faces=checked_final(out,state,choice)
        stats={};stages={}
        selected=selected_evidence(out,choice)
        for tag in ['initial_pose','T4','C2','C3','C4','T5','fitted_pose']:
            f=rec/(tag+'.npz')
            if not f.exists():continue
            with np.load(f) as r:
                stages[tag]=dict(v=(r['vertices']-off).round(6).tolist(),j=(r['joints']-off).tolist())
                data['bodyFaces']=r['faces'].tolist()
        for key in ('raw_triangulation','corrected_triangulation','calibrated','reliability','selected'):
            f=out/'skeleton'/(key+'.npz')
            if not f.exists():continue
            with np.load(f) as r:
                if not {'valid_3d','points_m','bone_residual'}.issubset(r.files):continue
                rel=r.get('reliability_3d')
                stats[key]=dict(p=np.nan_to_num(r['points_m']-off).tolist(),ok=r['valid_3d'].tolist(),
                    low=(rel<LOW).tolist() if rel is not None else [False]*12,anomalies=int(np.sum(abs(r['bone_residual'][:8])>.2)),
                    swaps=int(np.sum(r['assignment']!=np.arange(12))//2) if 'assignment' in r else None)
        # final/ is already in furniture space. Do not subtract registration again.
        stages['T7']=dict(v=vertices.tolist(),j=joints.tolist())
        data.update(bodyFaces=faces.tolist(),measurements=measurements(joints,selected,choice))
        data.update(observations=stats,stages=stages,choice=choice,run=state,
            before=read(out/'geometry/before.json'),after=read(out/'geometry/after.json'))
    return data

def launch(studio,key,export=False,policy='legacy'):
    if policy not in ('legacy','cp2_guarded_v1','cp2_recovery_v2','cp2_evidence_v3'):raise ValueError('未知选支策略')
    with studio.lock:
        if studio.closing or studio.job['state'] in ('validating','running','cancelling'):raise ValueError('正在执行另一任务')
        path=studio.general[key]
        rid=uuid.uuid4().hex
        out=studio.folder/'general'/rid
        if not out.resolve().is_relative_to(studio.folder.resolve()):raise ValueError('输出越界')
        if export:source=owned(studio,key)
        job=dict(id=rid,mode='general',state='running',key=key,start=time.time(),lines=[],done=[],cancel=False)
        studio.job=job
        def work():
            try:
                args=[sys.executable,'-B','-u',str(ROOT/'main.py'),'--pipeline','general','--case',str(path),
                    '--asset-root',str(studio.general_assets),'--output',str(out)]
                if not export:args+=['--selection-policy',policy]
                if export:
                    args+=['--export-general',str(source),'--blender',str(studio.blender)]
                with studio.lock:
                    if job['cancel']:raise ValueError('已取消')
                    proc=studio.proc=subprocess.Popen(args,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                        encoding='utf8',errors='replace',env=dict(os.environ,PYTHONUTF8='1',TMP=str(studio.folder),TEMP=str(studio.folder)),start_new_session=os.name!='nt')
                with proc.stdout as stream:
                    for line in stream:job['lines'].append(line.strip()[:350])
                if proc.wait():raise ValueError(' '.join(job['lines'][-2:]))
                with studio.lock:
                    if job['cancel']:raise ValueError('已取消')
                    if export:
                        if read(out/'verification.json')['status']!='PASS':raise ValueError('回读失败')
                        studio.blends[key]=(out/'interaction.blend',digest(out/'interaction.blend'))
                    else:
                        if read(out/'run.json')['status']!='COMPLETE':raise ValueError('无完成收据')
                        studio.runs[key]=(out,{p:digest(p) for p in out.rglob('*') if p.is_file()})
                        studio.blends.pop(key,None)
                    job.update(state='complete',done=[rid])
            except Exception as exc:
                job.update(state='cancelled' if job['cancel'] else 'failed',error=str(exc))
            finally:
                job['end']=time.time()
        studio.thread=threading.Thread(target=work)
        studio.thread.start()
        return rid

def owned(studio,key):
    out,hashes=studio.runs[key]
    if (out.resolve()!=out or not out.is_relative_to(studio.folder.resolve())
            or {p for p in out.rglob('*') if p.is_file()}!=set(hashes)
            or any(not p.resolve().is_relative_to(out) or digest(p)!=h for p,h in hashes.items())):
        raise ValueError('结果身份已改变，已停止测量')
    return out

def api(studio,a):
    op=a['op'];key=a.get('key')
    if op=='general-list':return list(studio.general)
    if op=='general-start':return launch(studio,key,policy=a.get('selection_policy','legacy'))
    if op=='general-export':return launch(studio,key,True)
    if op=='general-scene':
        result=owned(studio,key) if key in studio.runs else None
        if a.get('expected') and (result is None or result.name!=a['expected']):
            raise ValueError('结果不属于当前任务，已停止测量')
        scene=packet(studio.general[key],result)
        if result:scene['run_id']=result.name
        return scene
    if op=='general-open':
        target=owned(studio,key)
        if a.get('blend'):
            target,h=studio.blends[key]
            if digest(target)!=h:raise ValueError('导出文件已改变')
        if not target.resolve().is_relative_to(studio.folder.resolve()):raise ValueError('越界')
        os.startfile(target)
        return True
    raise ValueError('未知操作')
