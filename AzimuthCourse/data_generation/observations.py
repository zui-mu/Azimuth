"""Frozen detection only. No pose/label inputs to per-image observation."""
from .generate import D,R,sha,read,save
import time,sys,cv2,numpy as np
from azimuth.core.assets import configure_asset_root,unified_asset_files
from azimuth.prediction.unified.frontend import POINT_NAMES,POINT_INDICES,observation,_asset_file,local_cameras
from azimuth.prediction.unified._core import dwpose as w
from azimuth.solver.refiner.visual_fidelity import build_visual_context

def assets():
    configure_asset_root(None)
    a=unified_asset_files()
    return [_asset_file(a,k) for k in ('yolox_l.onnx','dw-ll_ucoco_384.onnx','config.json')]

def observe(net,bgr,camera,cut):
    tic=time.monotonic()
    data,ratio=w._detector_input(bgr)
    net.detector.setInput(data)
    pred,=net.detector.forward(net.detector_outputs)
    box=w._best_person_box(pred,ratio)
    points=scores=None
    if box is not None:
        crop,center,scale=w._pose_input(bgr,box)
        net.pose.setInput(crop)
        points,scores=w._pose_decode(net.pose.forward(net.pose_outputs),center,scale)
        assert points.shape==(133,2) and np.isfinite(points).all() and np.isfinite(scores).all()
    return dict(camera_id=camera['id'],box=box,confidence=float(max(pred[0,:,4]*pred[0,:,5])),
        xy=points,scores=scores,valid=None if points is None else (scores>=cut)&(points>=0).all(1)&(points<[512,384]).all(1),
        points={n:observation(points,scores,i,camera,cut) for n,i in zip(POINT_NAMES,POINT_INDICES,strict=True)},
        seconds=time.monotonic()-tic,size=[512,384])

def run(stages):
    cv2.setNumThreads(8)
    y,p,c=assets()
    cut=read(c)['keypoint_confidence_min']
    hashes={v.name:sha(v) for v in (y,p,c)}
    net=w.DWPose(detector_path=y,pose_path=p)
    for stage in stages:
        assert stage in ('probe','supp','train','development')
        for t in read(D/(stage+'.json')):
            path=R/t['views']
            assert t['split'] in ('train','validation','development') and path.parent==D/'captures'/stage
            dest=D/'observations'/stage/(t['key']+'.json')
            rec=read(path/'render.json')
            assert all(sha(path/k)==v for k,v in rec['images'].items()) and sha(path/'cameras.json')==t['camera_sha']
            if dest.exists() and dest.with_suffix('.sha').read_text()==sha(dest):
                prior=read(dest)
                assert prior['images']==rec['images'] and prior['weights']==hashes
                continue
            records=read(path/'cameras.json')
            cams=local_cameras(records,read(path/'registration.json'))
            rows=[]
            for cam in cams:
                image=cv2.imdecode(np.fromfile(path/cam['image'],np.uint8),cv2.IMREAD_COLOR)
                assert image.shape==(384,512,3)
                try:
                    rows.append(observe(net,image,cam,cut))
                except (cv2.error,ValueError) as exc:
                    rows.append(dict(camera_id=cam['id'],error=str(exc),box=None,points={
                        n:observation(None,None,i,cam,cut) for n,i in zip(POINT_NAMES,POINT_INDICES)},seconds=0))
            context=build_visual_context(rows,records,np.eye(4),[v['id'] for v in records])
            save(dest,dict(weights=hashes,cameras_sha256=t['camera_sha'],images=rec['images'],
                threshold=cut,observations=rows,visual_context=context))
            dest.with_suffix('.sha').write_text(sha(dest))
            print(t['key'],sum(v['box'] is not None for v in rows),sum(v['seconds'] for v in rows),flush=True)

if __name__=='__main__':
    run(sys.argv[1:])
