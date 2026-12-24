"""Refresh raw observations for allowed historical train/development only."""
from .generate import old,R,D,sha,read,save
from .observations import assets,observe,w,cv2,np,local_cameras,build_visual_context

def main():
    y,p,c=assets()
    cv2.setNumThreads(8)
    net=w.DWPose(detector_path=y,pose_path=p)
    hashes={f.name:sha(f) for f in (y,p,c)}
    cut=read(c)['keypoint_confidence_min']
    for x in old():
        path=R/x['views']
        dest=D/'observations/original'/(x['id']+'.json')
        assert sha(path/'cameras.json')==x['cameras_sha256']
        assert all(sha(path/k)==v for k,v in x['image_sha256'].items())
        marker=dest.with_suffix('.sha')
        if marker.exists() and marker.read_text()==sha(dest):
            assert read(dest)['images']==x['image_sha256']
            continue
        records=read(path/'cameras.json')
        cams=local_cameras(records,read(path/'registration.json'))
        rows=[observe(net,cv2.imdecode(np.fromfile(path/cam['image'],np.uint8),cv2.IMREAD_COLOR),cam,cut) for cam in cams]
        context=build_visual_context(rows,records,np.eye(4),[v['id'] for v in records])
        save(dest,dict(weights=hashes,cameras_sha256=x['cameras_sha256'],images=x['image_sha256'],
             threshold=cut,observations=rows,visual_context=context))
        marker.write_text(sha(dest))
        print(x['id'],sum(v['box'] is not None for v in rows),flush=True)

if __name__=='__main__':
    main()
