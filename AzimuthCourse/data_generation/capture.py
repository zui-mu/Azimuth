from .generate import *

def tasks(stage):
    base=old()
    cam=R/base[0]['views']/'cameras.json'
    source=[]
    if stage=='probe':
        source=[(x,x['appearance']) for x in base if x['case']==base[0]['case']]
    elif stage=='supp':
        pairs={x['case'] for x in base if x['appearance']=='varied'}
        source=[(x,'varied') for x in base if x['case'] not in pairs]
        assert len(source)==72
    else:
        for i in range(16):
            if design(i)['split']==stage:
                source.extend((x,a) for x in read(D/'quality'/f'd9_{i:02}.json')['rows'] for a in ('plain','varied'))
    for x,style in source:
        key=x.get('case',x['id'])+'__'+style
        path=D/'captures'/stage/key
        path.mkdir(parents=True,exist_ok=True)
        assert x.get('cameras_sha256',sha(cam))==sha(cam)
        (path/'cameras.json').write_bytes(cam.read_bytes())
        save(path/'registration.json',dict(furniture=x['furniture_id'],world_from_furniture=np.eye(4)))
        cad=R/x['furniture']
        palette=([.68,.51,.38],[.32,.17,.08],0.) if style=='plain' else (
            ([.48,.36,.28],[.16,.22,.28],.23) if x['split']=='train' else ([.42,.39,.36],[.32,.31,.22],-.17))
        yield dict(key=key,views=rel(path),mesh=x['mesh'],obj=rel(cad.parent/read(cad)['mesh']),
                   style=palette,appearance=style,split=x['split'],mesh_sha=sha(R/x['mesh']),camera_sha=sha(cam)),x

if __name__=='__main__':
    stage=sys.argv[1]
    pairs=list(tasks(stage))
    save(D/(stage+'.json'),[t for t,x in pairs])
    save(D/(stage+'_rows.json'),[x for t,x in pairs])
