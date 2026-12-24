from .generate import *
from .observations import assets
from datetime import datetime,timezone

if __name__=='__main__':
    p=D/'protocol_course9d.json'
    assert not p.exists()
    cam=R/old()[0]['views']/'cameras.json'
    save(p,dict(status='FROZEN',version='course9d_v1',utc=datetime.now(timezone.utc).isoformat(),
        source={str(f):sha(f) for f in Path('data_generation').glob('*.py')},
        identities={rel(f):sha(f) for f in [a.NEUTRAL,T,cam,*[C/f'furniture/contact_train_{k}/furniture.json' for k in ('low','high')]]},
        historical=[{k:x[k] for k in ('id','family','split','pose_sha256','image_sha256','cameras_sha256','receipts')} for x in old()],
        detector={f.name:sha(f) for f in assets()},cameras=read(cam),coordinates='m seat origin +X sitter right +Y forward +Z up; native axis-angle radians SMPLX 55, wrists 20/21 ankles 7/8',
        families=[dict(**design(i),cad=chair(design(i))) for i in range(16)],
        search='20 bases in order per family; each side 8 offsets max, first 5 viable, active top 4 by hip delta x opposite first. 2 hover and 55 thigh yields per pair. first complete grid. skip exhausted family, no recovery.',
        thresholds='all author.check_pose gates per cell incl strict_score joint_success, requested hand mode + free other, hover 25..50, lift 20..50, planted -0.1..5 mm, knee <135 deg. report seat sides -0.1..5 without load certification',
        renderer='Blender 5.2.3 Workbench studio FXAA opaque RGB; plain .68 .51 .38 / .32 .17 .08 EV0; varied train .48 .36 .28 / .16 .22 .28 EV+.23, others .42 .39 .36 / .32 .31 .22 EV-.17; separate from legacy',
        budget='4h from 18:04 UTC, 2GiB, 5 family workers, one Blender, one CPU detector 8 threads. 72 supplements + 288 new groups max. no negatives. preserve DWPose misses',
        isolation='preassigned by seed family; reject cross split pose, mesh, RGB or normalized mirrored body22 mean <5mm. sealed integrity geometry only, no detection or display; once only after final freeze and authorization'))
    digest=sha(p)
    p.with_suffix('.sha256').write_text(digest)
    print(digest)
