"""Measure frozen/refined image evidence and recheck contact after arm regression."""
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

S=Path(__file__).resolve().parent
sys.path.insert(0,str(S))
import run_study as run

arm=run.arm
from lift_mesh import LiftMeshRefiner

@torch.no_grad()
def main():
    torch.set_num_threads(4)
    args=SimpleNamespace(project=S.parents[2],study=S,output=S/'results/refined')
    run.sources()
    rows=arm.select_rows(S/'references','examples.json','test',8)
    data=arm.capture(args,rows,'holdout')
    body,chair,base,stats=arm.common_runtime(args)
    result={}
    for branch in ('frozen','refined'):
        arm.UPPER_ROOT=run.OLD.parent/'lower_body_scene_appearance_study/results/upper/varied' if branch=='frozen' else S/'upper'
        model=args.output.parent/branch/'direct'
        args.output=args.output.parent/branch
        predictor=arm.model_from_disk(args,audit_development=True)
        locator=arm.upper(args)
        features=arm.features(data,locator,body,base,stats)
        pixel,confidence,_=arm.image_features(locator,data.images)
        gold,depth=arm.project_joints(data.joints,data.cameras)
        framed=(depth>.02)&((gold>=0)&(gold<1)).all(-1)
        report={}
        for n,style in enumerate(arm.STYLE):
            error=((pixel[:,n]-gold)*torch.tensor([256.,192.])).norm(dim=-1)
            valid=features.weight[:,n,0]>0
            err3d=(features.observed[:,n,0]-data.joints).norm(dim=-1)*1000.
            report[style]=dict(wrist_pixel_error=error[:,:,4:][framed[:,:,4:]].mean().item(),
                                wrist_3d_error_mm=err3d[:,4:][valid[:,4:]].mean().item(),
                                elbow_3d_error_mm=err3d[:,2:4][valid[:,2:4]].mean().item())
            if branch=='refined':
                q,j=arm.eval_direct(predictor,features,body,n)
                t=features.t[:,n,0]
                solver=LiftMeshRefiner(args.project,body=body,chair=chair)
                corrected=[]
                for pose,translation in zip(q,t):
                    fitted,_,checks=solver.refine(pose.numpy(),translation.numpy(),left_height_m=0.,right_height_m=0.)
                    corrected.append(torch.tensor(fitted))
                cq=torch.stack(corrected)
                report[style]['contact_corrected']=arm.full_mesh_checks(body,chair,cq,t)
                j=arm.reconstruct_joints(body,cq,t)[:,arm.ARMS]
                report[style]['contact_corrected_pose']=arm.measure(data,j)
                if style=='varied':
                    i=next(i for i,r in enumerate(rows) if r['action']=='forward')
                    demo=S/'demo'
                    arm.lift.export(demo/'reference',body,data.q[i],data.t[i])
                    arm.lift.export(demo/'direct',body,q[i],t[i])
                    arm.lift.export(demo/'contact',body,cq[i],t[i])
                    arm.lift.write_json(demo/'case.json',rows[i])
        result[branch]=report
    arm.lift.write_json(S/'observation_and_contact.json',result)
    print({branch:{style:{k:v for k,v in report.items() if not k.startswith('contact')} for style,report in group.items()} for branch,group in result.items()},flush=True)

if __name__=='__main__': main()
