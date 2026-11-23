"""Build isolated bench and bed-edge pose families in registered furniture frames."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name("multifurniture_study")))
import build_cases as source
import furniture
from azimuth.body import load_pose, save_pose

SPECS = {
    "train": (("bench",.391,1.137,.421),("bench",.413,1.061,.433),
              ("bed",.419,1.082,1.662),("bed",.458,1.257,1.779)),
    "val": (("bench",.400,1.193,.447),("bed",.431,1.154,1.715)),
    "blind": (("bench",.397,1.147,.465),("bench",.411,1.248,.429),
              ("bed",.428,1.172,1.645),("bed",.448,1.279,1.838)),
}
COUNT = {"train":3,"val":2,"blind":2}
SEEDS = {"train":1580749,"val":1580951,"blind":1581741}
POSES = ("base","reach","left","right")


@torch.no_grad()
def build(split):
    furniture.HERE = HERE
    body = source.source.arms.make_builder(source.PROJECT).model
    q,t = load_pose(source.PROJECT/"model/seated_pose.npz")
    rows = []
    for ordinal,(kind,height,width,depth) in enumerate(SPECS[split],1):
        name=f"{kind}_supportmix_{split}_{ordinal:02d}"
        furniture.SIZES[name]=(split,kind,height,width,depth)
        furniture.save_asset(name)
        asset=furniture.geometry(HERE/"furniture"/name)
        pilot=source.PilotBuilder(body,q,t,asset)
        mesh=source.MeshTraining(body,asset)
        for n in range(COUNT[split]):
            for retry in range(5):
                rng=np.random.default_rng(np.random.SeedSequence([SEEDS[split],ordinal,n,retry]))
                try:
                    actions,_=source.family(pilot,mesh,rng,ordinal+n+retry)
                    break
                except RuntimeError as err:
                    if retry==4 or not str(err).startswith("Could not make a supported family"):
                        raise
            family=f"{name}_{n+1:02d}"
            for tag in POSES:
                (v,j,pose,t0),checks,feet=actions[tag]
                case=f"{family}_{tag}"
                target=HERE/"references/cases"/case/"reference"
                target.mkdir(parents=True,exist_ok=True)
                save_pose(target/"pose.npz",pose,t0)
                np.savez_compressed(target/"mesh.npz",vertices=v,joints_m=j,faces=body.faces)
                row=dict(id=case,family=family,pair=f"{split}_{n+1:02d}_{tag}",furniture=name,split=split,
                         action=tag,height_mm=feet,seat_height_mm=round(height*1000),
                         lifted_side=tag if tag in source.SIDES else None,kind=kind)
                furniture.write(target/"quality.json",dict(**row,geometry=checks))
                row["reference_sha256"]={key:sha256((target/key).read_bytes()).hexdigest()
                                          for key in ("pose.npz","mesh.npz","quality.json")}
                rows.append(row)
            print(split,family,"proposal",retry+1,flush=True)
    furniture.write(HERE/"references"/f"{split}.json",dict(examples=rows))


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for split in sys.argv[1:] or SPECS:
        build(split)
