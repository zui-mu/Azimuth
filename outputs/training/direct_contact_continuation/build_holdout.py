"""Make an independent continuation holdout using the evaluated reference builder."""
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name('direct_pose_geometry_study')))
import build_blind as builder


if __name__=='__main__':
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    builder.HERE=HERE
    builder.ASSETS={'bench_contact_holdout':('test','bench',.434,1.13,.439),
                    'bed_contact_holdout':('test','bed',.439,1.28,1.79)}
    original=builder.source.family

    def new_family(pilot,mesh,rng,index):
        seed=np.random.SeedSequence([512739,int(rng.integers(0,1<<31)),index])
        return original(pilot,mesh,np.random.default_rng(seed),index)

    builder.source.family=new_family
    builder.build()
