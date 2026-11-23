"""Build a fresh set of independently posed low benches and bed edges."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name("mixed_support_study")))
import build_mixed as builder
import torch

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
builder.HERE = HERE
builder.SPECS["routed"] = (("bench",.396,1.146,.443),("bench",.414,1.201,.475),
                              ("bed",.427,1.163,1.683),("bed",.447,1.243,1.783))
builder.SEEDS["routed"] = 9127193
builder.COUNT["routed"] = 2
builder.build("routed")
(HERE/"references/routed.json").replace(HERE/"references/blind.json")

