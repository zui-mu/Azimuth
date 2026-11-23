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
builder.SPECS["margin"] = (("bench",.394,1.133,.437),("bench",.420,1.225,.481),
                              ("bed",.430,1.174,1.712),("bed",.444,1.257,1.797))
builder.SEEDS["margin"] = 3321707
builder.COUNT["margin"] = 2
builder.build("margin")
(HERE/"references/margin.json").replace(HERE/"references/blind.json")


