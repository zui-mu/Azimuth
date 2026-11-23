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
builder.SPECS["amplitude"] = (("bench",.398,1.117,.451),("bench",.416,1.207,.468),
                              ("bed",.426,1.186,1.695),("bed",.449,1.268,1.811))
builder.SEEDS["amplitude"] = 1771477
builder.COUNT["amplitude"] = 2
builder.build("amplitude")
(HERE/"references/amplitude.json").replace(HERE/"references/blind.json")
