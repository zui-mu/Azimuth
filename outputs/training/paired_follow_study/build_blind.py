"""Create new pose families reserved for the paired-follow comparison."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.with_name("paired_height_study")))
import build_pairs as builder
import torch

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
builder.HERE = ROOT
builder.HEIGHTS = (409,446,472)
builder.SPLITS["blind"] = (2,1.108,.471,1092737)
builder.build("blind")
