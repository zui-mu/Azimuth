"""Generate an independent three-height holdout for contact and leg follow-through."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.with_name("paired_height_study")))
import build_pairs as builder
import torch

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
builder.HERE = HERE
builder.HEIGHTS = (405,444,468)
builder.SPLITS["blind"] = (3,1.137,.487,1281771)
builder.build("blind")
