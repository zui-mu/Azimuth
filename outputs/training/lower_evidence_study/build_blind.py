"""Generate a new calibrated three-height test with no shared pose family."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0,str(root.with_name("paired_height_study")))
import build_pairs as builder
import torch

torch.set_num_threads(3)
torch.set_num_interop_threads(1)
builder.HERE = root
builder.HEIGHTS = (407,442,466)
builder.SPLITS["blind"] = (2,1.164,.458,997461)
builder.build("blind")
