"""Continue the full-gradient checkpoint with a planted-sole or seat margin."""
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("foot_gradient_study")))
import gradient_model as previous
from direct_model import digest, read

RESULTS = HERE / "results"
PARENT = previous.RESULTS / "selection.json"
MODES = ("control", "planted_margin", "seat_margin")


def margin_loss(gaps):
    excess = (0.0008 - gaps).relu() + (gaps - 0.004).relu()
    scaled = excess / 0.006
    return F.smooth_l1_loss(scaled, torch.zeros_like(scaled), beta=0.35, reduction="none")


def planted_loss(gaps, side):
    active = torch.stack((side != 1, side != -1), dim=-1)
    return (margin_loss(gaps) * active).sum() / active.sum().clamp_min(1)


def sources():
    all_weights = read(PARENT)["modes"]["full_gradient"]
    return {r["seed"]:r for r in all_weights["trials"]}, all_weights["representative"], previous.sources()


def starting_model(source, seed, starts):
    return previous.checkpoint(source, starts[0][seed], starts[2])


def checkpoint(source, row, starts):
    path = HERE / row["path"]
    assert digest(path) == row["sha256"] and row["initial_sha256"] == starts[0][row["seed"]]["sha256"]
    model = starting_model(source, row["seed"], starts)
    model.lower.adapters.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model

