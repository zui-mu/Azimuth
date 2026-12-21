"""Historical CPU sampling. The arm controls replacements only."""
from dataclasses import dataclass
from itertools import combinations
from typing import NamedTuple

import torch


@dataclass(frozen=True)
class Budget:
    seed: int = 26111851
    steps: int = 600
    interval: int = 200

    def __post_init__(self):
        if (any(type(x) is not int for x in (self.steps, self.interval, self.seed))
                or not -(2**63) <= self.seed <= 2**64 - 1 - 99):
            raise ValueError("Expected integer budget and valid paired CPU seeds")
        if self.steps <= 0 or self.interval <= 0 or self.steps % self.interval:
            raise ValueError("Budget must end at a checkpoint")


class Draw(NamedTuple):
    rows: torch.Tensor
    styles: torch.Tensor
    cameras: torch.Tensor


def validate_arm(arm):
    if type(arm) is not str or arm not in ("control", "expanded"):
        raise ValueError("Unknown sampling strategy")


def batches(arm, budget=Budget()):
    validate_arm(arm)
    triples = torch.tensor(list(combinations(range(6), 3)))
    rng = torch.Generator().manual_seed(budget.seed)
    added = torch.Generator().manual_seed(budget.seed + 99)
    for _ in range(budget.steps):
        ix = torch.randint(96, (8,), generator=rng)
        styles = (torch.arange(8) % 2)[torch.randperm(8, generator=rng)]
        cameras = triples[torch.randint(len(triples), (8,), generator=rng)]
        if arm == "expanded":
            for style in range(2):
                slots = torch.where(styles == style)[0][:2]
                ix[slots] = torch.randint(108, (2,), generator=added) + 96
        yield Draw(ix, styles, cameras)
