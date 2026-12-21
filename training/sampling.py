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
        if self.steps <= 0 or self.interval <= 0 or self.steps % self.interval:
            raise ValueError("Budget must end at a checkpoint")


class Draw(NamedTuple):
    rows: torch.Tensor
    styles: torch.Tensor
    cameras: torch.Tensor


def batches(arm, budget=Budget()):
    if arm not in ("control", "expanded"):
        raise ValueError("Unknown sampling strategy")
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
