"""CPU continuation. No selection, release paths or held-out evaluation."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import torch

from azimuth.reconstruction.model_loading import EXPECTED_INPUT_FEATURES, validate_expanded_checkpoint

from .dataset import Corpus, source, training_assets
from .losses import evaluate
from .sampling import Budget, batches


@dataclass(frozen=True)
class OptimizerConfig:
    lr: float = .00015
    weight_decay: float = .003
    max_norm: float = 5.

    def build(self, model):
        return torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)


@dataclass(frozen=True)
class Candidate:
    arm: str
    step: int
    digest: str
    payload: bytes

    def restore(self):
        if sha256(self.payload).hexdigest() != self.digest:
            raise ValueError("Corrupt candidate")
        checkpoint = torch.load(BytesIO(self.payload), map_location="cpu", weights_only=True)
        return validate_expanded_checkpoint(checkpoint, expected_step=self.step)


def checkpoint(arm, step, model, normal):
    stream = BytesIO()
    torch.save(dict(state={k: v.detach().clone() for k, v in model.state_dict().items()},
                    normal=normal, input_features=EXPECTED_INPUT_FEATURES, step=step), stream)
    payload = stream.getvalue()
    return Candidate(arm, step, sha256(payload).hexdigest(), payload)


def backward(loss, model, optimizer, config, *, observe=None):
    if loss.ndim or not loss.requires_grad or not torch.isfinite(loss):
        raise ValueError("Expected finite differentiable scalar")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if any(p.grad is None for p in model.parameters() if p.requires_grad):
        raise ValueError("Incomplete gradient")
    if observe is not None:
        observe(model)
    return torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_norm, error_if_nonfinite=True)


def run(project, arm, *, budget=Budget(), config=OptimizerConfig(), authorize_updates=False,
        objective=evaluate):
    """Yield metrics and optional in-memory candidates. Default is one backward only."""
    if type(authorize_updates) is not bool:
        raise ValueError("Explicit boolean required")
    if torch.get_num_threads() != 4 or torch.get_num_interop_threads() != 1:
        raise ValueError("Set CPU threads to 4 and interop to 1 at process startup")
    pins, refs, model, normal, body, mesh = source(project)
    data = Corpus(training_assets(project)).compile(refs, body, mesh)
    optimizer = config.build(model)
    for step, draw in enumerate(batches(arm, budget), 1):
        result = objective(model, normal, body, mesh, *data.batch(draw))
        norm = backward(result["loss"], model, optimizer, config)
        candidate = None
        if authorize_updates:
            optimizer.step()
            if step % budget.interval == 0:
                candidate = checkpoint(arm, step, model, normal)
        yield dict(updates=step if authorize_updates else 0, source=pins, loss=result["loss"].item(),
                   visible=int(result["visible"].sum()), norm=norm.item()), candidate
        if not authorize_updates:
            break
