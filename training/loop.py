"""CPU continuation. No selection, release paths or held-out evaluation."""
from dataclasses import dataclass, asdict
from math import isfinite
from hashlib import sha256
from io import BytesIO

import torch

from azimuth.reconstruction.model_loading import (
    EXPECTED_GEOMETRY_WEIGHTS_SHA256, EXPECTED_INPUT_FEATURES, validate_expanded_checkpoint,
)

from .dataset import LOCK, Corpus, source, training_assets
from .losses import evaluate
from .sampling import Budget, batches, validate_arm


@dataclass(frozen=True)
class OptimizerConfig:
    lr: float = .00015
    weight_decay: float = .003
    max_norm: float = 5.

    def __post_init__(self):
        if (any(type(x) not in (int, float) or not isfinite(x) for x in
                (self.lr, self.weight_decay, self.max_norm))
                or self.lr <= 0 or self.weight_decay < 0 or self.max_norm <= 0):
            raise ValueError("Invalid AdamW configuration")

    def build(self, model):
        return torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)


def _identity(arm, step, source_sha256, budget, config):
    validate_arm(arm)
    if (source_sha256 != EXPECTED_GEOMETRY_WEIGHTS_SHA256
            or type(budget) is not Budget or type(config) is not OptimizerConfig
            or type(step) is not int or not 0 < step <= budget.steps or step % budget.interval):
        raise ValueError("Unexpected checkpoint provenance")
    return dict(schema="expanded.candidate.v1", arm=arm, step=step, source_sha256=source_sha256,
                supervision_sha256=LOCK, budget=asdict(budget), adamw=asdict(config))


@dataclass(frozen=True)
class Candidate:
    arm: str
    step: int
    digest: str
    payload: bytes
    source_sha256: str
    budget: Budget
    config: OptimizerConfig

    def restore(self):
        if sha256(self.payload).hexdigest() != self.digest:
            raise ValueError("Corrupt candidate")
        expected = _identity(self.arm, self.step, self.source_sha256, self.budget, self.config)
        envelope = torch.load(BytesIO(self.payload), map_location="cpu", weights_only=True)
        if not isinstance(envelope, dict) or envelope.get("identity") != expected:
            raise ValueError("Candidate identity mismatch")
        return validate_expanded_checkpoint(envelope.get("checkpoint"), expected_step=self.step)


def checkpoint(arm, step, model, normal, *, source_sha256=EXPECTED_GEOMETRY_WEIGHTS_SHA256,
               budget=Budget(), config=OptimizerConfig()):
    identity = _identity(arm, step, source_sha256, budget, config)
    stream = BytesIO()
    state = dict(state={k: v.detach().clone() for k, v in model.state_dict().items()},
                 normal=normal, input_features=EXPECTED_INPUT_FEATURES, step=step)
    torch.save(dict(identity=identity, checkpoint=state), stream)
    payload = stream.getvalue()
    return Candidate(arm, step, sha256(payload).hexdigest(), payload, source_sha256, budget, config)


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
    validate_arm(arm)
    if type(budget) is not Budget or type(config) is not OptimizerConfig:
        raise ValueError("Expected Budget and OptimizerConfig")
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
                candidate = checkpoint(arm, step, model, normal, budget=budget, config=config,
                                       source_sha256=pins["legacy_geometry_weights"]["sha256"])
        yield dict(updates=step if authorize_updates else 0, source=pins, loss=result["loss"].item(),
                   visible=int(result["visible"].sum()), norm=norm.item()), candidate
        if not authorize_updates:
            break
