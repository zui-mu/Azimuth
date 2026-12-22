"""Contact Gate exact training objective, augmentation and dry-run step."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from training.datasets.contact_gate_dataset import tensors, train_anchors


def augmented(x, generator, *, distance_std=0.0005, confidence_std=0.025,
              normal_mask_probability=0.25):
    augmented = x.clone()
    augmented[:, :2] = (augmented[:, :2] + distance_std * torch.randn(
        augmented[:, :2].shape, generator=generator)).clamp_min(0.)
    augmented[:, 3] = (augmented[:, 3] + confidence_std * torch.randn(
        len(x), generator=generator)).clamp(0., 1.)
    mask = torch.rand(len(x), generator=generator) < normal_mask_probability
    augmented[mask, 4:] = 0.
    return augmented


def contact_gate_loss(y_logits, y, active, *, smoothing=0.04, inactive_weight=0.25):
    active_loss = F.cross_entropy(y_logits[active], y[active], label_smoothing=smoothing)
    inactive_loss = F.cross_entropy(y_logits[~active], y[~active], label_smoothing=smoothing)
    loss = active_loss + inactive_weight * inactive_loss
    return loss, {
        "active_loss": float(active_loss.detach()),
        "inactive_loss": float(inactive_loss.detach()),
        "total_loss": float(loss.detach()),
        "active_rows": int(active.sum()),
        "inactive_rows": int((~active).sum()),
    }


def dry_run_step(net, rows, *, seed=91423, distance_std=0.0005,
                 confidence_std=0.025, normal_mask_probability=0.25,
                 smoothing=0.04, inactive_weight=0.25, clip=5.0):
    x, y, active = tensors(rows)
    generator = torch.Generator().manual_seed(seed + 11)
    before = {name: value.detach().clone() for name, value in net.named_parameters()}
    net.train()
    net.zero_grad(set_to_none=True)
    logits = net(augmented(x, generator, distance_std=distance_std,
                           confidence_std=confidence_std,
                           normal_mask_probability=normal_mask_probability))
    loss, parts = contact_gate_loss(logits, y, active, smoothing=smoothing,
                                    inactive_weight=inactive_weight)
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), clip,
                                                   error_if_nonfinite=True)
    gradient_summary = {
        name: {
            "finite": bool(parameter.grad is not None and torch.isfinite(parameter.grad).all()),
            "norm": float(parameter.grad.norm()) if parameter.grad is not None else None,
        }
        for name, parameter in net.named_parameters()
    }
    unchanged = all(torch.equal(value, before[name])
                    for name, value in net.named_parameters())
    return {
        "stage": "dry-run",
        "optimizer_steps": 0,
        "parameters_unchanged": unchanged,
        "loss": float(loss.detach()),
        "gradient_norm": float(gradient_norm),
        "gradients": gradient_summary,
        "parts": parts,
    }
