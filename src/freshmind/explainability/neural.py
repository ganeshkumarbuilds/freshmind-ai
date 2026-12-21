"""Integrated gradients through the deployed clipped inverse-log transform."""

import numpy as np
import torch


def output(model, sequence, calendar, scale):
    return torch.expm1(torch.clamp_min(model(sequence, calendar), 0) * scale)


def reference(sequence, kind="zero"):
    base = sequence.clone()
    if kind == "zero":
        base[:, :, 0] = 0
    elif kind == "historical_mean":
        mask = sequence[:, :, 1]
        mean = (sequence[:, :, 0] * mask).sum(1) / mask.sum(1).clamp_min(1)
        base[:, :, 0] = mean[:, None] * mask
    else:
        raise ValueError("Unknown attribution reference")
    return base


def integrated_gradients(model, sequence, calendar, scale, steps, kind="zero"):
    if (
        steps < 1
        or sequence.ndim != 3
        or sequence.shape[1:] != (28, 2)
        or calendar.shape != (len(sequence), 4)
        or not torch.isfinite(sequence).all()
    ):
        raise ValueError("Invalid attribution inputs")
    model.eval()
    base = reference(sequence, kind)
    delta = sequence - base
    # Midpoint quadrature; all structural masks and calendar values stay fixed.
    alpha = (
        torch.arange(steps, dtype=sequence.dtype, device=sequence.device) + 0.5
    ) / steps
    points = (
        (base[None] + alpha[:, None, None, None] * delta[None])
        .reshape(-1, 28, 2)
        .detach()
        .requires_grad_(True)
    )
    cal = calendar.repeat(steps, 1)
    values = output(model, points, cal, scale)
    gradient = (
        torch.autograd.grad(values.sum(), points)[0]
        .reshape(steps, len(sequence), 28, 2)
        .mean(0)
    )
    effect = (gradient * delta).detach()
    with torch.no_grad():
        actual = output(model, sequence, calendar, scale)
        ref = output(model, base, calendar, scale)
    residual = actual - ref - effect.sum((1, 2))
    return dict(
        contributions=effect.numpy(),
        prediction=actual.numpy(),
        reference=ref.numpy(),
        residual=residual.numpy(),
        steps=steps,
    )


def adaptive(model, sequence, calendar, scale, cfg, kind="zero"):
    steps = cfg["ig_steps"]
    first = None
    while True:
        result = integrated_gradients(model, sequence, calendar, scale, steps, kind)
        if first is None:
            first = result["residual"].copy()
        tolerance = cfg["ig_atol"] + cfg["ig_rtol"] * np.abs(
            result["prediction"] - result["reference"]
        )
        passed = np.abs(result["residual"]) <= tolerance
        if passed.all() or steps >= cfg["ig_max_steps"]:
            result.update(passed=passed, initial_residual=first)
            return result
        steps = min(steps * 2, cfg["ig_max_steps"])


def ablate(model, sequence, calendar, scale, kind="zero"):
    base = reference(sequence, kind)
    rows = {}
    with torch.no_grad():
        actual = output(model, sequence, calendar, scale)
        for days in (1, 7, 14, 28):
            altered = sequence.clone()
            altered[:, -days:, 0] = base[:, -days:, 0]
            rows[days] = (actual - output(model, altered, calendar, scale)).numpy()
    return rows
