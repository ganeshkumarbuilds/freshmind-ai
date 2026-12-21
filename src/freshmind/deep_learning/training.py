"""Single-process deterministic fitting and safe state-dictionary serialization."""

import time

import numpy as np
import torch

from freshmind.forecasting.resource_monitor import capture_snapshot, check_memory_budget

from .models import DemandLSTM
from .sequences import batch, batches, fit_scale


def predict(model, values, days, members, scale, cfg):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(members), cfg["batch_size"]):
            ix = members[start : start + cfg["batch_size"]]
            x, cal = batch(values, np.full(len(ix), days), ix, scale, cfg["lookback"])
            output = model(torch.from_numpy(x), torch.from_numpy(cal)).numpy()
            if not np.isfinite(output).all() or (output * scale > 80).any():
                raise ValueError("Invalid neural prediction")
            result.append(np.expm1(np.maximum(output, 0) * scale).astype(np.float64))
    return np.concatenate(result)


def fit(values, members, cutoff, cfg, inner_end=None, max_steps=None):
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(cfg["seed"])
    scale = fit_scale(values, cutoff, members)
    model = DemandLSTM(cfg["hidden"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = torch.nn.SmoothL1Loss()
    history = []
    steps = 0
    fitted = 0
    started = time.perf_counter()
    peak = capture_snapshot().tree_rss_bytes
    for epoch in range(cfg["epochs"]):
        model.train()
        total = 0.0
        count = 0
        for days, ix in batches(cutoff, members, cfg["batch_size"], rng):
            sequence, cal = batch(values, days, ix, scale, cfg["lookback"])
            target = torch.from_numpy(
                (np.log1p(values[days, ix]) / scale).astype(np.float32)
            )
            optimizer.zero_grad()
            loss = criterion(
                model(torch.from_numpy(sequence), torch.from_numpy(cal)), target
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite neural loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
            )
            optimizer.step()
            count += len(ix)
            fitted += len(ix)
            steps += 1
            if steps % 50 == 0:
                snapshot = capture_snapshot()
                check_memory_budget(snapshot, min_available_bytes=0)
                peak = max(peak, snapshot.tree_rss_bytes)
            total += float(loss.detach()) * len(ix)
            if max_steps is not None and steps >= max_steps:
                break
        row = dict(
            epoch=epoch + 1,
            loss=total / count,
            gradient_norm=float(norm),
            examples=count,
        )
        if inner_end is not None:
            error = volume = 0.0
            for day in range(cutoff + 1, inner_end + 1):
                prediction = predict(model, values, day, members, scale, cfg)
                actual = values[day, members]
                error += np.abs(prediction - actual).sum()
                volume += actual.sum()
            row["inner_wape"] = float(100 * error / volume) if volume else None
        history.append(row)
        if max_steps is not None and steps >= max_steps:
            break
    return (
        model,
        scale,
        dict(
            history=history,
            steps=steps,
            examples=fitted,
            seconds=time.perf_counter() - started,
            parameters=sum(p.numel() for p in model.parameters()),
            peak_rss=max(peak, capture_snapshot().tree_rss_bytes),
            optimizer=optimizer.state_dict(),
            rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
        ),
    )
