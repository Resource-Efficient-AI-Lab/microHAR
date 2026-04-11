"""Efficiency profiling: params, model size, latency, energy."""

from typing import Dict

import torch
import torch.nn as nn
from torchinfo import summary


def profile_model(
    model: nn.Module,
    num_channels: int,
    window_size: int,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
    n_warmup: int = 10,
    n_runs: int = 50,
) -> Dict[str, float]:
    """Profile a DL model for efficiency metrics.

    Returns
    -------
    dict with keys:
        params_k    : total trainable parameters in thousands
        size_kb     : model size in KB (FP32)
        latency_ms  : average inference latency in ms (per batch)
        energy_uj   : estimated energy in microjoules (latency × assumed TDP)
    """
    model = model.to(device)
    model.eval()

    # --- Parameter count and size ---
    info = summary(
        model,
        input_size=(batch_size, window_size, num_channels),
        verbose=0,
    )
    total_params = info.total_params
    params_k = total_params / 1000.0
    size_kb = (total_params * 4) / 1024.0  # FP32 = 4 bytes

    # --- Latency ---
    dummy = torch.randn(batch_size, window_size, num_channels, device=device)

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            model(dummy)

    # Timed runs
    if device.type == "cuda":
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.no_grad():
            for _ in range(n_runs):
                model(dummy)
        end.record()
        torch.cuda.synchronize()
        latency_ms = start.elapsed_time(end) / n_runs
    else:
        import time
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(n_runs):
                model(dummy)
            t1 = time.perf_counter()
        latency_ms = (t1 - t0) / n_runs * 1000.0

    # --- Energy estimate ---
    # Assume ~5 W TDP for edge CPU inference
    assumed_power_w = 5.0
    energy_uj = latency_ms * assumed_power_w * 1000.0  # ms * W * 1000 = μJ

    return {
        "params_k": round(params_k, 1),
        "size_kb": round(size_kb, 1),
        "latency_ms": round(latency_ms, 3),
        "energy_uj": round(energy_uj, 1),
    }
