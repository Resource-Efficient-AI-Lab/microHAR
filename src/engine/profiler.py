"""Efficiency profiling: params, size, latency, CPU, GPU, RAM, energy.

Multi-trial profiling for stable estimates: each trial runs n_runs inferences
with warmup, captures metrics, then we report mean +/- std across trials.
GPU thermal state and system load create real run-to-run variance, so a
single trial's energy reading isn't reliable.
"""

import time
import threading
from typing import Dict, List

import numpy as np
import psutil
import torch
import torch.nn as nn
from torchinfo import summary


def _monitor_cpu_ram(interval: float, results: dict, stop_event: threading.Event):
    """Background thread that samples CPU% and RAM during inference."""
    cpu_samples = []
    ram_samples = []
    process = psutil.Process()

    while not stop_event.is_set():
        cpu_samples.append(psutil.cpu_percent(interval=None))
        ram_samples.append(process.memory_info().rss / (1024 * 1024))  # MB
        stop_event.wait(interval)

    results["cpu_samples"] = cpu_samples
    results["ram_samples"] = ram_samples


def _get_gpu_metrics():
    """Read GPU utilization, memory, and power via pynvml."""
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)

        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        try:
            power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
            power_w = power_mw / 1000.0
        except pynvml.NVMLError:
            power_w = None

        pynvml.nvmlShutdown()
        return {
            "gpu_util_pct": util.gpu,
            "gpu_mem_used_mb": round(mem_info.used / (1024 * 1024), 1),
            "gpu_mem_total_mb": round(mem_info.total / (1024 * 1024), 1),
            "gpu_power_w": round(power_w, 2) if power_w is not None else None,
        }
    except Exception:
        return {
            "gpu_util_pct": None,
            "gpu_mem_used_mb": None,
            "gpu_mem_total_mb": None,
            "gpu_power_w": None,
        }


def _profile_single_trial(
    model: nn.Module,
    dummy: torch.Tensor,
    device: torch.device,
    n_warmup: int,
    n_runs: int,
) -> Dict:
    """Run one warmup + timed-inference trial, return metrics."""
    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    # CPU/RAM monitor
    cpu_ram_results = {}
    stop_event = threading.Event()
    monitor_thread = threading.Thread(
        target=_monitor_cpu_ram,
        args=(0.01, cpu_ram_results, stop_event),
        daemon=True,
    )
    monitor_thread.start()

    gpu_during_samples = []

    if device.type == "cuda":
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
        with torch.no_grad():
            for i in range(n_runs):
                model(dummy)
                if i % 10 == 0:
                    torch.cuda.synchronize()
                    gpu_during_samples.append(_get_gpu_metrics())
        end_event.record()
        torch.cuda.synchronize()
        latency_ms = start_event.elapsed_time(end_event) / n_runs
    else:
        with torch.no_grad():
            t0 = time.perf_counter()
            for _ in range(n_runs):
                model(dummy)
            t1 = time.perf_counter()
        latency_ms = (t1 - t0) / n_runs * 1000.0

    stop_event.set()
    monitor_thread.join(timeout=2.0)

    cpu_samples = cpu_ram_results.get("cpu_samples", [])
    ram_samples = cpu_ram_results.get("ram_samples", [])
    cpu_avg_pct = (sum(cpu_samples) / len(cpu_samples)) if cpu_samples else 0.0
    ram_peak_mb = max(ram_samples) if ram_samples else 0.0

    if device.type == "cuda":
        gpu_peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        gpu_utils = [s["gpu_util_pct"] for s in gpu_during_samples if s.get("gpu_util_pct") is not None]
        gpu_util_pct = (sum(gpu_utils) / len(gpu_utils)) if gpu_utils else 0.0
        gpu_powers = [s["gpu_power_w"] for s in gpu_during_samples if s.get("gpu_power_w") is not None]
        gpu_power_w = (sum(gpu_powers) / len(gpu_powers)) if gpu_powers else 5.0
    else:
        gpu_peak_mem_mb = 0.0
        gpu_util_pct = 0.0
        gpu_power_w = 5.0  # assumed CPU TDP

    energy_uj = latency_ms * gpu_power_w * 1000.0

    return {
        "latency_ms": latency_ms,
        "cpu_avg_pct": cpu_avg_pct,
        "ram_peak_mb": ram_peak_mb,
        "gpu_util_pct": gpu_util_pct,
        "gpu_mem_mb": gpu_peak_mem_mb,
        "gpu_power_w": gpu_power_w,
        "energy_uj": energy_uj,
    }


def profile_model(
    model: nn.Module,
    num_channels: int,
    window_size: int,
    batch_size: int = 1,
    device: torch.device = torch.device("cpu"),
    n_warmup: int = 10,
    n_runs: int = 100,
    n_trials: int = 5,
    settle_seconds: float = 0.5,
) -> Dict[str, float]:
    """Profile a DL model for single-sample inference efficiency.

    Runs n_trials independent profiling passes (each = n_warmup + n_runs)
    and reports the mean across trials. This stabilizes energy estimates
    against GPU thermal state and system load fluctuations.

    Returns dict with the per-trial means and (when n_trials > 1) std fields.
    """
    model = model.to(device)
    model.eval()

    # Param/size/MACs (constant — hardware-independent)
    info = summary(
        model, input_size=(batch_size, window_size, num_channels), verbose=0,
    )
    total_params = info.total_params
    params_k = total_params / 1000.0
    size_kb = (total_params * 4) / 1024.0
    # MACs (Multiply-Accumulate ops). FLOPs ~= 2 * MACs.
    # This is the hardware-independent proxy for energy on devices without
    # cuDNN-style fusion (mobile CPU, mobile GPU, NPU, MCU).
    macs = info.total_mult_adds

    dummy = torch.randn(batch_size, window_size, num_channels, device=device)

    # Run trials
    trial_results: List[Dict] = []
    for trial in range(n_trials):
        if trial > 0 and settle_seconds > 0:
            time.sleep(settle_seconds)  # let GPU thermal state settle
        trial_results.append(
            _profile_single_trial(model, dummy, device, n_warmup, n_runs)
        )

    # Aggregate (mean and std across trials)
    keys = trial_results[0].keys()
    out = {
        "params_k": round(params_k, 1),
        "size_kb": round(size_kb, 1),
        "macs_k": round(macs / 1000.0, 1),
    }
    for k in keys:
        vals = [t[k] for t in trial_results]
        out[k] = round(float(np.mean(vals)), 3)
        if n_trials > 1:
            out[f"{k}_std"] = round(float(np.std(vals)), 3)
    return out
