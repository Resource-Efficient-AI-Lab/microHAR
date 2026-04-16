"""Efficiency profiling: params, size, latency, CPU, GPU, RAM, energy."""

import time
import threading
from typing import Dict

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
            power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)  # milliwatts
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


def profile_model(
    model: nn.Module,
    num_channels: int,
    window_size: int,
    batch_size: int = 1,
    device: torch.device = torch.device("cpu"),
    n_warmup: int = 10,
    n_runs: int = 100,
) -> Dict[str, float]:
    """Profile a DL model for single-sample inference efficiency.

    Returns
    -------
    dict with keys:
        params_k        : trainable parameters (thousands)
        size_kb         : model size FP32 (KB)
        latency_ms      : avg single-sample inference latency (ms)
        cpu_avg_pct     : avg CPU utilization during inference (%)
        ram_peak_mb     : peak process RAM during inference (MB)
        gpu_util_pct    : GPU utilization during inference (%)
        gpu_mem_mb      : GPU memory used during inference (MB)
        gpu_power_w     : GPU power draw during inference (W)
        energy_uj       : estimated energy per single inference (uJ)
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
    size_kb = (total_params * 4) / 1024.0

    dummy = torch.randn(batch_size, window_size, num_channels, device=device)

    # --- Warmup ---
    with torch.no_grad():
        for _ in range(n_warmup):
            model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # --- Reset GPU memory tracking ---
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # --- Start CPU/RAM monitor ---
    cpu_ram_results = {}
    stop_event = threading.Event()
    monitor_thread = threading.Thread(
        target=_monitor_cpu_ram,
        args=(0.01, cpu_ram_results, stop_event),  # sample every 10ms
        daemon=True,
    )

    # --- GPU metrics before inference ---
    gpu_before = _get_gpu_metrics() if device.type == "cuda" else {}

    # --- Timed inference ---
    monitor_thread.start()

    # Sample GPU metrics during inference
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

    # --- Stop CPU/RAM monitor ---
    stop_event.set()
    monitor_thread.join(timeout=2.0)

    # --- Aggregate CPU/RAM ---
    cpu_samples = cpu_ram_results.get("cpu_samples", [])
    ram_samples = cpu_ram_results.get("ram_samples", [])
    cpu_avg_pct = round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else 0.0
    ram_peak_mb = round(max(ram_samples), 1) if ram_samples else 0.0

    # --- Aggregate GPU ---
    if device.type == "cuda":
        gpu_peak_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)

        gpu_utils = [s["gpu_util_pct"] for s in gpu_during_samples if s.get("gpu_util_pct") is not None]
        gpu_util_pct = round(sum(gpu_utils) / len(gpu_utils), 1) if gpu_utils else 0.0

        gpu_powers = [s["gpu_power_w"] for s in gpu_during_samples if s.get("gpu_power_w") is not None]
        gpu_power_w = round(sum(gpu_powers) / len(gpu_powers), 2) if gpu_powers else None
    else:
        gpu_peak_mem_mb = 0.0
        gpu_util_pct = 0.0
        gpu_power_w = None

    # --- Energy estimate ---
    if gpu_power_w is not None:
        energy_uj = round(latency_ms * gpu_power_w * 1000.0, 1)  # ms * W * 1000 = uJ
    else:
        assumed_power_w = 5.0
        energy_uj = round(latency_ms * assumed_power_w * 1000.0, 1)

    return {
        "params_k": round(params_k, 1),
        "size_kb": round(size_kb, 1),
        "latency_ms": round(latency_ms, 3),
        "cpu_avg_pct": cpu_avg_pct,
        "ram_peak_mb": ram_peak_mb,
        "gpu_util_pct": gpu_util_pct,
        "gpu_mem_mb": gpu_peak_mem_mb,
        "gpu_power_w": gpu_power_w if gpu_power_w is not None else 0.0,
        "energy_uj": energy_uj,
    }
