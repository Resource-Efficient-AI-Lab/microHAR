"""Export trained models for mobile deployment.

Pipeline: PyTorch -> ONNX (FP32) -> dynamic INT8 quantization -> CPU benchmark.

ONNX is chosen as the export format because:
  - Universal: runs on Android (NNAPI/XNNPACK), iOS (Core ML via converter),
    Linux/Windows ARM, microcontrollers (via TFLite converter)
  - Mature tooling (onnxruntime is widely deployed)
  - Most PyTorch ops export cleanly

CPU latency (via ONNX Runtime CPU EP) is the relevant metric for mobile,
since GPU profiling on CUDA tells us little about ARM CPU performance.
"""

import os
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn


def export_onnx(
    model: nn.Module,
    num_channels: int,
    window_size: int,
    output_path: str,
    opset_version: int = 14,
    batch_size: int = 1,
) -> int:
    """Export a PyTorch model to ONNX.

    Returns the file size in bytes.
    """
    model.eval()
    model = model.cpu()
    dummy = torch.randn(batch_size, window_size, num_channels)

    torch.onnx.export(
        model,
        dummy,
        output_path,
        opset_version=opset_version,
        input_names=["input"],
        output_names=["output"],
        do_constant_folding=True,
    )
    return os.path.getsize(output_path)


def quantize_onnx_dynamic(input_path: str, output_path: str) -> int:
    """Apply dynamic INT8 quantization (weights INT8, activations FP32).

    Quantizes MatMul/Gemm ops (Linear and LSTM weights). Skips Conv since
    ONNX Runtime lacks a grouped/depthwise ConvInteger implementation
    (would fail for DSConv-based models).
    """
    from onnxruntime.quantization import quantize_dynamic, QuantType

    quantize_dynamic(
        input_path,
        output_path,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],  # skip Conv (no grouped support)
    )
    return os.path.getsize(output_path)


def benchmark_onnx_cpu(
    onnx_path: str,
    num_channels: int,
    window_size: int,
    batch_size: int = 1,
    n_warmup: int = 10,
    n_runs: int = 100,
) -> Dict[str, float]:
    """Benchmark single-inference latency on CPU via ONNX Runtime.

    Returns dict with mean/std/min latency in ms.
    """
    import onnxruntime as ort

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1  # mobile-realistic single-threaded
    session = ort.InferenceSession(
        onnx_path,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    dummy = np.random.randn(batch_size, window_size, num_channels).astype(np.float32)
    input_name = session.get_inputs()[0].name

    # Warmup
    for _ in range(n_warmup):
        session.run(None, {input_name: dummy})

    # Timed runs
    timings = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy})
        timings.append((time.perf_counter() - t0) * 1000)

    return {
        "mean_ms": float(np.mean(timings)),
        "std_ms": float(np.std(timings)),
        "min_ms": float(np.min(timings)),
    }


def package_model(
    model_name: str,
    num_channels: int,
    window_size: int,
    num_classes: int,
    output_dir: str = "exports",
    checkpoint_path: Optional[str] = None,
    skip_quantize: bool = False,
) -> Dict:
    """Full pipeline: build/load model, export ONNX, quantize, benchmark on CPU.

    If checkpoint_path is None, uses random weights (size + latency are still
    accurate; only accuracy would change with real weights).
    """
    from ..models import create_model

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = create_model(
        model_name,
        num_channels=num_channels,
        window_size=window_size,
        num_classes=num_classes,
    )

    if checkpoint_path:
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))

    # FP32 export
    fp32_path = output_dir / f"{model_name}_fp32.onnx"
    fp32_size = export_onnx(model, num_channels, window_size, str(fp32_path))
    fp32_bench = benchmark_onnx_cpu(str(fp32_path), num_channels, window_size)

    result = {
        "model": model_name,
        "fp32_path": str(fp32_path),
        "fp32_size_kb": round(fp32_size / 1024, 1),
        "fp32_cpu_ms": round(fp32_bench["mean_ms"], 3),
        "fp32_cpu_std_ms": round(fp32_bench["std_ms"], 3),
    }

    if not skip_quantize:
        try:
            int8_path = output_dir / f"{model_name}_int8.onnx"
            int8_size = quantize_onnx_dynamic(str(fp32_path), str(int8_path))
            int8_bench = benchmark_onnx_cpu(str(int8_path), num_channels, window_size)
            result.update({
                "int8_path": str(int8_path),
                "int8_size_kb": round(int8_size / 1024, 1),
                "int8_cpu_ms": round(int8_bench["mean_ms"], 3),
                "int8_cpu_std_ms": round(int8_bench["std_ms"], 3),
                "size_reduction": round(fp32_size / int8_size, 2),
                "speedup": round(fp32_bench["mean_ms"] / int8_bench["mean_ms"], 2),
            })
        except Exception as e:
            result["int8_error"] = str(e)

    return result
