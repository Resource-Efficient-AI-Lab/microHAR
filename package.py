"""Package a model for mobile deployment.

Exports a registered model to ONNX (FP32 + INT8 quantized), benchmarks
single-inference CPU latency via ONNX Runtime, and reports file sizes.

Usage:
    python package.py --model tinier_tf --dataset uci_har
    python package.py --model crcr --dataset uci_har --output-dir mobile_models/

Notes:
  - Uses random weights unless --checkpoint is provided
  - CPU benchmark forces single-threaded execution (mobile-realistic)
  - Some models with custom Python loops (e.g., LRU, Mamba) may fail to
    export — ONNX requires unrollable graphs
"""

import argparse
import yaml

from src.data import DATASET_LOADERS
from src.engine.exporter import package_model
from src.models import is_classical


def main():
    parser = argparse.ArgumentParser(description="Package a model for mobile deployment")
    parser.add_argument("--model", required=True, help="Registered model name")
    parser.add_argument("--dataset", required=True, choices=list(DATASET_LOADERS.keys()))
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default="exports")
    parser.add_argument("--checkpoint", default=None, help="Path to .pt checkpoint (optional)")
    parser.add_argument("--skip-quantize", action="store_true", help="Skip INT8 quantization")
    args = parser.parse_args()

    if is_classical(args.model):
        print(f"Error: '{args.model}' is a classical ML model, not exportable to ONNX.")
        return

    with open(args.config) as f:
        config = yaml.safe_load(f)

    print(f"Loading dataset: {args.dataset}")
    har = DATASET_LOADERS[args.dataset](config["data"]["datasets_dir"])
    window_size = config["data"]["window_size"]

    print(f"Packaging {args.model} (channels={har.num_channels}, "
          f"window={window_size}, classes={har.num_classes})...")

    result = package_model(
        args.model,
        num_channels=har.num_channels,
        window_size=window_size,
        num_classes=har.num_classes,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        skip_quantize=args.skip_quantize,
    )

    print(f"\nDeployment package for {args.model}:")
    print(f"  FP32 ONNX:")
    print(f"    File:    {result['fp32_path']}")
    print(f"    Size:    {result['fp32_size_kb']} KB")
    print(f"    CPU:     {result['fp32_cpu_ms']} ms (+/- {result['fp32_cpu_std_ms']} ms)")

    if "int8_path" in result:
        print(f"  INT8 ONNX:")
        print(f"    File:    {result['int8_path']}")
        print(f"    Size:    {result['int8_size_kb']} KB ({result['size_reduction']}x smaller)")
        print(f"    CPU:     {result['int8_cpu_ms']} ms (+/- {result['int8_cpu_std_ms']} ms, {result['speedup']}x speedup)")
    elif "int8_error" in result:
        print(f"  INT8 quantization failed: {result['int8_error']}")


if __name__ == "__main__":
    main()
