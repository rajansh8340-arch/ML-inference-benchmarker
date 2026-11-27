"""CLI entrypoint for the LLM Inference, Quantization & Numerical Stability Benchmarker."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Ensure project root is importable when invoked as `python run_bench.py`
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runner import run_benchmark


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for benchmark execution."""
    parser = argparse.ArgumentParser(
        description=(
            "LLM Inference, Quantization & Numerical Stability Benchmarker "
            "(FP32/FP16 vs INT8/INT4)."
        )
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML benchmark config (e.g., configs/int4_quantized.yaml).",
    )
    parser.add_argument(
        "--synthetic-model",
        action="store_true",
        help=(
            "Instantiate lightweight multi-layer PyTorch Transformer for rapid "
            "CPU/GPU benchmarking without downloading multi-GB weights."
        ),
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["synthetic", "huggingface", "ollama"],
        default=None,
        help="Override model backend defined in YAML config.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Override HuggingFace model ID or Ollama model name (e.g., llama3.2).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory for JSON reports (default: reports/).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed for deterministic execution.",
    )
    parser.add_argument(
        "--json-stdout",
        action="store_true",
        help="Print structured summary JSON to stdout after saving report.",
    )
    return parser.parse_args(argv)


def _print_summary_table(report: dict, report_path: Path) -> None:
    """Print human-readable benchmark telemetry summary to stdout."""
    meta = report["metadata"]
    summary = report["summary"]
    num = report["numerical_stability"]
    batch_rows = report["profiling"]["batch_scaling"]

    print("=" * 78)
    print(
        f"LLM Inference Benchmarker | Experiment: {meta['experiment_name']} "
        f"({meta['precision'].upper()} / {meta['quantization_method']})"
    )
    print(
        f"Backend: {meta['backend']} | Model: {meta['model_id']} | "
        f"Device: {meta['device']} | Seed: {meta['seed']}"
    )
    print("-" * 78)
    print(
        f"Model Size        : {summary['model_size_mb']:.3f} MB "
        f"(Saved vs FP32: {summary['memory_saved_vs_fp32_pct']:.2f}%)"
    )
    print(
        f"Headline (B=1)    : TTFT = {summary['ttft_ms']:.2f} ms | "
        f"Throughput = {summary['tokens_per_sec']:.2f} tok/s | "
        f"Peak Mem = {summary['peak_memory_mb']:.2f} MB"
    )
    print(
        f"Reasoning Eval    : Exact Match = {summary['exact_match_pct']:.2f}% "
        f"({report['accuracy']['num_correct']}/{report['accuracy']['num_items']}) | "
        f"Accuracy Drop = {summary['accuracy_drop_pct']:.2f}% | "
        f"Perplexity = {summary['perplexity']}"
    )
    print(
        f"Numerical Health  : Mean Cos Sim = {summary['mean_activation_cosine_similarity']:.6f} | "
        f"Min Cos Sim = {summary['min_activation_cosine_similarity']:.6f} | "
        f"Mean L2 Drift = {summary['mean_activation_l2_drift']:.4f} | "
        f"Anomalies = {num['total_anomalies']}"
    )
    print("-" * 78)
    print("Batch-Size Scaling:")
    print(
        f"  {'Batch':>5} | {'TTFT (ms)':>10} | {'Decode tok/s':>12} | "
        f"{'ITL (ms)':>9} | {'Peak Mem (MB)':>13} | {'Tracemalloc (MB)':>16}"
    )
    for row in batch_rows:
        print(
            f"  {row['batch_size']:>5} | {row['ttft_ms']:>10.2f} | "
            f"{row['tokens_per_sec']:>12.2f} | {row['itl_ms']:>9.2f} | "
            f"{row['peak_memory_mb']:>13.2f} | {row['tracemalloc_peak_mb']:>16.3f}"
        )
    print("=" * 78)
    print(f"Saved structured report -> {report_path}")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 on success."""
    args = parse_args(argv)
    report, report_path = run_benchmark(
        config_path=args.config,
        synthetic_model=args.synthetic_model,
        backend_override=args.backend,
        model_id_override=args.model_id,
        output_dir_override=args.output_dir,
        seed_override=args.seed,
        project_root=PROJECT_ROOT,
    )
    if args.json_stdout:
        print(
            json.dumps(
                {"report_path": str(report_path), "summary": report["summary"]},
                indent=2,
            )
        )
    else:
        _print_summary_table(report, report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
