"""Comprehensive pytest suite for numerical stability hooks, profiling, quantization, and CLI determinism."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.accuracy_eval import evaluate_reasoning_accuracy
from src.numerical_debugger import (
    NumericalStabilityMonitor,
    compare_models_layerwise,
    compute_cosine_similarity,
    compute_l2_norm_drift,
    compute_sqnr_db,
)
from src.profiler import MemoryTracker, profile_inference
from src.quantizer import (
    QuantizedLinear,
    SyntheticCausalLM,
    SyntheticTokenizer,
    apply_quantization,
    compute_model_memory_footprint,
    load_model_bundle,
)


class _NaNInjectLayer(nn.Module):
    """Helper layer that injects a NaN or Inf into its forward activation."""

    def __init__(self, inject_value: float = float("nan")) -> None:
        super().__init__()
        self.inject_value = inject_value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.clone()
        out[0, 0] = self.inject_value
        return out


class _GradScaleLayer(nn.Module):
    """Helper layer that scales backward gradients by a fixed multiplier."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def _scale_hook(grad: torch.Tensor) -> torch.Tensor:
            return grad * self.scale

        if x.requires_grad:
            x.register_hook(_scale_hook)
        return x * 1.0


def test_forward_hook_pinpoints_nan_and_inf_layer() -> None:
    """Verify forward hooks detect and pinpoint exact layer with NaN or Inf."""
    model_nan = nn.Sequential()
    model_nan.add_module("proj_in", nn.Linear(16, 16))
    model_nan.add_module("faulty_nan_layer", _NaNInjectLayer(float("nan")))
    model_nan.add_module("proj_out", nn.Linear(16, 8))

    x = torch.randn(2, 16)
    with NumericalStabilityMonitor(model_nan) as mon:
        _ = model_nan(x)

    nan_layers = mon.get_anomalous_layers("ActivationNaN")
    assert "faulty_nan_layer" in nan_layers
    assert nan_layers[0] == "faulty_nan_layer"

    # Also verify Inf detection
    model_inf = nn.Sequential()
    model_inf.add_module("proj_in", nn.Linear(16, 16))
    model_inf.add_module("faulty_inf_layer", _NaNInjectLayer(float("inf")))
    model_inf.add_module("proj_out", nn.Linear(16, 8))

    with NumericalStabilityMonitor(model_inf) as mon_inf:
        _ = model_inf(x)

    inf_layers = mon_inf.get_anomalous_layers("ActivationInf")
    assert "faulty_inf_layer" in inf_layers
    assert inf_layers[0] == "faulty_inf_layer"


def test_backward_hook_pinpoints_exploding_and_vanishing_gradients() -> None:
    """Verify backward hooks pinpoint exploding, vanishing, and NaN gradients."""
    model_exp = nn.Sequential()
    model_exp.add_module("layer1", nn.Linear(16, 16))
    model_exp.add_module("explode_gate", _GradScaleLayer(scale=1e6))
    model_exp.add_module("layer2", nn.Linear(16, 4))

    x = torch.randn(2, 16, requires_grad=True)
    with NumericalStabilityMonitor(
        model_exp, grad_explosion_threshold=100.0, grad_vanishing_threshold=1e-7
    ) as mon_exp:
        out = model_exp(x)
        out.sum().backward()
        mon_exp.check_parameter_gradients()

    exploding = mon_exp.get_anomalous_layers("GradientExplosion")
    assert len(exploding) >= 1
    assert any(name in exploding for name in ("explode_gate", "layer1"))

    # Verify hooks cleanly detach after context exit
    assert len(mon_exp._handles) == 0
    for mod in model_exp.modules():
        assert len(mod._forward_hooks) == 0
        assert len(mod._backward_hooks) == 0

    # Verify vanishing gradient detection
    model_van = nn.Sequential()
    model_van.add_module("layer1", nn.Linear(16, 16))
    model_van.add_module("vanish_gate", _GradScaleLayer(scale=1e-12))
    model_van.add_module("layer2", nn.Linear(16, 4))

    x2 = torch.randn(2, 16, requires_grad=True)
    with NumericalStabilityMonitor(
        model_van, grad_explosion_threshold=100.0, grad_vanishing_threshold=1e-7
    ) as mon_van:
        out2 = model_van(x2)
        out2.sum().backward()

    vanishing = mon_van.get_anomalous_layers("GradientVanishing")
    assert "layer1" in vanishing or "vanish_gate" in vanishing


def test_numerical_drift_math_exactness() -> None:
    """Verify cosine similarity, L2 drift, and SQNR formulas against analytical values."""
    a = torch.tensor([3.0, 4.0])
    b = torch.tensor([3.0, 4.0])
    c = torch.tensor([-4.0, 3.0])
    d = torch.tensor([3.0, 5.0])

    assert math.isclose(compute_cosine_similarity(a, b), 1.0, rel_tol=1e-9)
    assert math.isclose(compute_cosine_similarity(a, c), 0.0, abs_tol=1e-9)
    assert math.isclose(compute_cosine_similarity(a, -a), -1.0, rel_tol=1e-9)

    abs_l2, rel_l2 = compute_l2_norm_drift(a, d)
    assert math.isclose(abs_l2, 1.0, rel_tol=1e-9)
    assert math.isclose(rel_l2, 1.0 / 5.0, rel_tol=1e-9)

    # Signal power = 25, noise power = 1 -> 10*log10(25)
    assert math.isclose(compute_sqnr_db(a, d), 10.0 * math.log10(25.0), rel_tol=1e-6)


def test_quantization_int4_and_dynamic_int8() -> None:
    """Verify INT4 bit-packed weight-only and PyTorch dynamic INT8 quantization."""
    torch.manual_seed(42)
    base_model = SyntheticCausalLM(
        vocab_size=128,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        intermediate_size=128,
        max_seq_len=64,
    )
    ref_model = copy.deepcopy(base_model).eval()
    fp32_mem = compute_model_memory_footprint(ref_model)["total_mb"]

    # Weight-only INT4
    q4_model, dev4, meta4 = apply_quantization(
        copy.deepcopy(base_model),
        precision="int4",
        quant_method="weight_only_int4",
        bits=4,
        group_size=32,
        symmetric=True,
        device="cpu",
    )
    q4_mem = compute_model_memory_footprint(q4_model)["total_mb"]
    assert meta4["quantized_layers"] > 0
    assert q4_mem < fp32_mem

    q_layers = [m for m in q4_model.modules() if isinstance(m, QuantizedLinear)]
    assert len(q_layers) > 0
    assert q_layers[0].qweight.dtype == torch.uint8

    sample_ids = torch.randint(6, 90, (2, 16), dtype=torch.long)
    stability = compare_models_layerwise(
        target_model=q4_model,
        reference_model=ref_model,
        sample_input_ids=sample_ids,
        model_precision="int4",
        quantization_method="weight_only_int4",
        target_device=dev4,
        run_backward_check=True,
    )
    assert stability.total_layers_monitored > 0
    assert stability.total_anomalies == 0
    assert 0.5 < stability.mean_activation_cosine_similarity < 1.0
    assert stability.mean_activation_l2_drift > 0.0

    # PyTorch eager dynamic INT8
    q8_model, dev8, meta8 = apply_quantization(
        copy.deepcopy(base_model),
        precision="int8",
        quant_method="dynamic_int8",
        bits=8,
        device="cpu",
    )
    assert meta8["quantized_layers"] > 0
    with torch.no_grad():
        out8 = q8_model(sample_ids.to(dev8))
    assert torch.isfinite(out8.logits).all()


def test_memory_profiler_accuracy() -> None:
    """Verify MemoryTracker accurately captures Python heap and PyTorch tensor RSS."""
    # 1. Exact Python heap tracking via tracemalloc (16 MiB bytearray)
    alloc_mb = 16.0
    alloc_bytes = int(alloc_mb * 1024 * 1024)
    with MemoryTracker(poll_interval_sec=0.002) as tracker_py:
        buf = bytearray(alloc_bytes)
        buf[0] = 1
        buf[-1] = 1
        assert len(buf) == alloc_bytes

    assert tracker_py.snapshot is not None
    assert 15.5 <= tracker_py.snapshot.tracemalloc_peak_mb <= 19.0

    # 2. C++/PyTorch tensor allocation tracking via psutil RSS
    tensor_elems = 6 * 1024 * 1024  # 24 MiB in float32
    with MemoryTracker(poll_interval_sec=0.002) as tracker_torch:
        tensor = torch.empty((tensor_elems,), dtype=torch.float32)
        tensor.fill_(1.0)  # Commit physical pages into RSS
        assert tensor.numel() == tensor_elems

    assert tracker_torch.snapshot is not None
    assert tracker_torch.snapshot.rss_delta_mb >= 18.0
    assert (
        tracker_torch.snapshot.peak_memory_mb
        >= tracker_torch.snapshot.rss_before_mb + 18.0
    )


def test_profiler_and_accuracy_eval_synthetic() -> None:
    """Verify batch-size scaling profiler and 20-item reasoning evaluator."""
    eval_path = PROJECT_ROOT / "data" / "reasoning_eval.json"
    items = json.loads(eval_path.read_text(encoding="utf-8"))
    assert len(items) == 20
    assert len({it["id"] for it in items}) == 20

    cfg = {
        "experiment": {"name": "test_run", "seed": 42},
        "model": {
            "backend": "synthetic",
            "precision": "fp16",
            "device": "cpu",
            "quantization": {"method": "none", "bits": 16},
            "synthetic": {
                "vocab_size": 128,
                "hidden_size": 64,
                "num_layers": 2,
                "num_heads": 4,
                "intermediate_size": 128,
                "max_seq_len": 128,
                "calibration_steps": 5,
            },
        },
        "evaluation": {"dataset_path": str(eval_path), "max_items": 20},
        "numerical_debug": {"compare_against_fp32": True},
    }
    bundle = load_model_bundle(cfg, synthetic_override=True, project_root=PROJECT_ROOT)
    prof = profile_inference(
        bundle=bundle,
        batch_sizes=[1, 4],
        prompt_tokens=16,
        max_new_tokens=8,
        warmup_runs=1,
        timed_runs=2,
    )
    assert len(prof.batch_scaling) == 2
    assert prof.ttft_ms > 0.0
    assert prof.tokens_per_sec > 0.0
    assert prof.peak_memory_mb > 0.0

    acc = evaluate_reasoning_accuracy(
        bundle=bundle, dataset_path=eval_path, max_items=5, max_gen_tokens=8
    )
    assert acc.num_items == 5
    assert acc.perplexity is not None and math.isfinite(acc.perplexity)
    assert 0.0 <= acc.exact_match_pct <= 100.0


def test_verdict_banner_logic() -> None:
    """Verify automated engineering deployment verdict rules."""
    from app import evaluate_deployment_verdict

    _, _, label_pass, _ = evaluate_deployment_verdict(
        mem_saved_pct=48.4,
        tps_speedup=1.35,
        ttft_speedup=12.0,
        acc_drop_pct=0.0,
        min_cos_sim=0.999,
        total_anomalies=0,
        nan_inf_count=0,
    )
    assert label_pass == "PASS: Production Ready"

    _, _, label_warn, _ = evaluate_deployment_verdict(
        mem_saved_pct=73.4,
        tps_speedup=0.25,
        ttft_speedup=0.65,
        acc_drop_pct=5.0,
        min_cos_sim=0.676,
        total_anomalies=0,
        nan_inf_count=0,
    )
    assert label_warn == "WARN: High Accuracy Drift"

    _, _, label_fail, _ = evaluate_deployment_verdict(
        mem_saved_pct=73.4,
        tps_speedup=1.1,
        ttft_speedup=1.1,
        acc_drop_pct=2.0,
        min_cos_sim=0.99,
        total_anomalies=1,
        nan_inf_count=1,
    )
    assert label_fail == "FAIL: Numerical Instability Detected"


def test_cli_determinism(tmp_path: Path) -> None:
    """Verify repeated CLI runs with the same seed produce deterministic metrics."""
    out_dir_1 = tmp_path / "run1"
    out_dir_2 = tmp_path / "run2"
    cli_script = PROJECT_ROOT / "run_bench.py"
    cfg_path = PROJECT_ROOT / "configs" / "int8_dynamic.yaml"

    for out_dir in (out_dir_1, out_dir_2):
        proc = subprocess.run(
            [
                sys.executable,
                str(cli_script),
                "--config",
                str(cfg_path),
                "--synthetic-model",
                "--output-dir",
                str(out_dir),
                "--seed",
                "42",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}\n{proc.stdout}"

    rep1 = json.loads((out_dir_1 / "int8_dynamic.json").read_text(encoding="utf-8"))
    rep2 = json.loads((out_dir_2 / "int8_dynamic.json").read_text(encoding="utf-8"))

    assert rep1["summary"]["exact_match_pct"] == rep2["summary"]["exact_match_pct"]
    assert rep1["summary"]["perplexity"] == rep2["summary"]["perplexity"]
    assert rep1["summary"]["model_size_mb"] == rep2["summary"]["model_size_mb"]
    assert (
        rep1["summary"]["mean_activation_cosine_similarity"]
        == rep2["summary"]["mean_activation_cosine_similarity"]
    )
    assert (
        rep1["summary"]["mean_activation_l2_drift"]
        == rep2["summary"]["mean_activation_l2_drift"]
    )
    assert rep1["summary"]["total_anomalies"] == rep2["summary"]["total_anomalies"]
    assert rep1["accuracy"]["items"] == [
        {**it, "latency_ms": rep1["accuracy"]["items"][i]["latency_ms"]}
        for i, it in enumerate(rep2["accuracy"]["items"])
    ]
