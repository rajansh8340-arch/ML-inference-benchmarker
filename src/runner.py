"""Reproducible benchmark experiment runner saving structured JSON reports."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from src.accuracy_eval import AccuracyEvalReport, evaluate_reasoning_accuracy
from src.numerical_debugger import (
    NumericalStabilityReport,
    compare_models_layerwise,
)
from src.profiler import ProfilingSummary, profile_inference
from src.quantizer import load_model_bundle, set_deterministic_seed


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML experiment configuration from disk."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in config {path}, got {type(data).__name__}.")
    return data


def _resolve_path(path_str: str | Path, project_root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (project_root / p)


def _find_baseline_metrics(
    output_dir: Path,
    current_exp_name: str,
    backend: str,
    model_id: str,
) -> tuple[float | None, float | None, str | None]:
    """Look up baseline accuracy and perplexity from an existing baseline report."""
    candidate_files = [output_dir / "fp16_baseline.json", output_dir / "fp32_baseline.json"]
    if output_dir.exists():
        for p in sorted(output_dir.glob("*.json")):
            if p not in candidate_files:
                candidate_files.append(p)

    for path in candidate_files:
        if not path.exists() or path.stem == current_exp_name:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        meta = data.get("metadata", {})
        q_method = str(meta.get("quantization_method", "")).lower()
        if (
            q_method == "none"
            and meta.get("backend") == backend
            and meta.get("model_id") == model_id
        ):
            acc = data.get("accuracy", {}).get("exact_match_pct")
            ppl = data.get("accuracy", {}).get("perplexity")
            return (
                float(acc) if acc is not None else None,
                float(ppl) if ppl is not None else None,
                path.name,
            )
    return None, None, None


def _build_probe_input_ids(
    bundle: Any,
    dataset_path: Path,
    num_prompts: int = 4,
) -> torch.Tensor:
    """Create a deterministic token batch from the evaluation prompts."""
    if dataset_path.exists():
        items = json.loads(dataset_path.read_text(encoding="utf-8"))[:num_prompts]
        prompts = [f"Q: {item['prompt']}\nA: " for item in items]
    else:
        prompts = [
            "Q: Compute 17 * 24 - 18.\nA: ",
            "Q: Solve for x: 5x + 12 = 47.\nA: ",
        ]

    encoded = bundle.tokenizer(prompts, return_tensors="pt")
    return encoded["input_ids"]


def run_benchmark(
    config_path: str | Path,
    synthetic_model: bool = False,
    backend_override: str | None = None,
    model_id_override: str | None = None,
    output_dir_override: str | Path | None = None,
    seed_override: int | None = None,
    project_root: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Execute end-to-end profiling, accuracy eval, and numerical stability audit.

    Returns:
        Tuple of ``(report_dict, saved_report_path)``.
    """
    cfg_path = Path(config_path)
    config = load_config(cfg_path)
    root = project_root or cfg_path.resolve().parent.parent

    exp_cfg = config.setdefault("experiment", {})
    model_cfg = config.setdefault("model", {})
    prof_cfg = config.get("profiling", {})
    eval_cfg = config.get("evaluation", {})
    debug_cfg = config.get("numerical_debug", {})

    if seed_override is not None:
        exp_cfg["seed"] = int(seed_override)
    seed = int(exp_cfg.get("seed", 42))
    set_deterministic_seed(seed)

    num_threads = prof_cfg.get("num_threads")
    if num_threads is not None and int(num_threads) > 0:
        torch.set_num_threads(int(num_threads))

    if backend_override is not None:
        model_cfg["backend"] = backend_override
    if model_id_override is not None:
        model_cfg["model_id"] = model_id_override

    exp_name = str(exp_cfg.get("name", cfg_path.stem))
    out_dir = _resolve_path(
        output_dir_override if output_dir_override is not None else exp_cfg.get("output_dir", "reports"),
        root,
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_model_bundle(
        config=config,
        synthetic_override=synthetic_model,
        project_root=root,
    )

    # 1. Systems profiling across batch sizes
    profiling: ProfilingSummary = profile_inference(
        bundle=bundle,
        batch_sizes=prof_cfg.get("batch_sizes", [1, 4, 8]),
        prompt_tokens=int(prof_cfg.get("prompt_tokens", 32)),
        max_new_tokens=int(prof_cfg.get("max_new_tokens", 24)),
        warmup_runs=int(prof_cfg.get("warmup_runs", 1)),
        timed_runs=int(prof_cfg.get("timed_runs", 3)),
    )

    # 2. Reasoning accuracy & perplexity evaluation
    dataset_path = _resolve_path(
        eval_cfg.get("dataset_path", "data/reasoning_eval.json"), root
    )
    max_items = int(eval_cfg.get("max_items", 20))
    max_gen_tokens = int(eval_cfg.get("max_gen_tokens", 24))

    baseline_acc_pct: float | None = None
    baseline_ppl: float | None = None
    baseline_source: str | None = None

    if bundle.quantization_method != "none":
        baseline_acc_pct, baseline_ppl, baseline_source = _find_baseline_metrics(
            output_dir=out_dir,
            current_exp_name=exp_name,
            backend=bundle.backend,
            model_id=bundle.model_id,
        )
        # Fallback to direct FP32 reference evaluation if no baseline JSON exists yet
        if baseline_acc_pct is None and bundle.reference_model is not None:
            ref_bundle = type(bundle)(
                backend=bundle.backend,
                model_id=bundle.model_id,
                model=bundle.reference_model,
                reference_model=None,
                tokenizer=bundle.tokenizer,
                device=torch.device("cpu"),
                precision="fp32",
                quantization_method="none",
                bits=32,
                model_size_mb=bundle.reference_size_mb,
                reference_size_mb=bundle.reference_size_mb,
                param_count=bundle.param_count,
                quantization_meta={"quantization_method": "none"},
            )
            ref_eval = evaluate_reasoning_accuracy(
                bundle=ref_bundle,
                dataset_path=dataset_path,
                max_items=max_items,
                max_gen_tokens=max_gen_tokens,
            )
            baseline_acc_pct = ref_eval.exact_match_pct
            baseline_ppl = ref_eval.perplexity
            baseline_source = "fp32_reference_model"

    accuracy_report: AccuracyEvalReport = evaluate_reasoning_accuracy(
        bundle=bundle,
        dataset_path=dataset_path,
        max_items=max_items,
        max_gen_tokens=max_gen_tokens,
        baseline_accuracy_pct=baseline_acc_pct,
        baseline_perplexity=baseline_ppl,
    )

    # 3. Forward/backward numerical stability & layer-wise cosine/L2 drift
    if bool(debug_cfg.get("enabled", True)) and bundle.backend != "ollama" and bundle.model is not None:
        probe_ids = _build_probe_input_ids(bundle, dataset_path=dataset_path)
        num_report: NumericalStabilityReport = compare_models_layerwise(
            target_model=bundle.model,
            reference_model=bundle.reference_model,
            sample_input_ids=probe_ids,
            model_precision=bundle.precision,
            quantization_method=bundle.quantization_method,
            target_device=bundle.device,
            reference_device="cpu",
            grad_explosion_threshold=float(
                debug_cfg.get("grad_explosion_threshold", 100.0)
            ),
            grad_vanishing_threshold=float(
                debug_cfg.get("grad_vanishing_threshold", 1e-7)
            ),
            run_backward_check=bool(debug_cfg.get("run_backward_check", True)),
        )
    else:
        num_report = NumericalStabilityReport(
            model_precision=bundle.precision,
            quantization_method=bundle.quantization_method,
            total_layers_monitored=0,
            mean_activation_cosine_similarity=1.0,
            min_activation_cosine_similarity=1.0,
            mean_activation_l2_drift=0.0,
            max_activation_l2_drift=0.0,
            mean_weight_cosine_similarity=None,
            total_anomalies=0,
        )

    memory_saved_vs_fp32_pct = 0.0
    if bundle.reference_size_mb > 0 and bundle.model_size_mb > 0:
        memory_saved_vs_fp32_pct = (
            (bundle.reference_size_mb - bundle.model_size_mb) / bundle.reference_size_mb
        ) * 100.0

    report: dict[str, Any] = {
        "metadata": {
            "experiment_name": exp_name,
            "description": str(exp_cfg.get("description", "")),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "backend": bundle.backend,
            "model_id": bundle.model_id,
            "precision": bundle.precision,
            "quantization_method": bundle.quantization_method,
            "bits": bundle.bits,
            "device": str(bundle.device),
            "quantization_meta": bundle.quantization_meta,
            "calibration_loss": bundle.calibration_loss,
            "baseline_source": baseline_source,
            "config_path": str(cfg_path),
        },
        "summary": {
            "ttft_ms": round(profiling.ttft_ms, 4),
            "tokens_per_sec": round(profiling.tokens_per_sec, 4),
            "peak_memory_mb": round(profiling.peak_memory_mb, 4),
            "tracemalloc_peak_mb": round(profiling.tracemalloc_peak_mb, 4),
            "vram_peak_mb": round(profiling.vram_peak_mb, 4),
            "model_size_mb": round(bundle.model_size_mb, 4),
            "reference_size_mb": round(bundle.reference_size_mb, 4),
            "memory_saved_vs_fp32_pct": round(memory_saved_vs_fp32_pct, 4),
            "exact_match_pct": round(accuracy_report.exact_match_pct, 4),
            "accuracy_drop_pct": round(accuracy_report.accuracy_drop_pct, 4),
            "perplexity": (
                round(accuracy_report.perplexity, 4)
                if accuracy_report.perplexity is not None
                else None
            ),
            "perplexity_drift": round(accuracy_report.perplexity_drift, 4),
            "mean_activation_cosine_similarity": round(
                num_report.mean_activation_cosine_similarity, 6
            ),
            "min_activation_cosine_similarity": round(
                num_report.min_activation_cosine_similarity, 6
            ),
            "mean_activation_l2_drift": round(num_report.mean_activation_l2_drift, 6),
            "max_activation_l2_drift": round(num_report.max_activation_l2_drift, 6),
            "total_anomalies": num_report.total_anomalies,
        },
        "profiling": profiling.to_dict(),
        "accuracy": accuracy_report.to_dict(),
        "numerical_stability": num_report.to_dict(),
    }

    report_path = out_dir / f"{exp_name}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, report_path
