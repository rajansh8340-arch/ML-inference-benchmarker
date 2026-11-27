"""PyTorch forward/backward numerical stability debugger and drift analyzer.

Provides exact tensor drift calculations (cosine similarity, L2 norm drift, SQNR)
between FP32/FP16 reference activations/weights and quantized layers, alongside
forward and backward hooks that pinpoint the exact layer where NaN, Inf,
exploding gradients, or vanishing gradients occur.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.nn as nn


def _extract_tensors(obj: Any) -> list[torch.Tensor]:
    """Recursively extract all torch.Tensor instances from module outputs/inputs."""
    tensors: list[torch.Tensor] = []
    if isinstance(obj, torch.Tensor):
        tensors.append(obj)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            tensors.extend(_extract_tensors(item))
    elif isinstance(obj, dict):
        for item in obj.values():
            tensors.extend(_extract_tensors(item))
    elif hasattr(obj, "logits") and isinstance(obj.logits, torch.Tensor):
        tensors.append(obj.logits)
    elif hasattr(obj, "last_hidden_state") and isinstance(
        obj.last_hidden_state, torch.Tensor
    ):
        tensors.append(obj.last_hidden_state)
    return tensors


def compute_cosine_similarity(
    reference: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-12,
) -> float:
    """Compute exact cosine similarity between two tensors in float64 precision.

    Args:
        reference: Reference tensor (typically FP32).
        target: Target tensor to compare (e.g., FP16/INT8/INT4).
        eps: Numerical floor for zero-norm guard.

    Returns:
        Cosine similarity in [-1.0, 1.0]. Returns 1.0 if both tensors have zero
        norm, or 0.0 if non-finite values or single-zero-norm mismatch occur.
    """
    ref_flat = reference.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    tgt_flat = target.detach().to(device="cpu", dtype=torch.float64).reshape(-1)

    if ref_flat.numel() != tgt_flat.numel():
        min_len = min(ref_flat.numel(), tgt_flat.numel())
        ref_flat = ref_flat[:min_len]
        tgt_flat = tgt_flat[:min_len]

    if ref_flat.numel() == 0:
        return 1.0

    if not (torch.isfinite(ref_flat).all() and torch.isfinite(tgt_flat).all()):
        return 0.0

    ref_norm = float(torch.linalg.vector_norm(ref_flat, ord=2).item())
    tgt_norm = float(torch.linalg.vector_norm(tgt_flat, ord=2).item())

    if ref_norm < eps and tgt_norm < eps:
        return 1.0
    if ref_norm < eps or tgt_norm < eps:
        return 0.0

    dot = float(torch.dot(ref_flat, tgt_flat).item())
    cos = dot / (ref_norm * tgt_norm)
    return max(-1.0, min(1.0, cos))


def compute_l2_norm_drift(
    reference: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Compute absolute and relative L2 norm drift between reference and target.

    Args:
        reference: Reference tensor (typically FP32).
        target: Target tensor.
        eps: Numerical floor for relative normalization.

    Returns:
        Tuple of ``(absolute_l2_drift, relative_l2_drift)``.
    """
    ref_flat = reference.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    tgt_flat = target.detach().to(device="cpu", dtype=torch.float64).reshape(-1)

    if ref_flat.numel() != tgt_flat.numel():
        min_len = min(ref_flat.numel(), tgt_flat.numel())
        ref_flat = ref_flat[:min_len]
        tgt_flat = tgt_flat[:min_len]

    if ref_flat.numel() == 0:
        return 0.0, 0.0

    diff_norm = float(torch.linalg.vector_norm(tgt_flat - ref_flat, ord=2).item())
    ref_norm = float(torch.linalg.vector_norm(ref_flat, ord=2).item())
    rel_drift = diff_norm / max(ref_norm, eps)
    return diff_norm, rel_drift


def compute_sqnr_db(
    reference: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-12,
) -> float:
    """Compute Signal-to-Quantization-Noise Ratio (SQNR) in decibels.

    Args:
        reference: Reference signal tensor.
        target: Quantized or perturbed tensor.
        eps: Numerical floor to avoid log-by-zero.

    Returns:
        SQNR in dB (capped at 120.0 dB for near-exact matches).
    """
    ref_flat = reference.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    tgt_flat = target.detach().to(device="cpu", dtype=torch.float64).reshape(-1)

    if ref_flat.numel() != tgt_flat.numel():
        min_len = min(ref_flat.numel(), tgt_flat.numel())
        ref_flat = ref_flat[:min_len]
        tgt_flat = tgt_flat[:min_len]

    if ref_flat.numel() == 0:
        return 120.0

    if not (torch.isfinite(ref_flat).all() and torch.isfinite(tgt_flat).all()):
        return -120.0

    signal_power = float(torch.sum(ref_flat * ref_flat).item())
    noise_power = float(torch.sum((tgt_flat - ref_flat) ** 2).item())
    if noise_power <= eps:
        return 120.0
    ratio = max(signal_power, eps) / noise_power
    return max(-120.0, min(120.0, 10.0 * math.log10(ratio)))


@dataclass
class AnomalyEvent:
    """Represents a single numerical instability event observed in a layer."""

    layer_name: str
    phase: str
    anomaly_type: str
    value: float
    threshold: float | None
    tensor_shape: list[int]
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize event to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class LayerActivationRecord:
    """Captured activation and gradient statistics for a monitored layer."""

    layer_name: str
    layer_type: str
    activation_shape: list[int]
    nan_count: int = 0
    inf_count: int = 0
    act_min: float = 0.0
    act_max: float = 0.0
    act_mean: float = 0.0
    act_std: float = 0.0
    act_l2_norm: float = 0.0
    grad_l2_norm: float | None = None
    grad_nan_count: int = 0
    grad_inf_count: int = 0
    activation_tensor: torch.Tensor | None = None


@dataclass
class LayerHealthMetrics:
    """Combined per-layer numerical health and quantization drift summary."""

    layer_name: str
    layer_type: str
    activation_shape: list[int]
    nan_count: int
    inf_count: int
    act_min: float
    act_max: float
    act_mean: float
    act_std: float
    act_l2_norm: float
    grad_l2_norm: float | None = None
    activation_cosine_similarity: float | None = None
    activation_l2_drift: float | None = None
    activation_rel_l2_drift: float | None = None
    activation_sqnr_db: float | None = None
    weight_cosine_similarity: float | None = None
    weight_l2_drift: float | None = None
    weight_sqnr_db: float | None = None
    status: str = "healthy"

    def to_dict(self) -> dict[str, Any]:
        """Serialize layer health record to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class NumericalStabilityReport:
    """Full numerical stability and quantization drift report across a model."""

    model_precision: str
    quantization_method: str
    total_layers_monitored: int
    mean_activation_cosine_similarity: float
    min_activation_cosine_similarity: float
    mean_activation_l2_drift: float
    max_activation_l2_drift: float
    mean_weight_cosine_similarity: float | None
    total_anomalies: int
    nan_layers: list[str] = field(default_factory=list)
    inf_layers: list[str] = field(default_factory=list)
    exploding_grad_layers: list[str] = field(default_factory=list)
    vanishing_grad_layers: list[str] = field(default_factory=list)
    anomalies: list[AnomalyEvent] = field(default_factory=list)
    layers: list[LayerHealthMetrics] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize full report to a JSON-compatible dictionary."""
        return {
            "model_precision": self.model_precision,
            "quantization_method": self.quantization_method,
            "total_layers_monitored": self.total_layers_monitored,
            "mean_activation_cosine_similarity": self.mean_activation_cosine_similarity,
            "min_activation_cosine_similarity": self.min_activation_cosine_similarity,
            "mean_activation_l2_drift": self.mean_activation_l2_drift,
            "max_activation_l2_drift": self.max_activation_l2_drift,
            "mean_weight_cosine_similarity": self.mean_weight_cosine_similarity,
            "total_anomalies": self.total_anomalies,
            "nan_layers": list(self.nan_layers),
            "inf_layers": list(self.inf_layers),
            "exploding_grad_layers": list(self.exploding_grad_layers),
            "vanishing_grad_layers": list(self.vanishing_grad_layers),
            "anomalies": [a.to_dict() for a in self.anomalies],
            "layers": [layer.to_dict() for layer in self.layers],
        }


class NumericalStabilityMonitor:
    """Forward and backward PyTorch hook engine for numerical anomaly detection.

    Registers hooks on leaf computational modules (Linear, QuantizedLinear,
    Normalization, Activation, Embedding, or user-specified module classes) and
    pinpoints the exact layer name where NaN, Inf, exploding gradients, or
    vanishing gradients occur.
    """

    def __init__(
        self,
        model: nn.Module,
        grad_explosion_threshold: float = 100.0,
        grad_vanishing_threshold: float = 1e-7,
        capture_activations: bool = True,
        target_module_types: tuple[type[nn.Module], ...] | None = None,
        max_captured_elements: int = 131072,
    ) -> None:
        """Initialize the numerical stability monitor.

        Args:
            model: PyTorch model to instrument.
            grad_explosion_threshold: L2 norm above which gradients flag explosion.
            grad_vanishing_threshold: L2 norm below which gradients flag vanishing.
            capture_activations: Whether to keep CPU float32 snapshots of activations.
            target_module_types: Optional tuple of module classes to monitor. If None,
                all leaf computational layers are monitored automatically.
            max_captured_elements: Upper bound on elements retained per activation tensor.
        """
        self.model = model
        self.grad_explosion_threshold = float(grad_explosion_threshold)
        self.grad_vanishing_threshold = float(grad_vanishing_threshold)
        self.capture_activations = capture_activations
        self.target_module_types = target_module_types
        self.max_captured_elements = max_captured_elements

        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self.records: dict[str, LayerActivationRecord] = {}
        self.anomalies: list[AnomalyEvent] = []
        self._seen_anomaly_keys: set[tuple[str, str, str]] = set()

    def _should_monitor(self, name: str, module: nn.Module) -> bool:
        """Determine whether a module should receive forward/backward hooks."""
        if not name:
            return False
        if self.target_module_types is not None:
            return isinstance(module, self.target_module_types)
        # Monitor all leaf modules (including custom QuantizedLinear and dynamic Linear)
        is_leaf = len(list(module.children())) == 0
        type_name = type(module).__name__
        if type_name in {"Dropout", "Identity"}:
            return False
        return is_leaf or type_name in {
            "QuantizedLinear",
            "DynamicQuantizedLinear",
            "Linear",
        }

    def _record_anomaly(self, event: AnomalyEvent) -> None:
        """Store unique anomaly events keyed by (layer, phase, type)."""
        key = (event.layer_name, event.phase, event.anomaly_type)
        if key not in self._seen_anomaly_keys:
            self._seen_anomaly_keys.add(key)
            self.anomalies.append(event)

    def _make_forward_hook(
        self, layer_name: str, layer_type: str
    ) -> Callable[[nn.Module, Any, Any], None]:
        """Create a forward hook function bound to a named layer."""

        def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            tensors = _extract_tensors(output)
            if not tensors:
                return
            primary = tensors[0].detach()
            float_t = primary.to(device="cpu", dtype=torch.float32)

            nan_count = int(torch.isnan(float_t).sum().item())
            inf_count = int(torch.isinf(float_t).sum().item())

            if nan_count > 0:
                self._record_anomaly(
                    AnomalyEvent(
                        layer_name=layer_name,
                        phase="forward",
                        anomaly_type="ActivationNaN",
                        value=float(nan_count),
                        threshold=0.0,
                        tensor_shape=list(float_t.shape),
                        message=(
                            f"Detected {nan_count} NaN activation(s) in forward pass "
                            f"at layer '{layer_name}' ({layer_type})."
                        ),
                    )
                )

            if inf_count > 0:
                self._record_anomaly(
                    AnomalyEvent(
                        layer_name=layer_name,
                        phase="forward",
                        anomaly_type="ActivationInf",
                        value=float(inf_count),
                        threshold=0.0,
                        tensor_shape=list(float_t.shape),
                        message=(
                            f"Detected {inf_count} Inf activation(s) in forward pass "
                            f"at layer '{layer_name}' ({layer_type})."
                        ),
                    )
                )

            finite_mask = torch.isfinite(float_t)
            if finite_mask.any():
                finite_vals = float_t[finite_mask]
                act_min = float(finite_vals.min().item())
                act_max = float(finite_vals.max().item())
                act_mean = float(finite_vals.mean().item())
                act_std = (
                    float(finite_vals.std(unbiased=False).item())
                    if finite_vals.numel() > 1
                    else 0.0
                )
                act_l2 = float(
                    torch.linalg.vector_norm(finite_vals.to(torch.float64), ord=2).item()
                )
            else:
                act_min = float("nan")
                act_max = float("nan")
                act_mean = float("nan")
                act_std = float("nan")
                act_l2 = float("nan")

            captured: torch.Tensor | None = None
            if self.capture_activations:
                flat = float_t.reshape(-1)
                if flat.numel() > self.max_captured_elements:
                    captured = flat[: self.max_captured_elements].clone()
                else:
                    captured = float_t.clone()

            existing = self.records.get(layer_name)
            grad_norm = existing.grad_l2_norm if existing else None
            grad_nan = existing.grad_nan_count if existing else 0
            grad_inf = existing.grad_inf_count if existing else 0

            self.records[layer_name] = LayerActivationRecord(
                layer_name=layer_name,
                layer_type=layer_type,
                activation_shape=list(float_t.shape),
                nan_count=nan_count,
                inf_count=inf_count,
                act_min=act_min,
                act_max=act_max,
                act_mean=act_mean,
                act_std=act_std,
                act_l2_norm=act_l2,
                grad_l2_norm=grad_norm,
                grad_nan_count=grad_nan,
                grad_inf_count=grad_inf,
                activation_tensor=captured,
            )

        return hook

    def _make_backward_hook(
        self, layer_name: str, layer_type: str
    ) -> Callable[[nn.Module, tuple[torch.Tensor | None, ...], tuple[torch.Tensor | None, ...]], None]:
        """Create a full backward hook function bound to a named layer."""

        def hook(
            _module: nn.Module,
            grad_input: tuple[torch.Tensor | None, ...],
            grad_output: tuple[torch.Tensor | None, ...],
        ) -> None:
            # Prefer grad_output (gradient flowing out of the layer's forward output),
            # and also inspect grad_input to catch internal gradient anomalies.
            out_tensors = [g for g in grad_output if isinstance(g, torch.Tensor)]
            in_tensors = [g for g in grad_input if isinstance(g, torch.Tensor)]
            tensors = out_tensors if out_tensors else in_tensors
            if not tensors:
                return

            max_norm = 0.0
            total_nan = 0
            total_inf = 0
            rep_shape = list(tensors[0].shape)

            for g in out_tensors + in_tensors:
                g_cpu = g.detach().to(device="cpu", dtype=torch.float32)
                nans = int(torch.isnan(g_cpu).sum().item())
                infs = int(torch.isinf(g_cpu).sum().item())
                total_nan += nans
                total_inf += infs
                if nans == 0 and infs == 0:
                    norm_val = float(
                        torch.linalg.vector_norm(
                            g_cpu.reshape(-1).to(torch.float64), ord=2
                        ).item()
                    )
                    if norm_val > max_norm:
                        max_norm = norm_val

            primary_g = tensors[0].detach().to(device="cpu", dtype=torch.float32)
            if torch.isfinite(primary_g).all():
                primary_norm = float(
                    torch.linalg.vector_norm(
                        primary_g.reshape(-1).to(torch.float64), ord=2
                    ).item()
                )
            else:
                primary_norm = float("nan")

            if total_nan > 0:
                self._record_anomaly(
                    AnomalyEvent(
                        layer_name=layer_name,
                        phase="backward",
                        anomaly_type="GradientNaN",
                        value=float(total_nan),
                        threshold=0.0,
                        tensor_shape=rep_shape,
                        message=(
                            f"Detected {total_nan} NaN gradient value(s) in backward pass "
                            f"at layer '{layer_name}' ({layer_type})."
                        ),
                    )
                )

            if total_inf > 0:
                self._record_anomaly(
                    AnomalyEvent(
                        layer_name=layer_name,
                        phase="backward",
                        anomaly_type="GradientInf",
                        value=float(total_inf),
                        threshold=0.0,
                        tensor_shape=rep_shape,
                        message=(
                            f"Detected {total_inf} Inf gradient value(s) in backward pass "
                            f"at layer '{layer_name}' ({layer_type})."
                        ),
                    )
                )

            effective_norm = (
                max_norm if math.isfinite(primary_norm) else float("inf")
            )
            if math.isfinite(effective_norm) and effective_norm > self.grad_explosion_threshold:
                self._record_anomaly(
                    AnomalyEvent(
                        layer_name=layer_name,
                        phase="backward",
                        anomaly_type="GradientExplosion",
                        value=effective_norm,
                        threshold=self.grad_explosion_threshold,
                        tensor_shape=rep_shape,
                        message=(
                            f"Gradient explosion at layer '{layer_name}' ({layer_type}): "
                            f"L2 norm {effective_norm:.4f} > threshold {self.grad_explosion_threshold:.4f}."
                        ),
                    )
                )
            elif (
                math.isfinite(primary_norm)
                and primary_norm < self.grad_vanishing_threshold
            ):
                self._record_anomaly(
                    AnomalyEvent(
                        layer_name=layer_name,
                        phase="backward",
                        anomaly_type="GradientVanishing",
                        value=primary_norm,
                        threshold=self.grad_vanishing_threshold,
                        tensor_shape=rep_shape,
                        message=(
                            f"Vanishing gradient at layer '{layer_name}' ({layer_type}): "
                            f"L2 norm {primary_norm:.3e} < threshold {self.grad_vanishing_threshold:.3e}."
                        ),
                    )
                )

            rec = self.records.get(layer_name)
            if rec is None:
                rec = LayerActivationRecord(
                    layer_name=layer_name,
                    layer_type=layer_type,
                    activation_shape=rep_shape,
                )
                self.records[layer_name] = rec
            rec.grad_l2_norm = primary_norm if math.isfinite(primary_norm) else max_norm
            rec.grad_nan_count += total_nan
            rec.grad_inf_count += total_inf

        return hook

    def attach(self) -> "NumericalStabilityMonitor":
        """Register forward and backward hooks on all eligible modules."""
        self.detach()
        for name, module in self.model.named_modules():
            if not self._should_monitor(name, module):
                continue
            layer_type = type(module).__name__
            fwd_handle = module.register_forward_hook(
                self._make_forward_hook(name, layer_type)
            )
            self._handles.append(fwd_handle)
            # Dynamic quantized modules and Embedding (integer input_ids) cannot
            # participate meaningfully in autograd backward input-grad hooks.
            if (
                not isinstance(module, nn.Embedding)
                and (
                    ("DynamicQuantized" not in layer_type and "Quantized" not in layer_type)
                    or hasattr(module, "dequantize_weight")
                )
            ):
                try:
                    bwd_handle = module.register_full_backward_hook(
                        self._make_backward_hook(name, layer_type)
                    )
                    self._handles.append(bwd_handle)
                except RuntimeError:
                    pass
        return self

    def detach(self) -> None:
        """Remove all registered hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def clear(self) -> None:
        """Reset recorded activations and anomalies while keeping hooks attached."""
        self.records.clear()
        self.anomalies.clear()
        self._seen_anomaly_keys.clear()

    def check_parameter_gradients(self) -> list[AnomalyEvent]:
        """Inspect `.grad` tensors on all model parameters for NaN/Inf/explosion."""
        found: list[AnomalyEvent] = []
        for param_name, param in self.model.named_parameters():
            if param.grad is None:
                continue
            g = param.grad.detach().to(device="cpu", dtype=torch.float32)
            nans = int(torch.isnan(g).sum().item())
            infs = int(torch.isinf(g).sum().item())
            layer_name = param_name.rsplit(".", 1)[0] if "." in param_name else param_name
            if nans > 0:
                evt = AnomalyEvent(
                    layer_name=layer_name,
                    phase="backward",
                    anomaly_type="GradientNaN",
                    value=float(nans),
                    threshold=0.0,
                    tensor_shape=list(g.shape),
                    message=f"Parameter '{param_name}' gradient contains {nans} NaN(s).",
                )
                self._record_anomaly(evt)
                found.append(evt)
            if infs > 0:
                evt = AnomalyEvent(
                    layer_name=layer_name,
                    phase="backward",
                    anomaly_type="GradientInf",
                    value=float(infs),
                    threshold=0.0,
                    tensor_shape=list(g.shape),
                    message=f"Parameter '{param_name}' gradient contains {infs} Inf(s).",
                )
                self._record_anomaly(evt)
                found.append(evt)
            if nans == 0 and infs == 0:
                norm_val = float(
                    torch.linalg.vector_norm(g.reshape(-1).to(torch.float64), ord=2).item()
                )
                if norm_val > self.grad_explosion_threshold:
                    evt = AnomalyEvent(
                        layer_name=layer_name,
                        phase="backward",
                        anomaly_type="GradientExplosion",
                        value=norm_val,
                        threshold=self.grad_explosion_threshold,
                        tensor_shape=list(g.shape),
                        message=(
                            f"Parameter '{param_name}' gradient norm {norm_val:.4f} "
                            f"> threshold {self.grad_explosion_threshold:.4f}."
                        ),
                    )
                    self._record_anomaly(evt)
                    found.append(evt)
        return found

    def get_anomalous_layers(self, anomaly_type: str | None = None) -> list[str]:
        """Return ordered unique layer names exhibiting anomalies."""
        seen: list[str] = []
        for evt in self.anomalies:
            if anomaly_type is None or evt.anomaly_type == anomaly_type:
                if evt.layer_name not in seen:
                    seen.append(evt.layer_name)
        return seen

    def __enter__(self) -> "NumericalStabilityMonitor":
        return self.attach()

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.detach()


def _extract_module_weight(module: nn.Module) -> torch.Tensor | None:
    """Extract float weight tensor from standard, dynamic-quantized, or packed modules."""
    if hasattr(module, "dequantize_weight") and callable(module.dequantize_weight):
        try:
            return module.dequantize_weight(torch.float32)
        except Exception:
            return None
    if hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
        return module.weight.detach()
    if hasattr(module, "weight") and callable(module.weight):
        # torch.ao.nn.quantized.dynamic.Linear exposes weight() method
        try:
            w = module.weight()
            if hasattr(w, "dequantize"):
                return w.dequantize()
            return w.detach()
        except Exception:
            return None
    return None


def compare_models_layerwise(
    target_model: nn.Module,
    reference_model: nn.Module | None,
    sample_input_ids: torch.Tensor,
    model_precision: str,
    quantization_method: str,
    target_device: torch.device | str = "cpu",
    reference_device: torch.device | str = "cpu",
    grad_explosion_threshold: float = 100.0,
    grad_vanishing_threshold: float = 1e-7,
    run_backward_check: bool = True,
) -> NumericalStabilityReport:
    """Run forward/backward diagnostics and compute per-layer quantization drift.

    Passes identical input tensors through ``reference_model`` (FP32) and
    ``target_model`` (FP16/INT8/INT4), computing layer-by-layer activation
    cosine similarity, L2 drift, SQNR, and weight quantization drift, plus
    forward/backward anomaly detection.
    """
    target_model.eval()
    target_dev = torch.device(target_device)

    ref_records: dict[str, LayerActivationRecord] = {}
    ref_modules: dict[str, nn.Module] = {}
    if reference_model is not None:
        reference_model.eval()
        ref_dev = torch.device(reference_device)
        ref_modules = dict(reference_model.named_modules())
        with NumericalStabilityMonitor(
            reference_model,
            grad_explosion_threshold=grad_explosion_threshold,
            grad_vanishing_threshold=grad_vanishing_threshold,
            capture_activations=True,
        ) as ref_mon:
            with torch.no_grad():
                _ = reference_model(sample_input_ids.to(ref_dev))
            ref_records = dict(ref_mon.records)

    target_modules = dict(target_model.named_modules())
    with NumericalStabilityMonitor(
        target_model,
        grad_explosion_threshold=grad_explosion_threshold,
        grad_vanishing_threshold=grad_vanishing_threshold,
        capture_activations=True,
    ) as tgt_mon:
        with torch.no_grad():
            _ = target_model(sample_input_ids.to(target_dev))

        if run_backward_check:
            _run_safe_backward_probe(
                target_model=target_model,
                sample_input_ids=sample_input_ids.to(target_dev),
                monitor=tgt_mon,
            )

        tgt_records = dict(tgt_mon.records)
        anomalies = list(tgt_mon.anomalies)

    layers: list[LayerHealthMetrics] = []
    act_cos_vals: list[float] = []
    act_l2_vals: list[float] = []
    weight_cos_vals: list[float] = []

    for name, rec in tgt_records.items():
        act_cos: float | None = None
        act_l2: float | None = None
        act_rel_l2: float | None = None
        act_sqnr: float | None = None
        w_cos: float | None = None
        w_l2: float | None = None
        w_sqnr: float | None = None

        ref_rec = ref_records.get(name)
        if (
            ref_rec is not None
            and ref_rec.activation_tensor is not None
            and rec.activation_tensor is not None
        ):
            act_cos = compute_cosine_similarity(
                ref_rec.activation_tensor, rec.activation_tensor
            )
            act_l2, act_rel_l2 = compute_l2_norm_drift(
                ref_rec.activation_tensor, rec.activation_tensor
            )
            act_sqnr = compute_sqnr_db(ref_rec.activation_tensor, rec.activation_tensor)
            act_cos_vals.append(act_cos)
            act_l2_vals.append(act_l2)
        elif reference_model is None and rec.nan_count == 0 and rec.inf_count == 0:
            act_cos = 1.0
            act_l2 = 0.0
            act_rel_l2 = 0.0
            act_sqnr = 120.0
            act_cos_vals.append(act_cos)
            act_l2_vals.append(act_l2)

        ref_mod = ref_modules.get(name)
        tgt_mod = target_modules.get(name)
        if ref_mod is not None and tgt_mod is not None:
            ref_w = _extract_module_weight(ref_mod)
            tgt_w = _extract_module_weight(tgt_mod)
            if ref_w is not None and tgt_w is not None and ref_w.shape == tgt_w.shape:
                w_cos = compute_cosine_similarity(ref_w, tgt_w)
                w_l2, _ = compute_l2_norm_drift(ref_w, tgt_w)
                w_sqnr = compute_sqnr_db(ref_w, tgt_w)
                weight_cos_vals.append(w_cos)

        status = "healthy"
        if (
            rec.nan_count > 0
            or rec.inf_count > 0
            or rec.grad_nan_count > 0
            or rec.grad_inf_count > 0
            or any(
                e.layer_name == name and e.anomaly_type == "GradientExplosion"
                for e in anomalies
            )
        ):
            status = "critical"
        elif act_cos is not None and act_cos < 0.98:
            status = "drift_warning"

        layers.append(
            LayerHealthMetrics(
                layer_name=name,
                layer_type=rec.layer_type,
                activation_shape=rec.activation_shape,
                nan_count=rec.nan_count,
                inf_count=rec.inf_count,
                act_min=rec.act_min,
                act_max=rec.act_max,
                act_mean=rec.act_mean,
                act_std=rec.act_std,
                act_l2_norm=rec.act_l2_norm,
                grad_l2_norm=rec.grad_l2_norm,
                activation_cosine_similarity=act_cos,
                activation_l2_drift=act_l2,
                activation_rel_l2_drift=act_rel_l2,
                activation_sqnr_db=act_sqnr,
                weight_cosine_similarity=w_cos,
                weight_l2_drift=w_l2,
                weight_sqnr_db=w_sqnr,
                status=status,
            )
        )

    nan_layers = sorted(
        {
            e.layer_name
            for e in anomalies
            if e.anomaly_type in {"ActivationNaN", "GradientNaN"}
        }
    )
    inf_layers = sorted(
        {
            e.layer_name
            for e in anomalies
            if e.anomaly_type in {"ActivationInf", "GradientInf"}
        }
    )
    exploding_layers = sorted(
        {e.layer_name for e in anomalies if e.anomaly_type == "GradientExplosion"}
    )
    vanishing_layers = sorted(
        {e.layer_name for e in anomalies if e.anomaly_type == "GradientVanishing"}
    )

    mean_act_cos = (
        sum(act_cos_vals) / len(act_cos_vals) if act_cos_vals else 1.0
    )
    min_act_cos = min(act_cos_vals) if act_cos_vals else 1.0
    mean_act_l2 = sum(act_l2_vals) / len(act_l2_vals) if act_l2_vals else 0.0
    max_act_l2 = max(act_l2_vals) if act_l2_vals else 0.0
    mean_w_cos = (
        sum(weight_cos_vals) / len(weight_cos_vals) if weight_cos_vals else None
    )

    return NumericalStabilityReport(
        model_precision=model_precision,
        quantization_method=quantization_method,
        total_layers_monitored=len(layers),
        mean_activation_cosine_similarity=mean_act_cos,
        min_activation_cosine_similarity=min_act_cos,
        mean_activation_l2_drift=mean_act_l2,
        max_activation_l2_drift=max_act_l2,
        mean_weight_cosine_similarity=mean_w_cos,
        total_anomalies=len(anomalies),
        nan_layers=nan_layers,
        inf_layers=inf_layers,
        exploding_grad_layers=exploding_layers,
        vanishing_grad_layers=vanishing_layers,
        anomalies=anomalies,
        layers=layers,
    )


def _run_safe_backward_probe(
    target_model: nn.Module,
    sample_input_ids: torch.Tensor,
    monitor: NumericalStabilityMonitor,
) -> None:
    """Execute a lightweight backward pass so backward hooks observe gradient health.

    Works for both continuous-weight models (FP32/FP16) and weight-only quantized
    models (via differentiable hidden states / input embeddings when supported).
    Skips gracefully if the model consists solely of non-differentiable C++ dynamic
    quantized kernels.
    """
    has_dynamic_q = any(
        "DynamicQuantized" in type(m).__name__ for m in target_model.modules()
    )
    if has_dynamic_q:
        return

    # Save and temporarily enable gradients for differentiable parameters
    prev_grad_flags = {p: p.requires_grad for p in target_model.parameters()}
    any_trainable = False
    for p in target_model.parameters():
        if p.is_floating_point():
            p.requires_grad_(True)
            any_trainable = True

    if not any_trainable:
        return

    try:
        target_model.zero_grad(set_to_none=True)
        out = target_model(sample_input_ids[:1])
        logits = out.logits if hasattr(out, "logits") else out[0]
        if logits.requires_grad:
            # Cross-entropy style scalar loss on next-token logits
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)).float(),
                sample_input_ids[:1, 1:].reshape(-1),
            )
            loss.backward()
            monitor.check_parameter_gradients()
    except RuntimeError:
        # Some backends or packed ops may not support autograd backward
        pass
    finally:
        target_model.zero_grad(set_to_none=True)
        for p, flag in prev_grad_flags.items():
            p.requires_grad_(flag)
