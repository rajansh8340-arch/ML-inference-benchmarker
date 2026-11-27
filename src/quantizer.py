"""Model loader and quantization engine for FP32, FP16, INT8, and INT4 precision.

Supports:
- Synthetic multi-layer PyTorch Causal Transformer (`--synthetic-model`) for
  reproducible sub-second local testing and benchmarking.
- HuggingFace `AutoModelForCausalLM` models on CPU or CUDA GPU.
- Local Ollama inference endpoint (`http://localhost:11434`).
- PyTorch eager dynamic INT8 quantization (`torch.ao.quantization.quantize_dynamic`)
  and custom groupwise weight-only INT8/INT4 bit-packed quantization.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any, Callable, Sequence
import warnings

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve execution device ('auto', 'cpu', or 'cuda')."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


class SyntheticTokenizer:
    """Deterministic ASCII-level tokenizer mimicking HuggingFace tokenizer API."""

    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3

    def __init__(self, vocab_size: int = 128) -> None:
        if vocab_size < 128:
            raise ValueError("SyntheticTokenizer requires vocab_size >= 128.")
        self.vocab_size = vocab_size
        # Reserve 0..3 for special tokens, map '\n'->4, '\t'->5, ASCII 32..126->6..100
        self._char_to_id: dict[str, int] = {"\n": 4, "\t": 5}
        self._id_to_char: dict[int, str] = {4: "\n", 5: "\t"}
        idx = 6
        for code in range(32, 127):
            ch = chr(code)
            self._char_to_id[ch] = idx
            self._id_to_char[idx] = ch
            idx += 1

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = False,
        max_length: int | None = None,
    ) -> list[int]:
        """Encode string into deterministic integer token IDs."""
        ids: list[int] = [self.bos_token_id] if add_bos else []
        for ch in text:
            ids.append(self._char_to_id.get(ch, self.unk_token_id))
        if add_eos:
            ids.append(self.eos_token_id)
        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
        return ids

    def decode(
        self, token_ids: Sequence[int] | torch.Tensor, skip_special_tokens: bool = True
    ) -> str:
        """Decode integer token IDs back into text."""
        if isinstance(token_ids, torch.Tensor):
            id_list = token_ids.detach().cpu().tolist()
        else:
            id_list = list(token_ids)

        chars: list[str] = []
        for tid in id_list:
            if tid in (
                self.pad_token_id,
                self.bos_token_id,
                self.eos_token_id,
                self.unk_token_id,
            ):
                if not skip_special_tokens:
                    specials = {0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "<unk>"}
                    chars.append(specials[tid])
                continue
            chars.append(self._id_to_char.get(int(tid), ""))
        return "".join(chars)

    def __call__(
        self,
        texts: str | Sequence[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 128,
        add_bos: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Batch-tokenize text(s) into padded `input_ids` and `attention_mask`."""
        batch = [texts] if isinstance(texts, str) else list(texts)
        encoded = [
            self.encode(
                t,
                add_bos=add_bos,
                add_eos=False,
                max_length=max_length if truncation else None,
            )
            for t in batch
        ]
        max_len = max(len(seq) for seq in encoded) if padding else len(encoded[0])
        padded_ids: list[list[int]] = []
        masks: list[list[int]] = []
        for seq in encoded:
            pad_len = max_len - len(seq)
            padded_ids.append(seq + [self.pad_token_id] * pad_len)
            masks.append([1] * len(seq) + [0] * pad_len)

        if return_tensors != "pt":
            raise ValueError("SyntheticTokenizer only supports return_tensors='pt'.")
        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


@dataclass
class CausalLMOutput:
    """Output container matching HuggingFace CausalLMOutputWithPast interface."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with float32 internal accumulation."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = x_fp32 * rms
        return (normed * self.weight.float()).to(orig_dtype)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional KV cache."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape
        q = (
            self.q_proj(x)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(x)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(x)
            .view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        new_kv = (k, v) if use_cache else None
        total_len = k.size(2)

        # Build explicit additive causal mask so KV-cached single-token decoding works
        if seq_len == total_len:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, is_causal=True
            )
        else:
            # Decoding step (seq_len == 1 attending to all past_len + 1 tokens)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, is_causal=False
            )

        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(merged), new_kv


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward network matching modern LLM architectures."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-norm causal Transformer decoder layer."""

    def __init__(
        self, hidden_size: int, num_heads: int, intermediate_size: int
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.attn = CausalSelfAttention(hidden_size, num_heads)
        self.norm2 = RMSNorm(hidden_size)
        self.mlp = SwiGLUMLP(hidden_size, intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_in = self.norm1(x)
        attn_out, new_kv = self.attn(
            attn_in, attention_mask=attention_mask, past_kv=past_kv, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, new_kv


class SyntheticCausalLM(nn.Module):
    """Lightweight multi-layer causal Transformer for fast CPU/GPU benchmarking."""

    def __init__(
        self,
        vocab_size: int = 128,
        hidden_size: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        intermediate_size: int = 256,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.intermediate_size = intermediate_size
        self.max_seq_len = max_seq_len

        self.tok_emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Embedding(max_seq_len, hidden_size)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(hidden_size, num_heads, intermediate_size)
                for _ in range(num_layers)
            ]
        )
        self.norm_f = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.04)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.04)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> CausalLMOutput:
        bsz, seq_len = input_ids.shape
        past_len = (
            past_key_values[0][0].size(2)
            if past_key_values is not None and len(past_key_values) > 0
            else 0
        )
        positions = torch.arange(
            past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long
        )
        positions = torch.clamp(positions, max=self.max_seq_len - 1)

        # Keep embedding outputs aligned with linear weight dtype if cast to fp16
        h = self.tok_emb(input_ids) + self.pos_emb(positions).unsqueeze(0)

        # Ensure h matches compute dtype of dynamic/static layers
        first_weight = next(
            (
                p
                for n, p in self.named_parameters()
                if "norm" not in n and "emb" not in n and p.is_floating_point()
            ),
            None,
        )
        if first_weight is not None and h.dtype != first_weight.dtype:
            h = h.to(first_weight.dtype)

        next_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            h, kv = block(
                h, attention_mask=attention_mask, past_kv=layer_past, use_cache=use_cache
            )
            if use_cache and kv is not None:
                next_kv.append(kv)

        h = self.norm_f(h)
        logits = self.lm_head(h)

        loss: torch.Tensor | None = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous().float()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutput(
            logits=logits,
            loss=loss,
            past_key_values=next_kv if use_cache else None,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 24,
        do_sample: bool = False,
        eos_token_id: int | None = 2,
        on_first_token: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Autoregressive greedy/sampling decoder with KV cache and TTFT hook."""
        del kwargs  # accept unused HF generate kwargs cleanly
        self.eval()
        generated = input_ids
        if generated.size(1) > self.max_seq_len - max_new_tokens:
            max_prompt = max(1, self.max_seq_len - max_new_tokens)
            generated = generated[:, -max_prompt:]

        # Prefill step
        out = self.forward(
            generated, attention_mask=attention_mask, use_cache=True
        )
        next_logits = out.logits[:, -1, :]
        past_kv = out.past_key_values

        if do_sample:
            probs = F.softmax(next_logits.float(), dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)

        if on_first_token is not None:
            on_first_token()

        generated = torch.cat([generated, next_token], dim=1)
        finished = (
            (next_token.squeeze(-1) == eos_token_id)
            if eos_token_id is not None
            else torch.zeros(generated.size(0), dtype=torch.bool, device=generated.device)
        )

        # Decode loop
        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and finished.all():
                break
            if generated.size(1) >= self.max_seq_len:
                break
            step_out = self.forward(
                next_token, past_key_values=past_kv, use_cache=True
            )
            past_kv = step_out.past_key_values
            step_logits = step_out.logits[:, -1, :]
            if do_sample:
                probs = F.softmax(step_logits.float(), dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(step_logits, dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=1)
            if eos_token_id is not None:
                finished = finished | (next_token.squeeze(-1) == eos_token_id)

        return generated


class QuantizedLinear(nn.Module):
    """Groupwise bit-packed INT4/INT8 weight-only quantized linear layer.

    Packs two 4-bit quantized weights per uint8 byte for INT4 mode, or stores
    int8/uint8 weights for INT8 mode, and dequantizes on-the-fly during forward
    passes in the active compute dtype.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int = 4,
        group_size: int = 64,
        symmetric: bool = True,
        has_bias: bool = True,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError(f"QuantizedLinear supports bits in {{4, 8}}, got {bits}.")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = max(1, min(group_size, in_features))
        self.symmetric = symmetric

        pad_rem = in_features % self.group_size
        self.padded_in_features = (
            in_features if pad_rem == 0 else in_features + (self.group_size - pad_rem)
        )
        self.num_groups = self.padded_in_features // self.group_size

        if bits == 4:
            if self.group_size % 2 != 0:
                # Ensure even group size for clean nibble packing
                self.group_size = self.group_size + 1
                pad_rem = in_features % self.group_size
                self.padded_in_features = (
                    in_features
                    if pad_rem == 0
                    else in_features + (self.group_size - pad_rem)
                )
                self.num_groups = self.padded_in_features // self.group_size
            self.register_buffer(
                "qweight",
                torch.zeros(
                    out_features,
                    self.num_groups,
                    self.group_size // 2,
                    dtype=torch.uint8,
                ),
            )
        else:
            qdtype = torch.int8 if symmetric else torch.uint8
            self.register_buffer(
                "qweight",
                torch.zeros(
                    out_features, self.num_groups, self.group_size, dtype=qdtype
                ),
            )

        self.register_buffer(
            "scales",
            torch.ones(out_features, self.num_groups, 1, dtype=torch.float16),
        )
        if not symmetric:
            self.register_buffer(
                "zero_points",
                torch.zeros(out_features, self.num_groups, 1, dtype=torch.float16),
            )
        else:
            self.register_buffer("zero_points", None)

        if has_bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        bits: int = 4,
        group_size: int = 64,
        symmetric: bool = True,
    ) -> "QuantizedLinear":
        """Quantize an existing nn.Linear layer into packed INT4/INT8 storage."""
        qmod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bits=bits,
            group_size=group_size,
            symmetric=symmetric,
            has_bias=linear.bias is not None,
        )
        w = linear.weight.detach().to(device="cpu", dtype=torch.float32)
        if qmod.padded_in_features > qmod.in_features:
            pad_cols = qmod.padded_in_features - qmod.in_features
            w = F.pad(w, (0, pad_cols), value=0.0)

        w_g = w.view(qmod.out_features, qmod.num_groups, qmod.group_size)

        if bits == 4:
            if symmetric:
                max_abs = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                scales = max_abs / 7.0
                q = torch.clamp(torch.round(w_g / scales), -7, 7).to(torch.int16)
                u = (q + 8).to(torch.uint8)
                qmod.scales.copy_(scales.to(torch.float16))
            else:
                w_min = w_g.amin(dim=-1, keepdim=True)
                w_max = w_g.amax(dim=-1, keepdim=True)
                scales = ((w_max - w_min) / 15.0).clamp(min=1e-8)
                zp = torch.clamp(torch.round(-w_min / scales), 0.0, 15.0)
                u = torch.clamp(torch.round(w_g / scales) + zp, 0, 15).to(torch.uint8)
                qmod.scales.copy_(scales.to(torch.float16))
                if qmod.zero_points is not None:
                    qmod.zero_points.copy_(zp.to(torch.float16))

            low = u[..., 0::2] & 0x0F
            high = (u[..., 1::2] & 0x0F) << 4
            qmod.qweight.copy_(low | high)
        else:
            if symmetric:
                max_abs = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                scales = max_abs / 127.0
                q = torch.clamp(torch.round(w_g / scales), -127, 127).to(torch.int8)
                qmod.scales.copy_(scales.to(torch.float16))
                qmod.qweight.copy_(q)
            else:
                w_min = w_g.amin(dim=-1, keepdim=True)
                w_max = w_g.amax(dim=-1, keepdim=True)
                scales = ((w_max - w_min) / 255.0).clamp(min=1e-8)
                zp = torch.clamp(torch.round(-w_min / scales), 0.0, 255.0)
                q = torch.clamp(torch.round(w_g / scales) + zp, 0, 255).to(torch.uint8)
                qmod.scales.copy_(scales.to(torch.float16))
                if qmod.zero_points is not None:
                    qmod.zero_points.copy_(zp.to(torch.float16))
                qmod.qweight.copy_(q)

        if linear.bias is not None and qmod.bias is not None:
            qmod.bias.data.copy_(linear.bias.detach().to(device="cpu", dtype=torch.float32))

        return qmod

    def dequantize_weight(self, compute_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Unpack and dequantize weights into floating-point compute dtype."""
        scales = self.scales.to(compute_dtype)
        if self.bits == 4:
            low = self.qweight & 0x0F
            high = (self.qweight >> 4) & 0x0F
            w_dq = (
                torch.stack((low, high), dim=-1)
                .reshape(self.out_features, self.num_groups, self.group_size)
                .to(compute_dtype)
            )
            if self.symmetric:
                w_dq.sub_(8.0).mul_(scales)
            else:
                if self.zero_points is not None:
                    w_dq.sub_(self.zero_points.to(compute_dtype))
                w_dq.mul_(scales)
        else:
            if self.symmetric:
                w_dq = self.qweight.to(compute_dtype) * scales
            else:
                zp = (
                    self.zero_points.to(compute_dtype)
                    if self.zero_points is not None
                    else 0.0
                )
                w_dq = (self.qweight.to(compute_dtype) - zp) * scales

        w_flat = w_dq.reshape(self.out_features, self.padded_in_features)
        return w_flat[:, : self.in_features]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(compute_dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, symmetric={self.symmetric}"
        )


def _replace_linear_with_quantized(
    module: nn.Module,
    bits: int,
    group_size: int,
    symmetric: bool,
) -> int:
    """Recursively replace nn.Linear layers with QuantizedLinear modules."""
    replaced = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            q_layer = QuantizedLinear.from_linear(
                child, bits=bits, group_size=group_size, symmetric=symmetric
            )
            setattr(module, child_name, q_layer)
            replaced += 1
        else:
            replaced += _replace_linear_with_quantized(
                child, bits=bits, group_size=group_size, symmetric=symmetric
            )
    return replaced


def compute_model_memory_footprint(model: nn.Module) -> dict[str, float]:
    """Compute exact parameter, buffer, and packed quantized weight memory in MB."""
    seen_ptrs: set[int] = set()
    param_bytes = 0
    buffer_bytes = 0
    quant_packed_bytes = 0
    param_count = 0

    for p in model.parameters():
        ptr = p.data_ptr()
        param_count += p.numel()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            param_bytes += p.numel() * p.element_size()

    for b in model.buffers():
        ptr = b.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            buffer_bytes += b.numel() * b.element_size()

    # Dynamic quantized modules hold weights in C++ packed params outside .parameters()
    for m in model.modules():
        if isinstance(m, QuantizedLinear):
            quant_packed_bytes += m.qweight.numel() * m.qweight.element_size()
            param_count += m.in_features * m.out_features
        elif "DynamicQuantized" in type(m).__name__ or (
            hasattr(m, "_packed_params") and callable(getattr(m, "weight", None))
        ):
            try:
                w = m.weight()
                quant_packed_bytes += w.numel() * w.element_size()
                param_count += w.numel()
                if callable(getattr(m, "bias", None)) and m.bias() is not None:
                    b = m.bias()
                    param_bytes += b.numel() * b.element_size()
                    param_count += b.numel()
            except Exception:
                pass

    # For dynamic quantized linear, packed C++ weights are not in model.buffers()
    total_bytes = param_bytes + buffer_bytes
    if any(
        "DynamicQuantized" in type(m).__name__
        or (hasattr(m, "_packed_params") and callable(getattr(m, "weight", None)))
        for m in model.modules()
    ):
        total_bytes += quant_packed_bytes

    mb = 1024.0 * 1024.0
    return {
        "total_mb": total_bytes / mb,
        "parameter_mb": param_bytes / mb,
        "buffer_mb": buffer_bytes / mb,
        "quantized_packed_mb": quant_packed_bytes / mb,
        "param_count": float(param_count),
    }


def calibrate_synthetic_model(
    model: SyntheticCausalLM,
    tokenizer: SyntheticTokenizer,
    dataset_path: str | Path,
    steps: int = 22,
    lr: float = 6e-3,
    seed: int = 42,
) -> float:
    """Run fast deterministic calibration on the synthetic FP32 model.

    Adapts the synthetic Transformer on prompt->answer pairs so that FP32/FP16
    baseline inference produces coherent answers and genuine quantization error
    can be measured as accuracy drop and perplexity drift.
    """
    if steps <= 0:
        return 0.0

    path = Path(dataset_path)
    if not path.exists():
        return 0.0

    items = json.loads(path.read_text(encoding="utf-8"))
    if not items:
        return 0.0

    set_deterministic_seed(seed)
    model.train()
    model.float()

    sequences: list[list[int]] = []
    prompt_lens: list[int] = []
    for item in items:
        prompt_str = f"Q: {item['prompt']}\nA: "
        full_str = f"{prompt_str}{item['answer']}"
        prompt_ids = tokenizer.encode(prompt_str, add_bos=True, add_eos=False)
        full_ids = tokenizer.encode(full_str, add_bos=True, add_eos=True)
        if len(full_ids) <= model.max_seq_len:
            sequences.append(full_ids)
            prompt_lens.append(len(prompt_ids))

    max_len = max(len(s) for s in sequences)
    batch_ids = torch.full(
        (len(sequences), max_len), tokenizer.pad_token_id, dtype=torch.long
    )
    labels = torch.full((len(sequences), max_len), -100, dtype=torch.long)

    for row, (seq, p_len) in enumerate(zip(sequences, prompt_lens)):
        batch_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        labels[row, p_len : len(seq)] = torch.tensor(seq[p_len:], dtype=torch.long)

    # For wider synthetic backbones (>=512 hidden), calibrate only the final block,
    # norm, and LM head so calibration stays sub-5s on CPU without multi-GB optimizer state.
    last_block_prefix = f"blocks.{max(0, model.num_layers - 1)}."
    if model.hidden_size >= 512:
        for name, param in model.named_parameters():
            if not (
                name.startswith(last_block_prefix)
                or name.startswith("norm_f.")
                or name.startswith("lm_head.")
            ):
                param.requires_grad_(False)
        eff_lr = min(lr, 2e-3)
    else:
        eff_lr = lr

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=eff_lr, weight_decay=0.01)
    final_loss = 0.0
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch_ids, labels=labels)
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        final_loss = float(out.loss.item())
        if final_loss <= 0.18:
            break

    for param in model.parameters():
        param.requires_grad_(True)
    model.eval()
    return final_loss


def apply_quantization(
    model: nn.Module,
    precision: str,
    quant_method: str,
    bits: int = 16,
    group_size: int = 64,
    symmetric: bool = True,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, torch.device, dict[str, Any]]:
    """Transform a base FP32 PyTorch model to the requested precision/quantization.

    Returns:
        Tuple of ``(quantized_model, effective_device, metadata_dict)``.
    """
    dev = resolve_device(str(device))
    method = quant_method.lower()
    prec = precision.lower()
    meta: dict[str, Any] = {
        "precision": prec,
        "quantization_method": method,
        "bits": bits,
        "group_size": group_size,
        "symmetric": symmetric,
        "quantized_layers": 0,
    }

    if method == "none" and prec == "fp32":
        model = model.to(device=dev, dtype=torch.float32)
        meta["effective_dtype"] = "torch.float32"
        return model, dev, meta

    if method == "none" and prec == "fp16":
        model = model.to(device=dev, dtype=torch.float16)
        meta["effective_dtype"] = "torch.float16"
        return model, dev, meta

    if method == "dynamic_int8" or (method == "none" and prec == "int8"):
        # torch.ao.quantization dynamic quantization requires CPU float32 input model
        cpu_dev = torch.device("cpu")
        model_cpu = model.to(device=cpu_dev, dtype=torch.float32).eval()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            warnings.simplefilter("ignore", UserWarning)
            supported = getattr(torch.backends.quantized, "supported_engines", [])
            if "fbgemm" in supported:
                torch.backends.quantized.engine = "fbgemm"
            elif "onednn" in supported:
                torch.backends.quantized.engine = "onednn"
            elif "qnnpack" in supported:
                torch.backends.quantized.engine = "qnnpack"
            q_model = torch.ao.quantization.quantize_dynamic(
                model_cpu, {nn.Linear}, dtype=torch.qint8
            )
        n_q = sum(
            1
            for m in q_model.modules()
            if "DynamicQuantized" in type(m).__name__ or hasattr(m, "_packed_params")
        )
        meta["quantization_method"] = "dynamic_int8"
        meta["bits"] = 8
        meta["quantized_layers"] = n_q
        meta["effective_dtype"] = "torch.qint8"
        return q_model, cpu_dev, meta

    if method in {"weight_only_int8", "weight_only_int4"} or prec in {"int8", "int4"}:
        eff_bits = 4 if (bits == 4 or "int4" in method or prec == "int4") else 8
        model_work = model.to(device="cpu", dtype=torch.float32).eval()
        replaced = _replace_linear_with_quantized(
            model_work,
            bits=eff_bits,
            group_size=group_size,
            symmetric=symmetric,
        )
        # True W4A16 / W8A16: keep non-quantized params (embeddings, norms, biases) in fp16
        compute_dtype = torch.float16
        for p in model_work.parameters():
            if p.is_floating_point():
                p.data = p.data.to(compute_dtype)
        model_work = model_work.to(dev)
        meta["bits"] = eff_bits
        meta["quantized_layers"] = replaced
        meta["effective_dtype"] = f"weight_only_int{eff_bits}_fp16_compute"
        return model_work, dev, meta

    raise ValueError(
        f"Unsupported precision/quantization combination: precision={precision!r}, method={quant_method!r}"
    )


class OllamaClient:
    """HTTP client for local Ollama inference server (http://localhost:11434)."""

    def __init__(
        self,
        model_name: str,
        base_url: str = "http://localhost:11434",
        timeout_sec: int = 60,
        seed: int = 42,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.seed = seed

    def check_connection(self) -> tuple[bool, list[str]]:
        """Check whether Ollama server is reachable and list pulled models."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            return True, models
        except requests.RequestException:
            return False, []

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Stream response from Ollama and measure TTFT and decode throughput."""
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_new_tokens,
                "seed": self.seed,
            },
        }
        start = time.perf_counter()
        first_token_time: float | None = None
        chunks: list[str] = []
        final_meta: dict[str, Any] = {}

        with requests.post(
            f"{self.base_url}/api/generate",
            json=payload,
            stream=True,
            timeout=self.timeout_sec,
        ) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                obj = json.loads(raw_line)
                token_text = obj.get("response", "")
                if token_text and first_token_time is None:
                    first_token_time = time.perf_counter()
                chunks.append(token_text)
                if obj.get("done"):
                    final_meta = obj
                    break

        end = time.perf_counter()
        if first_token_time is None:
            first_token_time = end

        ttft_ms = (first_token_time - start) * 1000.0
        total_ms = (end - start) * 1000.0
        eval_count = int(final_meta.get("eval_count", max(len(chunks), 1)))
        eval_duration_ns = float(final_meta.get("eval_duration", 0.0))
        if eval_duration_ns > 0:
            tokens_per_sec = eval_count / (eval_duration_ns / 1e9)
        else:
            decode_sec = max(end - first_token_time, 1e-6)
            tokens_per_sec = max(eval_count - 1, 1) / decode_sec

        return {
            "text": "".join(chunks),
            "ttft_ms": ttft_ms,
            "total_ms": total_ms,
            "tokens_per_sec": tokens_per_sec,
            "generated_tokens": eval_count,
            "prompt_tokens": int(final_meta.get("prompt_eval_count", 0)),
        }


@dataclass
class ModelBundle:
    """Unified runtime container for synthetic, HuggingFace, or Ollama models."""

    backend: str
    model_id: str
    model: nn.Module | None
    reference_model: nn.Module | None
    tokenizer: Any
    device: torch.device
    precision: str
    quantization_method: str
    bits: int
    model_size_mb: float
    reference_size_mb: float
    param_count: int
    quantization_meta: dict[str, Any]
    ollama_client: OllamaClient | None = None
    calibration_loss: float | None = None


def load_model_bundle(
    config: dict[str, Any],
    synthetic_override: bool = False,
    project_root: Path | None = None,
) -> ModelBundle:
    """Load target model (and FP32 reference if enabled) from experiment config."""
    exp_cfg = config.get("experiment", {})
    model_cfg = config.get("model", {})
    eval_cfg = config.get("evaluation", {})
    debug_cfg = config.get("numerical_debug", {})
    ollama_cfg = config.get("ollama", {})

    seed = int(exp_cfg.get("seed", 42))
    set_deterministic_seed(seed)

    backend = "synthetic" if synthetic_override else str(model_cfg.get("backend", "synthetic")).lower()
    precision = str(model_cfg.get("precision", "fp16")).lower()
    q_cfg = model_cfg.get("quantization", {})
    quant_method = str(q_cfg.get("method", "none")).lower()
    bits = int(q_cfg.get("bits", 16 if precision == "fp16" else 32))
    group_size = int(q_cfg.get("group_size", 64))
    symmetric = bool(q_cfg.get("symmetric", True))
    device_str = str(model_cfg.get("device", "auto"))

    root = project_root or Path.cwd()

    if backend == "ollama":
        model_id = str(model_cfg.get("model_id", "llama3.2"))
        base_url = str(ollama_cfg.get("base_url", "http://localhost:11434"))
        timeout_sec = int(ollama_cfg.get("timeout_sec", 60))
        client = OllamaClient(
            model_name=model_id, base_url=base_url, timeout_sec=timeout_sec, seed=seed
        )
        ok, available = client.check_connection()
        if not ok:
            raise ConnectionError(
                f"Cannot reach local Ollama server at {base_url}. "
                "Start Ollama (`ollama serve`) or run with `--synthetic-model`."
            )
        if available and not any(model_id in m for m in available):
            raise RuntimeError(
                f"Ollama model {model_id!r} not found locally (available: {available}). "
                f"Run `ollama pull {model_id}` or pass `--synthetic-model`."
            )
        return ModelBundle(
            backend="ollama",
            model_id=model_id,
            model=None,
            reference_model=None,
            tokenizer=None,
            device=torch.device("cpu"),
            precision=precision,
            quantization_method=quant_method,
            bits=bits,
            model_size_mb=0.0,
            reference_size_mb=0.0,
            param_count=0,
            quantization_meta={"backend": "ollama", "base_url": base_url},
            ollama_client=client,
        )

    if backend == "synthetic":
        syn_cfg = model_cfg.get("synthetic", {})
        vocab_size = int(syn_cfg.get("vocab_size", 128))
        tokenizer = SyntheticTokenizer(vocab_size=vocab_size)
        base_model = SyntheticCausalLM(
            vocab_size=vocab_size,
            hidden_size=int(syn_cfg.get("hidden_size", 128)),
            num_layers=int(syn_cfg.get("num_layers", 4)),
            num_heads=int(syn_cfg.get("num_heads", 4)),
            intermediate_size=int(syn_cfg.get("intermediate_size", 256)),
            max_seq_len=int(syn_cfg.get("max_seq_len", 128)),
        )
        dataset_rel = str(eval_cfg.get("dataset_path", "data/reasoning_eval.json"))
        dataset_path = root / dataset_rel if not Path(dataset_rel).is_absolute() else Path(dataset_rel)
        cal_steps = int(syn_cfg.get("calibration_steps", 22))
        cal_lr = float(syn_cfg.get("calibration_lr", 6e-3))
        cal_loss = calibrate_synthetic_model(
            base_model,
            tokenizer=tokenizer,
            dataset_path=dataset_path,
            steps=cal_steps,
            lr=cal_lr,
            seed=seed,
        )

        ref_model: nn.Module | None = None
        ref_size_mb = compute_model_memory_footprint(base_model)["total_mb"]
        if bool(debug_cfg.get("compare_against_fp32", True)):
            ref_model = copy.deepcopy(base_model).to(device="cpu", dtype=torch.float32).eval()

        target_model, eff_device, q_meta = apply_quantization(
            copy.deepcopy(base_model),
            precision=precision,
            quant_method=quant_method,
            bits=bits,
            group_size=group_size,
            symmetric=symmetric,
            device=device_str,
        )
        mem_info = compute_model_memory_footprint(target_model)
        return ModelBundle(
            backend="synthetic",
            model_id="synthetic-transformer-4L",
            model=target_model,
            reference_model=ref_model,
            tokenizer=tokenizer,
            device=eff_device,
            precision=precision,
            quantization_method=str(q_meta["quantization_method"]),
            bits=int(q_meta["bits"]),
            model_size_mb=mem_info["total_mb"],
            reference_size_mb=ref_size_mb,
            param_count=int(mem_info["param_count"]),
            quantization_meta=q_meta,
            calibration_loss=cal_loss,
        )

    if backend == "huggingface":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = str(model_cfg.get("model_id", "Qwen/Qwen2.5-0.5B-Instruct"))
        dev = resolve_device(device_str)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base_dtype = torch.float32 if (
            bool(debug_cfg.get("compare_against_fp32", True))
            or quant_method in {"dynamic_int8", "weight_only_int8", "weight_only_int4"}
            or precision in {"int8", "int4", "fp32"}
        ) else torch.float16

        base_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=base_dtype
        ).eval()

        ref_model = None
        ref_size_mb = compute_model_memory_footprint(base_model)["total_mb"]
        if bool(debug_cfg.get("compare_against_fp32", True)):
            ref_model = copy.deepcopy(base_model).to(device="cpu", dtype=torch.float32).eval()

        target_model, eff_device, q_meta = apply_quantization(
            base_model,
            precision=precision,
            quant_method=quant_method,
            bits=bits,
            group_size=group_size,
            symmetric=symmetric,
            device=dev,
        )
        mem_info = compute_model_memory_footprint(target_model)
        return ModelBundle(
            backend="huggingface",
            model_id=model_id,
            model=target_model,
            reference_model=ref_model,
            tokenizer=tokenizer,
            device=eff_device,
            precision=precision,
            quantization_method=str(q_meta["quantization_method"]),
            bits=int(q_meta["bits"]),
            model_size_mb=mem_info["total_mb"],
            reference_size_mb=ref_size_mb,
            param_count=int(mem_info["param_count"]),
            quantization_meta=q_meta,
        )

    raise ValueError(f"Unsupported backend: {backend!r}")
