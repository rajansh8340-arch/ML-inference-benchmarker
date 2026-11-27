"""Perplexity and exact-match reasoning benchmark evaluator.

Evaluates quantization degradation on the 20-item deterministic math, systems,
and Python code-reasoning dataset (`data/reasoning_eval.json`) by computing
token-level cross-entropy perplexity and greedy exact-match accuracy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import torch
import torch.nn.functional as F

from src.quantizer import ModelBundle


def normalize_answer(text: str) -> str:
    """Normalize prediction or ground-truth answer string for exact matching."""
    cleaned = text.strip()
    if "\n" in cleaned:
        cleaned = next((line.strip() for line in cleaned.splitlines() if line.strip()), "")
    cleaned = cleaned.strip("`'\"").strip()
    cleaned = cleaned.rstrip(".,;:!?")
    return cleaned


def extract_predicted_answer(raw_prediction: str, expected: str) -> str:
    """Extract final answer token/number from model generation."""
    norm_pred = normalize_answer(raw_prediction)
    norm_exp = normalize_answer(expected)

    if norm_pred.lower() == norm_exp.lower():
        return norm_pred

    # If expected is an integer/number and model emitted a verbose sentence, extract last number
    if re.fullmatch(r"-?\d+(?:\.\d+)?", norm_exp):
        matches = re.findall(r"-?\d+(?:\.\d+)?", raw_prediction)
        if matches:
            return matches[-1]

    # For single-word boolean answers, check clean word token match
    if norm_exp.lower() in {"true", "false"}:
        bool_matches = re.findall(r"\b(true|false)\b", raw_prediction, flags=re.IGNORECASE)
        if bool_matches:
            return bool_matches[-1]

    return norm_pred


@dataclass
class EvalItemResult:
    """Per-item evaluation telemetry for accuracy and perplexity inspection."""

    id: str
    category: str
    prompt: str
    expected: str
    raw_prediction: str
    extracted_prediction: str
    exact_match: bool
    item_perplexity: float | None
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize item evaluation result to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class AccuracyEvalReport:
    """Summary accuracy and perplexity report across the reasoning benchmark."""

    dataset_path: str
    num_items: int
    num_correct: int
    exact_match_accuracy: float
    exact_match_pct: float
    perplexity: float | None
    full_sequence_perplexity: float | None
    mean_nll: float | None
    accuracy_drop_pct: float = 0.0
    perplexity_drift: float = 0.0
    items: list[EvalItemResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize evaluation report to a JSON-compatible dictionary."""
        return {
            "dataset_path": self.dataset_path,
            "num_items": self.num_items,
            "num_correct": self.num_correct,
            "exact_match_accuracy": self.exact_match_accuracy,
            "exact_match_pct": self.exact_match_pct,
            "perplexity": self.perplexity,
            "full_sequence_perplexity": self.full_sequence_perplexity,
            "mean_nll": self.mean_nll,
            "accuracy_drop_pct": self.accuracy_drop_pct,
            "perplexity_drift": self.perplexity_drift,
            "items": [item.to_dict() for item in self.items],
        }


def _compute_sequence_nll(
    model: torch.nn.Module,
    tokenizer: Any,
    device: torch.device,
    prompt_str: str,
    full_str: str,
    backend: str,
) -> tuple[float, int, float, int]:
    """Compute answer-only and full-sequence token NLL sums via cross-entropy."""
    if backend == "synthetic":
        prompt_ids = tokenizer.encode(prompt_str, add_bos=True, add_eos=False)
        full_ids = tokenizer.encode(full_str, add_bos=True, add_eos=True)
    else:
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=True)
        eos_suffix = tokenizer.eos_token or ""
        full_ids = tokenizer.encode(full_str + eos_suffix, add_special_tokens=True)

    max_len = getattr(model, "max_seq_len", 512)
    if len(full_ids) > max_len:
        full_ids = full_ids[:max_len]

    input_tensor = torch.tensor([full_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_tensor)
        logits = out.logits if hasattr(out, "logits") else out[0]

    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_targets = input_tensor[:, 1:].contiguous()

    # Full sequence NLL
    full_loss_per_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_targets.view(-1),
        reduction="none",
    )
    full_nll_sum = float(full_loss_per_tok.sum().item())
    full_tok_count = int(shift_targets.numel())

    # Answer-only NLL (mask prompt tokens)
    answer_start = max(0, len(prompt_ids) - 1)
    ans_losses = full_loss_per_tok[answer_start:]
    if ans_losses.numel() == 0:
        ans_losses = full_loss_per_tok
    ans_nll_sum = float(ans_losses.sum().item())
    ans_tok_count = int(ans_losses.numel())

    return ans_nll_sum, ans_tok_count, full_nll_sum, full_tok_count


def evaluate_reasoning_accuracy(
    bundle: ModelBundle,
    dataset_path: str | Path = "data/reasoning_eval.json",
    max_items: int = 20,
    max_gen_tokens: int = 24,
    baseline_accuracy_pct: float | None = None,
    baseline_perplexity: float | None = None,
) -> AccuracyEvalReport:
    """Evaluate perplexity and exact-match accuracy on the reasoning benchmark."""
    path = Path(dataset_path)
    raw_items: list[dict[str, str]] = json.loads(path.read_text(encoding="utf-8"))
    eval_items = raw_items[:max_items]

    total_ans_nll = 0.0
    total_ans_tokens = 0
    total_full_nll = 0.0
    total_full_tokens = 0
    num_correct = 0
    item_results: list[EvalItemResult] = []

    for item in eval_items:
        prompt_str = f"Q: {item['prompt']}\nA: "
        expected = str(item["answer"])
        full_str = f"{prompt_str}{expected}"

        t0 = time.perf_counter()
        item_ppl: float | None = None

        if bundle.backend == "ollama":
            assert bundle.ollama_client is not None
            resp = bundle.ollama_client.generate_stream(
                prompt=prompt_str,
                max_new_tokens=max_gen_tokens,
                temperature=0.0,
            )
            raw_pred = resp["text"]
        else:
            assert bundle.model is not None
            model = bundle.model
            model.eval()
            tokenizer = bundle.tokenizer
            device = bundle.device

            ans_nll, ans_cnt, full_nll, full_cnt = _compute_sequence_nll(
                model=model,
                tokenizer=tokenizer,
                device=device,
                prompt_str=prompt_str,
                full_str=full_str,
                backend=bundle.backend,
            )
            total_ans_nll += ans_nll
            total_ans_tokens += ans_cnt
            total_full_nll += full_nll
            total_full_tokens += full_cnt
            item_ppl = math.exp(min(ans_nll / max(ans_cnt, 1), 20.0))

            encoded = tokenizer(prompt_str, return_tensors="pt")
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)
            prompt_len = input_ids.size(1)

            with torch.no_grad():
                if bundle.backend == "synthetic":
                    gen_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=max_gen_tokens,
                        do_sample=False,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                else:
                    gen_ids = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=max_gen_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )

            new_tokens = gen_ids[0, prompt_len:]
            raw_pred = tokenizer.decode(new_tokens, skip_special_tokens=True)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        extracted = extract_predicted_answer(raw_pred, expected)
        is_correct = (
            normalize_answer(extracted).lower() == normalize_answer(expected).lower()
        )
        if is_correct:
            num_correct += 1

        item_results.append(
            EvalItemResult(
                id=str(item["id"]),
                category=str(item.get("category", "general")),
                prompt=str(item["prompt"]),
                expected=expected,
                raw_prediction=raw_pred,
                extracted_prediction=extracted,
                exact_match=is_correct,
                item_perplexity=item_ppl,
                latency_ms=latency_ms,
            )
        )

    num_total = len(eval_items)
    exact_match_acc = (num_correct / num_total) if num_total > 0 else 0.0
    exact_match_pct = exact_match_acc * 100.0

    mean_nll: float | None = None
    perplexity: float | None = None
    full_ppl: float | None = None
    if total_ans_tokens > 0:
        mean_nll = total_ans_nll / total_ans_tokens
        perplexity = math.exp(min(mean_nll, 20.0))
    if total_full_tokens > 0:
        full_ppl = math.exp(min(total_full_nll / total_full_tokens, 20.0))

    acc_drop_pct = (
        max(0.0, baseline_accuracy_pct - exact_match_pct)
        if baseline_accuracy_pct is not None
        else 0.0
    )
    ppl_drift = (
        (perplexity - baseline_perplexity)
        if (perplexity is not None and baseline_perplexity is not None)
        else 0.0
    )

    return AccuracyEvalReport(
        dataset_path=str(dataset_path),
        num_items=num_total,
        num_correct=num_correct,
        exact_match_accuracy=exact_match_acc,
        exact_match_pct=exact_match_pct,
        perplexity=perplexity,
        full_sequence_perplexity=full_ppl,
        mean_nll=mean_nll,
        accuracy_drop_pct=acc_drop_pct,
        perplexity_drift=ppl_drift,
        items=item_results,
    )
