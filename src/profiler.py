"""Systems telemetry profiler for LLM inference latency, throughput, and memory.

Tracks Time-To-First-Token (TTFT), decode throughput (tokens/sec), inter-token
latency (ITL), and peak memory footprint via `tracemalloc`, `psutil` RSS polling,
and `torch.cuda` VRAM stats across batch sizes (e.g. [1, 4, 8]).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import threading
import time
import tracemalloc
from typing import Any, Callable, Sequence

import psutil
import torch

from src.quantizer import ModelBundle


@dataclass
class MemorySnapshot:
    """Memory telemetry captured during a profiled execution window."""

    rss_before_mb: float
    rss_peak_mb: float
    rss_after_mb: float
    rss_delta_mb: float
    tracemalloc_current_mb: float
    tracemalloc_peak_mb: float
    vram_before_mb: float
    vram_peak_mb: float
    vram_delta_mb: float
    peak_memory_mb: float

    def to_dict(self) -> dict[str, float]:
        """Return memory snapshot as a JSON-serializable dictionary."""
        return asdict(self)


class MemoryTracker:
    """Context manager capturing Python heap (`tracemalloc`), process RSS, and VRAM."""

    def __init__(self, poll_interval_sec: float = 0.005) -> None:
        self.poll_interval_sec = poll_interval_sec
        self._process = psutil.Process()
        self._stop_event = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self._started_tracemalloc = False
        self._rss_before_bytes = 0
        self._rss_peak_bytes = 0
        self._vram_before_bytes = 0
        self._cuda_available = torch.cuda.is_available()
        self.snapshot: MemorySnapshot | None = None

    def _poll_rss(self) -> None:
        while not self._stop_event.is_set():
            try:
                rss = self._process.memory_info().rss
                if rss > self._rss_peak_bytes:
                    self._rss_peak_bytes = rss
            except psutil.Error:
                pass
            time.sleep(self.poll_interval_sec)

    def __enter__(self) -> "MemoryTracker":
        if tracemalloc.is_tracing():
            tracemalloc.reset_peak()
            self._started_tracemalloc = False
        else:
            tracemalloc.start()
            self._started_tracemalloc = True

        self._rss_before_bytes = self._process.memory_info().rss
        self._rss_peak_bytes = self._rss_before_bytes

        if self._cuda_available:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self._vram_before_bytes = torch.cuda.memory_allocated()
        else:
            self._vram_before_bytes = 0

        self._stop_event.clear()
        self._poll_thread = threading.Thread(target=self._poll_rss, daemon=True)
        self._poll_thread.start()
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self._stop_event.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=0.5)

        rss_after_bytes = self._process.memory_info().rss
        if rss_after_bytes > self._rss_peak_bytes:
            self._rss_peak_bytes = rss_after_bytes

        current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        if self._started_tracemalloc:
            tracemalloc.stop()

        if self._cuda_available:
            torch.cuda.synchronize()
            vram_peak_bytes = torch.cuda.max_memory_allocated()
        else:
            vram_peak_bytes = 0

        mb = 1024.0 * 1024.0
        rss_before_mb = self._rss_before_bytes / mb
        rss_peak_mb = self._rss_peak_bytes / mb
        rss_after_mb = rss_after_bytes / mb
        rss_delta_mb = max(0.0, (self._rss_peak_bytes - self._rss_before_bytes) / mb)
        vram_before_mb = self._vram_before_bytes / mb
        vram_peak_mb = vram_peak_bytes / mb
        vram_delta_mb = max(0.0, (vram_peak_bytes - self._vram_before_bytes) / mb)

        self.snapshot = MemorySnapshot(
            rss_before_mb=rss_before_mb,
            rss_peak_mb=rss_peak_mb,
            rss_after_mb=rss_after_mb,
            rss_delta_mb=rss_delta_mb,
            tracemalloc_current_mb=current_bytes / mb,
            tracemalloc_peak_mb=peak_bytes / mb,
            vram_before_mb=vram_before_mb,
            vram_peak_mb=vram_peak_mb,
            vram_delta_mb=vram_delta_mb,
            peak_memory_mb=rss_peak_mb + vram_peak_mb,
        )


@dataclass
class BatchProfileResult:
    """Latency, throughput, and memory metrics for a single batch size."""

    batch_size: int
    prompt_tokens: int
    generated_tokens_per_seq: int
    ttft_ms: float
    ttft_p95_ms: float
    total_latency_ms: float
    itl_ms: float
    tokens_per_sec: float
    total_throughput_tokens_per_sec: float
    peak_memory_mb: float
    peak_rss_mb: float
    rss_delta_mb: float
    tracemalloc_peak_mb: float
    vram_peak_mb: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch profile metrics to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class ProfilingSummary:
    """Aggregated performance telemetry across all configured batch sizes."""

    device: str
    model_size_mb: float
    reference_size_mb: float
    param_count: int
    headline_batch_size: int
    ttft_ms: float
    tokens_per_sec: float
    peak_memory_mb: float
    tracemalloc_peak_mb: float
    vram_peak_mb: float
    batch_scaling: list[BatchProfileResult]

    def to_dict(self) -> dict[str, Any]:
        """Serialize full profiling telemetry to a JSON-compatible dictionary."""
        return {
            "device": self.device,
            "model_size_mb": self.model_size_mb,
            "reference_size_mb": self.reference_size_mb,
            "param_count": self.param_count,
            "headline_batch_size": self.headline_batch_size,
            "ttft_ms": self.ttft_ms,
            "tokens_per_sec": self.tokens_per_sec,
            "peak_memory_mb": self.peak_memory_mb,
            "tracemalloc_peak_mb": self.tracemalloc_peak_mb,
            "vram_peak_mb": self.vram_peak_mb,
            "batch_scaling": [b.to_dict() for b in self.batch_scaling],
        }


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _make_hf_first_token_processor(on_first_token: Callable[[], None]) -> Any:
    """Build a HuggingFace LogitsProcessorList that fires once after prefill."""
    from transformers import LogitsProcessor, LogitsProcessorList

    class _FirstTokenTimer(LogitsProcessor):
        def __init__(self) -> None:
            self.fired = False

        def __call__(
            self, input_ids: torch.LongTensor, scores: torch.FloatTensor
        ) -> torch.FloatTensor:
            if not self.fired:
                self.fired = True
                on_first_token()
            return scores

    return LogitsProcessorList([_FirstTokenTimer()])


def _run_pytorch_generation_timed(
    bundle: ModelBundle,
    batch_size: int,
    prompt_tokens: int,
    max_new_tokens: int,
) -> tuple[float, float, int, MemorySnapshot]:
    """Run one timed generation pass and return (ttft_ms, total_ms, new_toks, mem)."""
    assert bundle.model is not None
    model = bundle.model
    device = bundle.device

    # Deterministic input tokens within vocab range
    vocab = getattr(bundle.tokenizer, "vocab_size", 128)
    input_ids = torch.randint(
        low=6,
        high=max(7, min(vocab, 100)),
        size=(batch_size, prompt_tokens),
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.ones_like(input_ids)

    first_token_ts: list[float] = []

    def mark_first_token() -> None:
        _sync_if_cuda(device)
        first_token_ts.append(time.perf_counter())

    with MemoryTracker() as tracker:
        _sync_if_cuda(device)
        t_start = time.perf_counter()

        if bundle.backend == "synthetic":
            # Prevent early EOS stop during pure throughput profiling
            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=None,
                on_first_token=mark_first_token,
            )
        else:
            processors = _make_hf_first_token_processor(mark_first_token)
            with torch.no_grad():
                out_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=max_new_tokens,
                    do_sample=False,
                    logits_processor=processors,
                    pad_token_id=bundle.tokenizer.pad_token_id,
                )

        _sync_if_cuda(device)
        t_end = time.perf_counter()

    assert tracker.snapshot is not None
    t_first = first_token_ts[0] if first_token_ts else t_end
    ttft_ms = max(0.0, (t_first - t_start) * 1000.0)
    total_ms = max(1e-3, (t_end - t_start) * 1000.0)
    generated_per_seq = max(1, int(out_ids.size(1) - prompt_tokens))
    return ttft_ms, total_ms, generated_per_seq, tracker.snapshot


def _run_ollama_batch_timed(
    bundle: ModelBundle,
    batch_size: int,
    max_new_tokens: int,
) -> tuple[float, float, int, MemorySnapshot]:
    """Run concurrent/batched Ollama streaming generation and record telemetry."""
    assert bundle.ollama_client is not None
    client = bundle.ollama_client
    prompt = "Explain quantization error in 4-bit LLM inference concisely."

    with MemoryTracker() as tracker:
        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=batch_size) as pool:
            results = list(
                pool.map(
                    lambda _idx: client.generate_stream(
                        prompt=prompt, max_new_tokens=max_new_tokens, temperature=0.0
                    ),
                    range(batch_size),
                )
            )
        t_end = time.perf_counter()

    assert tracker.snapshot is not None
    mean_ttft = sum(r["ttft_ms"] for r in results) / len(results)
    total_ms = (t_end - t_start) * 1000.0
    avg_gen = max(1, int(round(sum(r["generated_tokens"] for r in results) / len(results))))
    return mean_ttft, total_ms, avg_gen, tracker.snapshot


def profile_inference(
    bundle: ModelBundle,
    batch_sizes: Sequence[int] = (1, 4, 8),
    prompt_tokens: int = 32,
    max_new_tokens: int = 24,
    warmup_runs: int = 1,
    timed_runs: int = 3,
) -> ProfilingSummary:
    """Measure TTFT, decode tokens/sec, peak memory, and batch scaling."""
    results: list[BatchProfileResult] = []
    batch_list = [int(b) for b in batch_sizes]

    for bsz in batch_list:
        for _ in range(max(0, warmup_runs)):
            if bundle.backend == "ollama":
                _run_ollama_batch_timed(bundle, bsz, max_new_tokens)
            else:
                _run_pytorch_generation_timed(
                    bundle, bsz, prompt_tokens, max_new_tokens
                )

        ttft_samples: list[float] = []
        total_ms_samples: list[float] = []
        decode_tps_samples: list[float] = []
        total_tps_samples: list[float] = []
        itl_samples: list[float] = []
        peak_mem_samples: list[float] = []
        peak_rss_samples: list[float] = []
        rss_delta_samples: list[float] = []
        tm_peak_samples: list[float] = []
        vram_peak_samples: list[float] = []
        gen_toks_last = max_new_tokens

        for _ in range(max(1, timed_runs)):
            if bundle.backend == "ollama":
                ttft_ms, total_ms, gen_toks, mem = _run_ollama_batch_timed(
                    bundle, bsz, max_new_tokens
                )
            else:
                ttft_ms, total_ms, gen_toks, mem = _run_pytorch_generation_timed(
                    bundle, bsz, prompt_tokens, max_new_tokens
                )

            gen_toks_last = gen_toks
            decode_ms = max(1e-3, total_ms - ttft_ms)
            decode_toks = max(1, gen_toks - 1) if gen_toks > 1 else 1
            decode_tps = (decode_toks * bsz) / (decode_ms / 1000.0)
            total_tps = (gen_toks * bsz) / (total_ms / 1000.0)
            itl_ms = decode_ms / decode_toks

            ttft_samples.append(ttft_ms)
            total_ms_samples.append(total_ms)
            decode_tps_samples.append(decode_tps)
            total_tps_samples.append(total_tps)
            itl_samples.append(itl_ms)
            peak_mem_samples.append(mem.peak_memory_mb)
            peak_rss_samples.append(mem.rss_peak_mb)
            rss_delta_samples.append(mem.rss_delta_mb)
            tm_peak_samples.append(mem.tracemalloc_peak_mb)
            vram_peak_samples.append(mem.vram_peak_mb)

        sorted_ttft = sorted(ttft_samples)
        p95_idx = min(len(sorted_ttft) - 1, int(0.95 * (len(sorted_ttft) - 1)))

        results.append(
            BatchProfileResult(
                batch_size=bsz,
                prompt_tokens=prompt_tokens,
                generated_tokens_per_seq=gen_toks_last,
                ttft_ms=sum(ttft_samples) / len(ttft_samples),
                ttft_p95_ms=sorted_ttft[p95_idx],
                total_latency_ms=sum(total_ms_samples) / len(total_ms_samples),
                itl_ms=sum(itl_samples) / len(itl_samples),
                tokens_per_sec=sum(decode_tps_samples) / len(decode_tps_samples),
                total_throughput_tokens_per_sec=(
                    sum(total_tps_samples) / len(total_tps_samples)
                ),
                peak_memory_mb=max(peak_mem_samples),
                peak_rss_mb=max(peak_rss_samples),
                rss_delta_mb=max(rss_delta_samples),
                tracemalloc_peak_mb=max(tm_peak_samples),
                vram_peak_mb=max(vram_peak_samples),
            )
        )

    headline = next((r for r in results if r.batch_size == 1), results[0])
    return ProfilingSummary(
        device=str(bundle.device),
        model_size_mb=bundle.model_size_mb,
        reference_size_mb=bundle.reference_size_mb,
        param_count=bundle.param_count,
        headline_batch_size=headline.batch_size,
        ttft_ms=headline.ttft_ms,
        tokens_per_sec=headline.tokens_per_sec,
        peak_memory_mb=max(r.peak_memory_mb for r in results),
        tracemalloc_peak_mb=max(r.tracemalloc_peak_mb for r in results),
        vram_peak_mb=max(r.vram_peak_mb for r in results),
        batch_scaling=results,
    )
