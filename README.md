# ML Inference, Quantization & Numerical Stability Benchmarker

A reproducible machine learning systems benchmarking suite for evaluating **LLM inference latency, memory efficiency, reasoning accuracy degradation, and layer-wise numerical stability** across `FP32` / `FP16` baselines and `INT8` / `INT4` quantized models.

Designed to run natively on **Windows CPU/CUDA**, **local Ollama** (`http://localhost:11434`), **HuggingFace Transformers**, and an instant **`--synthetic-model`** PyTorch Transformer mode so end-to-end telemetry and `pytest` verification run in seconds.

---

## Architecture

```mermaid
flowchart LR
    CFG["configs/*.yaml<br/>(FP16 / INT4 / Ollama / HF)"] --> RUN["src/runner.py<br/>Reproducible Experiment Runner"]
    CLI["run_bench.py<br/>CLI Entrypoint"] --> RUN
    RUN --> QNT["src/quantizer.py<br/>Synthetic / HF / Ollama +<br/>FP16 / Dynamic INT8 / Packed INT4"]
    QNT --> PROF["src/profiler.py<br/>TTFT, tok/s, ITL,<br/>tracemalloc + psutil + VRAM"]
    QNT --> EVAL["src/accuracy_eval.py<br/>20-Item Math & Code Eval<br/>Perplexity & Exact Match"]
    QNT --> DBG["src/numerical_debugger.py<br/>Forward/Backward Hooks +<br/>Cosine & L2 Activation Drift"]
    DATA["data/reasoning_eval.json<br/>20 Deterministic Prompts"] --> EVAL
    PROF --> REP["reports/*.json<br/>Structured Telemetry Reports"]
    EVAL --> REP
    DBG --> REP
    REP --> UI["app.py<br/>Dark-Mode Streamlit Telemetry UI"]
```

### Project Layout

```text
ml-inference-benchmarker/
├── configs/
│   ├── fp16_baseline.yaml
│   ├── int8_dynamic.yaml
│   └── int4_quantized.yaml
├── src/
│   ├── __init__.py
│   ├── quantizer.py           # FP32/FP16 vs PyTorch dynamic INT8 & bit-packed INT4/INT8
│   ├── profiler.py            # TTFT, decode tok/s, ITL, tracemalloc + psutil RSS + VRAM
│   ├── accuracy_eval.py       # Cross-entropy perplexity + 20-item exact-match evaluator
│   ├── numerical_debugger.py  # Forward/backward hooks (NaN/Inf/grad norms) & layer drift
│   └── runner.py              # Reproducible experiment runner writing reports/*.json
├── data/
│   └── reasoning_eval.json    # 20 deterministic math, systems & Python code prompts
├── tests/
│   └── test_profiler_and_hooks.py
├── app.py                     # Dark-mode Streamlit dashboard (Pareto, scaling, layer drift)
├── run_bench.py               # CLI entrypoint
├── Makefile
├── requirements.txt
└── README.md
```

---

## Mathematical Foundations

### 1. Uniform Groupwise Quantization Error & SQNR
Given a weight group $w \in \mathbb{R}^G$ and target bit-width $b \in \{4, 8\}$:

- **Symmetric quantization** (used in `weight_only_int4`, $b=4$, $q_{\max} = 2^{b-1} - 1 = 7$):
  $$\Delta = \frac{\max(|w|)}{q_{\max}}, \qquad q = \operatorname{clamp}\!\left(\operatorname{round}\!\left(\frac{w}{\Delta}\right), -q_{\max}, q_{\max}\right), \qquad \hat{w} = q \cdot \Delta$$
- **Asymmetric quantization** ($q \in [0, 2^b - 1]$):
  $$\Delta = \frac{\max(w) - \min(w)}{2^b - 1}, \qquad z = \operatorname{round}\!\left(\frac{-\min(w)}{\Delta}\right), \qquad \hat{w} = (q - z) \cdot \Delta$$

Under the uniform quantization noise approximation $e = \hat{w} - w \sim \mathcal{U}(-\Delta/2, \Delta/2)$, the expected quantization error variance is:
$$\mathbb{E}[e^2] = \frac{\Delta^2}{12}$$
which predicts a theoretical Signal-to-Quantization-Noise Ratio (SQNR) gain of $\approx 6.02\text{ dB}$ per bit:
$$\text{SQNR}_{\text{dB}} = 10 \log_{10}\!\left(\frac{\|x\|_2^2}{\|\hat{x} - x\|_2^2}\right)$$

In `src/numerical_debugger.py`, activation and weight distortion between the FP32 reference tensor $x_{\text{ref}}$ and quantized tensor $x_q$ at every layer $l$ is measured exactly in `float64` via:
- **Cosine Similarity**:
  $$\cos(x_{\text{ref}}^{(l)}, x_q^{(l)}) = \frac{\langle x_{\text{ref}}^{(l)}, x_q^{(l)} \rangle}{\|x_{\text{ref}}^{(l)}\|_2 \, \|x_q^{(l)}\|_2}$$
- **L2 Norm Drift** (absolute & relative):
  $$D_{L_2}^{(l)} = \|x_q^{(l)} - x_{\text{ref}}^{(l)}\|_2, \qquad D_{\text{rel}}^{(l)} = \frac{\|x_q^{(l)} - x_{\text{ref}}^{(l)}\|_2}{\|x_{\text{ref}}^{(l)}\|_2}$$

### 2. LLM Inference Phases: TTFT vs. Decode Throughput
Autoregressive LLM generation splits into two distinct hardware regimes:
1. **Prefill Phase -> Time-To-First-Token ($\text{TTFT}$)**:
   Processes all $S_p$ prompt tokens in parallel through $L$ Transformer blocks. Compute cost scales as $\mathcal{O}(B \cdot S_p \cdot d^2 + B \cdot S_p^2 \cdot d)$, making prefill predominantly **compute-bound** (FLOPs-limited):
   $$\text{TTFT} = t_{\text{first\_token}} - t_{\text{request\_start}}$$
2. **Decode Phase -> Tokens/Sec & Inter-Token Latency ($\text{ITL}$)**:
   Generates $S_g - 1$ subsequent tokens autoregressively using the KV cache ($S_{\text{step}} = 1$). Every step streams all model weights from memory for a single vector-matrix product per sequence, making decode predominantly **memory-bandwidth-bound** at low batch sizes:
   $$\text{ITL} = \frac{t_{\text{end}} - t_{\text{first\_token}}}{\max(S_g - 1, 1)}, \qquad \text{Decode Throughput} = \frac{B \cdot \max(S_g - 1, 1)}{t_{\text{end}} - t_{\text{first\_token}}}$$

*(Note: in pure Python/PyTorch eager CPU mode without fused C++/CUDA dequant-GEMM kernels, unpacking 4-bit nibbles adds dequantization latency overhead per step while cutting weight memory by >80% vs. FP32 and ~69% vs. FP16.)*

---

## Sample Benchmark Results (Synthetic 2-Layer Transformer `h=1536`, CPU, Seed=42)

Measured from `run_bench.py --synthetic-model` across `fp16_baseline.yaml`, `int8_dynamic.yaml`, and `int4_quantized.yaml`:

| Metric | `fp16_baseline` (FP16) | `int8_dynamic` (Dynamic `qint8`) | `int4_quantized` (W4A16 INT4) |
| :--- | :---: | :---: | :---: |
| **Model Size (MB)** | `109.515 MB` | `56.467 MB` (**-48.4% vs FP16**) | `29.056 MB` (**-73.5% vs FP16**) |
| **TTFT (Batch=1)** | `103.06 ms` | `9.46 ms` (**10.89x faster**) | `158.34 ms` |
| **Decode Throughput (B=1)** | `185.35 tok/s` | `209.05 tok/s` (**1.13x dec / 2.26x E2E**) | `24.50 tok/s` |
| **Decode Throughput (B=4)** | `268.44 tok/s` | `802.48 tok/s` (**2.99x faster**) | `80.74 tok/s` |
| **Decode Throughput (B=8)** | `252.05 tok/s` | `1178.36 tok/s` (**4.68x faster**) | `125.32 tok/s` |
| **Exact-Match Accuracy** | `95.00%` (19/20) | `95.00%` (`0.0%` drop) | `90.00%` (`-5.0%` drop) |
| **Answer Perplexity** | `1.0074` | `1.0097` (+0.0023) | `1.4951` (+0.4877) |
| **Mean Layer Cosine Sim** | `0.999999` | `0.993609` | `0.888362` |
| **Numerical Anomalies** | `0` | `0` | `0` |
| **Deployment Verdict** | Baseline | `PASS: Production Ready` | `WARN: High Accuracy Drift` |

---

## Quickstart

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Unit & Integration Tests
```bash
pytest -v tests/
```

### 3. Run Benchmarks
**Synthetic Transformer Mode (seconds, offline-ready):**
```bash
python run_bench.py --config configs/fp16_baseline.yaml --synthetic-model
python run_bench.py --config configs/int4_quantized.yaml --synthetic-model
```

**HuggingFace Transformers Mode:**
```bash
python run_bench.py --config configs/fp16_baseline.yaml --backend huggingface --model-id Qwen/Qwen2.5-0.5B-Instruct
python run_bench.py --config configs/int4_quantized.yaml --backend huggingface --model-id Qwen/Qwen2.5-0.5B-Instruct
```

**Local Ollama Mode (`http://localhost:11434`):**
```bash
python run_bench.py --config configs/int4_quantized.yaml --backend ollama --model-id llama3.2
```

### 4. Launch Dark-Mode Telemetry Dashboard
```bash
streamlit run app.py
```
Or using the `Makefile`:
```bash
make test
make bench-all
make ui
```
