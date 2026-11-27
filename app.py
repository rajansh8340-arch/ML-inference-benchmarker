"""Dark-mode Streamlit telemetry dashboard for LLM inference & quantization."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runner import run_benchmark

st.set_page_config(
    page_title="LLM Inference & Quantization Telemetry",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_CSS = """
<style>
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1e293b;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, #111827, #162033);
        border: 1px solid #263449 !important;
        border-radius: 12px !important;
        padding: 4px 8px !important;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8 !important;
    }
    div[data-testid="stMetricValue"] {
        font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
        font-size: 1.75rem !important;
        font-weight: 700 !important;
        color: #f8fafc !important;
        white-space: nowrap;
    }
    div[data-testid="stMetricDelta"] {
        font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
        font-size: 0.85rem !important;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: -6px;
        margin-bottom: 4px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .verdict-banner {
        border-radius: 12px;
        padding: 14px 18px;
        margin: 10px 0 18px 0;
        display: flex;
        align-items: center;
        gap: 14px;
        border: 1px solid;
    }
    .verdict-pass {
        background: rgba(16, 185, 129, 0.10);
        border-color: #059669;
    }
    .verdict-warn {
        background: rgba(245, 158, 11, 0.10);
        border-color: #d97706;
    }
    .verdict-fail {
        background: rgba(239, 68, 68, 0.12);
        border-color: #dc2626;
    }
    .verdict-badge {
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        white-space: nowrap;
    }
    .badge-pass { background: rgba(16, 185, 129, 0.22); color: #34d399; border: 1px solid #059669; }
    .badge-warn { background: rgba(245, 158, 11, 0.22); color: #fbbf24; border: 1px solid #d97706; }
    .badge-fail { background: rgba(239, 68, 68, 0.24); color: #f87171; border: 1px solid #dc2626; }
    .verdict-text {
        font-size: 0.92rem;
        color: #e2e8f0;
        line-height: 1.4;
    }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


def load_reports(reports_dir: Path) -> dict[str, dict[str, Any]]:
    """Load all structured JSON benchmark reports from the reports directory."""
    reports: dict[str, dict[str, Any]] = {}
    if not reports_dir.exists():
        return reports
    for path in sorted(reports_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            name = str(payload.get("metadata", {}).get("experiment_name", path.stem))
            reports[name] = payload
        except (OSError, json.JSONDecodeError):
            continue
    return reports


def compute_pareto_frontier(df: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    """Identify non-dominated Pareto-optimal points (minimize x, maximize y)."""
    ordered = df.sort_values(by=[x_col, y_col], ascending=[True, False]).reset_index(
        drop=True
    )
    frontier_rows: list[pd.Series] = []
    best_y = float("-inf")
    for _, row in ordered.iterrows():
        val_y = float(row[y_col])
        if val_y >= best_y:
            frontier_rows.append(row)
            best_y = val_y
    return pd.DataFrame(frontier_rows)


def evaluate_deployment_verdict(
    mem_saved_pct: float,
    tps_speedup: float,
    ttft_speedup: float,
    acc_drop_pct: float,
    min_cos_sim: float,
    total_anomalies: int,
    nan_inf_count: int,
) -> tuple[str, str, str, str]:
    """Compute automated ML systems deployment verdict and 1-sentence summary."""
    if total_anomalies > 0 or nan_inf_count > 0 or min_cos_sim < 0.40:
        return (
            "verdict-fail",
            "badge-fail",
            "FAIL: Numerical Instability Detected",
            (
                f"Detected {total_anomalies} hook anomalies ({nan_inf_count} NaN/Inf events) "
                f"and min layer cosine similarity {min_cos_sim:.4f}; halt rollout and inspect "
                f"layer-wise gradient/activation bounds before deployment."
            ),
        )
    if acc_drop_pct > 3.0 or min_cos_sim < 0.95:
        return (
            "verdict-warn",
            "badge-warn",
            "WARN: High Accuracy Drift",
            (
                f"Memory footprint dropped {mem_saved_pct:.1f}% with zero NaNs, but reasoning "
                f"accuracy fell by {acc_drop_pct:.1f} pp (min cosine {min_cos_sim:.4f}); "
                f"consider dynamic INT8 or mixed-precision sensitive layers before production."
            ),
        )
    return (
        "verdict-pass",
        "badge-pass",
        "PASS: Production Ready",
        (
            f"Reduces model memory by {mem_saved_pct:.1f}% with {tps_speedup:.2f}x decode "
            f"speedup ({ttft_speedup:.2f}x TTFT), only {acc_drop_pct:.1f}% accuracy drop, "
            f"and 0 NaN/Inf anomalies (min cosine {min_cos_sim:.4f})."
        ),
    )


def main() -> None:
    """Render the Streamlit LLM Inference & Quantization Telemetry dashboard."""
    st.title("⚡ LLM Inference, Quantization & Numerical Stability Telemetry")
    st.caption(
        "Executive ML systems telemetry comparing FP16/FP32 baselines against INT8/INT4 quantized models: "
        "TTFT, decode throughput, memory footprint, reasoning perplexity, and layer-wise numerical drift."
    )

    default_reports_dir = PROJECT_ROOT / "reports"
    reports: dict[str, dict[str, Any]] = {}
    baseline_name = ""
    candidate_name = ""
    default_cand_idx = 0
    report_names: list[str] = []
    latency_metric_choice = "TTFT (ms)"

    with st.sidebar:
        st.header("Telemetry Controls")
        reports_path_input = st.text_input(
            "Reports Directory", value=str(default_reports_dir)
        )
        reports_dir = Path(reports_path_input)
        reports = load_reports(reports_dir)

        if not reports:
            st.warning("No JSON reports found.")
        else:
            report_names = list(reports.keys())
            default_base_idx = (
                report_names.index("fp16_baseline")
                if "fp16_baseline" in report_names
                else 0
            )
            non_base = [n for n in report_names if n != report_names[default_base_idx]]
            if "int8_dynamic" in report_names:
                default_cand_name = "int8_dynamic"
            elif "int4_quantized" in report_names:
                default_cand_name = "int4_quantized"
            else:
                default_cand_name = non_base[0] if non_base else report_names[0]
            default_cand_idx = report_names.index(default_cand_name)

            baseline_name = st.selectbox(
                "Baseline Report", options=report_names, index=default_base_idx
            )
            candidate_name = st.selectbox(
                "Candidate Report (Quantized)",
                options=report_names,
                index=default_cand_idx,
            )

            st.markdown("---")
            latency_metric_choice = st.radio(
                "Pareto Latency Axis",
                options=["TTFT (ms)", "Total Batch=1 Latency (ms)"],
                index=0,
            )

        st.markdown("---")
        with st.expander("🚀 Run Live Benchmark", expanded=False):
            live_backend = st.selectbox(
                "Backend",
                options=["synthetic", "ollama"],
                index=0,
                key="live_backend_select",
            )
            live_config_choice = st.selectbox(
                "Model / Precision",
                options=["fp16_baseline", "int8_dynamic", "int4_quantized"],
                index=1,
                key="live_config_select",
            )
            live_ollama_model: str | None = None
            if live_backend == "ollama":
                live_ollama_model = st.text_input(
                    "Ollama Model ID", value="llama3.2", key="live_ollama_model"
                )
            if st.button("Run Benchmark", type="primary", width="stretch"):
                cfg_file = PROJECT_ROOT / "configs" / f"{live_config_choice}.yaml"
                try:
                    with st.spinner(
                        f"Running `{live_config_choice}` on `{live_backend}`..."
                    ):
                        run_benchmark(
                            config_path=cfg_file,
                            synthetic_model=(live_backend == "synthetic"),
                            backend_override=live_backend,
                            model_id_override=live_ollama_model,
                            output_dir_override=reports_dir,
                            project_root=PROJECT_ROOT,
                        )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Benchmark execution failed: {exc}")

    if not reports:
        st.info(
            "No benchmark reports found in `reports/`. Use **Run Live Benchmark** in the "
            "sidebar or run the CLI:\n\n"
            "```bash\n"
            "python run_bench.py --config configs/fp16_baseline.yaml --synthetic-model\n"
            "python run_bench.py --config configs/int8_dynamic.yaml --synthetic-model\n"
            "python run_bench.py --config configs/int4_quantized.yaml --synthetic-model\n"
            "```"
        )
        return

    base = reports[baseline_name]
    cand = reports[candidate_name]

    b_sum = base["summary"]
    c_sum = cand["summary"]
    b_meta = base["metadata"]
    c_meta = cand["metadata"]
    c_num = cand.get("numerical_stability", {})

    b_size = float(b_sum.get("model_size_mb", 0.0))
    c_size = float(c_sum.get("model_size_mb", 0.0))
    mem_saved_pct = ((b_size - c_size) / b_size * 100.0) if b_size > 0 else 0.0

    b_tps = float(b_sum.get("tokens_per_sec", 0.0))
    c_tps = float(c_sum.get("tokens_per_sec", 0.0))
    tps_speedup = (c_tps / b_tps) if b_tps > 0 else 1.0

    b_ttft = float(b_sum.get("ttft_ms", 0.0))
    c_ttft = float(c_sum.get("ttft_ms", 0.0))
    ttft_speedup = (b_ttft / c_ttft) if c_ttft > 0 else 1.0

    b_acc = float(b_sum.get("exact_match_pct", 0.0))
    c_acc = float(c_sum.get("exact_match_pct", 0.0))
    acc_change_pct = c_acc - b_acc
    acc_drop_pct = max(0.0, b_acc - c_acc)

    b_ppl = b_sum.get("perplexity")
    c_ppl = c_sum.get("perplexity")
    ppl_drift = (
        (float(c_ppl) - float(b_ppl))
        if (b_ppl is not None and c_ppl is not None)
        else 0.0
    )

    c_cos = float(c_sum.get("mean_activation_cosine_similarity", 1.0))
    c_min_cos = float(c_sum.get("min_activation_cosine_similarity", 1.0))
    c_l2 = float(c_sum.get("mean_activation_l2_drift", 0.0))
    c_anom = int(c_sum.get("total_anomalies", 0))
    nan_inf_count = len(c_num.get("nan_layers", [])) + len(c_num.get("inf_layers", []))

    st.subheader(
        f"Side-by-Side Comparison: `{baseline_name}` ({b_meta['precision'].upper()}) "
        f"vs. `{candidate_name}` ({c_meta['precision'].upper()} / {c_meta['quantization_method']})"
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        with st.container(border=True):
            st.metric(
                label="Memory Saved",
                value=f"{mem_saved_pct:.1f}%",
                delta=f"{c_size - b_size:+.2f} MB",
                delta_color="inverse",
            )
            st.markdown(
                f"<div class='kpi-sub'>{b_size:.1f} → {c_size:.1f} MB | RSS {c_sum['peak_memory_mb']:.0f} MB</div>",
                unsafe_allow_html=True,
            )

    b_scaling = base.get("profiling", {}).get("batch_scaling", [])
    c_scaling = cand.get("profiling", {}).get("batch_scaling", [])
    b_e2e = float(b_scaling[0]["total_throughput_tokens_per_sec"]) if b_scaling else b_tps
    c_e2e = float(c_scaling[0]["total_throughput_tokens_per_sec"]) if c_scaling else c_tps
    e2e_speedup = (c_e2e / b_e2e) if b_e2e > 0 else 1.0

    with col2:
        with st.container(border=True):
            st.metric(
                label="Speedup Factor",
                value=f"{tps_speedup:.2f}x",
                delta=f"{c_tps - b_tps:+.1f} tok/s",
                delta_color="normal",
            )
            st.markdown(
                f"<div class='kpi-sub'>E2E {e2e_speedup:.2f}x | TTFT {ttft_speedup:.2f}x</div>",
                unsafe_allow_html=True,
            )

    with col3:
        with st.container(border=True):
            st.metric(
                label="Reasoning Accuracy",
                value=f"{c_acc:.1f}%",
                delta=f"{acc_change_pct:+.1f}%",
                delta_color="normal",
            )
            ppl_sub = f"{float(c_ppl):.3f} ({ppl_drift:+.3f})" if c_ppl is not None else "N/A"
            st.markdown(
                f"<div class='kpi-sub'>Base {b_acc:.1f}% | PPL {ppl_sub}</div>",
                unsafe_allow_html=True,
            )

    with col4:
        with st.container(border=True):
            st.metric(
                label="Numerical Health",
                value=f"{c_cos:.4f}",
                delta=f"{c_anom} anomalies",
                delta_color="inverse" if c_anom > 0 else "off",
            )
            st.markdown(
                f"<div class='kpi-sub'>Min Cos {c_min_cos:.4f} | L2 Δ {c_l2:.2f}</div>",
                unsafe_allow_html=True,
            )

    # Automated Engineering Verdict Banner
    banner_cls, badge_cls, badge_label, verdict_summary = evaluate_deployment_verdict(
        mem_saved_pct=mem_saved_pct,
        tps_speedup=tps_speedup,
        ttft_speedup=ttft_speedup,
        acc_drop_pct=acc_drop_pct,
        min_cos_sim=c_min_cos,
        total_anomalies=c_anom,
        nan_inf_count=nan_inf_count,
    )
    st.markdown(
        f"""
        <div class="verdict-banner {banner_cls}">
            <span class="verdict-badge {badge_cls}">{badge_label}</span>
            <div class="verdict-text">{verdict_summary}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    overview_rows: list[dict[str, Any]] = []
    for name, rep in reports.items():
        m = rep["metadata"]
        s = rep["summary"]
        overview_rows.append(
            {
                "Experiment": name,
                "Backend": m["backend"],
                "Precision": m["precision"].upper(),
                "Quant Method": m["quantization_method"],
                "Bits": m["bits"],
                "Model Size (MB)": round(s["model_size_mb"], 3),
                "TTFT (ms)": round(s["ttft_ms"], 2),
                "Decode tok/s": round(s["tokens_per_sec"], 2),
                "Peak Mem (MB)": round(s["peak_memory_mb"], 2),
                "Exact Match (%)": round(s["exact_match_pct"], 1),
                "Perplexity": round(s["perplexity"], 3) if s["perplexity"] is not None else None,
                "Mean Cos Sim": round(s["mean_activation_cosine_similarity"], 5),
                "Anomalies": s["total_anomalies"],
            }
        )
    overview_df = pd.DataFrame(overview_rows)
    with st.expander("📋 Loaded Experiment Telemetry Matrix", expanded=True):
        st.dataframe(overview_df, width="stretch", hide_index=True)

    tab_pareto, tab_scaling, tab_drift, tab_eval = st.tabs(
        [
            "🎯 Pareto Frontier (Latency vs. Accuracy)",
            "📈 Batch-Size Scaling [1, 4, 8]",
            "🔬 Layer-Wise Numerical Drift Inspector",
            "🧪 20-Item Reasoning & Perplexity Diff",
        ]
    )

    with tab_pareto:
        pareto_rows = []
        for name, rep in reports.items():
            s = rep["summary"]
            m = rep["metadata"]
            scaling_list = rep.get("profiling", {}).get("batch_scaling", [])
            b1 = next(
                (r for r in scaling_list if r["batch_size"] == 1),
                scaling_list[0] if scaling_list else {"total_latency_ms": s["ttft_ms"]},
            )
            lat_val = (
                float(s["ttft_ms"])
                if latency_metric_choice == "TTFT (ms)"
                else float(b1["total_latency_ms"])
            )
            pareto_rows.append(
                {
                    "Experiment": name,
                    "Precision": f"{m['precision'].upper()} ({m['quantization_method']})",
                    "Latency_ms": lat_val,
                    "Accuracy_pct": float(s["exact_match_pct"]),
                    "Model_Size_MB": max(0.25, float(s["model_size_mb"])),
                    "Throughput_tok_s": float(s["tokens_per_sec"]),
                    "Perplexity": s.get("perplexity"),
                }
            )
        p_df = pd.DataFrame(pareto_rows)
        frontier_df = compute_pareto_frontier(p_df, "Latency_ms", "Accuracy_pct")

        fig_pareto = px.scatter(
            p_df,
            x="Latency_ms",
            y="Accuracy_pct",
            size="Model_Size_MB",
            color="Precision",
            text="Experiment",
            hover_data=["Throughput_tok_s", "Perplexity", "Model_Size_MB"],
            template="plotly_dark",
            title=f"Pareto Frontier: {latency_metric_choice} vs. Exact-Match Accuracy (%)",
        )
        fig_pareto.update_traces(
            textposition="top center",
            marker=dict(line=dict(width=1.5, color="#f8fafc")),
        )
        if len(frontier_df) >= 2:
            fig_pareto.add_trace(
                go.Scatter(
                    x=frontier_df["Latency_ms"],
                    y=frontier_df["Accuracy_pct"],
                    mode="lines",
                    name="Pareto Frontier",
                    line=dict(color="#34d399", width=2.5, dash="dash"),
                )
            )
        fig_pareto.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.65)",
            xaxis_title=f"{latency_metric_choice} (Lower is Better ←)",
            yaxis_title="Exact-Match Accuracy (%) (Higher is Better ↑)",
            yaxis=dict(range=[-5, 108]),
            height=460,
        )
        st.plotly_chart(fig_pareto, width="stretch")

    with tab_scaling:
        scaling_rows = []
        ordered_names = (
            [baseline_name, candidate_name]
            if baseline_name != candidate_name
            else [baseline_name]
        )
        for name in ordered_names:
            for row in reports[name]["profiling"]["batch_scaling"]:
                scaling_rows.append({"Experiment": name, **row})
        for name, rep in reports.items():
            if name not in {baseline_name, candidate_name}:
                for row in rep["profiling"]["batch_scaling"]:
                    scaling_rows.append({"Experiment": name, **row})

        s_df = pd.DataFrame(scaling_rows)
        c_left, c_right = st.columns(2)
        with c_left:
            fig_tps = px.line(
                s_df,
                x="batch_size",
                y="tokens_per_sec",
                color="Experiment",
                markers=True,
                template="plotly_dark",
                title="Decode Throughput Scaling (Tokens/Sec vs. Batch Size)",
            )
            fig_tps.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.65)",
                xaxis=dict(tickvals=sorted(s_df["batch_size"].unique())),
                xaxis_title="Batch Size",
                yaxis_title="Decode Throughput (tok/s)",
                height=390,
            )
            st.plotly_chart(fig_tps, width="stretch")

        with c_right:
            fig_mem = px.bar(
                s_df,
                x="batch_size",
                y="ttft_ms",
                color="Experiment",
                barmode="group",
                template="plotly_dark",
                title="Time-To-First-Token Scaling (TTFT ms vs. Batch Size)",
            )
            fig_mem.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.65)",
                xaxis=dict(type="category", title="Batch Size"),
                yaxis_title="TTFT (ms)",
                height=390,
            )
            st.plotly_chart(fig_mem, width="stretch")

        fig_rss = px.line(
            s_df,
            x="batch_size",
            y="peak_memory_mb",
            color="Experiment",
            markers=True,
            template="plotly_dark",
            title="Peak Memory Footprint (RSS + VRAM MB vs. Batch Size)",
        )
        fig_rss.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.65)",
            xaxis=dict(tickvals=sorted(s_df["batch_size"].unique())),
            xaxis_title="Batch Size",
            yaxis_title="Peak Memory (MB)",
            height=340,
        )
        st.plotly_chart(fig_rss, width="stretch")

    with tab_drift:
        inspect_name = st.selectbox(
            "Inspect Layer-Wise Numerical Stability For:",
            options=report_names,
            index=default_cand_idx,
            key="drift_inspector_select",
        )
        num_data = reports[inspect_name]["numerical_stability"]
        layers = num_data.get("layers", [])
        anomalies = num_data.get("anomalies", [])

        if anomalies:
            st.error(f"Detected {len(anomalies)} numerical stability anomaly event(s)!")
            st.dataframe(pd.DataFrame(anomalies), width="stretch", hide_index=True)
        else:
            st.success(
                f"Zero NaN, Inf, exploding gradient, or vanishing gradient events across "
                f"{num_data.get('total_layers_monitored', 0)} monitored layers."
            )

        if layers:
            l_df = pd.DataFrame(layers)
            d1, d2 = st.columns(2)
            with d1:
                fig_cos = px.bar(
                    l_df,
                    x="layer_name",
                    y="activation_cosine_similarity",
                    color="status",
                    color_discrete_map={
                        "healthy": "#34d399",
                        "drift_warning": "#fbbf24",
                        "critical": "#f87171",
                    },
                    template="plotly_dark",
                    title="Layer-Wise Activation Cosine Similarity vs. FP32 Reference",
                )
                min_cos = (
                    float(l_df["activation_cosine_similarity"].dropna().min())
                    if l_df["activation_cosine_similarity"].notna().any()
                    else 0.0
                )
                fig_cos.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(17,24,39,0.65)",
                    xaxis_tickangle=-45,
                    yaxis=dict(range=[max(0.0, min_cos - 0.05), 1.005]),
                    height=420,
                )
                st.plotly_chart(fig_cos, width="stretch")

            with d2:
                fig_l2 = px.bar(
                    l_df,
                    x="layer_name",
                    y="activation_l2_drift",
                    color="layer_type",
                    template="plotly_dark",
                    title="Layer-Wise Activation L2 Norm Drift ||Q(x) - FP32(x)||₂",
                )
                fig_l2.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(17,24,39,0.65)",
                    xaxis_tickangle=-45,
                    height=420,
                )
                st.plotly_chart(fig_l2, width="stretch")

            display_cols = [
                "layer_name",
                "layer_type",
                "status",
                "activation_cosine_similarity",
                "activation_l2_drift",
                "activation_rel_l2_drift",
                "activation_sqnr_db",
                "weight_cosine_similarity",
                "grad_l2_norm",
                "nan_count",
                "inf_count",
            ]
            available_cols = [c for c in display_cols if c in l_df.columns]
            st.dataframe(l_df[available_cols], width="stretch", hide_index=True)
        else:
            st.info("No PyTorch layer hook telemetry recorded for this backend.")

    with tab_eval:
        b_items = {it["id"]: it for it in base["accuracy"].get("items", [])}
        c_items = {it["id"]: it for it in cand["accuracy"].get("items", [])}
        diff_rows = []
        for item_id, c_it in c_items.items():
            b_it = b_items.get(item_id, {})
            diff_rows.append(
                {
                    "ID": item_id,
                    "Category": c_it.get("category"),
                    "Expected": c_it.get("expected"),
                    f"{baseline_name} Pred": b_it.get("extracted_prediction", ""),
                    f"{baseline_name} Pass": "✅" if b_it.get("exact_match") else "❌",
                    f"{candidate_name} Pred": c_it.get("extracted_prediction", ""),
                    f"{candidate_name} Pass": "✅" if c_it.get("exact_match") else "❌",
                    "Base PPL": round(b_it["item_perplexity"], 3)
                    if b_it.get("item_perplexity")
                    else None,
                    "Cand PPL": round(c_it["item_perplexity"], 3)
                    if c_it.get("item_perplexity")
                    else None,
                }
            )
        st.dataframe(pd.DataFrame(diff_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
