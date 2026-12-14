"""Streamlit dashboard for the QEC code comparison benchmark."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.qec_benchmark import (  # noqa: E402
    CODE_SPECS,
    DEFAULT_PROBABILITIES,
    NOISE_MODELS,
    run_sweep,
)
from src.stim_validation import run_stim_comparison  # noqa: E402

RESULTS_PATH = PROJECT_ROOT / "results" / "benchmark_results.csv"
STIM_RESULTS_PATH = PROJECT_ROOT / "results" / "stim_comparison.csv"
FAST_PREVIEW_SHOTS = 256
FAST_PREVIEW_FIDELITY_SHOTS = 8


@st.cache_data(show_spinner=False)
def _load_results(path: str, modified_time: float) -> pd.DataFrame:
    del modified_time
    return pd.read_csv(path)


def main() -> None:
    st.set_page_config(page_title="Small QEC Code Benchmark", page_icon="⚛", layout="wide")
    st.title("Comparative Analysis of Small Quantum Error-Correcting Codes")
    st.caption("Circuit-level Qiskit Aer comparison modeled on the supplied paper.")

    with st.sidebar:
        st.header("Benchmark controls")
        selected_noise = st.selectbox("Noise model", list(NOISE_MODELS), format_func=NOISE_MODELS.get)
        preview_probability = st.selectbox(
            "Preview physical error probability",
            DEFAULT_PROBABILITIES,
            index=2,
            format_func=lambda probability: f"{probability:g}",
        )
        st.caption(
            f"Quick preview always uses {FAST_PREVIEW_SHOTS} LER shots and "
            f"{FAST_PREVIEW_FIDELITY_SHOTS} Bell-fidelity shots."
        )
        with st.expander("Full-sweep shot settings"):
            shots = st.select_slider("LER shots", options=[256, 512, 1024, 2048], value=256)
            fidelity_shots = st.select_slider(
                "Bell-fidelity shots",
                options=[8, 16, 32, 64],
                value=8,
            )
            st.caption("Higher shot counts improve precision but take longer.")
        seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42)
        preview_clicked = st.button("Run quick preview (25 points)", type="primary")
        full_sweep_clicked = st.button("Run full 125-point sweep")
        if preview_clicked or full_sweep_clicked:
            probabilities = (
                (float(preview_probability),)
                if preview_clicked
                else DEFAULT_PROBABILITIES
            )
            point_count = len(CODE_SPECS) * len(NOISE_MODELS) * len(probabilities)
            with st.spinner(f"Running Qiskit Aer circuits for {point_count} configurations..."):
                results = run_sweep(
                    shots=FAST_PREVIEW_SHOTS if preview_clicked else int(shots),
                    fidelity_shots=(
                        FAST_PREVIEW_FIDELITY_SHOTS
                        if preview_clicked
                        else int(fidelity_shots)
                    ),
                    seed=int(seed),
                    probabilities=probabilities,
                )
                RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
                results.to_csv(RESULTS_PATH, index=False)
                _load_results.clear()
            st.success(f"Saved {len(results)} benchmark points.")
        if st.button("Run Stim/Aer data-only cross-check"):
            with st.spinner("Comparing the 25 compatible depolarizing configurations..."):
                stim_results = run_stim_comparison()
                STIM_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
                stim_results.to_csv(STIM_RESULTS_PATH, index=False)
            st.success(
                f"{int(stim_results['within_three_combined_se'].sum())}/"
                f"{len(stim_results)} points are within three combined standard errors."
            )

    if not RESULTS_PATH.exists():
        st.info("No benchmark results yet. Use the sidebar button or run `python scripts/run_benchmark.py`.")
        st.markdown(
            "This project compares the three-qubit repetition variants, five-qubit perfect code, "
            "Steane code, and Shor code with noisy encoding, stabilizer syndrome extraction, "
            "conditional recovery, and logical measurement."
        )
        return

    results = _load_results(str(RESULTS_PATH), RESULTS_PATH.stat().st_mtime)
    filtered = results.loc[results["noise_model"] == selected_noise]
    st.subheader(f"{NOISE_MODELS[selected_noise]} results")

    cols = st.columns(3)
    cols[0].metric("Codes compared", len(CODE_SPECS))
    cols[1].metric("Noise probabilities", filtered["physical_error_probability"].nunique())
    cols[2].metric("Shots per point", int(filtered["shots"].iloc[0]))

    chart_tab, fidelity_tab, resource_tab, table_tab, stim_tab = st.tabs(
        [
            "Logical error rate",
            "Entangled-reference fidelity",
            "Circuit resources",
            "Benchmark data",
            "Stim cross-check",
        ]
    )
    with chart_tab:
        ler_chart_data = filtered.copy()
        plot_floor = 0.5 / ler_chart_data["shots"]
        ler_chart_data["plot_ler"] = np.maximum(ler_chart_data["logical_error_rate"], plot_floor)
        ler_chart_data["plot_ler_low"] = np.maximum(ler_chart_data["ler_ci_low"], plot_floor)
        ler_chart = px.line(
            ler_chart_data,
            x="physical_error_probability",
            y="plot_ler",
            color="code_label",
            markers=True,
            log_x=True,
            log_y=True,
            error_y=ler_chart_data["ler_ci_high"] - ler_chart_data["plot_ler"],
            error_y_minus=ler_chart_data["plot_ler"] - ler_chart_data["plot_ler_low"],
            labels={
                "physical_error_probability": "Physical error probability",
                "plot_ler": "Logical error rate",
                "code_label": "Code",
            },
        )
        ler_chart.update_layout(legend_title_text="Code")
        st.plotly_chart(ler_chart, width="stretch")
        st.caption("Zero observed rates are plotted at 0.5/shots for visibility on the log axis; the table and CSV retain zero.")
    with fidelity_tab:
        fidelity_chart = px.line(
            filtered,
            x="physical_error_probability",
            y="logical_fidelity",
            color="code_label",
            markers=True,
            log_x=True,
            range_y=[0, 1],
            error_y=filtered["fidelity_ci_high"] - filtered["logical_fidelity"],
            error_y_minus=filtered["logical_fidelity"] - filtered["fidelity_ci_low"],
            labels={
                "physical_error_probability": "Physical error probability",
                "logical_fidelity": "Entangled-reference fidelity",
                "code_label": "Code",
            },
        )
        st.plotly_chart(fidelity_chart, width="stretch")
    with resource_tab:
        resource_summary = (
            filtered.sort_values("physical_error_probability")
            .groupby(["code", "code_label"], as_index=False)
            .first()
        )
        depth_chart = px.bar(
            resource_summary,
            x="code_label",
            y="circuit_depth",
            color="code_label",
            labels={"code_label": "Code", "circuit_depth": "Circuit depth"},
        )
        st.plotly_chart(depth_chart, width="stretch")
        st.dataframe(
            resource_summary[
                [
                    "code_label",
                    "data_qubits",
                    "syndrome_checks",
                    "total_qubits",
                    "circuit_depth",
                    "gate_count",
                    "runtime_seconds",
                ]
            ],
            hide_index=True,
            width="stretch",
        )
    with table_tab:
        st.dataframe(
            filtered.sort_values(["physical_error_probability", "code_label"]),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download selected noise results",
            filtered.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_noise}_results.csv",
            mime="text/csv",
        )
    with stim_tab:
        if not STIM_RESULTS_PATH.exists():
            st.info("Run the Stim/Aer cross-check from the sidebar or `python scripts/compare_stim.py`.")
        else:
            stim_results = pd.read_csv(STIM_RESULTS_PATH)
            passing = int(stim_results["within_three_combined_se"].sum())
            st.metric("Within three combined standard errors", f"{passing}/{len(stim_results)}")
            st.caption(
                "Data-qubit-only depolarizing comparison; Aer uses explicit X/Y/Z probabilities p/3 "
                "to match Stim's total non-identity probability p."
            )
            st.dataframe(stim_results, hide_index=True, width="stretch")

    with st.expander("Code configurations"):
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Code": spec.label,
                        "Data qubits": spec.n_qubits,
                        "Syndrome checks": len(spec.stabilizers),
                        "Corrected single-qubit errors": ", ".join(spec.correctable_paulis),
                    }
                    for spec in CODE_SPECS.values()
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    with st.expander("Modeling notes and limitations"):
        st.markdown(
            "- Qiskit Aer applies gate noise to the synthesized encoder, syndrome-extraction, and "
            "conditional-recovery circuits after transpilation at optimization level zero.\n"
            "- Bit flip, phase flip, depolarizing, exact amplitude-damping, and readout channels are modeled.\n"
            "- Repetition codes correct only their designated Pauli type; the five-qubit, Steane, and Shor "
            "codes use single-error X/Y/Z recovery.\n"
            "- Encoding circuits are synthesized from each code's stabilizer and logical operators; "
            "resource counts depend on this valid synthesis and may differ from hand-optimized circuits.\n"
            "- A zero observed logical-error count is not evidence that the underlying rate is zero; "
            "95% Wilson intervals are included in the exported CSV."
        )


if __name__ == "__main__":
    main()
