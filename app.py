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
    NOISE_MODELS,
    run_sweep,
)

RESULTS_PATH = PROJECT_ROOT / "results" / "benchmark_results.csv"


@st.cache_data(show_spinner=False)
def _load_results(path: str, modified_time: float) -> pd.DataFrame:
    del modified_time
    return pd.read_csv(path)


def main() -> None:
    st.set_page_config(page_title="Small QEC Code Benchmark", page_icon="⚛", layout="wide")
    st.title("Comparative Analysis of Small Quantum Error-Correcting Codes")
    st.caption("A reproducible, syndrome-level benchmark inspired by the supplied paper.")

    with st.sidebar:
        st.header("Benchmark controls")
        selected_noise = st.selectbox("Noise model", list(NOISE_MODELS), format_func=NOISE_MODELS.get)
        shots = st.select_slider("Shots per configuration", options=[256, 512, 1024, 2048], value=1024)
        seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42)
        st.caption("The amplitude-damping option uses a Pauli-twirled approximation.")
        if st.button("Run full 125-point sweep", type="primary"):
            with st.spinner("Running the stabilizer-syndrome benchmark..."):
                results = run_sweep(shots=int(shots), seed=int(seed))
                RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
                results.to_csv(RESULTS_PATH, index=False)
                _load_results.clear()
            st.success(f"Saved {len(results)} benchmark points.")

    if not RESULTS_PATH.exists():
        st.info("No benchmark results yet. Use the sidebar button or run `python scripts/run_benchmark.py`.")
        st.markdown(
            "This project compares the three-qubit repetition variants, five-qubit perfect code, "
            "Steane code, and Shor code using stabilizer syndromes and single-error recovery."
        )
        return

    results = _load_results(str(RESULTS_PATH), RESULTS_PATH.stat().st_mtime)
    filtered = results.loc[results["noise_model"] == selected_noise]
    st.subheader(f"{NOISE_MODELS[selected_noise]} results")

    cols = st.columns(3)
    cols[0].metric("Codes compared", len(CODE_SPECS))
    cols[1].metric("Noise probabilities", filtered["physical_error_probability"].nunique())
    cols[2].metric("Shots per point", int(filtered["shots"].iloc[0]))

    chart_tab, fidelity_tab, table_tab = st.tabs(["Logical error rate", "Entangled-reference fidelity", "Benchmark data"])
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
            "- Pauli errors and syndrome measurements are simulated with a vectorized Monte Carlo model.\n"
            "- Single-qubit Pauli recovery is applied from the measured syndrome; the repetition variants "
            "correct only their designated Pauli type.\n"
            "- Amplitude damping is represented by its Pauli-twirled channel, not the exact Kraus channel.\n"
            "- The current version does not simulate noisy encoding/recovery gates, circuit depth, or compare "
            "against Stim/Aer. Its results are therefore not directly interchangeable with the paper's "
            "circuit-level numbers.\n"
            "- A zero observed logical-error count is not evidence that the underlying rate is zero; "
            "95% Wilson intervals are included in the exported CSV."
        )


if __name__ == "__main__":
    main()
