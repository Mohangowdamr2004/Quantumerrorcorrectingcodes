# Small Quantum Error-Correcting Code Benchmark

A standalone, runnable QEC comparison project inspired by the supplied paper. It compares bit- and phase-flip repetition modes, the five-qubit perfect code, the Steane code, and the Shor code across five noise models and five physical error probabilities. It reports logical error rate, 95% Wilson intervals, and logical entangled-reference fidelity in a Streamlit dashboard and CSV export.

## Run on Windows

Open PowerShell in this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\run_benchmark.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. The CSV is saved to `results/benchmark_results.csv`. The dashboard can also rerun the full 125-point benchmark.

Run the focused tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Simulation scope

The current implementation is a fast, vectorized stabilizer-syndrome Monte Carlo simulator. It injects data-qubit Pauli errors, measures stabilizer syndromes, and applies a single-error decoder. The repetition variants correct only their designated error type; the five-qubit, Steane, and Shor decoders correct single-qubit X, Y, and Z errors under ideal syndrome extraction.

Amplitude damping is included as a **Pauli-twirled approximation**, not as the exact Kraus channel. Readout noise affects measured syndrome bits and the logical measurement. The reported fidelity is the probability that the recovered state has no residual logical Pauli error.

This is a separate, focused project and does not change the existing ML error-mitigation application. It is not a reproduction of the paper's circuit-level Qiskit Aer experiment: it does not yet model noisy encoding/recovery gates, circuit depth/resource costs, or the Stim cross-check. Its data-only results should not be compared numerically with the paper's circuit-level table. These distinctions are displayed in the dashboard and are intended to keep the benchmark claims explicit.
