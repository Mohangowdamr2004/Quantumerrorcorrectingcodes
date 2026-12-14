# Comparative Analysis of Small Quantum Error-Correcting Codes

A standalone Qiskit Aer project implementing the main experimental concept in the supplied paper: compare the three-qubit bit- and phase-flip repetition variants, five-qubit perfect code, Steane code, and Shor code under several physical noise channels.

The default sweep covers **5 code variants × 5 noise models × 5 probabilities = 125 configurations**. It records logical error rate (LER), 95% Wilson intervals, encoded-Bell fidelity, total qubits, circuit depth, gate count, and simulator runtime. Results are saved as CSV and visualized in Streamlit.

## Windows setup and run

Open PowerShell in this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Its quick preview runs 25 configurations (all codes and noise models at one selected probability, `0.01` by default) with fixed 256 LER shots and 8 Bell-fidelity shots per point. Full-sweep shot settings are separate, so they cannot make the quick preview slower. Use the separate full-sweep button to run all 125 configurations. The command-line runner also runs the full 125-point grid:

```powershell
.\.venv\Scripts\python.exe scripts\run_benchmark.py
```

For a higher-precision full sweep, use:

```powershell
.\.venv\Scripts\python.exe scripts\run_benchmark.py --shots 1024 --fidelity-shots 64
```

Higher shot counts take longer but reduce sampling uncertainty.

Run the independent Stim comparison (data-qubit depolarizing noise only):

```powershell
.\.venv\Scripts\python.exe scripts\compare_stim.py
```

Run tests:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Circuit and noise methodology

- Each code's encoder is synthesized from its stabilizer generators and logical operators as a Clifford circuit.
- The LER experiment encodes `|0>`, measures the syndrome with one ancilla per stabilizer, applies conditional single-error recovery, and measures the logical-Z representative.
- The fidelity experiment prepares an encoded Bell state, runs the same noisy syndrome/recovery circuit, and estimates overlap with the ideal encoded Bell state from Aer trajectories.
- Circuits are transpiled with optimization level zero. Qiskit Aer applies gate noise to the synthesized encoder, syndrome extraction, and recovery operations, plus readout noise where selected.
- The five channels are bit flip, phase flip, depolarizing, exact amplitude damping, and readout. The default probabilities are `0.001, 0.005, 0.01, 0.02, 0.05`.
- The default base seed is 42; each result row records the deterministic seed used so a sweep can be reproduced.
- Repetition variants correct only their designated Pauli type. The five-qubit, Steane, and Shor codes use single-qubit X/Y/Z syndrome recovery.
- The Stim cross-check is deliberately restricted to compatible **data-only Pauli depolarizing noise**. It uses 10,000 Stim shots and 1,024 Aer shots by default, records separate seeds for both simulators, and sets Aer X/Y/Z probabilities to `p/3` to match Stim's total non-identity probability `p`.

## Interpretation and limitations

This project follows the paper's experimental concept and channel/sweep structure, but it is not expected to reproduce the paper's exact numeric tables: the synthesized Clifford encoders and syndrome circuits can differ from the authors' hand-designed circuits. Each configuration performs one correction round with bare ancillas, so the circuits are not fault-tolerant. No physical hardware or device-calibrated noise is included.

The dashboard and CSV distinguish circuit-level Aer results from the data-only Stim cross-check. A zero observed LER does not imply a zero underlying error rate; the exported LER values include 95% Wilson intervals.
