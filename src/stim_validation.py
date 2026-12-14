"""Independent Stim comparison for data-qubit-only depolarizing noise."""

from __future__ import annotations

import numpy as np
import pandas as pd
import stim

from src.qec_benchmark import (
    CODE_SPECS,
    DEFAULT_PROBABILITIES,
    _build_decoder,
    _syndrome_matrix,
)
from src.aer_benchmark import simulate_aer_data_only_depolarizing


def _stim_pauli(x: np.ndarray, z: np.ndarray) -> stim.PauliString:
    physical_order = "".join(
        "Y"
        if x[q] and z[q]
        else "X"
        if x[q]
        else "Z"
        if z[q]
        else "I"
        for q in range(len(x))
    )
    return stim.PauliString(physical_order[::-1])


def simulate_stim_data_only_depolarizing(
    code: str,
    probability: float,
    shots: int = 10_000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Sample data errors in Stim, then measure syndrome, recover, and decode."""
    if code not in CODE_SPECS:
        raise ValueError(f"Unknown code {code!r}; choose from {list(CODE_SPECS)}")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    if shots <= 0:
        raise ValueError("shots must be positive")

    spec = CODE_SPECS[code]
    stabilizer_strings = tuple(pauli[::-1] for pauli in spec.stabilizers)
    logical_z = stim.PauliString(spec.logical_z[::-1])
    state_stabilizers = [
        stim.PauliString(pauli)
        for pauli in (*stabilizer_strings, spec.logical_z[::-1])
    ]
    stab_x, stab_z = _syndrome_matrix(spec)
    decoder = _build_decoder(spec, stab_x, stab_z)
    rng = np.random.default_rng(seed)
    error_probability = (1.0 - probability, probability / 3.0, probability / 3.0, probability / 3.0)
    pauli_names = np.array(["I", "X", "Y", "Z"])
    error_count = 0

    for _ in range(shots):
        simulator = stim.TableauSimulator()
        simulator.set_state_from_stabilizers(state_stabilizers)
        sampled = rng.choice(4, size=spec.n_qubits, p=error_probability)
        error_string = "".join(pauli_names[sampled])
        simulator.do_pauli_string(stim.PauliString(error_string[::-1]))

        syndrome = tuple(
            simulator.measure_observable(stim.PauliString(pauli))
            for pauli in stabilizer_strings
        )
        correction = decoder.get(syndrome)
        if correction is not None:
            simulator.do_pauli_string(_stim_pauli(*correction))

        error_count += simulator.measure_observable(logical_z)

    return {
        "logical_error_rate": error_count / shots,
        "errors": error_count,
        "shots": shots,
    }


def run_stim_comparison(
    aer_shots: int = 1024,
    stim_shots: int = 10_000,
    seed: int = 42,
    probabilities: tuple[float, ...] = DEFAULT_PROBABILITIES,
) -> pd.DataFrame:
    """Compare Stim and Aer on all 25 compatible data-only configurations."""
    rows: list[dict[str, object]] = []
    for code_index, (code, spec) in enumerate(CODE_SPECS.items()):
        for probability_index, probability in enumerate(probabilities):
            run_seed = seed + code_index * 25 + probability_index * 5
            stim_result = simulate_stim_data_only_depolarizing(
                code,
                probability,
                shots=stim_shots,
                seed=run_seed,
            )
            aer_result = simulate_aer_data_only_depolarizing(
                code,
                probability,
                shots=aer_shots,
                seed=run_seed + 1,
            )
            stim_rate = float(stim_result["logical_error_rate"])
            aer_rate = float(aer_result["logical_error_rate"])
            combined_se = float(
                np.sqrt(
                    stim_rate * (1.0 - stim_rate) / stim_shots
                    + aer_rate * (1.0 - aer_rate) / aer_shots
                )
            )
            difference = abs(stim_rate - aer_rate)
            rows.append(
                {
                    "code": code,
                    "code_label": spec.label,
                    "physical_error_probability": probability,
                    "stim_seed": run_seed,
                    "aer_seed": run_seed + 1,
                    "stim_shots": stim_shots,
                    "aer_shots": aer_shots,
                    "stim_ler": stim_rate,
                    "aer_ler": aer_rate,
                    "absolute_difference": difference,
                    "combined_standard_error": combined_se,
                    "within_three_combined_se": difference <= 3.0 * combined_se,
                }
            )
    return pd.DataFrame(rows)
