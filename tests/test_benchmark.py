from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.qec_benchmark import (
    CODE_SPECS,
    DEFAULT_PROBABILITIES,
    NOISE_MODELS,
    _build_decoder,
    _pauli_vector,
    _syndrome,
    _syndrome_matrix,
    run_sweep,
    simulate_configuration,
)
from src.stim_validation import simulate_stim_data_only_depolarizing


@pytest.mark.parametrize("spec", CODE_SPECS.values(), ids=lambda spec: spec.key)
def test_decoder_corrects_each_supported_single_qubit_pauli(spec) -> None:
    stab_x, stab_z = _syndrome_matrix(spec)
    decoder = _build_decoder(spec, stab_x, stab_z)
    for qubit in range(spec.n_qubits):
        for pauli in spec.correctable_paulis:
            error = ["I"] * spec.n_qubits
            error[qubit] = pauli
            error_x, error_z = _pauli_vector("".join(error))
            syndrome = _syndrome(error_x[None, :], error_z[None, :], stab_x, stab_z)[0]
            correction = decoder[tuple(int(bit) for bit in syndrome)]
            residual_x = error_x ^ correction[0]
            residual_z = error_z ^ correction[1]
            residual_syndrome = _syndrome(
                residual_x[None, :],
                residual_z[None, :],
                stab_x,
                stab_z,
            )[0]
            logical_x = _pauli_vector(spec.logical_x)
            logical_z = _pauli_vector(spec.logical_z)
            assert not residual_syndrome.any()
            assert (residual_x @ logical_x[1] + residual_z @ logical_x[0]) % 2 == 0
            assert (residual_x @ logical_z[1] + residual_z @ logical_z[0]) % 2 == 0


@pytest.mark.parametrize("code", CODE_SPECS)
@pytest.mark.parametrize("noise", NOISE_MODELS)
def test_zero_noise_preserves_logical_state(code: str, noise: str) -> None:
    result = simulate_configuration(
        code,
        noise,
        probability=0.0,
        shots=8,
        fidelity_shots=2,
        seed=3,
    )
    assert result["logical_error_rate"] == 0.0
    assert result["logical_fidelity"] == pytest.approx(1.0, abs=1e-10)
    assert result["total_qubits"] == result["data_qubits"] + result["syndrome_checks"]
    assert result["circuit_depth"] > 0
    assert result["gate_count"] > 0


def test_sweep_has_expected_125_configuration_shape() -> None:
    results = run_sweep(shots=2, fidelity_shots=1, seed=17)
    assert len(results) == len(CODE_SPECS) * len(NOISE_MODELS) * len(DEFAULT_PROBABILITIES)
    assert results["logical_error_rate"].between(0.0, 1.0).all()
    assert results["logical_fidelity"].between(0.0, 1.0).all()
    assert results["seed"].min() == 17
    assert results["seed"].max() == 141


def test_single_probability_preview_has_25_configurations() -> None:
    results = run_sweep(
        shots=2,
        fidelity_shots=1,
        seed=17,
        probabilities=(DEFAULT_PROBABILITIES[2],),
    )
    assert len(results) == len(CODE_SPECS) * len(NOISE_MODELS)
    assert results["physical_error_probability"].unique().tolist() == [0.01]


@pytest.mark.parametrize("noise", NOISE_MODELS)
def test_circuit_resources_do_not_depend_on_noise_probability(noise: str) -> None:
    ideal = simulate_configuration(
        "repetition_bit",
        noise,
        probability=0.0,
        shots=2,
        fidelity_shots=1,
        seed=4,
    )
    noisy = simulate_configuration(
        "repetition_bit",
        noise,
        probability=0.01,
        shots=2,
        fidelity_shots=1,
        seed=4,
    )
    assert ideal["circuit_depth"] == noisy["circuit_depth"]
    assert ideal["gate_count"] == noisy["gate_count"]


@pytest.mark.parametrize("code", CODE_SPECS)
def test_stim_data_only_reference_preserves_zero_noise_state(code: str) -> None:
    result = simulate_stim_data_only_depolarizing(code, probability=0.0, shots=4, seed=8)
    assert result["logical_error_rate"] == 0.0


@pytest.mark.parametrize("spec", CODE_SPECS.values(), ids=lambda spec: spec.key)
def test_stabilizers_and_logical_operators_are_consistent(spec) -> None:
    logical_x = _pauli_vector(spec.logical_x)
    logical_z = _pauli_vector(spec.logical_z)

    def commutes(left, right) -> bool:
        return int((left[0] @ right[1] + left[1] @ right[0]) % 2) == 0

    stabilizers = [
        _pauli_vector(pauli)
        for pauli in spec.stabilizers
    ]
    for index, left in enumerate(stabilizers):
        assert all(commutes(left, right) for right in stabilizers[index + 1 :])
        assert commutes(left, logical_x)
        assert commutes(left, logical_z)
    assert not commutes(logical_x, logical_z)


def test_invalid_probability_and_shot_count_are_rejected() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        simulate_configuration("steane", "depolarizing", 1.1)
    with pytest.raises(ValueError, match="shot counts must be positive"):
        simulate_configuration("steane", "depolarizing", 0.01, shots=0)


def test_streamlit_dashboard_starts_without_exceptions() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=15)
    assert not app.exception
    assert [widget.value for widget in app.select_slider] == [256, 8]
