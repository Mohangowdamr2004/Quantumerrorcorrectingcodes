"""Fast stabilizer-level Monte Carlo benchmark for small quantum codes.

The simulator samples data-qubit Pauli errors, measures stabilizer syndromes,
and applies a minimum-weight single-error recovery. It is not a gate-level
Qiskit Aer simulation; see the project README for the modeling boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray

PauliVector = tuple[NDArray[np.uint8], NDArray[np.uint8]]


@dataclass(frozen=True)
class CodeSpec:
    key: str
    label: str
    stabilizers: tuple[str, ...]
    logical_x: str
    logical_z: str
    correctable_paulis: tuple[str, ...]

    @property
    def n_qubits(self) -> int:
        return len(self.logical_x)


CODE_SPECS: Final[dict[str, CodeSpec]] = {
    "repetition_bit": CodeSpec(
        "repetition_bit",
        "Repetition (bit-flip)",
        ("ZZI", "IZZ"),
        "XXX",
        "ZII",
        ("X",),
    ),
    "repetition_phase": CodeSpec(
        "repetition_phase",
        "Repetition (phase-flip)",
        ("XXI", "IXX"),
        "XXX",
        "ZZZ",
        ("Z",),
    ),
    "five_qubit": CodeSpec(
        "five_qubit",
        "Five-qubit perfect",
        ("XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"),
        "XXXXX",
        "ZZZZZ",
        ("X", "Y", "Z"),
    ),
    "steane": CodeSpec(
        "steane",
        "Steane [[7,1,3]]",
        (
            "XXXXIII",
            "XXIIXXI",
            "XIXIXIX",
            "ZZZZIII",
            "ZZIIZZI",
            "ZIZIZIZ",
        ),
        "XXXXXXX",
        "ZZZZZZZ",
        ("X", "Y", "Z"),
    ),
    "shor": CodeSpec(
        "shor",
        "Shor [[9,1,3]]",
        (
            "ZZIIIIIII",
            "IZZIIIIII",
            "IIIZZIIII",
            "IIIIZZIII",
            "IIIIIIZZI",
            "IIIIIIIZZ",
            "XXXXXXIII",
            "IIIXXXXXX",
        ),
        "XXXXXXXXX",
        "ZIIZIIZII",
        ("X", "Y", "Z"),
    ),
}

NOISE_MODELS: Final[dict[str, str]] = {
    "bit_flip": "Bit flip",
    "phase_flip": "Phase flip",
    "depolarizing": "Depolarizing",
    "amplitude_damping_pauli_twirled": "Amplitude damping (Pauli-twirled)",
    "readout": "Syndrome and logical readout",
}

DEFAULT_PROBABILITIES: Final[tuple[float, ...]] = (0.001, 0.005, 0.01, 0.02, 0.05)
RESULT_COLUMNS: Final[tuple[str, ...]] = (
    "code",
    "code_label",
    "noise_model",
    "noise_label",
    "physical_error_probability",
    "shots",
    "logical_error_rate",
    "ler_ci_low",
    "ler_ci_high",
    "logical_fidelity",
    "fidelity_ci_low",
    "fidelity_ci_high",
    "data_qubits",
    "syndrome_checks",
)


def _pauli_vector(pauli_string: str) -> PauliVector:
    """Return binary X and Z components for an I/X/Y/Z string."""
    allowed = {"I", "X", "Y", "Z"}
    if not pauli_string or any(char not in allowed for char in pauli_string):
        raise ValueError(f"Invalid Pauli string: {pauli_string!r}")
    x = np.fromiter((char in "XY" for char in pauli_string), dtype=np.uint8)
    z = np.fromiter((char in "YZ" for char in pauli_string), dtype=np.uint8)
    return x, z


def _syndrome_matrix(spec: CodeSpec) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    vectors = [_pauli_vector(item) for item in spec.stabilizers]
    return (
        np.stack([vector[0] for vector in vectors]),
        np.stack([vector[1] for vector in vectors]),
    )


def _syndrome(
    x: NDArray[np.uint8],
    z: NDArray[np.uint8],
    stab_x: NDArray[np.uint8],
    stab_z: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    return (x @ stab_z.T + z @ stab_x.T) % 2


def _syndrome_key(syndrome: NDArray[np.uint8]) -> tuple[int, ...]:
    return tuple(int(bit) for bit in syndrome)


def _build_decoder(
    spec: CodeSpec,
    stab_x: NDArray[np.uint8],
    stab_z: NDArray[np.uint8],
) -> dict[tuple[int, ...], tuple[NDArray[np.uint8], NDArray[np.uint8]]]:
    """Map each correctable syndrome to its single-qubit Pauli recovery."""
    zero = np.zeros(spec.n_qubits, dtype=np.uint8)
    decoder = {_syndrome_key(_syndrome(zero[None, :], zero[None, :], stab_x, stab_z)[0]): (zero, zero)}

    for qubit in range(spec.n_qubits):
        for pauli in spec.correctable_paulis:
            x = np.zeros(spec.n_qubits, dtype=np.uint8)
            z = np.zeros(spec.n_qubits, dtype=np.uint8)
            if pauli in "XY":
                x[qubit] = 1
            if pauli in "YZ":
                z[qubit] = 1
            key = _syndrome_key(_syndrome(x[None, :], z[None, :], stab_x, stab_z)[0])
            decoder.setdefault(key, (x, z))
    return decoder


def _wilson_interval(successes: int, total: int, z_score: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("shots must be positive")
    observed = successes / total
    z2 = z_score * z_score
    denominator = 1.0 + z2 / total
    center = (observed + z2 / (2.0 * total)) / denominator
    margin = z_score * np.sqrt(observed * (1.0 - observed) / total + z2 / (4.0 * total * total)) / denominator
    return max(0.0, float(center - margin)), min(1.0, float(center + margin))


def _pauli_probabilities(noise_model: str, probability: float) -> tuple[float, float, float, float]:
    """Return probabilities in I, X, Y, Z order."""
    if noise_model == "bit_flip":
        return 1.0 - probability, probability, 0.0, 0.0
    if noise_model == "phase_flip":
        return 1.0 - probability, 0.0, 0.0, probability
    if noise_model == "depolarizing":
        component = probability / 3.0
        return 1.0 - probability, component, component, component
    if noise_model == "amplitude_damping_pauli_twirled":
        gamma = probability
        transverse = np.sqrt(1.0 - gamma)
        p_x = gamma / 4.0
        p_z = (1.0 - transverse - p_x) / 2.0
        p_i = 1.0 - 2.0 * p_x - p_z
        return float(p_i), float(p_x), float(p_x), float(p_z)
    if noise_model == "readout":
        return 1.0, 0.0, 0.0, 0.0
    raise ValueError(f"Unknown noise model: {noise_model!r}")


def _sample_pauli_errors(
    rng: np.random.Generator,
    spec: CodeSpec,
    noise_model: str,
    probability: float,
    shots: int,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    paulis = rng.choice(4, size=(shots, spec.n_qubits), p=_pauli_probabilities(noise_model, probability))
    x = np.isin(paulis, (1, 2)).astype(np.uint8)
    z = np.isin(paulis, (2, 3)).astype(np.uint8)
    return x, z


def simulate_configuration(
    code: str,
    noise_model: str,
    probability: float,
    shots: int = 1024,
    seed: int = 42,
) -> dict[str, object]:
    """Simulate one syndrome-decoding configuration and return measured metrics."""
    if code not in CODE_SPECS:
        raise ValueError(f"Unknown code {code!r}; choose from {list(CODE_SPECS)}")
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"Unknown noise model {noise_model!r}; choose from {list(NOISE_MODELS)}")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    if shots <= 0:
        raise ValueError("shots must be positive")

    spec = CODE_SPECS[code]
    rng = np.random.default_rng(seed)
    stab_x, stab_z = _syndrome_matrix(spec)
    decoder = _build_decoder(spec, stab_x, stab_z)

    error_x, error_z = _sample_pauli_errors(rng, spec, noise_model, probability, shots)
    measured_syndromes = _syndrome(error_x, error_z, stab_x, stab_z)
    if noise_model == "readout":
        measured_syndromes ^= rng.binomial(1, probability, measured_syndromes.shape).astype(np.uint8)

    corrections = [decoder.get(_syndrome_key(syndrome)) for syndrome in measured_syndromes]
    correction_x = np.zeros_like(error_x)
    correction_z = np.zeros_like(error_z)
    for row, correction in enumerate(corrections):
        if correction is not None:
            correction_x[row], correction_z[row] = correction

    residual_x = error_x ^ correction_x
    residual_z = error_z ^ correction_z
    residual_syndrome = _syndrome(residual_x, residual_z, stab_x, stab_z)

    logical_x, logical_z = _pauli_vector(spec.logical_x), _pauli_vector(spec.logical_z)
    logical_flip = (
        residual_x @ logical_z[1] + residual_z @ logical_x[1]
    ) % 2
    if noise_model == "readout":
        measured_support = np.flatnonzero(logical_z[1])
        readout_flips = rng.binomial(1, probability, (shots, len(measured_support))).sum(axis=1) % 2
        logical_flip ^= readout_flips.astype(np.uint8)

    logical_x_anti_commutation = (residual_x @ logical_x[1] + residual_z @ logical_x[0]) % 2
    logical_z_anti_commutation = (residual_x @ logical_z[1] + residual_z @ logical_z[0]) % 2
    in_code_space = np.all(residual_syndrome == 0, axis=1)
    no_logical_pauli = (
        in_code_space
        & (logical_x_anti_commutation == 0)
        & (logical_z_anti_commutation == 0)
    )

    error_count = int(np.count_nonzero(logical_flip))
    fidelity_count = int(np.count_nonzero(no_logical_pauli))
    ler_low, ler_high = _wilson_interval(error_count, shots)
    fidelity_low, fidelity_high = _wilson_interval(fidelity_count, shots)

    return {
        "code": spec.key,
        "code_label": spec.label,
        "noise_model": noise_model,
        "noise_label": NOISE_MODELS[noise_model],
        "physical_error_probability": probability,
        "shots": shots,
        "logical_error_rate": error_count / shots,
        "ler_ci_low": ler_low,
        "ler_ci_high": ler_high,
        "logical_fidelity": fidelity_count / shots,
        "fidelity_ci_low": fidelity_low,
        "fidelity_ci_high": fidelity_high,
        "data_qubits": spec.n_qubits,
        "syndrome_checks": len(spec.stabilizers),
    }


def run_sweep(
    shots: int = 1024,
    seed: int = 42,
    probabilities: tuple[float, ...] = DEFAULT_PROBABILITIES,
) -> pd.DataFrame:
    """Run the default five-code, five-noise, five-probability benchmark."""
    rows: list[dict[str, object]] = []
    for code_index, code in enumerate(CODE_SPECS):
        for noise_index, noise_model in enumerate(NOISE_MODELS):
            for probability_index, probability in enumerate(probabilities):
                run_seed = seed + code_index * 100_000 + noise_index * 1_000 + probability_index
                rows.append(
                    simulate_configuration(
                        code=code,
                        noise_model=noise_model,
                        probability=probability,
                        shots=shots,
                        seed=run_seed,
                    )
                )
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)
