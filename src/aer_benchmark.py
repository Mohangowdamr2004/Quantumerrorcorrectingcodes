"""Circuit-level Qiskit Aer benchmark for the small stabilizer codes."""

from __future__ import annotations

from functools import lru_cache
import time
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.quantum_info import Clifford, Statevector
from qiskit.synthesis import synth_clifford_full
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    amplitude_damping_error,
    depolarizing_error,
    pauli_error,
)

from src.qec_benchmark import (
    CODE_SPECS,
    NOISE_MODELS,
    RESULT_COLUMNS,
    CodeSpec,
    _build_decoder,
    _pauli_vector,
    _syndrome_matrix,
    _wilson_interval,
)

ONE_QUBIT_GATES: Final[tuple[str, ...]] = (
    "h", "id", "p", "rz", "s", "sdg", "sx", "sxdg", "t", "tdg",
    "u", "u1", "u2", "u3", "x", "y", "z",
)
TWO_QUBIT_GATES: Final[tuple[str, ...]] = ("cx", "cy", "cz", "swap")
TRANSPILE_BASIS: Final[tuple[str, ...]] = ONE_QUBIT_GATES + TWO_QUBIT_GATES
NON_GATE_OPERATIONS: Final[frozenset[str]] = frozenset(
    {"barrier", "if_else", "measure", "reset", "save_statevector", "switch_case"}
)


def _symplectic_product(
    left: NDArray[np.uint8],
    right: NDArray[np.uint8],
    n_qubits: int,
) -> int:
    return int(
        (left[:n_qubits] @ right[n_qubits:] + left[n_qubits:] @ right[:n_qubits]) % 2
    )


def _as_pauli_label(vector: NDArray[np.uint8], n_qubits: int) -> str:
    physical_order = "".join(
        "Y"
        if vector[q] and vector[n_qubits + q]
        else "X"
        if vector[q]
        else "Z"
        if vector[n_qubits + q]
        else "I"
        for q in range(n_qubits)
    )
    return physical_order[::-1]


def _complete_destabilizers(
    stabilizer_strings: tuple[str, ...],
) -> list[str]:
    """Complete commuting stabilizers into a Clifford tableau."""
    n_qubits = len(stabilizer_strings)
    rows = np.stack(
        [
            np.concatenate(_pauli_vector(pauli)).astype(np.uint8)
            for pauli in stabilizer_strings
        ]
    )
    equations = np.concatenate((rows[:, n_qubits:], rows[:, :n_qubits]), axis=1)
    destabilizers: list[NDArray[np.uint8]] = []

    for constraint in range(n_qubits):
        target = np.zeros(n_qubits, dtype=np.uint8)
        target[constraint] = 1
        augmented = np.concatenate((equations.copy(), target[:, None]), axis=1)
        pivots: list[int] = []
        pivot_row = 0

        for column in range(2 * n_qubits):
            candidates = np.flatnonzero(augmented[pivot_row:, column])
            if not len(candidates):
                continue
            swap_row = pivot_row + int(candidates[0])
            augmented[[pivot_row, swap_row]] = augmented[[swap_row, pivot_row]]
            for row in range(n_qubits):
                if row != pivot_row and augmented[row, column]:
                    augmented[row] ^= augmented[pivot_row]
            pivots.append(column)
            pivot_row += 1
            if pivot_row == n_qubits:
                break

        if pivot_row != n_qubits:
            raise ValueError("Stabilizer generators must be linearly independent.")

        dual = np.zeros(2 * n_qubits, dtype=np.uint8)
        for row, column in enumerate(pivots):
            dual[column] = augmented[row, -1]
        destabilizers.append(dual)

    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            if _symplectic_product(destabilizers[i], destabilizers[j], n_qubits):
                destabilizers[i] ^= rows[j]

    return [_as_pauli_label(vector, n_qubits) for vector in destabilizers]


@lru_cache(maxsize=10)
def _preparation_circuit(code: str, include_reference: bool) -> QuantumCircuit:
    """Synthesize an encoder or encoded Bell-state preparation from stabilizers."""
    spec = CODE_SPECS[code]
    if include_reference:
        stabilizers = tuple(pauli + "I" for pauli in spec.stabilizers) + (
            spec.logical_z + "Z",
            spec.logical_x + "X",
        )
    else:
        stabilizers = spec.stabilizers + (spec.logical_z,)

    destabilizers = _complete_destabilizers(stabilizers)
    clifford = Clifford.from_dict(
        {
            "destabilizer": destabilizers,
            "stabilizer": [_as_pauli_label(np.concatenate(_pauli_vector(s)), len(s)) for s in stabilizers],
        }
    )
    return synth_clifford_full(clifford)


def build_noise_model(noise_model: str, probability: float) -> NoiseModel:
    """Attach the selected channel after transpiled one- and two-qubit gates."""
    if noise_model not in NOISE_MODELS:
        raise ValueError(f"Unknown noise model {noise_model!r}")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")

    model = NoiseModel()
    one_qubit_error = None
    two_qubit_error = None

    if noise_model == "bit_flip":
        one_qubit_error = pauli_error([("X", probability), ("I", 1.0 - probability)])
        two_qubit_error = one_qubit_error.tensor(one_qubit_error)
    elif noise_model == "phase_flip":
        one_qubit_error = pauli_error([("Z", probability), ("I", 1.0 - probability)])
        two_qubit_error = one_qubit_error.tensor(one_qubit_error)
    elif noise_model == "depolarizing":
        one_qubit_error = depolarizing_error(probability, 1)
        two_qubit_error = depolarizing_error(probability, 2)
    elif noise_model == "amplitude_damping":
        one_qubit_error = amplitude_damping_error(probability)
        two_qubit_error = one_qubit_error.tensor(one_qubit_error)
    elif noise_model == "readout":
        model.add_all_qubit_readout_error(
            ReadoutError(
                [
                    [1.0 - probability, probability],
                    [probability, 1.0 - probability],
                ]
            )
        )

    if one_qubit_error is not None:
        model.add_all_qubit_quantum_error(one_qubit_error, list(ONE_QUBIT_GATES))
        model.add_all_qubit_quantum_error(two_qubit_error, list(TWO_QUBIT_GATES))
    return model


def _append_syndrome_extraction(
    circuit: QuantumCircuit,
    spec: CodeSpec,
    ancilla_start: int,
    syndrome: ClassicalRegister,
) -> None:
    for check_index, stabilizer in enumerate(spec.stabilizers):
        ancilla = ancilla_start + check_index
        circuit.h(ancilla)
        for data_qubit, pauli in enumerate(stabilizer):
            if pauli == "X":
                circuit.cx(ancilla, data_qubit)
            elif pauli == "Y":
                circuit.cy(ancilla, data_qubit)
            elif pauli == "Z":
                circuit.cz(ancilla, data_qubit)
        circuit.h(ancilla)
        circuit.measure(ancilla, syndrome[check_index])


def _append_recovery(
    circuit: QuantumCircuit,
    spec: CodeSpec,
    syndrome: ClassicalRegister,
) -> None:
    stab_x, stab_z = _syndrome_matrix(spec)
    decoder = _build_decoder(spec, stab_x, stab_z)

    for bits, (correction_x, correction_z) in decoder.items():
        if not (correction_x.any() or correction_z.any()):
            continue
        value = sum(bit << index for index, bit in enumerate(bits))
        with circuit.if_test((syndrome, value)):
            for qubit in range(spec.n_qubits):
                if correction_x[qubit] and correction_z[qubit]:
                    circuit.y(qubit)
                elif correction_x[qubit]:
                    circuit.x(qubit)
                elif correction_z[qubit]:
                    circuit.z(qubit)


def _logical_error_circuit(spec: CodeSpec) -> QuantumCircuit:
    n_qubits = spec.n_qubits
    syndrome = ClassicalRegister(len(spec.stabilizers), "syndrome")
    logical_support = tuple(i for i, pauli in enumerate(spec.logical_z) if pauli == "Z")
    logical = ClassicalRegister(len(logical_support), "logical")
    circuit = QuantumCircuit(
        QuantumRegister(n_qubits + len(spec.stabilizers), "q"),
        syndrome,
        logical,
    )
    circuit.compose(_preparation_circuit(spec.key, False), qubits=range(n_qubits), inplace=True)
    _append_syndrome_extraction(circuit, spec, n_qubits, syndrome)
    _append_recovery(circuit, spec, syndrome)
    for result_bit, data_qubit in enumerate(logical_support):
        circuit.measure(data_qubit, logical[result_bit])
    return circuit


def _bell_fidelity_circuit(spec: CodeSpec) -> QuantumCircuit:
    n_qubits = spec.n_qubits
    syndrome = ClassicalRegister(len(spec.stabilizers), "syndrome")
    circuit = QuantumCircuit(
        QuantumRegister(n_qubits + 1 + len(spec.stabilizers), "q"),
        syndrome,
    )
    circuit.compose(_preparation_circuit(spec.key, True), qubits=range(n_qubits + 1), inplace=True)
    _append_syndrome_extraction(circuit, spec, n_qubits + 1, syndrome)
    _append_recovery(circuit, spec, syndrome)
    return circuit


def _logical_error_count(counts: dict[str, int], syndrome_bits: int, output_bits: int) -> int:
    errors = 0
    for key, count in counts.items():
        bits = key.replace(" ", "")
        logical_value = sum(
            int(bits[-1 - syndrome_bits - index]) for index in range(output_bits)
        ) % 2
        errors += logical_value * count
    return errors


def _fidelity_samples(
    saved_states: list[object],
    target: NDArray[np.complex128],
    n_code_qubits: int,
    n_syndrome_qubits: int,
) -> NDArray[np.float64]:
    subsystem_dimension = 1 << (n_code_qubits + 1)
    syndrome_dimension = 1 << n_syndrome_qubits
    values = np.empty(len(saved_states), dtype=np.float64)
    for index, saved in enumerate(saved_states):
        vector = np.asarray(saved)
        branches = vector.reshape((syndrome_dimension, subsystem_dimension))
        overlaps = branches @ target.conj()
        values[index] = min(1.0, max(0.0, float(np.vdot(overlaps, overlaps).real)))
    return values


def _fidelity_interval(values: NDArray[np.float64]) -> tuple[float, float]:
    if len(values) <= 1:
        return float(values.mean()), float(values.mean())
    margin = 1.959963984540054 * float(values.std(ddof=1)) / np.sqrt(len(values))
    mean = float(values.mean())
    return max(0.0, mean - margin), min(1.0, mean + margin)


def _gate_count(circuit: QuantumCircuit) -> int:
    count = 0
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name in NON_GATE_OPERATIONS:
            if operation.name in {"if_else", "switch_case"}:
                count += sum(_gate_count(block) for block in operation.blocks)
            continue
        count += 1
    return count


def simulate_aer_configuration(
    code: str,
    noise_model: str,
    probability: float,
    shots: int = 1024,
    fidelity_shots: int = 64,
    seed: int = 42,
) -> dict[str, object]:
    """Run logical-error and encoded-Bell fidelity circuits in Qiskit Aer."""
    if code not in CODE_SPECS:
        raise ValueError(f"Unknown code {code!r}; choose from {list(CODE_SPECS)}")
    if shots <= 0 or fidelity_shots <= 0:
        raise ValueError("LER and fidelity shot counts must be positive")

    spec = CODE_SPECS[code]
    start = time.perf_counter()
    noise = build_noise_model(noise_model, probability)
    backend = AerSimulator(method="statevector", noise_model=noise)

    ler_circuit = transpile(
        _logical_error_circuit(spec),
        basis_gates=list(TRANSPILE_BASIS),
        optimization_level=0,
    )
    ler_result = backend.run(
        ler_circuit,
        shots=shots,
        seed_simulator=seed,
    ).result()
    if not ler_result.success:
        raise RuntimeError(f"Aer LER simulation failed: {ler_result.status}")

    logical_support = sum(pauli == "Z" for pauli in spec.logical_z)
    error_count = _logical_error_count(
        ler_result.get_counts(),
        len(spec.stabilizers),
        logical_support,
    )

    fidelity_circuit = transpile(
        _bell_fidelity_circuit(spec),
        basis_gates=list(TRANSPILE_BASIS),
        optimization_level=0,
    )
    fidelity_circuit.save_statevector(pershot=True)
    fidelity_result = backend.run(
        fidelity_circuit,
        shots=fidelity_shots,
        seed_simulator=seed + 1,
    ).result()
    if not fidelity_result.success:
        raise RuntimeError(f"Aer Bell-fidelity simulation failed: {fidelity_result.status}")

    ideal_bell = Statevector.from_instruction(_preparation_circuit(spec.key, True)).data
    fidelity_values = _fidelity_samples(
        fidelity_result.data(0)["statevector"],
        ideal_bell,
        spec.n_qubits,
        len(spec.stabilizers),
    )
    fidelity_low, fidelity_high = _fidelity_interval(fidelity_values)
    ler_low, ler_high = _wilson_interval(error_count, shots)

    return {
        "code": spec.key,
        "code_label": spec.label,
        "noise_model": noise_model,
        "noise_label": NOISE_MODELS[noise_model],
        "physical_error_probability": probability,
        "seed": seed,
        "shots": shots,
        "fidelity_shots": fidelity_shots,
        "logical_error_rate": error_count / shots,
        "ler_ci_low": ler_low,
        "ler_ci_high": ler_high,
        "logical_fidelity": float(fidelity_values.mean()),
        "fidelity_ci_low": fidelity_low,
        "fidelity_ci_high": fidelity_high,
        "data_qubits": spec.n_qubits,
        "syndrome_checks": len(spec.stabilizers),
        "total_qubits": spec.n_qubits + len(spec.stabilizers),
        "circuit_depth": ler_circuit.depth(),
        "gate_count": _gate_count(ler_circuit),
        "runtime_seconds": time.perf_counter() - start,
    }


def simulate_aer_data_only_depolarizing(
    code: str,
    probability: float,
    shots: int = 1024,
    seed: int = 42,
) -> dict[str, object]:
    """Run the paper's data-qubit-only depolarizing comparison in Aer."""
    if code not in CODE_SPECS:
        raise ValueError(f"Unknown code {code!r}; choose from {list(CODE_SPECS)}")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    if shots <= 0:
        raise ValueError("shots must be positive")

    spec = CODE_SPECS[code]
    syndrome = ClassicalRegister(len(spec.stabilizers), "syndrome")
    logical_support = tuple(i for i, pauli in enumerate(spec.logical_z) if pauli == "Z")
    logical = ClassicalRegister(len(logical_support), "logical")
    circuit = QuantumCircuit(
        QuantumRegister(spec.n_qubits + len(spec.stabilizers), "q"),
        syndrome,
        logical,
    )
    circuit.compose(_preparation_circuit(spec.key, False), qubits=range(spec.n_qubits), inplace=True)
    for data_qubit in range(spec.n_qubits):
        circuit.id(data_qubit)
    _append_syndrome_extraction(circuit, spec, spec.n_qubits, syndrome)
    _append_recovery(circuit, spec, syndrome)
    for result_bit, data_qubit in enumerate(logical_support):
        circuit.measure(data_qubit, logical[result_bit])

    single_qubit_error = pauli_error(
        [
            ("I", 1.0 - probability),
            ("X", probability / 3.0),
            ("Y", probability / 3.0),
            ("Z", probability / 3.0),
        ]
    )
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(single_qubit_error, ["id"])
    backend = AerSimulator(method="statevector", noise_model=noise)
    compiled = transpile(circuit, backend, optimization_level=0)
    if compiled.count_ops().get("id", 0) != spec.n_qubits:
        raise RuntimeError("Transpilation removed an explicit data-noise location.")
    result = backend.run(compiled, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(f"Aer data-only simulation failed: {result.status}")
    errors = _logical_error_count(
        result.get_counts(),
        len(spec.stabilizers),
        len(logical_support),
    )
    return {
        "logical_error_rate": errors / shots,
        "errors": errors,
        "shots": shots,
    }


def run_aer_sweep(
    shots: int = 1024,
    fidelity_shots: int = 64,
    seed: int = 42,
    probabilities: tuple[float, ...] | None = None,
) -> pd.DataFrame:
    """Run the five-code, five-channel, five-probability Aer benchmark."""
    from src.qec_benchmark import DEFAULT_PROBABILITIES

    selected_probabilities = probabilities or DEFAULT_PROBABILITIES
    rows: list[dict[str, object]] = []
    for code_index, code in enumerate(CODE_SPECS):
        for noise_index, noise_model in enumerate(NOISE_MODELS):
            for probability_index, probability in enumerate(selected_probabilities):
                run_seed = seed + code_index * 25 + noise_index * 5 + probability_index
                rows.append(
                    simulate_aer_configuration(
                        code=code,
                        noise_model=noise_model,
                        probability=probability,
                        shots=shots,
                        fidelity_shots=fidelity_shots,
                        seed=run_seed,
                    )
                )
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)
