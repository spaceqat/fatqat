"""End-to-end channel noise: lowering, path classification, DM/SV semantics."""

import numpy as np
import pytest

from fatqat.implementation import default_matrix_implementation_map

from fatqat.simulator._engine._execution_policy import _select_execution_path

import fatqat as fq
import fatqat.operations as ops
from fatqat._backends.steps import ApplyChannelStep, ApplyMatrixStep
from fatqat.simulator import SCQubitSimulator, Simulator
from fatqat.errors import BackendValidationError
from fatqat.noise import (
    AmplitudeDamping,
    Channel,
    Depolarizing,
    NoiseModel,
    PhaseDamping,
    ThermalRelaxation,
    TransitionRelaxation,
)
from fatqat.simulator._engine.engines.numpy_engine import NumpySVEngine
from fatqat.simulator import EvolutionState
from fatqat.simulator._execution_contract import (
    _ResultRequest,
    _RunContext,
)
from fatqat.simulator._engine._execution_policy import _ExecutionPolicy


def _total_variation(counts_a, counts_b, shots):
    """Total-variation distance between two count dicts, as a fraction of shots."""
    keys = set(counts_a) | set(counts_b)
    diff = sum(abs(counts_a.get(k, 0) - counts_b.get(k, 0)) for k in keys)
    return 0.5 * diff / shots


def _depolarized_x_model(p=0.2):
    noise = NoiseModel()
    noise.add(Depolarizing(p=p), operation=ops.X)
    return noise


def _x_program(with_measurement=False):
    program = fq.Program(1, 1 if with_measurement else 0)
    program.add(ops.X, 0)
    if with_measurement:
        program.measure(0, 0)
    return program


# --- lowering ---


def test_channel_lowered_right_after_its_gate_with_same_targets():
    backend = Simulator(noise=_depolarized_x_model())
    program = _x_program()
    plan, facts = backend._lower_program(program)

    assert isinstance(plan[0], ApplyMatrixStep)
    assert isinstance(plan[1], ApplyChannelStep)
    assert plan[1].target_indices == plan[0].target_indices
    assert len(plan[1].kraus_ops) == 4
    assert all(not k.flags.writeable for k in plan[1].kraus_ops)
    assert facts.has_channel is True


def test_channel_inherits_the_gate_condition():
    backend = Simulator(noise=_depolarized_x_model())
    program = fq.Program(1, 1)
    program.add(ops.X, 0, condition=(0, 1))
    plan, _ = backend._lower_program(program)

    assert isinstance(plan[1], ApplyChannelStep)
    assert plan[1].condition == plan[0].condition
    assert plan[1].condition is not None


def test_noise_free_backend_lowers_no_channel_steps():
    backend = Simulator()
    program = _x_program()
    plan, facts = backend._lower_program(program)

    assert all(not isinstance(s, ApplyChannelStep) for s in plan)
    assert facts.has_channel is False


def test_unresolvable_channel_type_rejects_at_construction():
    class Leakage(Channel):
        pass

    noise = NoiseModel()
    noise.add(Leakage(), operation=ops.X)
    with pytest.raises(BackendValidationError, match="Leakage"):
        Simulator(noise=noise)


def test_mis_shaped_rule_rejected_but_non_cptp_accepted():
    # Shape is checked at resolution; trace preservation deliberately is not
    # (the same posture as gate matrices, which are never unitarity-checked).
    class Custom(Channel):
        pass

    channel_map = default_matrix_implementation_map()
    channel_map.add(Custom, lambda channel, *, targets: (np.eye(3, dtype=complex),))
    noise = NoiseModel()
    noise.add(Custom(), operation=ops.X)
    backend = Simulator(noise=noise, implementation_map=channel_map)
    program = _x_program()
    with pytest.raises(BackendValidationError, match="shape"):
        backend._lower_program(program)

    channel_map.add(
        Custom, lambda channel, *, targets: (0.5 * np.eye(2, dtype=complex),)
    )
    backend = Simulator(noise=noise, implementation_map=channel_map)
    plan, _ = backend._lower_program(program)
    assert any(isinstance(step, ApplyChannelStep) for step in plan)


def test_viewed_gate_resolves_a_channel_per_expanded_member():
    # Channel resolution moved inside the per-emission loop: a viewed rotation
    # over N members with an attached channel emits N (matrix, channel) pairs,
    # each channel carrying the member's own engine index.
    from fatqat.registers import GridRegister

    atoms = GridRegister(2, 3, name="atoms")
    program = fq.Program([atoms])
    noise = NoiseModel()
    noise.add(Depolarizing(p=0.1), operation=ops.RX)
    backend = Simulator(noise=noise)
    program.add(ops.RX(0.3), atoms.row(0))  # public members 0, 1, 2
    plan, facts = backend._lower_program(program)

    matrix_steps = [s for s in plan if isinstance(s, ApplyMatrixStep)]
    channel_steps = [s for s in plan if isinstance(s, ApplyChannelStep)]
    assert [s.target_indices for s in matrix_steps] == [(5,), (4,), (3,)]
    assert [s.target_indices for s in channel_steps] == [(5,), (4,), (3,)]
    # Interleaved matrix-then-channel per member, not batched.
    assert [type(s).__name__ for s in plan] == [
        "ApplyMatrixStep",
        "ApplyChannelStep",
    ] * 3
    assert facts.has_channel is True


def test_reset_attached_channel_acts_after_the_reset():
    noise = NoiseModel()
    noise.add(Depolarizing(p=0.4), operation=ops.Reset)
    backend = Simulator(method="density_matrix", noise=noise)
    program = fq.Program(1)
    program.add(ops.X, 0)
    program.add(ops.Reset, 0)
    result = backend.run(program, result_config={"counts": False, "final_state": True})
    rho = result.result().get_density_matrix()
    # the reset leaves |0>, then depolarizing moves p / 2 of it to |1>
    assert np.real(np.diag(rho)) == pytest.approx([0.8, 0.2])


# --- path classification ---


def test_unconditional_channel_keeps_density_matrix_on_fast_path():
    backend = Simulator(method="DM", noise=_depolarized_x_model())
    program = _x_program(with_measurement=True)
    _plan, _facts = backend._lower_program(program)
    execution_path = _select_execution_path(
        _plan,
        quantum_capabilities=backend._engine.capabilities.quantum,
        initial_state=backend._prepare_initial_state(None),
    )

    assert execution_path == "single_pass"


def test_channel_forces_statevector_onto_dynamic_path():
    backend = Simulator(method="SV", noise=_depolarized_x_model())
    program = _x_program(with_measurement=True)
    _plan, _facts = backend._lower_program(program)
    execution_path = _select_execution_path(
        _plan,
        quantum_capabilities=backend._engine.capabilities.quantum,
        initial_state=backend._prepare_initial_state(None),
    )

    assert execution_path == "per_shot"


def test_statevector_export_with_noise_requires_single_shot():
    backend = Simulator(method="SV", noise=_depolarized_x_model())
    program = _x_program()
    with pytest.raises(BackendValidationError, match="stochastic execution"):
        backend.run(
            program,
            shots=4,
            result_config={"counts": False, "final_state": True},
        )
    result = backend.run(
        program,
        shots=1,
        execution_config={"seed": 3},
        result_config={"counts": False, "final_state": True},
    ).result()
    assert np.isclose(np.linalg.norm(result.get_statevector()), 1.0)


# --- execution semantics ---


def test_density_matrix_channel_is_exact():
    p = 0.2
    backend = Simulator(method="DM", noise=_depolarized_x_model(p))
    result = backend.run(
        _x_program(),
        result_config={"counts": False, "final_state": True},
    ).result()

    expected = (1 - p) * np.diag([0.0, 1.0]) + p * np.eye(2) / 2
    assert np.allclose(result.get_density_matrix(), expected)


def test_numpy_qubit_channel_preserves_complex_coherences():
    class PhasedDamping(Channel):
        """Damp the excited level and rotate the surviving amplitude."""

    kraus = (np.diag([1, 0.8j]), np.array([[0, 0.6], [0, 0]]))
    channel_map = default_matrix_implementation_map()
    channel_map.add(PhasedDamping, lambda channel, *, targets: kraus)
    noise = NoiseModel()
    noise.add(PhasedDamping(), operation=ops.CX, target_positions=1)
    program = fq.Program(2)
    program.add(ops.H, 0)
    program.add(ops.CX, (0, 1))
    backend = Simulator(
        "DM", runtime="numpy", noise=noise, implementation_map=channel_map
    )

    result = backend.run(program).result().get_density_matrix()
    no_jump = np.array([1, 0, 0, 0.8j]) / np.sqrt(2)
    jump = np.array([0, 0, 0.6, 0]) / np.sqrt(2)
    expected = np.outer(no_jump, no_jump.conj()) + np.outer(jump, jump)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("gate", [ops.Fourier, ops.CX])
def test_numpy_multi_kraus_channel_in_target_order(gate):
    class JointNoise(Channel):
        """A channel with four asymmetric complex Kraus operators."""

    left, middle, right = (fq.QuantumRegister(1, dim=d) for d in (2, 3, 2))
    program = fq.Program([left, middle, right])
    # List the occupied subspace in gate order, with spectators fixed at zero.
    if gate is ops.CX:
        program.add(ops.H, right[0])
        program.add(gate, (right[0], left[0]))
        indices = [0, 6, 1, 7]
        state = np.array([1, 0, 0, 1]) / np.sqrt(2)
    else:
        program.add(gate, middle[0])
        indices = [0, 2, 4]
        state = np.ones(3) / np.sqrt(3)

    dim = len(indices)
    rng = np.random.default_rng(27)
    shape = (4 * dim, dim)
    isometry, _ = np.linalg.qr(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    kraus = tuple(np.split(isometry, 4))
    channel_map = default_matrix_implementation_map()
    channel_map.add(JointNoise, lambda channel, *, targets: kraus)
    noise = NoiseModel()
    noise.add(JointNoise(), operation=gate)
    backend = Simulator(
        "DM", runtime="numpy", noise=noise, implementation_map=channel_map
    )

    rho = np.outer(state, state)
    expected = np.zeros((12, 12), dtype=complex)
    expected[np.ix_(indices, indices)] = sum(k @ rho @ k.conj().T for k in kraus)
    result = backend.run(program).result().get_density_matrix()
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_transition_relaxation_distinguishes_sequential_and_shared_jumps():
    qreg = fq.QuantumRegister(1, dim=3)
    program = fq.Program([qreg])
    program.add(ops.Shift(2), qreg[0])

    separate = NoiseModel()
    separate.add(
        TransitionRelaxation(p=0.2, coefficients={(2, 0): 1}),
        operation=ops.Shift,
    )
    separate.add(
        TransitionRelaxation(p=0.3, coefficients={(2, 1): 1}),
        operation=ops.Shift,
    )
    separate_state = (
        Simulator(method="DM", runtime="numpy", noise=separate)
        .run(program, result_config={"counts": False, "final_state": True})
        .result()
        .get_density_matrix()
    )
    # The second channel acts on the 0.8 population left by the first.
    assert np.allclose(np.diag(separate_state), [0.2, 0.24, 0.56])
    assert separate_state[0, 1] == pytest.approx(0.0)

    shared = NoiseModel()
    shared.add(
        TransitionRelaxation(p=0.2, coefficients={(2, 0): 1, (2, 1): 1j}),
        operation=ops.Shift,
    )
    shared_state = (
        Simulator(method="DM", runtime="numpy", noise=shared)
        .run(program, result_config={"counts": False, "final_state": True})
        .result()
        .get_density_matrix()
    )
    assert np.allclose(np.diag(shared_state), [0.2, 0.2, 0.6])
    assert shared_state[0, 1] == pytest.approx(-0.2j)


def test_statevector_trajectories_match_density_matrix_statistics():
    p = 0.2
    shots = 4000
    program = _x_program(with_measurement=True)
    counts = (
        Simulator(method="SV", noise=_depolarized_x_model(p))
        .run(program, shots=shots, execution_config={"seed": 7})
        .result()
        .get_counts()
    )

    # X then depolarizing: P(1) = 1 - p/2.
    assert abs(counts.get("1", 0) / shots - (1 - p / 2)) < 0.02


def test_density_matrix_counts_sample_the_noisy_distribution():
    p = 0.2
    shots = 4000
    program = _x_program(with_measurement=True)
    counts = (
        Simulator(method="DM", noise=_depolarized_x_model(p))
        .run(program, shots=shots, execution_config={"seed": 7})
        .result()
        .get_counts()
    )

    assert abs(counts.get("1", 0) / shots - (1 - p / 2)) < 0.02


def test_skipped_conditioned_gate_skips_its_channel():
    # q0 measures 0 deterministically, so the conditioned X (and its noise)
    # must not fire: q1 stays exactly |0><0|.
    noise = _depolarized_x_model(p=0.5)
    program = fq.Program(2, 1)
    program.measure(0, 0)
    program.add(ops.X, 1, condition=(0, 1))
    result = (
        Simulator(method="DM", noise=noise)
        .run(
            program,
            shots=1,
            execution_config={"seed": 5},
            result_config={"final_state": True},
        )
        .result()
    )

    rho = result.get_density_matrix()
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1.0
    assert np.allclose(rho, expected)


def test_taken_conditioned_gate_applies_its_channel():
    # q0 is flipped first, so c reads 1 and the conditioned X on q1 fires,
    # depolarizing q1: rho_q1 = (1-p)|1><1| + p I/2 while q0 stays |1>.
    p = 0.5
    noise = _depolarized_x_model(p)
    program = fq.Program(2, 1)
    program.add(ops.X, 0)
    program.measure(0, 0)
    program.add(ops.X, 1, condition=(0, 1))
    result = (
        Simulator(method="DM", noise=noise)
        .run(
            program,
            shots=1,
            execution_config={"seed": 5},
            result_config={"final_state": True},
        )
        .result()
    )

    rho = result.get_density_matrix()
    # Public q0 is the most-significant digit. q0=1 is fixed while q1 is mixed.
    expected = np.zeros((4, 4), dtype=complex)
    expected[2, 2] = p / 2  # q0=1, q1=0
    expected[3, 3] = 1 - p / 2  # q0=1, q1=1
    assert np.allclose(rho, expected)


def test_seeded_noisy_runs_are_reproducible():
    backend = Simulator(method="SV", noise=_depolarized_x_model())
    program = _x_program(with_measurement=True)
    first = (
        backend.run(program, shots=64, execution_config={"seed": 11})
        .result()
        .get_counts()
    )
    second = (
        backend.run(program, shots=64, execution_config={"seed": 11})
        .result()
        .get_counts()
    )

    assert first == second


def test_threaded_compiled_shots_match_serial_with_channels():
    pytest.importorskip("numba")
    from fatqat.simulator._engine.engines import numba_engine as nb

    if nb._MAX_THREADS < 2:
        pytest.skip("Numba exposes no parallel thread capacity")
    noise = _depolarized_x_model()
    program = _x_program(with_measurement=True)
    serial = (
        Simulator(method="SV", noise=noise)
        .run(
            program,
            shots=8,
            execution_config={
                "seed": 13,
                "shot_parallelism": "serial",
                "kernel_parallelism": "serial",
            },
        )
        .result()
        .get_counts()
    )
    parallel = (
        Simulator(method="SV", noise=noise)
        .run(
            program,
            shots=8,
            execution_config={
                "seed": 13,
                "shot_parallelism": "threads",
                "kernel_parallelism": "serial",
                "max_workers": 2,
            },
        )
        .result()
        .get_counts()
    )

    assert parallel == serial


# --- validate_noise_model ---


def test_validate_noise_model_accepts_catalog_channels():
    backend = Simulator()
    assert backend.validate_noise_model(_depolarized_x_model()) is None


def test_validate_noise_model_requires_a_noise_model():
    with pytest.raises(BackendValidationError, match="noise_model"):
        Simulator().validate_noise_model(object())


def test_validate_noise_model_rejects_unknown_channel():
    class Leakage(Channel):
        pass

    noise = NoiseModel()
    noise.add(Leakage(), operation=ops.X)
    with pytest.raises(
        BackendValidationError,
        match="Leakage.*no channel implementation",
    ):
        Simulator().validate_noise_model(noise)


def test_validate_noise_model_rejects_rate_mode_damping():
    noise = NoiseModel()
    noise.add(AmplitudeDamping(rate=0.01), operation=ops.X)
    with pytest.raises(
        BackendValidationError,
        match=r"AmplitudeDamping\(rate\).*rate mode",
    ):
        Simulator().validate_noise_model(noise)


def test_matrix_capability_rejects_background_and_thermal_generator_forms():
    background = NoiseModel()
    background.add(PhaseDamping(rate=0.01), targets=0)
    with pytest.raises(
        BackendValidationError,
        match="background.*continuous-time evolution",
    ):
        Simulator().validate_noise_model(background)

    thermal = NoiseModel()
    thermal.add(ThermalRelaxation(t1=60e-6, t2=80e-6), operation=ops.X)
    with pytest.raises(
        BackendValidationError,
        match="ThermalRelaxation.*matrix-family policy",
    ):
        Simulator().validate_noise_model(thermal)


def test_matrix_custom_finite_channels_are_map_driven_not_field_name_driven():
    class CustomFinite(Channel):
        rate = "a finite-channel calibration label, not a generator mode"

    channel_map = default_matrix_implementation_map()
    channel_map.add(
        CustomFinite,
        lambda channel, *, targets: (np.eye(2, dtype=complex),),
    )
    noise = NoiseModel()
    noise.add(CustomFinite(), operation=ops.X)

    assert Simulator(implementation_map=channel_map).validate_noise_model(noise) is None


def test_matrix_rejects_thermal_relaxation_even_with_a_registered_kraus_rule():
    channel_map = default_matrix_implementation_map()
    channel_map.add(
        ThermalRelaxation,
        lambda channel, *, targets: (np.eye(2, dtype=complex),),
    )
    noise = NoiseModel()
    noise.add(ThermalRelaxation(t1=60e-6, t2=80e-6), operation=ops.X)

    with pytest.raises(BackendValidationError) as caught:
        Simulator(implementation_map=channel_map).validate_noise_model(noise)

    message = str(caught.value)
    assert "ThermalRelaxation" in message
    assert "matrix-family policy" in message
    assert "registered channel implementation" in message


def test_matrix_backend_captures_noise_registrations_at_construction():
    source = NoiseModel()
    source.add(Depolarizing(p=0.0), operation=ops.X)
    backend = Simulator(method="DM", noise=source)
    source.add(AmplitudeDamping(p=1.0), operation=ops.X)

    result = backend.run(
        _x_program(), result_config={"counts": False, "final_state": True}
    ).result()
    assert np.allclose(result.get_density_matrix(), np.diag([0.0, 1.0]))


def test_validate_noise_model_distinguishes_probability_and_rate_modes():
    noise = NoiseModel()
    noise.add(AmplitudeDamping(p=0.1), operation=ops.X)
    noise.add(Depolarizing(p=0.1), operation=ops.Y)
    noise.add(
        TransitionRelaxation(rate=0.01, coefficients={(1, 0): 1}),
        operation=ops.H,
    )
    noise.add(Depolarizing(rate=0.01), operation=ops.Z)
    with pytest.raises(BackendValidationError) as caught:
        Simulator().validate_noise_model(noise)

    message = str(caught.value)
    assert "TransitionRelaxation(rate)" in message
    assert "Depolarizing(rate)" in message


@pytest.mark.parametrize(
    "channel", [AmplitudeDamping(rate=0.01), Depolarizing(rate=0.01)]
)
def test_constructor_rejects_rate_mode_channels(channel):
    noise = NoiseModel()
    noise.add(channel, operation=ops.X)
    with pytest.raises(BackendValidationError, match="rate mode"):
        Simulator(noise=noise)


# --- validate_for: run() direct-raise strict selector-identity validation ---


def test_run_rejects_foreign_logical_gate_selector_directly():
    program = _x_program()
    foreign = fq.QuantumRegister(1, name="q")
    noise = NoiseModel()
    noise.add(Depolarizing(p=0.1), operation=ops.X, targets=(foreign[0],))
    backend = Simulator(noise=noise)

    with pytest.raises(BackendValidationError):
        backend.run(program)


def test_run_rejects_unmapped_physical_gate_label_directly():
    # (99,) on a three-subsystem generic-simulator program: not a member of
    # the effective layout's device labels for this run.
    program = fq.Program(3)
    program.add(ops.RZ(0.1), 0)
    noise = NoiseModel()
    noise.add(Depolarizing(p=0.1), operation=ops.X, targets=(99,))
    backend = Simulator(noise=noise)

    with pytest.raises(BackendValidationError):
        backend.run(program)


def test_run_succeeds_when_valid_gate_selector_matches_no_occurrence():
    # Site 15 is legal on the fixed device but is not modeled by this run.
    # The selector validates and produces no numerical term.
    program = fq.Program(3)
    program.add(ops.RZ(0.1), 0)
    noise = NoiseModel()
    noise.add(Depolarizing(p=0.1), operation=ops.Y, targets=(15,))
    backend = SCQubitSimulator(noise=noise)

    result = backend.run(program).result()
    assert result is not None


def test_numba_compiled_multi_shot_plan_matches_numpy_channels():
    # A channel-bearing plan compiles into the multi-shot Numba kernel, which weighs
    # quantum-jump branches from the reduced density matrix while NumPy norms
    # each branch - same distribution, counts agree statistically not bit-wise.
    pytest.importorskip("numba")
    from fatqat.simulator._engine.engines.numba_engine import NumbaSVEngine

    noise = NoiseModel()
    noise.add(Depolarizing(p=0.3), operation=ops.X)
    backend = Simulator(noise=noise)
    program = fq.Program(1, 1)
    program.add(ops.X, 0)
    program.measure(0, 0)
    plan, _facts = backend._lower_program(program)

    # Direct engine execution below supplies an explicit private serial policy.
    shots = 400
    request = _ResultRequest(counts=True, final_state=False)
    counts = {}
    for cls in (NumpySVEngine, NumbaSVEngine):
        simulator = cls()
        start = np.array([0, 1], dtype=complex)
        untouched = start.copy()
        context = _RunContext(
            request=request,
            system_dims=(2,),
            n_clbits=1,
            shots=shots,
            seed=7,
        )
        execution_path = _select_execution_path(
            plan,
            quantum_capabilities=simulator.capabilities.quantum,
            initial_state=EvolutionState(quantum=start),
        )
        policy = _ExecutionPolicy(
            execution_path=execution_path,
            shot_strategy="serial",
            kernel_strategy="serial",
            worker_limit=1,
            fusion=False,
            workflow="numba_trajectories" if cls is NumbaSVEngine else "python",
        )
        payload = simulator.prepare_payload(
            tuple(plan),
            system_dims=context.system_dims,
            n_clbits=context.n_clbits,
            policy=policy,
        )
        raw = simulator.execute_payload(
            context,
            payload,
            policy,
            initial_state=EvolutionState(quantum=start),
        )
        assert raw.state is None
        assert np.array_equal(start, untouched)
        if cls is NumbaSVEngine:
            with pytest.raises(RuntimeError, match="initialized"):
                simulator.export_state()
        counts[cls.__name__] = dict(
            zip(
                (tuple(key) for key in raw.outcome_keys.tolist()),
                raw.outcome_counts.tolist(),
            )
        )
    tv = _total_variation(counts["NumpySVEngine"], counts["NumbaSVEngine"], shots)
    assert tv < 0.05


def test_numba_compiled_multi_shot_matches_numpy_on_a_qudit_dynamic_plan():
    # Every compiled step kind at once on a qutrit register: two channels on one
    # occurrence, a feedforward gate, a reset, two measurements. Draw order must
    # stay aligned with NumPy; counts agree statistically, not bit-for-bit.
    pytest.importorskip("numba")

    def counts_for(runtime):
        noise = NoiseModel()
        noise.add(
            TransitionRelaxation(p=0.2, coefficients={(1, 0): 1, (2, 1): 1}),
            operation=ops.Shift,
        )
        noise.add(PhaseDamping(p=0.15), operation=ops.Shift)
        qreg = fq.QuantumRegister(2, dim=3)
        creg = fq.ClassicalRegister(2, dim=3)
        program = fq.Program([qreg], [creg])
        program.add(ops.Shift(1), qreg[0])
        program.measure(qreg[0], creg[0])
        program.add(ops.Shift(1), qreg[1], condition=(creg[0], 1))
        program.add(ops.Reset, qreg[0])
        program.measure(qreg[1], creg[1])
        backend = Simulator(method="SV", runtime=runtime, noise=noise)
        job = backend.run(program, shots=400, execution_config={"seed": 11})
        return job.result().get_counts()

    assert _total_variation(counts_for("numba"), counts_for("numpy"), 400) < 0.05


def test_reduced_diagonal_matches_the_full_reduced_density_matrix():
    # The marginal the diagonal weighing reads must be the diagonal of what
    # the general path builds, for any target tuple and mix of dimensions.
    pytest.importorskip("numba")
    from fatqat.simulator._engine.engines.numba_engine import NumbaSVEngine
    from fatqat.simulator._engine.numerics.numba_kernels._channel import (
        _reduced_density,
        _reduced_diagonal,
    )

    dims = (2, 3, 2)
    size = 12
    rng = np.random.default_rng(5)
    state = rng.normal(size=size) + 1j * rng.normal(size=size)
    state /= np.linalg.norm(state)

    engine = NumbaSVEngine()
    engine.initialize(dims, 0)
    for targets in ((0,), (1,), (0, 2), (2, 1)):
        offsets, comp_strides, comp_dims, _, _ = engine._build_apply_layout(targets)
        cosets = size // offsets.shape[0]
        full = _reduced_density(state, offsets, comp_strides, comp_dims, cosets)
        marginal = _reduced_diagonal(state, offsets, comp_strides, comp_dims, cosets)

        assert np.allclose(marginal, np.real(np.diagonal(full)))
        assert np.isclose(marginal.sum(), 1.0)


def test_numba_dm_channel_matches_numpy_on_a_qudit_channel_plan():
    # The DM channel path applies the numba-built super-operator in one pass
    # while NumPy sums per-Kraus sandwiches, so the two agree numerically not
    # bit-for-bit (kernel exactness vs the Kronecker sum: tests/noise/test_nb.py).
    pytest.importorskip("numba")

    noise = NoiseModel()
    noise.add(
        TransitionRelaxation(p=0.2, coefficients={(1, 0): 1, (2, 1): 1}),
        operation=ops.Shift,
    )
    noise.add(PhaseDamping(p=0.4), operation=ops.Shift)
    qreg = fq.QuantumRegister(1, dim=3)

    states = []
    for runtime in ("numpy", "numba"):
        program = fq.Program([qreg])
        program.add(ops.Fourier, qreg[0])
        program.add(ops.Shift(1), qreg[0])
        backend = Simulator(method="DM", runtime=runtime, noise=noise)
        job = backend.run(program, result_config={"counts": False, "final_state": True})
        states.append(job.result().get_density_matrix())

    assert np.allclose(states[0], states[1])


def test_scoped_damping_decays_only_the_selected_cz_slot():
    """Scoped noise must affect its selected qubit, not merely lower correctly."""
    for slot, expected_marginals in ((0, (0.5, 1.0)), (1, (1.0, 0.5))):
        program = fq.Program(2)
        program.add(ops.X, 0)
        program.add(ops.X, 1)
        # CZ changes only the |11> phase, leaving these populations intact.
        program.add(ops.CZ, (0, 1))
        noise = NoiseModel()
        noise.add(
            AmplitudeDamping(p=0.5),
            operation=ops.CZ,
            target_positions=(slot,),
        )

        density_matrix = (
            Simulator(method="DM", noise=noise)
            .run(
                program,
                result_config={"counts": False, "final_state": True},
            )
            .result()
            .get_density_matrix()
        )
        p_q0 = np.real(density_matrix[2, 2] + density_matrix[3, 3])
        p_q1 = np.real(density_matrix[1, 1] + density_matrix[3, 3])
        assert np.allclose((p_q0, p_q1), expected_marginals)


def test_scoped_channel_uses_only_the_qudit_extent_dimension():
    program = fq.Program([fq.QuantumRegister(2, dim=3)])
    program.add(ops.Sum, (0, 1))
    noise = NoiseModel()
    noise.add(PhaseDamping(p=0.1), operation=ops.Sum, target_positions=(1,))

    plan, _ = Simulator(noise=noise)._lower_program(program)
    channel_steps = [step for step in plan if isinstance(step, ApplyChannelStep)]

    assert channel_steps[0].target_indices == (0,)
    assert all(kraus.shape == (3, 3) for kraus in channel_steps[0].kraus_ops)


def test_multi_slot_extent_has_joint_kraus_dimension():
    program = fq.Program(3)
    program.add(ops.CCX, (0, 1, 2))
    noise = NoiseModel()
    noise.add(Depolarizing(p=0.01), operation=ops.CCX, target_positions=(1, 2))

    plan, _ = Simulator(noise=noise)._lower_program(program)
    channel_steps = [step for step in plan if isinstance(step, ApplyChannelStep)]

    assert channel_steps[0].target_indices == (1, 0)
    assert all(kraus.shape == (4, 4) for kraus in channel_steps[0].kraus_ops)


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_numba_single_trajectory_counts_agree_with_state_request(seed):
    program = fq.Program(2, 2)
    program.add(ops.H, 0)
    program.add(ops.CX, (0, 1))
    program.measure(0, 0)
    program.add(ops.X, 1)
    program.measure(1, 1)
    noise = NoiseModel()
    noise.add(Depolarizing(p=0.3), operation=ops.X)
    backend = Simulator("SV", runtime="numba", noise=noise)
    config = {
        "seed": seed,
        "shot_parallelism": "serial",
        "kernel_parallelism": "serial",
    }

    counts = (
        backend.run(
            program, shots=1, execution_config=config, result_config={"counts": True}
        )
        .result()
        .get_counts()
    )
    with_state = backend.run(
        program,
        shots=1,
        execution_config=config,
        result_config={"counts": True, "final_state": True},
    ).result()

    assert counts == with_state.get_counts()
    assert sum(counts.values()) == 1
    assert np.isclose(np.linalg.norm(with_state.get_statevector()), 1.0)
