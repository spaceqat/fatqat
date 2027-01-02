"""Estimator: exact expectation values, result shape, and rejected programs."""

import tracemalloc

import numpy as np
import pytest

import fatqat as fq
import fatqat.operations as ops
import fatqat.simulator._execution_contract as execution_contract
from fatqat.errors import (
    BackendExecutionError,
    BackendValidationError,
    ResultFieldUnavailableError,
    UnsupportedOperationError,
)
from fatqat.implementation import MatrixImplementationMap
from fatqat.job import Job
from fatqat.observable import Observable, Projector


def _bell(measured=False):
    program = fq.Program(2, 2) if measured else fq.Program(2)
    program.add(ops.H, 0)
    program.add(ops.CX, (0, 1))
    if measured:
        program.measure((0, 1), (0, 1))
    return program


def _estimator(method="SV", noise=None):
    return fq.Estimator(fq.simulator.Simulator(method=method, noise=noise))


def _noise_model():
    noise = fq.NoiseModel()
    noise.add(fq.noise.Depolarizing(p=0.1), operation=ops.CX)
    return noise


class _IntSubclass(int):
    pass


def _parameterized_template():
    features = fq.ParameterVector("features", 2)
    theta = fq.ParameterVector("theta", 2)
    program = fq.Program(2)
    program.add(ops.RX(features[0]), 0)
    program.add(ops.RY(theta[0]), 0)
    program.add(ops.RX(features[1]), 1)
    program.add(ops.RY(theta[1]), 1)
    return program, features, theta


# --- parameter sweeps -------------------------------------------------------


def test_exact_scalar_parameter_sweep_matches_explicit_runs():
    angle = fq.Parameter("angle")
    program = fq.Program(1)
    program.add(ops.RY(angle), 0)
    observable = Observable([("Z", 1.0)])
    values = np.array([0.0, 0.4, 1.1])
    estimator = _estimator()

    swept = estimator.run_sweep(program, observable, {angle: values}).result()
    explicit = [
        estimator.run(program.assign_parameters({angle: value}), observable).result()
        for value in values
    ]

    assert [result.get_expectation() for result in swept] == pytest.approx(
        [result.get_expectation() for result in explicit]
    )
    assert [result.get_standard_error() for result in swept] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    "config",
    [None, {"kernel_parallelism": "threads", "max_workers": 2, "fusion": True}],
    ids=["auto", "threads"],
)
def test_qnn_shaped_vector_sweep_preserves_multi_observable_shape(config):
    if config is not None:
        from fatqat.simulator._engine.engines import numba_engine

        if numba_engine._MAX_THREADS < 2:
            pytest.skip("Numba exposes no parallel thread capacity")

    program, features, theta = _parameterized_template()
    feature_batch = np.array([[0.1, 0.2], [0.4, 0.5], [0.7, 0.8]])
    theta_value = np.array([0.3, 0.6])
    theta_batch = np.broadcast_to(theta_value, (len(feature_batch), len(theta)))
    observables = [
        Observable([("ZI", 1.0), ("XY", -0.5), ("YY", 0.3)]),
        Observable([("II", 0.2)]),
        Observable.from_sparse([("ONE", (1,), 1.0)]),
    ]
    estimator = _estimator()

    swept = estimator.run_sweep(
        program,
        observables,
        {features: feature_batch, theta: theta_batch},
        execution_config=config,
    ).result()
    explicit = [
        estimator.run(
            program.assign_parameters(
                {features: feature_batch[index], theta: theta_batch[index]}
            ),
            observables,
        ).result()
        for index in range(len(feature_batch))
    ]

    assert all(
        result.get_expectation().shape == (len(observables),) for result in swept
    )
    assert all(
        np.allclose(left.get_expectation(), right.get_expectation())
        for left, right in zip(swept, explicit, strict=True)
    )


@pytest.mark.parametrize(
    "noisy, chunk_bytes",
    [(False, None), (False, 1), (True, None)],
    ids=["deterministic", "deterministic-row-chunks", "stochastic"],
)
def test_sampled_sweep_matches_same_seed_repeated_runs(monkeypatch, noisy, chunk_bytes):
    # Noise makes a statevector run stochastic, so every term reruns the plan.
    # A tiny state budget samples deterministic base states one row at a time.
    if chunk_bytes is not None:
        monkeypatch.setattr(execution_contract, "_SWEEP_STATE_BYTES", chunk_bytes)
    angle = fq.Parameter("angle")
    program = fq.Program(1)
    program.add(ops.RY(angle), 0)
    observable = Observable([("X", 1.0)])
    values = np.array([0.2, 0.9])
    noise = None
    if noisy:
        noise = fq.NoiseModel()
        noise.add(fq.noise.Depolarizing(p=0.1), operation=ops.RY)
    estimator = _estimator(noise=noise)
    config = {"seed": 23}
    swept = estimator.run_sweep(
        program,
        observable,
        {angle: values},
        shots=256,
        execution_config=config,
    ).result()
    explicit = [
        estimator.run(
            program.assign_parameters({angle: value}),
            observable,
            shots=256,
            execution_config=config,
        ).result()
        for value in values
    ]

    assert [result.get_expectation() for result in swept] == [
        result.get_expectation() for result in explicit
    ]
    assert [result.get_standard_error() for result in swept] == pytest.approx(
        [result.get_standard_error() for result in explicit]
    )


def test_exact_sweep_keeps_one_evolved_state_at_a_time():
    # Exact values need each row's state only until it is contracted.
    n_qubits, rows = 8, 64
    angles = [fq.Parameter(f"angle{i}") for i in range(n_qubits)]
    program = fq.Program(n_qubits)
    for qubit, angle in enumerate(angles):
        program.add(ops.RY(angle), qubit)
    observable = Observable([("Z" * n_qubits, 1.0)])
    values = {angle: np.linspace(0.0, 1.0, rows) for angle in angles}
    estimator = _estimator("density_matrix")
    estimator.run_sweep(program, observable, values, shots=0).result()

    tracemalloc.start()
    try:
        estimator.run_sweep(program, observable, values, shots=0).result()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    state_bytes = 16 * 4**n_qubits
    assert peak < 8 * state_bytes


@pytest.mark.parametrize(
    "error, fails_job",
    [
        (BackendValidationError("direct backend failure"), False),
        (RuntimeError("stored backend failure"), True),
        (KeyboardInterrupt("backend interrupted"), False),
    ],
    ids=["raised", "failed-job", "interrupt"],
)
def test_estimator_sweep_backend_failure_keeps_the_same_exception(
    monkeypatch, error, fails_job
):
    angle = fq.Parameter("angle")
    program = fq.Program(1)
    program.add(ops.RX(angle), 0)
    observable = Observable([("Z", 1.0)])
    estimator = _estimator()

    def fail(*_args, **_kwargs):
        if fails_job:
            return Job(status="ERROR", error=error)
        raise error

    monkeypatch.setattr(estimator._backend, "_run_expectation", fail)
    with pytest.raises(type(error)) as caught:
        outer = estimator.run_sweep(program, observable, {angle: [0.1, 0.2]})
        assert outer.status == "ERROR"
        outer.result()
    assert caught.value is error


def test_ordinary_estimator_rejects_unbound_without_translating_message():
    angle = fq.Parameter("angle")
    program = fq.Program(1)
    program.add(ops.RX(angle), 0)

    with pytest.raises(
        BackendValidationError,
        match="^program has unbound parameters: angle$",
    ) as caught:
        _estimator().run(program, Observable([("Z", 1.0)]))
    assert "no single final state" not in str(caught.value)


# --- exact values ------------------------------------------------------------


@pytest.mark.parametrize("method, width", [("SV", 17), ("DM", 2)])
def test_asymmetric_observables_use_public_qubit_order_exactly(method, width):
    # The wider statevector lets Numba evaluate terms in parallel.
    program = fq.Program(width)
    program.add(ops.X, 0)
    observables = [
        Observable([("ZI", 1.0)]),
        Observable([("IZ", 1.0)]),
        Observable([("ZI", 0.5), ("IZ", 0.75)]),
    ]

    values = _estimator(method).run(program, observables).result().get_expectation()
    assert values == pytest.approx([-1.0, 1.0, 0.25], abs=1e-12)


def test_sampled_asymmetric_observables_keep_public_target_association():
    program = fq.Program(2)
    program.add(ops.X, 0)
    observables = [Observable([("ZI", 1.0)]), Observable([("IZ", 1.0)])]

    values = (
        _estimator("SV")
        .run(program, observables, shots=64, execution_config={"seed": 7})
        .result()
        .get_expectation()
    )
    assert values == pytest.approx([-1.0, 1.0], abs=1e-12)


@pytest.mark.parametrize(
    "label, expected",
    [("ZZ", 1.0), ("XX", 1.0), ("YY", -1.0), ("ZI", 0.0), ("IZ", 0.0)],
)
@pytest.mark.parametrize("method", ["SV", "DM"])
def test_bell_expectation_values(label, expected, method):
    result = _estimator(method).run(_bell(), Observable([(label, 1.0)])).result()

    assert result.get_expectation() == pytest.approx(expected, abs=1e-12)


def test_initial_state_starts_the_evolution():
    # |01> -> (|01> + |10>) / sqrt(2), on which ZZ is exactly -1.
    program = _bell()
    one = fq.simulator.BasisState({program.quantum_registers[0][1]: 1})

    result = (
        _estimator().run(program, Observable([("ZZ", 1.0)]), initial_state=one).result()
    )

    assert result.get_expectation() == pytest.approx(-1.0, abs=1e-12)


def test_initial_state_is_reused_for_every_sweep_row():
    angle = fq.Parameter("angle")
    program = fq.Program(1)
    program.add(ops.RY(angle), 0)
    one = fq.simulator.BasisState({program.quantum_registers[0][0]: 1})

    results = (
        _estimator()
        .run_sweep(
            program,
            Observable([("Z", 1.0)]),
            {angle: [0.0, np.pi / 2, np.pi]},
            initial_state=one,
        )
        .result()
    )

    assert [result.get_expectation() for result in results] == pytest.approx(
        [-1.0, 0.0, 1.0], abs=1e-12
    )


def test_multi_term_observable_returns_weighted_sum():
    # 1.0*(+1) + 0.5*(+1) + 0.25*(-1)
    observable = Observable([("ZZ", 1.0), ("XX", 0.5), ("YY", 0.25)])

    value = _estimator().run(_bell(), observable).result().get_expectation()
    assert value == pytest.approx(1.25, abs=1e-12)


def test_identity_term_contributes_its_coefficient():
    value = _estimator().run(_bell(), Observable([("II", 2.5)])).result()

    assert value.get_expectation() == pytest.approx(2.5, abs=1e-12)


def test_occupation_via_one_projector():
    # Bell state: each qubit is |1> half the time.
    occupation = Observable.from_sparse([("ONE", (0,), 1.0)])

    value = _estimator().run(_bell(), occupation).result().get_expectation()
    assert value == pytest.approx(0.5, abs=1e-12)


def test_density_matrix_with_noise_stays_exact():
    # Depolarizing(p=0.1) on the CX pulls the ideal +1 down to +0.9 exactly -
    # a density matrix applies the Kraus sum, so no sampling is involved.
    estimator = _estimator("DM", noise=_noise_model())

    value = estimator.run(_bell(), Observable([("ZZ", 1.0)])).result()
    assert value.get_expectation() == pytest.approx(0.9, abs=1e-12)


# --- result shape mirrors input shape ---------------------------------------


def test_single_observable_returns_a_scalar():
    value = _estimator().run(_bell(), Observable([("ZZ", 1.0)])).result()

    assert np.ndim(value.get_expectation()) == 0


def test_sequence_of_observables_returns_an_array():
    observables = [
        Observable([("ZZ", 1.0)]),
        Observable([("XX", 1.0)]),
        Observable([("ZI", 1.0)]),
    ]

    values = _estimator().run(_bell(), observables).result().get_expectation()

    assert values.shape == (3,)
    assert values == pytest.approx([1.0, 1.0, 0.0], abs=1e-12)


def test_run_program_batch_applies_all_observables_to_each_program():
    ground = fq.Program(2)
    observables = [Observable([(label, 1.0)]) for label in ("ZZ", "XX", "ZI")]
    estimator = _estimator()

    results = estimator.run([ground, _bell()], observables).result()
    np.testing.assert_allclose(
        [result.get_expectation() for result in results],
        [[1, 0, 1], [1, 1, 0]],
        atol=1e-12,
    )
    single = estimator.run([ground], observables[0]).result()
    assert isinstance(single, list)
    assert len(single) == 1
    assert np.ndim(single[0].get_expectation()) == 0
    assert single[0].get_expectation() == pytest.approx(1.0)


def test_one_element_sequence_still_returns_an_array():
    values = _estimator().run(_bell(), [Observable([("ZZ", 1.0)])]).result()

    assert values.get_expectation().shape == (1,)


def test_all_observables_share_a_single_evolution():
    # Evaluating K observables must agree with evaluating them one at a time;
    # the shared evolution is an optimization, not a change of answer.
    estimator = _estimator()
    observables = [Observable([("ZZ", 1.0)]), Observable([("XX", 1.0)])]

    together = estimator.run(_bell(), observables).result().get_expectation()
    separately = [
        estimator.run(_bell(), observable).result().get_expectation()
        for observable in observables
    ]
    assert together == pytest.approx(separately, abs=1e-12)


def test_metadata_reports_only_the_matrix_execution_path():
    result = _estimator().run(_bell(), [Observable([("ZZ", 1.0)])]).result()

    assert result.metadata == {
        "backend_name": "Simulator",
        "method": "statevector",
        "runtime": "numba",
        "shots": 0,
    }


# --- rejected programs -------------------------------------------------------


def test_measured_program_rejected():
    with pytest.raises(BackendValidationError, match="collapses"):
        _estimator().run(_bell(measured=True), Observable([("ZZ", 1.0)]))


def test_observable_factors_must_name_program_subsystems():
    with pytest.raises(BackendValidationError, match="names subsystem 2"):
        _estimator().run(_bell(), Observable([("ZZZ", 1.0)]))
    # Unnamed subsystems carry the identity: Z on qubit 0 of a Bell pair.
    shorter = _estimator().run(_bell(), Observable([("Z", 1.0)])).result()
    assert shorter.get_expectation() == pytest.approx(0.0, abs=1e-12)


def test_run_program_batch_checks_shared_observables_before_execution():
    def unexpected_matrix(operation, targets):
        pytest.fail("the first program ran before the second was validated")

    rules = MatrixImplementationMap()
    rules.add(ops.H, unexpected_matrix)
    estimator = fq.Estimator(fq.simulator.Simulator(implementation_map=rules))
    first = fq.Program(2)
    first.add(ops.H, 0)
    with pytest.raises(BackendValidationError, match="names subsystem 1"):
        estimator.run([first, fq.Program(1)], Observable([("ZZ", 1.0)]))


def test_factors_are_checked_against_subsystem_dimensions():
    program = fq.Program([fq.QuantumRegister(1, dim=3)])
    with pytest.raises(BackendValidationError, match="qubits only"):
        _estimator().run(program, Observable([("Z", 1.0)]))
    with pytest.raises(BackendValidationError, match="needs dim > 3"):
        _estimator().run(program, Observable.from_sparse([(Projector(3), (0,), 1.0)]))
    with pytest.raises(BackendValidationError, match="needs dim > 2"):
        _estimator("DM").run(
            _bell(), Observable.from_sparse([(Projector(2), (0,), 1.0)]), shots=8
        )


def test_noisy_statevector_exact_request_is_rejected():
    estimator = _estimator("SV", noise=_noise_model())

    with pytest.raises(UnsupportedOperationError, match="exact statevector"):
        estimator.run(_bell(), Observable([("ZZ", 1.0)]))


def test_noisy_statevector_sampling_uses_native_trajectories():
    observable = Observable([("ZZ", 1.0)])
    sampled = (
        _estimator("SV", noise=_noise_model())
        .run(_bell(), observable, shots=4_000, execution_config={"seed": 17})
        .result()
    )
    exact = _estimator("DM", noise=_noise_model()).run(_bell(), observable).result()

    assert sampled.get_expectation() == pytest.approx(
        exact.get_expectation(), abs=5 * sampled.get_standard_error()
    )


def test_statevector_reset_exact_request_is_rejected():
    program = fq.Program(1)
    program.add(ops.H, 0)
    program.add(ops.Reset, 0)

    with pytest.raises(UnsupportedOperationError, match="exact statevector"):
        _estimator("SV").run(program, Observable([("Z", 1.0)]))


def test_statevector_reset_sampling_uses_native_trajectories():
    program = fq.Program(1)
    program.add(ops.H, 0)
    program.add(ops.Reset, 0)

    result = (
        _estimator("SV")
        .run(
            program,
            Observable([("Z", 1.0)]),
            shots=64,
            execution_config={"seed": 9},
        )
        .result()
    )

    assert result.get_expectation() == 1.0
    assert result.get_standard_error() == 0.0


def test_noise_that_never_fires_is_accepted():
    # The channel is registered on a gate the program never uses, so no channel
    # reaches the lowered plan and the run stays deterministic. Judging this
    # from the noise model alone would reject a perfectly well-defined value;
    # the backend knows what actually landed in *this* program.
    noise = fq.NoiseModel()
    noise.add(fq.noise.Depolarizing(p=0.1), operation=ops.Swap)

    value = (
        _estimator("SV", noise=noise)
        .run(_bell(), Observable([("ZZ", 1.0)]))
        .result()
        .get_expectation()
    )
    assert value == pytest.approx(1.0, abs=1e-12)


def test_density_matrix_reset_is_accepted():
    # A density-matrix reset is the deterministic partial-trace channel, so the
    # final state - and the expectation value - stay well defined.
    program = fq.Program(2)
    program.add(ops.H, 0)
    program.add(ops.Reset, 0)

    value = _estimator("DM").run(program, Observable([("ZI", 1.0)])).result()
    assert value.get_expectation() == pytest.approx(1.0, abs=1e-12)


def test_empty_observable_sequence_rejected():
    with pytest.raises(BackendValidationError, match="no observables"):
        _estimator().run(_bell(), [])


def test_non_observable_input_rejected():
    with pytest.raises(TypeError, match="Observable"):
        _estimator().run(_bell(), ["ZZ"])


@pytest.mark.parametrize("shots", [-1, True, np.int64(1), _IntSubclass(1), 1.5])
def test_invalid_shots_rejected(shots):
    with pytest.raises(BackendValidationError, match="shots must be"):
        _estimator().run(_bell(), Observable([("ZZ", 1.0)]), shots=shots)


def test_execution_config_must_be_a_dict_or_none():
    with pytest.raises(TypeError, match="dict or None"):
        _estimator().run(
            _bell(),
            Observable([("ZZ", 1.0)]),
            execution_config=[("seed", 1)],
        )


def test_expectation_absent_from_a_plain_backend_run():
    result = (
        fq.simulator.Simulator(method="SV")
        .run(_bell(), result_config={"counts": False, "final_state": True})
        .result()
    )

    with pytest.raises(ResultFieldUnavailableError, match="Estimator"):
        result.get_expectation()
    with pytest.raises(ResultFieldUnavailableError, match="Estimator"):
        result.get_standard_error()


# --- sampling ----------------------------------------------------------------


def _sampling_program(num_qubits=3):
    program = fq.Program(num_qubits)
    for qubit in range(num_qubits):
        program.add(ops.RY(0.4 + 0.3 * qubit), qubit)
    for qubit in range(num_qubits - 1):
        program.add(ops.CX, (qubit, qubit + 1))
    return program


def test_exact_run_reports_zero_standard_error():
    result = _estimator().run(_bell(), Observable([("ZZ", 1.0)])).result()

    assert result.get_standard_error() == 0.0
    assert result.get_data("standard_error") == 0.0
    assert result.available_data == frozenset({"expectation", "standard_error"})


@pytest.mark.parametrize("method", ["SV", "DM"])
def test_sampled_value_converges_to_the_exact_one(method):
    # 200_000 shots put the standard error near 2e-3, so a 5-sigma window is
    # tight enough to catch a wrong distribution and loose enough not to flake.
    program = _sampling_program()
    observable = Observable([("ZZZ", 1.0), ("XXI", 0.5), ("IYY", -0.75)])
    estimator = _estimator(method)

    exact = estimator.run(program, observable).result().get_expectation()
    sampled = estimator.run(
        program, observable, shots=200_000, execution_config={"seed": 11}
    ).result()

    assert sampled.get_expectation() == pytest.approx(
        exact, abs=5 * sampled.get_standard_error()
    )


def test_projector_term_sampling_converges():
    # Eigenvalues {0, 1} rather than {+1, -1}: the outcome distribution needs
    # the term's second moment, so a Pauli-only sampler would be biased here.
    program = _sampling_program()
    observable = Observable.from_sparse(
        [("ONE", (0,), 1.0), (["ONE", "Z"], (1, 2), 0.5)]
    )
    estimator = _estimator()

    exact = estimator.run(program, observable).result().get_expectation()
    sampled = estimator.run(
        program, observable, shots=200_000, execution_config={"seed": 5}
    ).result()

    assert sampled.get_expectation() == pytest.approx(
        exact, abs=5 * sampled.get_standard_error()
    )


def test_standard_error_shrinks_as_one_over_sqrt_shots():
    program = _sampling_program()
    observable = Observable([("XXI", 1.0)])
    estimator = _estimator()

    few = estimator.run(program, observable, shots=1_000).result().get_standard_error()
    many = (
        estimator.run(program, observable, shots=100_000).result().get_standard_error()
    )

    assert few / many == pytest.approx(10.0, rel=0.15)


def test_deterministic_term_has_no_spread():
    # <ZZ> = 1 exactly on a Bell state, so every shot returns +1: a sampled
    # run must reproduce the exact value with zero error, not jitter near it.
    result = (
        _estimator()
        .run(
            _bell(), Observable([("ZZ", 1.0)]), shots=100, execution_config={"seed": 3}
        )
        .result()
    )

    assert result.get_expectation() == pytest.approx(1.0, abs=1e-12)
    # The variance lands on the rounding floor rather than exactly 0, and the
    # standard error takes its square root, so ~1e-17 of residue shows up as ~1e-9.
    assert result.get_standard_error() == pytest.approx(0.0, abs=1e-8)


def test_sampling_is_reproducible_under_a_seed():
    program = _sampling_program()
    observable = Observable([("ZZZ", 1.0), ("XXI", 0.5)])
    estimator = _estimator()

    def sample(seed):
        return (
            estimator.run(
                program, observable, shots=500, execution_config={"seed": seed}
            )
            .result()
            .get_expectation()
        )

    assert sample(2) == sample(2)
    assert sample(2) != sample(7)


def test_sampled_sequence_returns_arrays_for_both_fields():
    observables = [Observable([("ZZ", 1.0)]), Observable([("XX", 1.0)])]

    result = (
        _estimator()
        .run(_bell(), observables, shots=1_000, execution_config={"seed": 1})
        .result()
    )

    assert result.get_expectation().shape == (2,)
    assert result.get_standard_error().shape == (2,)


def test_one_shot_sequence_reports_uncertainty_only_for_sampled_terms():
    observables = [Observable([("II", 2.0)]), Observable([("ZI", 1.0)])]

    result = (
        _estimator()
        .run(_bell(), observables, shots=1, execution_config={"seed": 1})
        .result()
    )

    assert result.get_standard_error()[0] == 0.0
    assert np.isnan(result.get_standard_error()[1])


def test_sampling_works_with_a_noisy_density_matrix():
    program = _sampling_program()
    observable = Observable([("ZZZ", 1.0)])
    estimator = _estimator("DM", noise=_noise_model())

    exact = estimator.run(program, observable).result().get_expectation()
    sampled = estimator.run(
        program, observable, shots=200_000, execution_config={"seed": 4}
    ).result()

    assert sampled.get_expectation() == pytest.approx(
        exact, abs=5 * sampled.get_standard_error()
    )


def test_sampled_metadata_records_the_shot_count():
    result = _estimator().run(_bell(), Observable([("ZZ", 1.0)]), shots=512).result()

    assert result.metadata["shots"] == 512


# --- backend expectation contract -------------------------------------------


@pytest.mark.parametrize("method", ["unitary", "superop"])
def test_operator_backend_rejected_at_request_time(method):
    estimator = fq.Estimator(fq.simulator.Simulator(method=method))

    with pytest.raises(UnsupportedOperationError, match="operator"):
        estimator.run(_bell(), Observable([("ZZ", 1.0)]))


@pytest.mark.parametrize("method", ["SV", "DM", "statevector", "density_matrix"])
def test_state_backends_still_accepted(method):
    assert fq.Estimator(fq.simulator.Simulator(method=method)) is not None


def test_backend_without_expectation_hook_is_rejected_at_construction():
    class _Bare:
        pass

    with pytest.raises(BackendValidationError, match="callable.*hook"):
        fq.Estimator(_Bare())


def test_synchronous_backend_capability_error_propagates_unchanged():
    error = UnsupportedOperationError("unsupported expectation capability")

    class _RejectingBackend:
        def _run_expectation(self, *_args, **_kwargs):
            raise error

    with pytest.raises(UnsupportedOperationError) as caught:
        fq.Estimator(_RejectingBackend()).run(_bell(), Observable([("ZZ", 1.0)]))

    assert caught.value is error


def test_failed_backend_job_keeps_the_same_exception_object():
    error = BackendExecutionError("stored backend failure")

    class _FailedBackend:
        def _run_expectation(self, *_args, **_kwargs):
            return Job(status="ERROR", error=error)

    job = fq.Estimator(_FailedBackend()).run(_bell(), Observable([("ZZ", 1.0)]))

    assert job.status == "ERROR"
    with pytest.raises(BackendExecutionError) as caught:
        job.result()
    assert caught.value is error


def test_unrelated_validation_errors_are_not_rewrapped():
    class Unknown(ops.Operation):
        name = "Unknown"
        num_subsystems = 1

    program = fq.Program(1)
    program.add(Unknown(), 0)

    with pytest.raises(UnsupportedOperationError) as caught:
        _estimator().run(program, Observable([("Z", 1.0)]))
    assert "no single final state" not in str(caught.value)


def test_bad_execution_config_error_is_not_rewrapped():
    program = fq.Program(1)
    program.add(ops.H, 0)

    with pytest.raises(BackendValidationError) as caught:
        _estimator().run(
            program,
            Observable([("Z", 1.0)]),
            execution_config={"no_such_option": True},
        )
    assert "no single final state" not in str(caught.value)
