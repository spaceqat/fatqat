"""Internal three-level atom backend ownership and execution coverage."""

from copy import deepcopy
import inspect
from typing import get_type_hints
import warnings

import numpy as np
import pytest

import fatqat as fq
import fatqat.operations as ops
from fatqat._pulse_values import PulseControl
from fatqat.emulator._atom_3level import (
    Atom3LevelEmulator,
    Atom3LevelModel,
)
from fatqat.emulator._atom_3level.realization import (
    _default_atom_3level_gate_implementation_map,
)
from fatqat.emulator._core.backend import _PulseBackend
from fatqat.errors import (
    BackendExecutionError,
    BackendValidationError,
    UnsupportedOperationError,
)
from fatqat.job import Job
from fatqat.noise import (
    AmplitudeDamping,
    Depolarizing,
    NoiseModel,
    PhaseDamping,
    ThermalRelaxation,
)
from fatqat.registers import RegisterRef
from fatqat.emulator import SampledWaveform


def _backend(
    atom_3level_model,
    atom_3level_calibration,
    *,
    noise=None,
    rows=1,
    cols=2,
    spacing=2.0,
    method="density_matrix",
):
    return Atom3LevelEmulator(
        atom_3level_model,
        arrangement=fq.emulator.AtomArrangement.rectangular(rows, cols, spacing),
        method=method,
        noise=noise,
    )


def test_atom_3level_private_module_identity_and_backend_ownership(
    atom_3level_model, atom_3level_calibration
):
    assert Atom3LevelEmulator.__module__ == "fatqat.emulator._atom_3level.backend"
    arrangement = fq.emulator.AtomArrangement.rectangular(1, 2, 2.0)
    backend = Atom3LevelEmulator(atom_3level_model, arrangement=arrangement)
    assert backend.model is atom_3level_model
    assert backend.arrangement is arrangement
    assert type(backend).__bases__ == (_PulseBackend,)
    assert not hasattr(backend, "_dele" + "gate")
    assert not any(
        name in type(backend).__dict__
        for name in ("run", "propagator", "_prepare_program", "_execute")
    )
    for name, value in (
        ("model", atom_3level_model),
        ("arrangement", arrangement),
    ):
        with pytest.raises(AttributeError):
            setattr(backend, name, value)
    assert not hasattr(backend, "noise")
    for keyword in (
        "coordinates",
        "runtime",
        "adapter",
    ):
        with pytest.raises(TypeError, match=keyword):
            Atom3LevelEmulator(
                atom_3level_model,
                arrangement=arrangement,
                **{keyword: object()},
            )
    assert not hasattr(fq.emulator, "_prepare_atom_3level_runtime")
    assert not hasattr(fq.emulator, "_Atom3LevelQutipAdapter")


def test_atom_3level_constructor_has_the_internal_family_contract():
    parameters = inspect.signature(Atom3LevelEmulator).parameters
    assert tuple(parameters) == (
        "model",
        "arrangement",
        "method",
        "noise",
        "gate_implementation_map",
    )
    assert parameters["model"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert parameters["arrangement"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["arrangement"].default is inspect.Parameter.empty
    assert parameters["method"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["method"].default == "statevector"
    assert parameters["noise"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["noise"].default is None
    assert parameters["gate_implementation_map"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["gate_implementation_map"].default is None
    assert issubclass(Atom3LevelEmulator, _PulseBackend)


def test_atom_3level_execution_methods_keep_the_shared_forwarding_contract():
    run = inspect.signature(Atom3LevelEmulator.run).parameters
    assert tuple(run) == (
        "self",
        "program",
        "shots",
        "resource_layout",
        "execution_config",
        "result_config",
        "simulation_config",
    )
    assert run["program"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert all(
        run[name].kind is inspect.Parameter.KEYWORD_ONLY
        for name in (
            "shots",
            "resource_layout",
            "execution_config",
            "result_config",
            "simulation_config",
        )
    )
    assert run["shots"].default == 1024
    assert run["resource_layout"].default is None
    assert run["execution_config"].default is None
    assert run["result_config"].default is None
    assert run["simulation_config"].default is None
    assert get_type_hints(Atom3LevelEmulator.run)["return"] == (
        Job[fq.Result] | Job[list[fq.Result]]
    )
    assert not hasattr(Atom3LevelEmulator, "propagator")
    assert not hasattr(Atom3LevelEmulator, "apply_final_frame")


def test_atom_3level_constructor_rejects_removed_lindblad_keyword(
    atom_3level_model,
):
    arrangement = fq.emulator.AtomArrangement.chain(2, spacing=6.0)
    with pytest.raises(TypeError, match="lindblad_implementation_map"):
        Atom3LevelEmulator(
            atom_3level_model,
            arrangement=arrangement,
            lindblad_implementation_map=object(),
        )


def test_atom_3level_backend_lowers_model_factory_direct_control(
    atom_3level_model, atom_3level_calibration
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    program = fq.Program(2)
    operation = ops.PulseOperation(
        1.0,
        (
            PulseControl(
                atom_3level_model.control.raman(0),
                SampledWaveform((0.0, 1.0), (0.0, 0.1j)),
            ),
        ),
    )
    program.add(operation)

    (block,) = backend._prepare_program(program).plan
    assert block.controls == operation.controls
    assert block.target_indices == (0,)


def test_atom3_coherent_statevector_is_flat_and_full_physical(
    atom_3level_model,
):
    backend = Atom3LevelEmulator(
        atom_3level_model,
        arrangement=fq.emulator.AtomArrangement.rectangular(1, 2, 2.0),
        method="statevector",
    )
    program = fq.Program(2)
    program.add(ops.RX(np.pi / 2), 0)

    result = backend.run(program).result()
    state = result.get_statevector().full().ravel()

    assert result.available_data == frozenset({"statevector"})
    assert state.shape == (9,)
    assert np.linalg.norm(state) == pytest.approx(1.0)
    assert abs(state[0]) < 0.999


def test_atom3_views_and_broadcast_match_the_loop_over_single_gates(
    atom_3level_model,
):
    backend = Atom3LevelEmulator(
        atom_3level_model,
        arrangement=fq.emulator.AtomArrangement.rectangular(1, 2, 2.0),
        method="statevector",
    )
    atoms = fq.QuantumRegister(2, name="atoms")
    grouped = fq.Program([atoms])
    grouped.add(ops.RZ(0.3), atoms[[0, 1]])
    grouped.add(fq.broadcast(ops.RX, [0.7, 0.2]), atoms[[1, 0]])
    loop = fq.Program([atoms])
    loop.add(ops.RZ(0.3), atoms[0])
    loop.add(ops.RZ(0.3), atoms[1])
    loop.add(ops.RX(0.7), atoms[1])
    loop.add(ops.RX(0.2), atoms[0])

    def state(program):
        return backend.run(program).result().get_statevector().full()

    assert np.allclose(state(grouped), state(loop), atol=1e-12)


def test_atom_3level_result_shot_validation_preserves_exact_messages(
    atom_3level_model, atom_3level_calibration
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    program = fq.Program(2, 1)
    program.measure(0, 0)

    with pytest.raises(BackendValidationError) as exc:
        backend.run(program, shots=1.5)
    assert str(exc.value) == (
        "shots must be an int when requested results depend on it"
    )

    with pytest.raises(BackendValidationError) as exc:
        backend.run(program, shots=2, result_config={"final_state": True})
    assert str(exc.value) == (
        "density_matrix with physical measurement sampling is only supported "
        "for shots == 1"
    )


def test_atom_3level_measurement_keeps_the_qutrit_to_bit_digit_map(
    atom_3level_model, atom_3level_calibration
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    program = fq.Program(2, 1)
    program.measure(0, 0)

    plan = backend._prepare_program(program).plan

    assert plan[0].reported_digit_maps == ((0, 1, 1),)


def test_atom_3level_default_map_does_not_bind_calibration_to_model_identity(
    atom_3level_model,
    atom_3level_calibration,
    atom_3level_model_document,
):
    same_identity = deepcopy(atom_3level_model_document)
    same_identity["parameters"]["c6"] *= -1
    declared_same = Atom3LevelModel.from_document(same_identity)
    assert _backend(declared_same, atom_3level_calibration).model is declared_same

    changed_identity = deepcopy(atom_3level_model_document)
    changed_identity["model"]["revision"] = "new-revision"
    changed_model = Atom3LevelModel.from_document(changed_identity)
    assert _backend(changed_model, atom_3level_calibration).model is changed_model


def test_atom_3level_supplied_map_is_type_checked_copied_and_empty_is_explicit(
    atom_3level_model, atom_3level_calibration
):
    arrangement = fq.emulator.AtomArrangement.rectangular(1, 2, 2.0)
    with pytest.raises(BackendValidationError, match="PulseImplementationMap"):
        Atom3LevelEmulator(
            atom_3level_model,
            arrangement=arrangement,
            gate_implementation_map=object(),
        )
    supplied = _default_atom_3level_gate_implementation_map(
        model=atom_3level_model, calibration=atom_3level_calibration
    )
    backend = Atom3LevelEmulator(
        atom_3level_model,
        arrangement=arrangement,
        method="unitary",
        gate_implementation_map=supplied,
    )
    assert backend._gate_implementation_map is not supplied
    supplied.remove(ops.RX)
    program = fq.Program(2)
    program.add(ops.RX(0.2), 0)
    assert backend.run(program).result().get_unitary().full().shape == (9, 9)

    empty = fq.emulator.PulseImplementationMap()
    direct_only = Atom3LevelEmulator(
        atom_3level_model,
        arrangement=arrangement,
        method="unitary",
        gate_implementation_map=empty,
    )
    with pytest.raises(UnsupportedOperationError, match="RX is not supported"):
        direct_only.run(program)


def test_compiled_map_transfers_while_target_c6_and_geometry_control_evolution(
    atom_3level_model,
    atom_3level_calibration,
    atom_3level_model_document,
):
    compiled = _default_atom_3level_gate_implementation_map(
        model=atom_3level_model, calibration=atom_3level_calibration
    )
    changed_document = deepcopy(atom_3level_model_document)
    changed_document["model"]["revision"] = "finer-target"
    changed_document["parameters"]["c6"] *= -1
    changed_model = Atom3LevelModel.from_document(changed_document)
    source_target = Atom3LevelEmulator(
        atom_3level_model,
        arrangement=fq.emulator.AtomArrangement.rectangular(1, 2, 2.0),
        method="unitary",
        gate_implementation_map=compiled,
    )
    changed_target = Atom3LevelEmulator(
        changed_model,
        arrangement=fq.emulator.AtomArrangement.rectangular(1, 2, 3.0),
        method="unitary",
        gate_implementation_map=compiled,
    )
    program = fq.Program(2)
    program.add(ops.CZ, (0, 1))
    source_plan = source_target._prepare_program(program).plan
    changed_plan = changed_target._prepare_program(program).plan
    for first, second in zip(
        source_plan[0].controls, changed_plan[0].controls, strict=True
    ):
        assert first.channel == second.channel
        assert np.array_equal(first.waveform.values, second.waveform.values)
    assert not np.allclose(
        source_target.run(program).result().get_unitary().full(),
        changed_target.run(program).result().get_unitary().full(),
    )


def test_custom_map_uses_only_public_atom_structural_authoring_values(
    atom_3level_model,
):
    implementation_map = fq.emulator.PulseImplementationMap()

    def custom_x(_operation, *, device_operands):
        (site,) = device_operands
        waveform = SampledWaveform((0.0, 0.2), (0.1, 0.1))
        return fq.emulator.PulseDefinition(
            0.2,
            (
                PulseControl(atom_3level_model.control.raman(site), waveform),
                PulseControl(atom_3level_model.control.rydberg(site), waveform),
            ),
            (fq.emulator.PhaseShift(atom_3level_model.frame(site), 0.1),),
        )

    implementation_map.add(ops.X, custom_x)
    backend = Atom3LevelEmulator(
        atom_3level_model,
        arrangement=fq.emulator.AtomArrangement.rectangular(1, 1, 2.0),
        gate_implementation_map=implementation_map,
    )
    program = fq.Program(1)
    program.add(ops.X, 0)
    (block,) = backend._prepare_program(program).plan
    assert len(block.controls) == 2
    assert block.control_bindings[0].engine_indices == (0,)
    assert block.control_bindings[0].engine_indices == (0,)


def test_atom_3level_noise_is_retained_validated_and_binary(
    atom_3level_model, atom_3level_calibration
):
    empty = NoiseModel()
    backend = _backend(atom_3level_model, atom_3level_calibration, noise=empty)
    assert backend._noise_model is not empty
    assert backend._noise_model._noise_sources() == ()
    assert backend.validate_noise_model(empty) is None
    readout = _readout(np.array([[0.9, 0.1], [0.1, 0.9]]))
    assert backend.validate_noise_model(readout) is None

    for channel in (
        ThermalRelaxation(t1=5.0, t2=4.0),
        AmplitudeDamping(p=0.1),
        PhaseDamping(p=0.1),
        Depolarizing(p=0.1),
    ):
        rejected = NoiseModel()
        rejected.add(channel, operation=ops.X)
        with pytest.raises(BackendValidationError, match=type(channel).__name__):
            _backend(atom_3level_model, atom_3level_calibration, noise=rejected)

    empty.add(PhaseDamping(rate=0.1), operation=ops.X)
    with pytest.raises(BackendValidationError, match="PhaseDamping"):
        backend.validate_noise_model(empty)
    driven = fq.Program(2)
    driven.add(ops.RX(0.1), 0)
    backend.run(driven).result()
    _backend(
        atom_3level_model,
        atom_3level_calibration,
        method="unitary",
    ).run(driven).result().get_unitary().full()

    with pytest.raises(BackendValidationError, match="2 x 2"):
        _backend(atom_3level_model, atom_3level_calibration, noise=_readout(np.eye(3)))


def _readout(matrix):
    model = NoiseModel()
    model.add(fq.noise.ReadoutConfusion(matrix))
    return model


def _capture_adapter_bindings(monkeypatch):
    from fatqat.emulator._atom_3level import qutip_adapter as atom_3level_qutip_adapter

    captured = []
    actual = atom_3level_qutip_adapter._Atom3LevelQutipAdapter

    def capture(target, **kwargs):
        captured.append((target, kwargs["engine_allocation"]))
        return actual(target, **kwargs)

    monkeypatch.setattr(atom_3level_qutip_adapter, "_Atom3LevelQutipAdapter", capture)
    return captured


def test_atom_3level_binding_is_exact_row_major_all_occupied_for_run_and_unitary(
    atom_3level_model, atom_3level_calibration, monkeypatch
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    unitary_backend = _backend(
        atom_3level_model, atom_3level_calibration, method="unitary"
    )
    captured = _capture_adapter_bindings(monkeypatch)
    run_program = fq.Program(2)
    run_program.add(ops.RZ(0.2), 0)
    backend.run(
        run_program, result_config={"counts": False, "final_state": True}
    ).result()
    propagate_program = fq.Program(2)
    propagate_program.add(ops.RZ(0.3), 1)
    unitary_backend.run(propagate_program).result().get_unitary().full()
    assert len(captured) == 2
    for target, allocation in captured:
        assert target in (backend._target, unitary_backend._target)
        assert allocation.device_operands == (0, 1)
        assert allocation.system_dims == (3, 3)
        assert tuple(
            interaction.distance_um for interaction in target.interactions
        ) == (2.0,)


def test_atom_3level_declaration_order_binds_multi_register_nonprefix_refs(
    atom_3level_model, atom_3level_calibration, monkeypatch
):
    left = fq.QuantumRegister(1, name="left")
    right = fq.QuantumRegister(1, name="right")
    program = fq.Program([left, right])
    # The first operation addresses the second declaration, not a prefix.
    program.add(ops.RZ(0.2), right[0])
    backend = _backend(atom_3level_model, atom_3level_calibration, method="unitary")
    captured = _capture_adapter_bindings(monkeypatch)
    propagator = backend.run(program).result().get_unitary().full()
    assert len(captured) == 1
    target, allocation = captured[0]
    assert target is backend._target
    assert allocation.device_operands == (0, 1)
    assert allocation.system_dims == (3, 3)
    assert np.allclose(
        propagator,
        np.kron(np.eye(3), np.diag((1.0, np.exp(0.2j), 1.0))),
    )


def test_atom_3level_exact_binding_dimension_capacity_and_qutrit_result(
    atom_3level_model, atom_3level_calibration
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    with pytest.raises(BackendValidationError, match="exactly"):
        backend.run(fq.Program(1))
    with pytest.raises(BackendValidationError, match="exactly"):
        backend.run(fq.Program(3))
    with pytest.raises(BackendValidationError, match="dimension-two"):
        backend.run(fq.Program([fq.QuantumRegister(2, dim=3)]))
    program = fq.Program(2)
    program.add(ops.RX(np.pi), 0)
    result = backend.run(
        program, result_config={"counts": False, "final_state": True}
    ).result()
    assert result.get_density_matrix().full().shape == (9, 9)


def test_atom_3level_binary_measurement_reset_and_readout_unitary_inert(
    atom_3level_model, atom_3level_calibration
):
    backend = _backend(
        atom_3level_model,
        atom_3level_calibration,
        noise=_readout(np.array([[0.0, 1.0], [1.0, 0.0]])),
    )
    program = fq.Program(2, 1)
    program.add(ops.RX(np.pi), 0)
    program.measure(0, 0)
    program.add(ops.Reset, 0)
    result = backend.run(
        program, shots=1, result_config={"counts": True, "final_state": True}
    ).result()
    assert result.get_counts() == {"0": 1}
    assert result.get_density_matrix().full().shape == (9, 9)
    coherent = fq.Program(2)
    coherent.add(ops.RZ(0.2), 0)
    noisy_unitary = _backend(
        atom_3level_model,
        atom_3level_calibration,
        noise=backend._noise_model,
        method="unitary",
    )
    empty = _backend(atom_3level_model, atom_3level_calibration, method="unitary")
    assert np.allclose(
        noisy_unitary.run(coherent).result().get_unitary().full(),
        empty.run(coherent).result().get_unitary().full(),
    )


@pytest.mark.parametrize(
    ("first", "second", "expected_index"),
    ((0, 0, 0), (0, 1, 1), (1, 0, 3), (1, 1, 4)),
)
def test_atom_3level_all_computational_inputs_remain_physical_qutrit_states(
    atom_3level_model, atom_3level_calibration, first, second, expected_index
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    program = fq.Program(2)
    if first:
        program.add(ops.RX(np.pi), 0)
    if second:
        program.add(ops.RX(np.pi), 1)
    density = (
        backend.run(program, result_config={"counts": False, "final_state": True})
        .result()
        .get_density_matrix()
        .full()
    )
    assert density.shape == (9, 9)
    assert density[expected_index, expected_index].real > 0.9999
    assert np.isclose(np.trace(density), 1.0, atol=1e-8)


def test_atom_3level_superposition_and_final_frame_unitary(
    atom_3level_model, atom_3level_calibration
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    superposition = fq.Program(2)
    superposition.add(ops.RX(np.pi / 2), 0)
    density = (
        backend.run(superposition, result_config={"counts": False, "final_state": True})
        .result()
        .get_density_matrix()
        .full()
    )
    assert density[0, 0].real == pytest.approx(0.5, abs=2e-6)
    assert density[3, 3].real == pytest.approx(0.5, abs=2e-6)
    assert abs(density[0, 3]) > 0.49

    framed = fq.Program(2)
    framed.add(ops.RZ(0.37), 0)
    final = (
        _backend(atom_3level_model, atom_3level_calibration, method="unitary")
        .run(framed)
        .result()
        .get_unitary()
        .full()
    )
    assert not np.allclose(final, np.eye(9))


@pytest.mark.parametrize("case", ("rz", "cz"))
def test_atom_3level_state_methods_match_unitary_terminal_frame(
    atom_3level_model, atom_3level_calibration, case
):
    program = fq.Program(2)
    program.add(ops.RX(np.pi / 2), 0)
    if case == "rz":
        program.add(ops.RZ(0.37), 0)
    else:
        program.add(ops.RX(np.pi / 2), 1)
        program.add(ops.CZ, (0, 1))

    unitary = (
        _backend(atom_3level_model, atom_3level_calibration, method="unitary")
        .run(program)
        .result()
        .get_unitary()
        .full()
    )
    expected_ket = unitary[:, 0]
    expected_density = np.outer(expected_ket, expected_ket.conj())

    statevector = (
        _backend(atom_3level_model, atom_3level_calibration, method="statevector")
        .run(program, result_config={"counts": False, "final_state": True})
        .result()
        .get_statevector()
        .full()
        .ravel()
    )
    density = (
        _backend(atom_3level_model, atom_3level_calibration, method="density_matrix")
        .run(program, result_config={"counts": False, "final_state": True})
        .result()
        .get_density_matrix()
        .full()
    )

    assert np.allclose(statevector, expected_ket, atol=1e-4)
    assert np.allclose(density, expected_density, atol=1e-4)


@pytest.mark.parametrize("count", (1, 2, 3, 4))
def test_atom_3level_sequential_rotations_compose_by_pulse_area(
    atom_3level_model, atom_3level_calibration, count
):
    backend = _backend(
        atom_3level_model,
        atom_3level_calibration,
        method="unitary",
    )
    program = fq.Program(2)
    for _ in range(count):
        program.add(ops.RX(np.pi / 2), 0)

    unitary = backend.run(program).result().get_unitary().full()
    computational = unitary[np.ix_([0, 1, 3, 4], [0, 1, 3, 4])]

    assert np.diag(computational) == pytest.approx(
        np.full(4, np.cos(count * np.pi / 4)),
        abs=2e-5,
    )


def test_atom_3level_measurement_returns_the_physical_single_shot_posterior_before_reset(
    atom_3level_model, atom_3level_calibration
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    program = fq.Program(2, 1)
    program.add(ops.RX(np.pi / 2), 0)
    program.measure(0, 0)
    result = backend.run(
        program,
        shots=1,
        execution_config={"seed": 23},
        result_config={"counts": True, "final_state": True},
    ).result()
    density = result.get_density_matrix().full()
    assert density.shape == (9, 9)
    # Public factor 0 is the most-significant qutrit digit.
    counts = result.get_counts()
    assert counts in ({"0": 1}, {"1": 1})
    outcome = int(next(iter(counts)))
    assert density[3 * outcome, 3 * outcome].real > 0.999999


def test_atom_3level_feedforward_uses_the_reported_binary_bit_and_sampling_is_seeded(
    atom_3level_model, atom_3level_calibration
):
    noise = _readout(np.array([[0.0, 1.0], [1.0, 0.0]]))
    backend = _backend(atom_3level_model, atom_3level_calibration, noise=noise)
    program = fq.Program(2, 1)
    program.add(ops.RX(np.pi), 0)
    program.measure(0, 0)
    # Physical |1> reports as 0 under confusion, so this conditional rotation
    # executes and returns the qutrit to |0>.
    program.add(ops.RX(np.pi), 0, condition=(0, 0))
    first = backend.run(
        program,
        shots=1,
        execution_config={"seed": 17},
        result_config={"counts": True, "final_state": True},
    ).result()
    second = backend.run(
        program,
        shots=1,
        execution_config={"seed": 17},
        result_config={"counts": True, "final_state": True},
    ).result()
    assert first.get_counts() == second.get_counts() == {"0": 1}
    assert first.get_density_matrix().full()[0, 0].real > 0.999


def test_atom_3level_stochastic_measurement_is_seed_reproducible(
    atom_3level_model, atom_3level_calibration
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    program = fq.Program(2, 1)
    program.add(ops.RX(np.pi / 2), 0)
    program.measure(0, 0)
    config = {"counts": True, "final_state": False}
    first = backend.run(
        program, shots=40, execution_config={"seed": 91}, result_config=config
    ).result()
    second = backend.run(
        program, shots=40, execution_config={"seed": 91}, result_config=config
    ).result()
    assert first.get_counts() == second.get_counts()
    assert set(first.get_counts()) == {"0", "1"}


def test_atom_3level_execution_failure_is_an_eager_failed_job_without_solver_surface(
    atom_3level_model, atom_3level_calibration, monkeypatch
):
    backend = _backend(atom_3level_model, atom_3level_calibration)

    def fail(*_args, **_kwargs):
        raise RuntimeError("private adapter failure")

    monkeypatch.setattr(backend, "_create_runner", fail)
    job = backend.run(fq.Program(2))
    with pytest.raises(
        BackendExecutionError, match="Pulse backend execution failed"
    ) as excinfo:
        job.result()
    assert not any(
        token in str(excinfo.value).lower() for token in ("adapter", "solver", "qutip")
    )


def test_atom_3level_result_metadata_keeps_common_runtime_facts(
    atom_3level_model, atom_3level_calibration
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    program = fq.Program(2)
    program.add(ops.RX(0.1), 0)
    result = backend.run(
        program, result_config={"counts": False, "final_state": True}
    ).result()
    assert result.metadata["backend_name"] == "Atom3LevelEmulator"
    assert result.metadata["runtime"] == "qutip"
    assert result.metadata["runtime_details"] == {
        "solver": "mesolve",
        "solver_options": {
            "nsteps": 100000,
            "max_step": pytest.approx(0.1 / (4 * np.pi)),
        },
    }
    assert result.metadata["execution_config"]["schedule_mode"] == "ASAP"
    assert result.metadata["result_config"] == {
        "counts": False,
        "final_state": True,
    }

    def check_public(value, path=()):
        if isinstance(value, RegisterRef):
            assert path == ("state_axes", "register_ref")
            return
        assert isinstance(value, (str, int, float, bool, type(None), tuple, list, dict))
        if isinstance(value, dict):
            for key, child in value.items():
                assert isinstance(key, str)
                assert not any(
                    token in key.lower() for token in ("coordinate", "handle", "engine")
                )
                check_public(child, (*path, key))
        elif isinstance(value, (tuple, list)):
            for child in value:
                check_public(child, path)

    check_public(result.metadata)


def test_atom_3level_load_atoms_is_ordinary_unsupported_operation(
    atom_3level_model, atom_3level_calibration
):
    backend = _backend(atom_3level_model, atom_3level_calibration)
    program = fq.Program(2)
    program.add(ops.Put, (0, 1))
    with pytest.raises(UnsupportedOperationError):
        backend.run(program)


def test_weak_blockade_neither_rejects_nor_emits_the_removed_advisory(
    atom_3level_model, atom_3level_calibration, atom_3level_model_document
):
    pair = fq.Program(2)
    pair.add(ops.CZ, (0, 1))
    weak = _backend(atom_3level_model, atom_3level_calibration, spacing=20.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _backend(
            atom_3level_model,
            atom_3level_calibration,
            spacing=20.0,
            method="unitary",
        ).run(pair).result().get_unitary().full()
        weak.run(pair, shots=1)
    assert not any("V/Omega" in str(warning.message) for warning in caught)

    negative_document = deepcopy(atom_3level_model_document)
    negative_document["parameters"]["c6"] = -atom_3level_model.c6_angular_per_us_um6
    negative_model = Atom3LevelModel.from_document(negative_document)
    negative = _backend(negative_model, atom_3level_calibration, spacing=20.0)
    _backend(
        negative_model,
        atom_3level_calibration,
        spacing=20.0,
        method="unitary",
    ).run(pair).result().get_unitary().full()
    assert negative._target.interactions[0].signed_strength_rad_per_us < 0
    prepared = negative._prepare_program(pair)
    runner = negative._create_runner(
        prepared,
        simulation=negative._execution_config_cls(),
        execution_mode="density_matrix",
        retain_final_state=True,
    )
    assert runner.interaction_drift().full()[8, 8].real < 0
