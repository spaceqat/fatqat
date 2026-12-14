"""Tests the neutral-atom backend: native-gate constraints, dynamic
connectivity, and the Put/loss atom lifecycle.
"""

from dataclasses import replace

import numpy as np
import pytest

from fatqat.simulator._engine._execution_policy import _select_execution_path

import fatqat.operations as ops
from fatqat._backends.steps import ApplyMatrixStep, LossStep, PutStep
from fatqat.simulator import (
    AtomArraySimulator,
    ClassicalState,
    EvolutionState,
    Simulator,
)
from fatqat.errors import BackendValidationError, UnsupportedOperationError
from fatqat.noise import (
    AmplitudeDamping,
    Depolarizing,
    Loss,
    NoiseModel,
    PauliChannel,
    ReadoutConfusion,
)
from fatqat.program import Program
from fatqat.registers import QuantumRegister


def _matrix_steps(plan):
    return [step for step in plan if isinstance(step, ApplyMatrixStep)]


def _two_qubit_matrix_steps(plan):
    return [s for s in _matrix_steps(plan) if len(s.target_indices) == 2]


# --- dimension / binding ------------------------------------------------------


def test_rejects_non_qubit_dimension():
    p = Program([QuantumRegister(4, dim=3)])
    with pytest.raises(BackendValidationError, match="qubit dimensions"):
        AtomArraySimulator()._resolve_resource_layout(p)


def test_public_device_labels_are_separate_from_private_engine_indices():
    p = Program(3)
    backend = AtomArraySimulator()
    ref = p.quantum_registers[0][2]
    resource_layout = backend._resolve_resource_layout(p)
    engine_index_allocation = backend._allocate_engine_indices(p, resource_layout)
    assert engine_index_allocation.engine_index(resource_layout.device_label(ref)) == 0
    assert resource_layout.device_label(ref) == 2


def test_resource_layout_covers_all_scalar_refs():
    atoms = QuantumRegister(4, name="atoms")
    p = Program([atoms])
    resource_layout = AtomArraySimulator()._resolve_resource_layout(p)
    assert {resource_layout.device_label(atoms[i]) for i in range(4)} == {0, 1, 2, 3}


# --- native gate set ----------------------------------------------------------


def test_implementation_map_exposes_four_native_families():
    m = AtomArraySimulator().implementation_map
    assert m.supports(ops.RX) and m.supports(ops.RY) and m.supports(ops.RZ)
    assert m.supports(ops.CZ)
    assert not m.supports(ops.CX)


def test_cz_is_registered_as_a_universal_rule_not_by_edge():
    # Connectivity, not a fixed edge set, gates CZ legality now, so CZ carries a
    # single class-keyed universal rule and no device-operand edges.
    m = AtomArraySimulator().implementation_map
    assert m.implementation_for(ops.CZ) is not None
    assert not m.device_operands_for(ops.CZ)


def test_cx_is_unsupported_end_to_end():
    p = Program(2)
    p.add(ops.Pair, (0, 1))  # even paired, CX has no native implementation
    p.add(ops.CX, (0, 1))
    with pytest.raises(UnsupportedOperationError):
        AtomArraySimulator().run(
            p, result_config={"counts": False, "final_state": True}
        )


# --- connectivity: Pair/Unpair gate CZ legality --------------------------------


def test_cz_on_unpaired_atoms_raises():
    # An unpaired CZ is a compile-time program error (a missing Pair), distinct
    # from missing atoms or run-time atom loss: it is rejected at lowering.
    p = Program(2)
    p.add(ops.CZ, (0, 1))  # never paired -> program error
    with pytest.raises(BackendValidationError, match="paired"):
        AtomArraySimulator().run(
            p, result_config={"counts": False, "final_state": True}
        )


def test_cz_executes_after_pair():
    p = Program(2)
    p.add(ops.Put, (0, 1))
    p.add(ops.Pair, (0, 1))
    p.add(ops.CZ, (0, 1))
    result = AtomArraySimulator().run(
        p, result_config={"counts": False, "final_state": True}
    )
    assert result.result().get_statevector().shape == (4,)


def test_cz_after_unpair_raises():
    p = Program(2)
    p.add(ops.Put, (0, 1))
    p.add(ops.Pair, (0, 1))
    p.add(ops.CZ, (0, 1))  # paired -> kept
    p.add(ops.Unpair, (0, 1))
    p.add(ops.CZ, (0, 1))  # unpaired again -> program error
    with pytest.raises(BackendValidationError, match="paired"):
        AtomArraySimulator().run(
            p, result_config={"counts": False, "final_state": True}
        )


def test_v_shape_pairing_allows_both_connected_edges():
    # pair(0,1) and pair(0,2) but not (1,2): CZ(0,1) and CZ(0,2) are legal and
    # survive -- a "V", exactly representable, unlike a clique.
    p = Program(3)
    p.add(ops.Put, (0, 1, 2))
    p.add(ops.Pair, (0, 1))
    p.add(ops.Pair, (0, 2))
    p.add(ops.CZ, (0, 1))
    p.add(ops.CZ, (0, 2))
    result = AtomArraySimulator().run(
        p, result_config={"counts": False, "final_state": True}
    )
    assert result.result().get_statevector().shape == (8,)


def test_v_shape_cz_on_the_missing_edge_raises():
    # The missing edge of the "V" is not paired, so CZ(1, 2) is a program error.
    p = Program(3)
    p.add(ops.Put, (0, 1, 2))
    p.add(ops.Pair, (0, 1))
    p.add(ops.Pair, (0, 2))
    p.add(ops.CZ, (1, 2))  # (1, 2) never paired -> program error
    with pytest.raises(BackendValidationError, match="paired"):
        AtomArraySimulator().run(
            p, result_config={"counts": False, "final_state": True}
        )


def test_lost_atom_on_a_paired_cz_is_dropped_silently_not_raised():
    # The mirror of the unpaired-CZ error: when a CZ *is* paired, an atom lost
    # at run time (physical, per shot) silently prevents it -- the program runs
    # and reports erasure, with no error raised. Loss is not visible at lowering
    # (it is a per-shot engine effect), so the paired CZ lowers and is kept.
    noise = NoiseModel()
    noise.add(Loss(p=1.0), operation=ops.Put)  # both atoms lost right after load
    p = Program(2, 2)
    p.add(ops.Put, (0, 1))
    p.add(ops.Pair, (0, 1))
    p.add(ops.RX(np.pi), 0)
    p.add(ops.CZ, (0, 1))  # legal (paired); an atom is gone, so it is skipped
    p.measure_all()
    plan, _facts = AtomArraySimulator(noise=noise)._lower_program(p)
    assert len(_two_qubit_matrix_steps(plan)) == 1  # kept at lowering
    counts = (
        AtomArraySimulator(noise=noise)
        .run(p, shots=10, execution_config={"seed": 0})
        .result()
        .get_counts()
    )
    assert counts == {"22": 10}  # both sites erased, no exception


def test_paired_cz_matches_manual_scalar_sequence():
    atom_p = Program(2)
    atom_p.add(ops.Put, (0, 1))
    atom_p.add(ops.Pair, (0, 1))
    atom_p.add(ops.RX(np.pi), 0)  # excite so CZ has a visible effect
    atom_p.add(ops.CZ, (0, 1))
    atom_sv = (
        AtomArraySimulator()
        .run(atom_p, result_config={"counts": False, "final_state": True})
        .result()
        .get_statevector()
    )

    manual_p = Program(2)
    manual_p.add(ops.RX(np.pi), 0)
    manual_p.add(ops.CZ, (0, 1))
    manual_sv = (
        Simulator()
        .run(manual_p, result_config={"counts": False, "final_state": True})
        .result()
        .get_statevector()
    )
    assert np.allclose(atom_sv, manual_sv)


def test_conditional_pair_rejected():
    p = Program(2, 1)
    p.add(ops.Put, (0, 1))
    p.add(ops.Pair, (0, 1), condition=(p.classical_registers[0][0], 0))
    with pytest.raises(BackendValidationError, match="unconditional"):
        AtomArraySimulator().run(
            p, result_config={"counts": False, "final_state": True}
        )


def test_conditional_unpair_rejected():
    p = Program(2, 1)
    p.add(ops.Put, (0, 1))
    p.add(ops.Unpair, (0, 1), condition=(p.classical_registers[0][0], 0))
    with pytest.raises(BackendValidationError, match="unconditional"):
        AtomArraySimulator().run(
            p, result_config={"counts": False, "final_state": True}
        )


def _pair_cz_unpair_program(grouped):
    atoms = QuantumRegister(4, name="atoms")
    program = Program([atoms], 4)
    program.add(ops.Put, atoms.all())
    program.add(ops.RY(np.pi / 2), atoms.all())
    movers, partners = atoms[[0, 2]], atoms[[3, 1]]
    for operation in (ops.Pair, ops.CZ, ops.Unpair):
        if grouped:
            program.add(operation, (movers, partners))
        else:
            for pair in zip(movers, partners):
                program.add(operation, pair)
    program.add(ops.RY(np.pi / 2), atoms.all())
    program.measure_all()
    return program


def test_pairing_views_matches_the_loop_over_single_pairs():
    noise = NoiseModel()
    noise.add(Loss(p=0.3), operation=ops.Pair)

    def counts(grouped):
        return (
            AtomArraySimulator(noise=noise)
            .run(
                _pair_cz_unpair_program(grouped),
                shots=200,
                execution_config={"seed": 5},
            )
            .result()
            .get_counts()
        )

    assert counts(grouped=True) == counts(grouped=False)


@pytest.mark.parametrize("unpair_first", [False, True])
def test_cz_on_views_that_are_not_paired_raises(unpair_first):
    atoms = QuantumRegister(4, name="atoms")
    program = Program([atoms])
    program.add(ops.Put, atoms.all())
    program.add(ops.Pair, (atoms[[0, 2]], atoms[[1, 3]]))
    if unpair_first:
        program.add(ops.Unpair, (atoms[[0, 2]], atoms[[1, 3]]))
        partners = atoms[[1, 3]]
    else:
        partners = atoms[[3, 1]]  # never paired with these movers
    program.add(ops.CZ, (atoms[[0, 2]], partners))
    with pytest.raises(BackendValidationError, match="paired"):
        AtomArraySimulator().run(
            program, result_config={"counts": False, "final_state": True}
        )


# --- Put atom lifecycle -------------------------------------------------------


def test_atom_lifecycle_translates_to_common_facts():
    program = Program(1)
    program.add(ops.Put, 0)

    backend = AtomArraySimulator()
    _plan, facts = backend._prepare_program(program)
    execution_path = _select_execution_path(
        _plan,
        quantum_capabilities=backend._engine.capabilities.quantum,
        initial_state=backend._prepare_initial_state(None),
    )

    assert execution_path == "per_shot"
    assert facts.stochastic_final_state is False


def test_atom_loss_translates_to_stochastic_per_shot_execution():
    noise = NoiseModel()
    noise.add(Loss(p=0.5), operation=ops.RX)
    program = Program(1)
    program.add(ops.Put, 0)
    program.add(ops.RX(0.1), 0)

    backend = AtomArraySimulator(noise=noise)
    _plan, facts = backend._prepare_program(program)
    execution_path = _select_execution_path(
        _plan,
        quantum_capabilities=backend._engine.capabilities.quantum,
        initial_state=backend._prepare_initial_state(None),
    )

    assert execution_path == "per_shot"
    assert facts.stochastic_final_state is True


@pytest.mark.parametrize(
    ("step_kind", "step_type"),
    [("put", PutStep), ("loss", LossStep)],
)
def test_atom_extension_steps_preserve_conditions(step_kind, step_type):
    noise = NoiseModel()
    program = Program(1, 1)
    if step_kind == "put":
        program.add(ops.Put, 0, condition=(0, 0))
    else:
        noise.add(Loss(p=0.5), operation=ops.RX)
        program.add(ops.Put, 0)
        program.add(ops.RX(0.1), 0, condition=(0, 0))

    backend = AtomArraySimulator(noise=noise)
    plan, _facts = backend._lower_program(program)
    execution_path = _select_execution_path(
        plan,
        quantum_capabilities=backend._engine.capabilities.quantum,
        initial_state=backend._prepare_initial_state(None),
    )
    extension = next(step for step in plan if isinstance(step, step_type))

    assert extension.condition == ((0, 0),)
    facts = backend._analyze_lowered_plan((extension,))
    assert execution_path == "per_shot"
    assert facts.has_condition is True


def test_atom_measurement_uses_per_shot_execution():
    program = Program(1, 1)
    program.add(ops.Put, 0)
    program.measure(0, 0)

    backend = AtomArraySimulator()
    _plan, _facts = backend._lower_program(program)
    execution_path = _select_execution_path(
        _plan,
        quantum_capabilities=backend._engine.capabilities.quantum,
        initial_state=backend._prepare_initial_state(None),
    )

    assert execution_path == "per_shot"


@pytest.mark.parametrize("runtime", ["numpy", "numba"])
def test_gate_before_put_executes_while_empty(runtime):
    program = Program(1, 1)
    program.add(ops.RX(np.pi), 0)  # native X-equivalent; skipped while empty
    program.add(ops.Put, 0)
    program.measure(0, 0)

    backend = AtomArraySimulator(runtime=runtime)
    counts = (
        backend.run(program, shots=8, execution_config={"seed": 0})
        .result()
        .get_counts()
    )

    assert counts == {"0": 8}

    # The previous run left the atom loaded; the next run starts empty again.
    empty = Program(1, 1)
    empty.measure(0, 0)
    counts = backend.run(empty, shots=8, execution_config={"seed": 0})
    assert counts.result().get_counts() == {"2": 8}


def test_engine_without_occupancy_accepts_only_implicit_occupancy(monkeypatch):
    backend = AtomArraySimulator(runtime="numpy")
    trajectory = backend._engine.capabilities.trajectory
    monkeypatch.setattr(
        backend._engine,
        "_capabilities",
        replace(
            backend._engine.capabilities,
            trajectory=replace(trajectory, occupancy=False),
        ),
    )
    program = Program(1, 1)
    program.measure(0, 0)

    standard = Simulator(runtime="numpy")
    standard._engine = backend._engine
    assert standard.run(program, shots=1).result().get_counts() == {"0": 1}

    with pytest.raises(BackendValidationError, match="cannot track carrier occupancy"):
        backend.run(program)


def test_plain_simulator_rejects_atom_put():
    program = Program(1)
    program.add(ops.Put, 0)

    with pytest.raises(UnsupportedOperationError):
        Simulator().run(program)


def test_program_without_put_reports_every_atom_missing():
    p = Program(2, 2)
    p.add(ops.RX(np.pi), 0)
    p.add(ops.RX(np.pi), 1)
    p.measure_all()
    counts = (
        AtomArraySimulator()
        .run(p, shots=4, execution_config={"seed": 0})
        .result()
        .get_counts()
    )
    assert counts == {"22": 4}


def test_empty_site_erasure_is_not_encoded_in_final_state():
    program = Program(1, 1)
    program.measure(0, 0)

    result = (
        AtomArraySimulator()
        .run(
            program,
            shots=1,
            result_config={"counts": True, "final_state": True},
            execution_config={"seed": 0},
        )
        .result()
    )

    assert result.get_counts() == {"2": 1}
    assert np.allclose(result.get_statevector(), [1, 0])


def test_never_loaded_operations_do_not_change_final_state():
    backend = AtomArraySimulator()

    def final_state(*, include_empty_site_operations):
        program = Program(2)
        program.add(ops.Put, 0)
        program.add(ops.RX(np.pi), 0)
        if include_empty_site_operations:
            program.add(ops.RX(np.pi), 1)
            program.add(ops.Reset, 1)
        return (
            backend.run(program, shots=1, result_config={"final_state": True})
            .result()
            .get_statevector()
        )

    assert np.allclose(
        final_state(include_empty_site_operations=True),
        final_state(include_empty_site_operations=False),
    )


def test_gate_on_put_site_executes_normally():
    p = Program(2)
    p.add(ops.Put, (0, 1))
    p.add(ops.RX(0.3), 0)
    p.add(ops.RX(0.3), 1)
    atom_sv = (
        AtomArraySimulator()
        .run(p, result_config={"counts": False, "final_state": True})
        .result()
        .get_statevector()
    )
    manual = Program(2)
    manual.add(ops.RX(0.3), 0)
    manual.add(ops.RX(0.3), 1)
    manual_sv = (
        Simulator()
        .run(manual, result_config={"counts": False, "final_state": True})
        .result()
        .get_statevector()
    )
    assert np.allclose(atom_sv, manual_sv)


def test_measurement_of_empty_site_reads_erasure():
    # Supported operations are inert on a never-Put site, which still reports
    # the erasure digit 2 rather than a plausible qubit result.
    p = Program(2, 1)
    p.add(ops.Put, 0)  # site 1 never Put -> empty
    p.add(ops.RX(np.pi), 1)
    p.add(ops.Reset, 1)
    p.measure(1, 0)
    counts = (
        AtomArraySimulator()
        .run(p, shots=4, result_config={"counts": True}, execution_config={"seed": 0})
        .result()
        .get_counts()
    )
    assert counts == {"2": 4}


def test_empty_site_erasure_bypasses_readout_noise():
    # An empty site reports erasure regardless of a configured readout confusion
    # matrix: the erasure short-circuits classical readout.
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])  # would flip a real 0 -> 1
    noise = NoiseModel()
    noise.add(ReadoutConfusion(matrix), targets=1)

    p = Program(2, 1)
    p.add(ops.Put, 0)  # site 1 empty
    p.measure(1, 0)
    counts = (
        AtomArraySimulator(noise=noise)
        .run(p, shots=4, result_config={"counts": True}, execution_config={"seed": 0})
        .result()
        .get_counts()
    )
    assert counts == {"2": 4}


def test_put_restores_a_lost_site():
    noise = NoiseModel()
    noise.add(Loss(p=1.0), operation=ops.RY)
    p = Program(1, 1)
    p.add(ops.Put, 0)
    p.add(ops.RY(0.0), 0)  # loss ejects the atom
    p.add(ops.Put, 0)  # reload a fresh |0>
    p.add(ops.RX(np.pi), 0)
    p.measure(0, 0)
    counts = (
        AtomArraySimulator(noise=noise)
        .run(p, shots=8, execution_config={"seed": 0})
        .result()
        .get_counts()
    )
    assert counts == {"1": 8}


def test_put_on_occupied_site_is_a_noop():
    def build(with_second_put):
        p = Program(1, 1)
        p.add(ops.Put, 0)
        p.add(ops.RX(np.pi), 0)
        if with_second_put:
            p.add(ops.Put, 0)  # already occupied -> no-op
        p.measure(0, 0)
        return p

    def counts(p):
        return (
            AtomArraySimulator()
            .run(p, shots=8, execution_config={"seed": 0})
            .result()
            .get_counts()
        )

    assert counts(build(True)) == counts(build(False)) == {"1": 8}


def test_process_workers_preserve_initial_atom_occupancy():
    pytest.importorskip("numba")
    program = Program(1, 1)
    program.add(ops.RX(np.pi), 0)
    program.add(ops.Put, 0)
    program.measure(0, 0)
    backend = AtomArraySimulator(runtime="numba")

    def counts(shot_parallelism):
        return (
            backend.run(
                program,
                shots=8,
                execution_config={
                    "seed": 7,
                    "shot_parallelism": shot_parallelism,
                    "kernel_parallelism": "serial",
                    "max_workers": 2 if shot_parallelism == "processes" else 1,
                },
            )
            .result()
            .get_counts()
        )

    # Empty occupancy skips RX, then Put loads |0>. Dropping the explicit
    # occupancy seed in a worker would apply RX first and report 1 instead.
    assert counts("processes") == counts("serial") == {"0": 8}


def test_compiled_atom_trajectories_match_the_python_workflow():
    # Serial and threaded Numba shots run the compiled trajectory loop; Numba
    # process workers and NumPy run the Python workflow. Each shot uses its own
    # seed stream, so the routes agree only if loss, reload, and reset draws
    # happen in the same order and change the same later outcomes.
    pytest.importorskip("numba")
    from fatqat.simulator._engine.engines import numba_engine as nb

    noise = NoiseModel()
    noise.add(Loss(p=0.3), operation=ops.RX)
    noise.add(Loss(p=0.2), operation=ops.Put)
    noise.add(Depolarizing(p=0.3), operation=ops.CZ, target_positions=0)
    noise.add(ReadoutConfusion(np.array([[0.9, 0.2], [0.1, 0.8]])), targets=2)
    program = Program(4, 4)
    program.add(ops.RX(np.pi / 2), 0)
    program.add(ops.RX(np.pi / 2), 2)
    program.add(ops.Put, 1)
    program.add(ops.RX(np.pi / 3), 1)
    program.add(ops.Pair, (0, 1))
    # Local noise on site 0 still applies when its partner is gone.
    program.add(ops.CZ, (0, 1))
    program.measure(0, 0)
    program.add(ops.Put, 0)  # reloads site 0 only if it was lost
    program.add(ops.RX(np.pi / 2), 0, condition=(0, 1))
    program.add(ops.Put, 3, condition=(0, 0))  # otherwise site 3 stays empty
    program.add(ops.RX(np.pi / 4), 3)
    program.measure((0, 1, 2, 3), (0, 1, 2, 3))
    initial = EvolutionState(classical=ClassicalState(occupied={0, 2}))

    def counts(runtime, shot_parallelism):
        return (
            AtomArraySimulator(runtime=runtime, noise=noise)
            .run(
                program,
                shots=150,
                initial_state=initial,
                execution_config={
                    "seed": 2026,
                    "shot_parallelism": shot_parallelism,
                    "kernel_parallelism": "serial",
                    "max_workers": 1 if shot_parallelism == "serial" else 2,
                },
            )
            .result()
            .get_counts()
        )

    reference = counts("numba", "processes")
    assert counts("numpy", "serial") == reference
    assert counts("numba", "serial") == reference
    if nb._MAX_THREADS >= 2:
        assert counts("numba", "threads") == reference
    # The run must be stochastic and report both lost and never-loaded sites.
    assert len(reference) > 10
    assert any(key[0] == "2" for key in reference)
    assert any(key[-1] == "2" for key in reference)


# --- atom loss ----------------------------------------------------------------


@pytest.mark.parametrize("runtime", ["numpy", "numba"])
@pytest.mark.parametrize("method", ["statevector", "density_matrix"])
@pytest.mark.parametrize("survivor", [0, 1])
@pytest.mark.parametrize("lost", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_cz_local_relaxation_with_absent_partner(
    runtime, method, survivor, lost, enabled
):
    noise = NoiseModel()
    noise.add(Loss(p=1), operation=ops.RY)
    for position in (0, 1):
        noise.add(AmplitudeDamping(p=1), operation=ops.CZ, target_positions=position)
    program = Program(2, 2)
    program.add(ops.Put, survivor)
    program.add(ops.RX(np.pi), survivor)
    if lost:
        program.add(ops.Put, 1 - survivor)
        program.add(ops.RY(0), 1 - survivor)
    program.add(ops.Pair, (0, 1))
    program.add(ops.CZ, (0, 1), condition=(0, 0 if enabled else 1))
    program.measure(survivor, 0)
    program.measure(1 - survivor, 1)
    counts = (
        AtomArraySimulator(runtime=runtime, method=method, noise=noise)
        .run(program, shots=8, execution_config={"seed": 23})
        .result()
        .get_counts()
    )
    assert counts == {"02" if enabled else "12": 8}


@pytest.mark.parametrize("operation", [ops.CZ, ops.Pair, ops.Unpair])
@pytest.mark.parametrize("channel", [Depolarizing(p=0.1), PauliChannel({"XX": 0.1})])
@pytest.mark.parametrize("loaded", [False, True])
def test_atom_array_rejects_joint_channels(operation, channel, loaded):
    noise = NoiseModel()
    noise.add(channel, operation=operation)
    program = Program(2)
    if loaded:
        program.add(ops.Put, 0)
        program.add(ops.Put, 1)
    program.add(ops.Pair, (0, 1))
    if operation is not ops.Pair:
        program.add(operation, (0, 1))
    with pytest.raises(
        BackendValidationError, match="single-subsystem.*target_positions"
    ):
        AtomArraySimulator(noise=noise).run(program).result()


@pytest.mark.parametrize("channel", [Depolarizing(p=1), PauliChannel({"X": 1})])
def test_atom_array_accepts_local_channels_on_cz(channel):
    noise = NoiseModel()
    noise.add(channel, operation=ops.CZ, target_positions=1)
    program = Program(2, 1)
    program.add(ops.Put, 1)
    program.add(ops.Pair, (0, 1))
    program.add(ops.CZ, (0, 1))
    program.measure(1, 0)
    counts = (
        AtomArraySimulator(noise=noise)
        .run(program, shots=64, execution_config={"seed": 23})
        .result()
        .get_counts()
    )
    if isinstance(channel, PauliChannel):
        assert counts == {"1": 64}
    else:
        assert set(counts) == {"0", "1"}


@pytest.mark.parametrize("runtime", ["numpy", "numba"])
def test_atom_loss_ejects_the_atom(runtime):
    noise = NoiseModel()
    noise.add(Loss(p=1.0), operation=ops.RX)
    p = Program(1, 1)
    p.add(ops.Put, 0)
    p.add(ops.RX(np.pi), 0)  # applies, then the atom is lost
    p.measure(0, 0)
    counts = (
        AtomArraySimulator(runtime=runtime, noise=noise)
        .run(p, shots=10, execution_config={"seed": 0})
        .result()
        .get_counts()
    )
    assert counts == {"2": 10}


def test_atom_loss_rejected_by_a_non_atom_backend():
    noise = NoiseModel()
    noise.add(Loss(p=0.1), operation=ops.RX)
    with pytest.raises(BackendValidationError, match="Loss.*carrier loss"):
        Simulator().validate_noise_model(noise)


def test_atom_loss_accepted_by_atom_backend():
    noise = NoiseModel()
    noise.add(Loss(p=0.1), operation=ops.RX)
    assert AtomArraySimulator().validate_noise_model(noise) is None


def test_atom_loss_run_rejected_by_plain_simulator():
    noise = NoiseModel()
    noise.add(Loss(p=0.1), operation=ops.RX)
    program = Program(1, 1)
    program.add(ops.RX(np.pi), 0)
    program.measure(0, 0)
    with pytest.raises(BackendValidationError):
        Simulator(noise=noise).run(program)


# --- stochastic-state result / method constraints -----------------------------


def _atom_loss_program_without_measurement():
    program = Program(1)
    program.add(ops.Put, 0)
    program.add(ops.RX(np.pi), 0)
    return program


def _probabilistic_atom_loss_model():
    noise = NoiseModel()
    noise.add(Loss(p=0.5), operation=ops.RX)
    return noise


@pytest.mark.parametrize("method", ["statevector", "density_matrix"])
def test_atom_loss_final_state_requires_one_shot(method):
    backend = AtomArraySimulator(method=method, noise=_probabilistic_atom_loss_model())
    with pytest.raises(BackendValidationError, match="stochastic execution"):
        backend.run(
            _atom_loss_program_without_measurement(),
            shots=4,
            result_config={"counts": False, "final_state": True},
        )


def test_atom_loss_default_result_does_not_export_a_random_state():
    result = (
        AtomArraySimulator(noise=_probabilistic_atom_loss_model())
        .run(_atom_loss_program_without_measurement(), shots=4)
        .result()
    )
    assert "statevector" not in result.available_data


def test_atom_loss_final_state_allows_one_shot():
    result = (
        AtomArraySimulator(noise=_probabilistic_atom_loss_model())
        .run(
            _atom_loss_program_without_measurement(),
            shots=1,
            result_config={"counts": False, "final_state": True},
        )
        .result()
    )
    assert "statevector" in result.available_data


def test_put_only_final_state_remains_deterministic_for_any_shots():
    program = Program(1)
    program.add(ops.Put, 0)
    program.add(ops.RX(np.pi), 0)
    program.add(ops.Put, 0)  # no-op on the occupied site; still deterministic
    state = (
        AtomArraySimulator()
        .run(program, shots=0, result_config={"counts": False, "final_state": True})
        .result()
        .get_statevector()
    )
    assert np.allclose(np.abs(state), [0, 1])


def test_final_classical_state_reports_occupancy_after_put():
    program = Program(2)
    program.add(ops.Put, (0, 1))
    classical = (
        AtomArraySimulator()
        .run(program, shots=10, result_config={"final_classical_state": True})
        .result()
        .get_classical_state()
    )
    assert classical.occupied == {0, 1}


@pytest.mark.parametrize("method", ["unitary", "superop"])
def test_operator_methods_are_rejected_at_construction(method):
    with pytest.raises(BackendValidationError, match="supports only"):
        AtomArraySimulator(method=method)


# --- misc backend surface -----------------------------------------------------


def test_empty_program_lowers_to_nothing():
    p = Program(0, 0)
    plan, facts = AtomArraySimulator()._lower_program(p)
    assert plan == ()
    assert not facts.has_measurement


def test_atom_array_simulator_is_public():
    import fatqat.simulator as simulator_pkg

    assert "AtomArraySimulator" in simulator_pkg.__all__
