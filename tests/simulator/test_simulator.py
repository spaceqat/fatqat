"""Tests Simulator method selection and the Barrier no-op contract."""

import numpy as np
import pytest

from fatqat.compiler import CompilationResult, ExecutableCompilationResult
from fatqat.simulator import Simulator
from fatqat.errors import BackendValidationError
import fatqat.operations as ops
from fatqat.program import Program
from fatqat.resource_layout import ResourceLayout


def _bell(with_barriers: bool = False) -> Program:
    p = Program(2, 2)
    p.add(ops.H, 0)
    if with_barriers:
        p.add(ops.Barrier, (0, 1))
    p.add(ops.CX, (0, 1))
    if with_barriers:
        p.add(ops.Barrier, 0)
    p.measure((0, 1), (0, 1))
    return p


# --- method selection --------------------------------------------------------


def test_default_method_is_statevector():
    backend = Simulator()
    assert backend._state_field == "statevector"


@pytest.mark.parametrize("alias", ["density_matrix", "DM", "dm", "Dm"])
def test_density_matrix_aliases(alias):
    assert Simulator(method=alias)._state_field == "density_matrix"


@pytest.mark.parametrize("alias", ["statevector", "SV", "sv"])
def test_statevector_aliases(alias):
    assert Simulator(method=alias)._state_field == "statevector"


def test_unknown_method_rejected():
    with pytest.raises(BackendValidationError, match="unsupported method"):
        Simulator(method="mps")


def test_method_like_values_keep_string_coercion():
    class DensityMatrixMethod:
        def __str__(self):
            return "DM"

    assert Simulator(method=DensityMatrixMethod()).method == "density_matrix"


def test_alias_selects_identical_behavior():
    p = _bell()
    a = Simulator(method="SV").run(p, shots=64, execution_config={"seed": 7}).result()
    b = (
        Simulator(method="statevector")
        .run(p, shots=64, execution_config={"seed": 7})
        .result()
    )
    assert a.get_counts() == b.get_counts()
    c = Simulator(method="DM").run(p, shots=64, execution_config={"seed": 7}).result()
    d = (
        Simulator(method="density_matrix")
        .run(p, shots=64, execution_config={"seed": 7})
        .result()
    )
    assert c.get_counts() == d.get_counts()


def test_run_accepts_an_executable_program_with_its_bundled_layout():
    program = _bell()
    qubits = program.quantum_registers[0]
    layout = ResourceLayout({qubits[0]: 0, qubits[1]: 1})
    executable = ExecutableCompilationResult(
        output="native-ir",
        route=("lower",),
        program=program,
        resource_layout=layout,
    )
    backend = Simulator()

    actual = backend.run(
        executable,
        shots=32,
        execution_config={"seed": 7},
    ).result()
    expected = backend.run(
        program,
        shots=32,
        resource_layout=layout,
        execution_config={"seed": 7},
    ).result()

    assert actual.get_counts() == expected.get_counts()


def test_run_rejects_an_explicit_layout_for_an_executable_program():
    program = Program(1)
    qubit = program.quantum_registers[0][0]
    layout = ResourceLayout({qubit: 0})
    executable = ExecutableCompilationResult(
        output="native-ir",
        route=("lower",),
        program=program,
        resource_layout=layout,
    )

    with pytest.raises(ValueError, match="resource_layout"):
        Simulator().run(executable, resource_layout=layout)


def test_run_rejects_a_non_executable_compilation_result():
    result = CompilationResult(output="intermediate-ir", route=("normalize",))

    with pytest.raises(TypeError, match="Program or ExecutableProgram"):
        Simulator().run(result)


def test_run_program_batch_keeps_each_layout_and_result_in_input_order():
    program = Program(2)
    qubits = program.quantum_registers[0]
    executable = ExecutableCompilationResult(
        output="native-ir",
        route=("lower",),
        program=program,
        resource_layout=ResourceLayout({qubits[0]: 1, qubits[1]: 0}),
    )
    flip = Program(1, 1)
    flip.add(ops.X, 0)
    flip.measure_all()
    backend = Simulator()

    results = backend.run(
        [executable, flip], shots=32, execution_config={"seed": 7}
    ).result()

    assert isinstance(results, list)
    state, measured = results
    axes = state.metadata["state_axes"]
    assert [axis["device_operand"] for axis in axes] == [1, 0]
    assert measured.get_counts() == {"1": 32}


def test_run_program_batch_offsets_seed_without_changing_options():
    program = _bell()
    backend = Simulator()
    config = {"seed": 42}
    results = backend.run(
        (program, program), shots=128, execution_config=config
    ).result()

    assert config == {"seed": 42}
    for result, seed in zip(results, [42, 43], strict=True):
        assert result.metadata["execution_config"]["seed"] == seed
        replay = backend.run(program, shots=128, execution_config={"seed": seed})
        assert result.get_counts() == replay.result().get_counts()


def test_run_program_batch_rejects_empty_and_nested_sequences():
    backend = Simulator()
    with pytest.raises(ValueError, match="at least one program"):
        backend.run([])
    with pytest.raises(TypeError, match="Program or ExecutableProgram"):
        backend.run([_bell(), [_bell()]])


def test_method_selects_native_state_field():
    p = Program(1)
    p.add(ops.H, 0)
    sv = (
        Simulator(method="SV")
        .run(p, result_config={"counts": False, "final_state": True})
        .result()
        .get_statevector()
    )
    rho = (
        Simulator(method="DM")
        .run(p, result_config={"counts": False, "final_state": True})
        .result()
        .get_density_matrix()
    )
    assert np.allclose(rho, np.outer(sv, sv.conj()))


def test_metadata_records_method_and_backend_name():
    p = _bell()
    result = (
        Simulator(method="DM").run(p, shots=5, execution_config={"seed": 0}).result()
    )
    assert result.metadata["backend_name"] == "Simulator"
    assert result.metadata["method"] == "density_matrix"


# --- barrier: no simulation semantics ----------------------------------------


def test_barrier_is_skipped_in_lowering():
    backend = Simulator()
    p = _bell(with_barriers=True)
    plan, facts = backend._lower_program(p)
    p_ref = _bell()
    plan_ref, _ = backend._lower_program(p_ref)
    assert len(plan) == len(plan_ref)  # barriers emit no steps
    assert facts.has_measurement is True and facts.has_reset is False


@pytest.mark.parametrize("method", ["SV", "DM"])
def test_barrier_does_not_change_counts(method):
    with_b = (
        Simulator(method=method)
        .run(_bell(with_barriers=True), shots=128, execution_config={"seed": 11})
        .result()
    )
    without = (
        Simulator(method=method)
        .run(_bell(), shots=128, execution_config={"seed": 11})
        .result()
    )
    assert with_b.get_counts() == without.get_counts()


def test_barrier_does_not_change_state():
    p = Program(2)
    p.add(ops.H, 0)
    p.add(ops.Barrier, (0, 1))
    p.add(ops.CX, (0, 1))
    sv = (
        Simulator()
        .run(p, result_config={"counts": False, "final_state": True})
        .result()
        .get_statevector()
    )
    assert np.allclose(sv, np.array([1, 0, 0, 1]) / np.sqrt(2))


def test_barrier_is_preserved_in_program_instructions():
    # The compiler-facing contract: the frontend keeps barriers verbatim.
    p = _bell(with_barriers=True)
    barriers = [
        step
        for step in p._instructions
        if hasattr(step, "operation") and step.operation is ops.Barrier
    ]
    assert len(barriers) == 2
    assert barriers[0].targets != barriers[1].targets


# --- resource-layout / engine-allocation hook split --------------------------


def test_resource_layout_failure_raises_directly_not_as_a_failed_job():
    # A validation failure in _resolve_resource_layout must propagate
    # directly from run(), never be captured into a failed Job.
    class _ExplodingResourceLayoutBackend(Simulator):
        def _resolve_resource_layout(self, program, supplied_layout=None):
            raise BackendValidationError("resource layout boom")

    backend = _ExplodingResourceLayoutBackend()
    p = Program(1)
    p.add(ops.H, 0)
    with pytest.raises(BackendValidationError, match="resource layout boom"):
        backend.run(p)


def test_engine_index_allocation_failure_raises_directly_not_as_a_failed_job(
    monkeypatch,
):
    # Same guarantee for _allocate_engine_indices. Injected via monkeypatch,
    # not a subclass override: no real backend overrides this hook (unlike
    # _resolve_resource_layout above), so a subclass would misrepresent it
    # as a supported extension point.
    def exploding(program, resource_layout):
        raise BackendValidationError("engine allocation boom")

    backend = Simulator()
    monkeypatch.setattr(backend, "_allocate_engine_indices", exploding)
    p = Program(1)
    p.add(ops.H, 0)
    with pytest.raises(BackendValidationError, match="engine allocation boom"):
        backend.run(p)
