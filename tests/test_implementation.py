"""Tests matrix implementation rules and immutable matrix payloads."""

import numpy as np
import pytest
import scipy.linalg

import fatqat as fq
import fatqat.operations as ops
from fatqat.simulator import Simulator
from fatqat._pulse_values import ControlChannel, PulseControl
from fatqat._backends.steps import ApplyMatrixStep
from fatqat.implementation import (
    FixedMatrix,
    MatrixImplementationMap,
    MatrixImplementation,
    default_matrix_implementation_map,
)
from fatqat.implementation.matrix_map import _DimMatrix
from fatqat.implementation.matrices import (
    beam_splitter_matrix,
    cclock_matrix,
    clock_matrix,
    fourier_matrix,
    fourierdg_matrix,
    sum_matrix,
    subspace_rx_matrix,
    subspace_ry_matrix,
    subspace_rz_matrix,
    swap_levels_matrix,
)
from fatqat.registers import QuantumRegister
from fatqat.emulator import SampledWaveform


class _DirectChannel(ControlChannel):
    pass


def _direct_pulse():
    return ops.PulseOperation(
        1.0,
        (PulseControl(_DirectChannel(), SampledWaveform((0.0, 1.0), (0.0, 0.0))),),
    )


# --- Fixed-gate registration ------------------------------------------------
# We deliberately do not re-assert each fixed gate's literal matrix: those
# constants live in the source and are unlikely to change, so a value check is
# a tautology. What is worth guarding is that every fixed gate is actually
# wired into the default map under its class key and returns a matrix of the
# right dimension.


@pytest.mark.parametrize(
    "gate,n_qubits",
    [
        (ops.I, 1),
        (ops.H, 1),
        (ops.S, 1),
        (ops.Sdg, 1),
        (ops.SX, 1),
        (ops.X, 1),
        (ops.Y, 1),
        (ops.Z, 1),
        (ops.T, 1),
        (ops.Tdg, 1),
        (ops.CX, 2),
        (ops.CZ, 2),
        (ops.Swap, 2),
        (ops.CY, 2),
        (ops.CS, 2),
        (ops.iSwap, 2),
        (ops.CCX, 3),
        (ops.CSwap, 3),
    ],
)
def test_fixed_gate_is_registered_with_correct_shape(gate, n_qubits):
    m = default_matrix_implementation_map()
    matrix = m.implementation_for(type(gate))(gate)
    dim = 2**n_qubits
    assert matrix.shape == (dim, dim)


def test_sx_matrix_squares_to_x():
    m = default_matrix_implementation_map()
    sx = m.implementation_for(ops.SX)(ops.SX)
    x = m.implementation_for(ops.X)(ops.X)

    assert np.allclose(sx @ sx, x)
    assert np.allclose(sx.conj().T @ sx, np.eye(2))


# --- Parametric rules read their operation's theta --------------------------
# Unlike the fixed gates above, these are not tautologies: they verify the rule
# reads `op.theta` off the bare Operation and builds the matrix from it.


def test_parametric_rx_reads_theta():
    m = default_matrix_implementation_map()
    theta = 0.5
    rx = m.implementation_for(ops.RX)(ops.RX(theta), targets=())
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    assert np.allclose(rx, [[c, -1j * s], [-1j * s, c]])


def test_parametric_phase_reads_theta():
    m = default_matrix_implementation_map()
    theta = 0.9
    phase = m.implementation_for(ops.Phase)(ops.Phase(theta), targets=())
    assert np.allclose(phase, [[1, 0], [0, np.exp(1j * theta)]])


def test_parametric_cphase_reads_theta():
    m = default_matrix_implementation_map()
    theta = 1.1
    cphase = m.implementation_for(ops.CPhase)(ops.CPhase(theta), targets=())
    assert np.allclose(cphase, np.diag([1, 1, 1, np.exp(1j * theta)]))


def test_unregistered_class_returns_none():
    m = MatrixImplementationMap()
    assert m.implementation_for(type(ops.X)) is None


def test_implementation_map_enumerates_compiler_capabilities():
    m = MatrixImplementationMap()
    m.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)), device_operands=(0,))
    m.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)), device_operands=(1,))

    assert m.supported_operations() == frozenset({type(ops.X)})
    assert m.device_operands_for(ops.X) == frozenset({(0,), (1,)})
    assert m.supports(ops.X, device_operands=(0,))
    assert not m.supports(ops.X, device_operands=(2,))
    assert m.implementation_for(ops.X, device_operands=(0,)) is not None


def test_implementation_map_has_no_legacy_api_aliases():
    import fatqat.implementation as implementation

    assert not hasattr(MatrixImplementationMap, "register")
    assert not hasattr(MatrixImplementationMap, "register_for")
    assert not hasattr(MatrixImplementationMap, "get")
    assert not hasattr(MatrixImplementationMap, "target_keys")
    assert not hasattr(MatrixImplementationMap, "unregister")
    assert not hasattr(implementation, "ImplementationMap")
    assert not hasattr(implementation, "TargetKey")


def test_apply_matrix_step_value_object():
    step = ApplyMatrixStep(matrix=np.eye(2, dtype=complex), target_indices=(3,))
    assert step.target_indices == (3,)
    with pytest.raises(ValueError):
        step.matrix[0, 0] = 5.0


# --- FixedMatrix payload behavior -------------------------------------------


def test_fixed_matrix_is_a_matrix_implementation():
    rule = FixedMatrix(np.eye(2, dtype=complex))
    assert isinstance(rule, MatrixImplementation)


def test_fixed_matrix_returns_stored_matrix_regardless_of_operation():
    rule = FixedMatrix(np.array([[0, 1], [1, 0]], dtype=complex))
    assert np.allclose(rule(ops.X), [[0, 1], [1, 0]])
    assert np.allclose(rule(ops.RX(1.23)), [[0, 1], [1, 0]])


@pytest.mark.parametrize(
    "matrix,match",
    [
        (np.zeros((2, 3)), "square"),
        (np.eye(1), "side length"),
    ],
    ids=["non_square", "side_below_two"],
)
def test_fixed_matrix_rejects_invalid_shape(matrix, match):
    with pytest.raises(ValueError, match=match):
        FixedMatrix(matrix)


def test_fixed_matrix_accepts_non_power_of_two_side_length():
    # Deliberately not restricted to qubit-only power-of-two sizes: FixedMatrix
    # has no way to know what dimension its caller intends (e.g. a qutrit's
    # dim=3 gate), so it only requires squareness, not a power-of-two side.
    rule = FixedMatrix(np.eye(3, dtype=complex))
    assert np.allclose(rule(ops.X), np.eye(3))


def test_fixed_matrix_buffer_is_read_only():
    rule = FixedMatrix(np.eye(2, dtype=complex))
    matrix = rule(ops.X)
    with pytest.raises(ValueError):
        matrix[0, 0] = 5.0


def test_fixed_matrix_copies_input_array():
    source = np.eye(2, dtype=complex)
    rule = FixedMatrix(source)
    source[0, 0] = 99.0
    assert rule(ops.X)[0, 0] == 1.0


# --- register: key normalization --------------------------------------------


def test_add_accepts_operation_instance_key():
    m = MatrixImplementationMap()
    rule = FixedMatrix(np.eye(2, dtype=complex))
    m.add(ops.X, rule)
    assert m.implementation_for(ops.X) is rule
    assert m.implementation_for(type(ops.X)) is rule


def test_add_accepts_operation_class_key():
    class MyGate(ops.Operation):
        name = "MyGate"
        num_subsystems = 1

    m = MatrixImplementationMap()
    rule = FixedMatrix(np.eye(2, dtype=complex))
    m.add(MyGate, rule)
    assert m.implementation_for(MyGate) is rule
    assert m.implementation_for(MyGate()) is rule


def test_add_rejects_non_operation_key():
    m = MatrixImplementationMap()
    rule = FixedMatrix(np.eye(2, dtype=complex))
    with pytest.raises(TypeError):
        m.add("not an operation", rule)


def test_add_accepts_fixed_matrix_for_variable_arity_operation():
    class VariableGate(ops.Operation):
        name = "VariableGate"
        num_subsystems = None

    m = MatrixImplementationMap()
    m.add(VariableGate, np.eye(2), device_operands=(0,))
    resolved = m.implementation_for(VariableGate, device_operands=(0,))
    target = QuantumRegister(1)[0]
    np.testing.assert_array_equal(
        resolved(VariableGate(), targets=(target,)), np.eye(2)
    )


@pytest.mark.parametrize("device_operands", [None, ()])
def test_add_rejects_direct_control_operations(device_operands):
    m = MatrixImplementationMap()
    with pytest.raises(TypeError, match="direct-control"):
        m.add(
            _direct_pulse(), np.eye(2, dtype=complex), device_operands=device_operands
        )


def test_variable_arity_registration_still_rejects_an_invalid_rule():
    class VariableGate(ops.Operation):
        name = "VariableGate"
        num_subsystems = None

    m = MatrixImplementationMap()
    with pytest.raises(TypeError, match="rule for VariableGate must be"):
        m.add(VariableGate, "not an implementation")


@pytest.mark.parametrize("runtime", ["numpy", "numba"])
@pytest.mark.parametrize("device_specific", [False, True])
def test_variable_arity_matrix_executes_at_different_widths(runtime, device_specific):
    class FlipAll(ops.Operation):
        name = "FlipAll"
        num_subsystems = None

    def flip_all(operation, *, targets):
        del operation
        dimension = int(np.prod([target.register.dim for target in targets]))
        return np.fliplr(np.eye(dimension, dtype=complex))

    implementations = MatrixImplementationMap()
    if device_specific:
        for targets in [(2,), (2, 0)]:
            implementations.add(FlipAll, flip_all, device_operands=targets)
        assert (
            implementations.implementation_for(FlipAll, device_operands=(0, 2)) is None
        )
    else:
        implementations.add(FlipAll, flip_all)
    simulator = Simulator(runtime=runtime, implementation_map=implementations)
    for targets, expected in [((2,), "001"), ((2, 0), "101")]:
        program = fq.Program(3, 3)
        program.add(FlipAll(), targets)
        for index in range(3):
            program.measure(index, index)
        assert simulator.run(program, shots=4).result().get_counts() == {expected: 4}


# --- remove -------------------------------------------------------------


def test_remove_removes_by_instance_or_class():
    m = default_matrix_implementation_map()
    m.remove(ops.T)
    assert m.implementation_for(ops.T) is None
    assert m.implementation_for(type(ops.T)) is None

    m2 = default_matrix_implementation_map()
    m2.remove(type(ops.T))
    assert m2.implementation_for(ops.T) is None


def test_remove_missing_operation_is_a_noop():
    m = MatrixImplementationMap()
    m.remove(ops.X)


# --- target-aware registration/resolution -----------------------------------


def test_add_resolves_by_device_operands():
    m = MatrixImplementationMap()
    rule_0 = FixedMatrix(np.eye(2, dtype=complex))
    rule_1 = FixedMatrix(np.array([[0, 1], [1, 0]], dtype=complex))

    m.add(ops.X, rule_0, device_operands=(0,))
    m.add(ops.X, rule_1, device_operands=(1,))

    assert m.supports(ops.X)
    assert m.implementation_for(ops.X, device_operands=(0,)) is rule_0
    assert m.implementation_for(ops.X, device_operands=(1,)) is rule_1
    assert m.implementation_for(ops.X, device_operands=(2,)) is None
    assert m.device_operands_for(ops.X) == frozenset({(0,), (1,)})
    assert m.implementation_for(ops.X) is None


def test_add_accepts_non_integer_hashable_device_operands():
    m = MatrixImplementationMap()
    rule = FixedMatrix(np.eye(2, dtype=complex))

    m.add(ops.X, rule, device_operands=("zone-a",))

    assert m.implementation_for(ops.X, device_operands=("zone-a",)) is rule
    assert m.device_operands_for(ops.X) == frozenset({("zone-a",)})


def test_add_rejects_wrong_device_operand_arity():
    m = MatrixImplementationMap()
    rule = FixedMatrix(np.eye(2, dtype=complex))

    with pytest.raises(ValueError, match="expects 1 device operand"):
        m.add(ops.X, rule, device_operands=(0, 1))


def test_get_legacy_rule_falls_back_to_class_keyed_rule():
    m = MatrixImplementationMap()
    rule = FixedMatrix(np.eye(2, dtype=complex))

    m.add(ops.X, rule)

    assert m.supports(ops.X)
    assert m.implementation_for(ops.X, device_operands=(100,)) is rule
    assert m.device_operands_for(ops.X) == frozenset()


def test_add_rejects_unconstrained_implementation_after_device_specific_additions():
    m = MatrixImplementationMap()
    m.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)), device_operands=(0,))

    with pytest.raises(ValueError, match="device-specific implementations"):
        m.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)))


def test_add_checks_registration_mode_before_wrapping_an_invalid_rule():
    m = MatrixImplementationMap()
    m.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)), device_operands=(0,))

    with pytest.raises(ValueError, match="device-specific implementations"):
        m.add(ops.X, np.ones(3))


def test_add_rejects_device_specific_implementation_after_unconstrained_addition():
    m = MatrixImplementationMap()
    m.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)))

    with pytest.raises(ValueError, match="unconstrained rule"):
        m.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)), device_operands=(0,))


def test_remove_allows_switching_registration_mode():
    m = MatrixImplementationMap()
    m.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)), device_operands=(0,))
    m.remove(ops.X)

    rule = FixedMatrix(np.eye(2, dtype=complex))
    m.add(ops.X, rule)

    assert m.implementation_for(ops.X, device_operands=(100,)) is rule


def test_supports_is_false_for_unregistered_operation():
    m = MatrixImplementationMap()
    assert not m.supports(ops.X)
    assert m.implementation_for(ops.X, device_operands=(0,)) is None


def test_remove_removes_target_aware_rules():
    m = MatrixImplementationMap()
    m.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)), device_operands=(0,))

    m.remove(ops.X)

    assert not m.supports(ops.X)
    assert m.device_operands_for(ops.X) == frozenset()


def test_copy_preserves_device_specific_implementations_independently():
    m = MatrixImplementationMap()
    rule = FixedMatrix(np.eye(2, dtype=complex))
    m.add(ops.X, rule, device_operands=(0,))

    clone = m.copy()
    clone.remove(ops.X)

    assert m.implementation_for(ops.X, device_operands=(0,)) is rule
    assert clone.implementation_for(ops.X, device_operands=(0,)) is None


def test_copy_device_operand_tables_are_independently_mutable():
    # Regression: copy() must deep-copy the per-operation target-key dict,
    # not just the outer op_cls -> dict mapping, or mutating one map's
    # target-aware registrations for an operation leaks into the other.
    m = MatrixImplementationMap()
    m.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)), device_operands=(0,))

    clone = m.copy()
    clone.add(ops.X, FixedMatrix(np.eye(2, dtype=complex)), device_operands=(1,))

    assert m.device_operands_for(ops.X) == frozenset({(0,)})
    assert clone.device_operands_for(ops.X) == frozenset({(0,), (1,)})


# --- register: rule wrapping (ndarray) --------------------------------------


def test_add_wraps_bare_ndarray_in_fixed_matrix():
    m = MatrixImplementationMap()
    matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    m.add(ops.X, matrix)
    rule = m.implementation_for(ops.X)
    assert isinstance(rule, FixedMatrix)
    assert np.allclose(rule(ops.X), matrix)


def test_add_accepts_ndarray_of_any_square_shape_for_operation():
    # The registry no longer cross-checks a bare ndarray's shape against the
    # operation's arity (e.g. 2**n for an n-subsystem gate): a rule has no
    # way to know the operation's intended dimension in general (a custom
    # qutrit gate registered against a 1-subsystem op class is legitimate),
    # so only squareness (>= 2x2) is validated, in `FixedMatrix`.
    m = MatrixImplementationMap()
    m.add(ops.X, np.eye(4, dtype=complex))
    assert m.implementation_for(ops.X)(ops.X, targets=()).shape == (4, 4)


# --- register: rule wrapping (callable) -------------------------------------


def _accepts_plain(gate):
    return np.eye(2, dtype=complex)


def _accepts_varargs(*args):
    return np.eye(2, dtype=complex)


def _accepts_optional_second(op, extra=None):
    return np.eye(2, dtype=complex)


@pytest.mark.parametrize(
    "rule",
    [
        _accepts_plain,
        _accepts_varargs,
        _accepts_optional_second,
    ],
    ids=["plain", "varargs", "optional_second"],
)
def test_add_accepts_valid_callable_signatures(rule):
    m = MatrixImplementationMap()
    m.add(ops.RX, rule)
    wrapped = m.implementation_for(ops.RX)
    assert not isinstance(wrapped, FixedMatrix)  # wrapped, not stored as a matrix
    assert np.allclose(wrapped(ops.RX(0.3), targets=()), np.eye(2))


def _wrong_shape_zero_args():
    return np.eye(2, dtype=complex)


def test_wrong_shape_callable_fails_at_use_not_registration():
    # add() no longer arity-checks callables; a wrong-shape rule is accepted
    # cleanly and instead fails the first time it is invoked (where the backend
    # wraps it in a MatrixImplementationError). Here we invoke the wrapped rule
    # directly and expect the raw call-time TypeError.
    m = MatrixImplementationMap()
    m.add(ops.RX, _wrong_shape_zero_args)  # accepted at registration
    with pytest.raises(TypeError):
        m.implementation_for(ops.RX)(ops.RX(0.3), targets=())


def test_add_rejects_non_callable_non_ndarray_rule():
    m = MatrixImplementationMap()
    with pytest.raises(
        TypeError, match="MatrixImplementation, np.ndarray, or callable"
    ):
        m.add(ops.X, "not a rule")


@pytest.mark.parametrize("exc", [ValueError, TypeError])
def test_add_accepts_callable_when_signature_is_uninspectable(monkeypatch, exc):
    import fatqat.implementation as implementation

    def raise_exc(_rule):
        raise exc("uninspectable signature")

    monkeypatch.setattr(implementation.inspect, "signature", raise_exc)

    m = MatrixImplementationMap()

    def some_rule(op):
        return np.eye(2, dtype=complex)

    m.add(ops.RX, some_rule)  # must not raise despite uninspectable signature
    assert np.allclose(m.implementation_for(ops.RX)(ops.RX(0.3), targets=()), np.eye(2))


# --- copy -------------------------------------------------------------------


def test_copy_is_independent_of_original():
    m = default_matrix_implementation_map()
    clone = m.copy()

    clone.remove(ops.X)

    assert m.implementation_for(ops.X) is not None
    assert clone.implementation_for(ops.X) is None


def test_copy_preserves_existing_registrations():
    m = default_matrix_implementation_map()
    clone = m.copy()
    assert clone.implementation_for(ops.X) is m.implementation_for(ops.X)


# --- widened contract: rule(op, *, targets=...) -----------------------------


def _targets(dim, n=1):
    reg = QuantumRegister(n, dim=dim)
    return tuple(reg[i] for i in range(n))


def test_fixed_matrix_ignores_targets():
    fm = FixedMatrix(np.eye(2, dtype=complex))
    out = fm(ops.X, targets=_targets(2))
    assert np.allclose(out, np.eye(2))


def test_bare_callable_op_only_still_works():
    m = MatrixImplementationMap()
    m.add(ops.RX, lambda op: np.eye(2, dtype=complex))
    rule = m.implementation_for(ops.RX(0.1))
    assert np.allclose(rule(ops.RX(0.1), targets=_targets(2)), np.eye(2))


def test_targets_aware_callable_receives_refs():
    seen = {}

    def rule(op, targets):
        seen["dim"] = targets[0].register.dim
        return np.eye(targets[0].register.dim, dtype=complex)

    m = MatrixImplementationMap()
    m.add(ops.X, rule)
    out = m.implementation_for(ops.X)(ops.X, targets=_targets(3))
    assert seen["dim"] == 3
    assert out.shape == (3, 3)


def test_dimensioned_matrix_derives_dims():
    dm = _DimMatrix(lambda dims: np.eye(dims[0], dtype=complex))
    out = dm(ops.X, targets=_targets(3))
    assert out.shape == (3, 3)


def test_bare_ndarray_non_power_of_two_registers():
    m = MatrixImplementationMap()
    m.add(ops.X, np.eye(3, dtype=complex))  # 3x3 for a custom qutrit rule
    assert m.implementation_for(ops.X)(ops.X, targets=_targets(3)).shape == (3, 3)


def test_non_square_ndarray_still_rejected():
    m = MatrixImplementationMap()
    with pytest.raises(ValueError):
        m.add(ops.X, np.ones((2, 3), dtype=complex))


# --- Shift/Clock/Sum: dimension-generic gates -------------------------------


def _qutrit_targets(n):
    reg = QuantumRegister(n, dim=3)
    return tuple(reg[i] for i in range(n))


@pytest.mark.parametrize("theta", [0.0, -0.42])
def test_beam_splitter_matches_full_truncated_generator(theta):
    # Compare all sectors, including totals above the single-mode cutoff.
    dim, phi = 7, 0.37
    lower = np.diag(np.sqrt(np.arange(1, dim)), 1)
    hop = np.exp(1j * phi) * np.kron(lower, lower.T)
    expected = scipy.linalg.expm(theta * (hop - hop.conj().T))

    np.testing.assert_allclose(
        beam_splitter_matrix(dim, theta, phi), expected, rtol=0, atol=1e-12
    )


def test_clock_matrix_qutrit_phases():
    c = clock_matrix(3, 1)
    omega = np.exp(2j * np.pi / 3)
    assert np.allclose(np.diag(c), [1, omega, omega**2])


def test_sum_matrix_controlled_add_qutrits():
    s = sum_matrix((3, 3))
    # |i,j> -> |i, (i+j) mod 3>; local index = i*3 + j (operand0 = control = MSB).
    # |2,2> (index 8) -> |2, (2+2)%3=1> (index 2*3+1 = 7).
    vec = np.zeros(9, dtype=complex)
    vec[8] = 1.0
    out = s @ vec
    assert np.argmax(np.abs(out)) == 7


def test_sum_matrix_mismatched_dims_raises():
    with pytest.raises(ValueError):
        sum_matrix((3, 2))


def test_default_map_has_new_gates():
    m = default_matrix_implementation_map()
    assert m.implementation_for(ops.Shift(1))(
        ops.Shift(1), targets=_qutrit_targets(1)
    ).shape == (3, 3)
    assert m.implementation_for(ops.Clock(1))(
        ops.Clock(1), targets=_qutrit_targets(1)
    ).shape == (3, 3)
    assert m.implementation_for(ops.Sum)(ops.Sum, targets=_qutrit_targets(2)).shape == (
        9,
        9,
    )


def test_shift_reduces_to_x_at_dim2():
    m = default_matrix_implementation_map()
    qb = QuantumRegister(1, dim=2)
    got = m.implementation_for(ops.Shift(1))(ops.Shift(1), targets=(qb[0],))
    assert np.allclose(got, np.array([[0, 1], [1, 0]], dtype=complex))


def test_swap_levels_matrix_qutrit():
    m = swap_levels_matrix(3, 0, 2)
    expected = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=complex)
    assert np.allclose(m, expected)


def test_swap_levels_reduces_to_x_at_dim2():
    got = swap_levels_matrix(2, 0, 1)
    assert np.allclose(got, np.array([[0, 1], [1, 0]], dtype=complex))


def test_default_map_has_swap_levels():
    m = default_matrix_implementation_map()
    got = m.implementation_for(ops.SwapLevels(0, 1))(
        ops.SwapLevels(0, 1), targets=_qutrit_targets(1)
    )
    assert got.shape == (3, 3)


def test_fourier_matrix_qutrit_is_unitary_dft():
    f = fourier_matrix(3)
    omega = np.exp(2j * np.pi / 3)
    expected = np.array(
        [[1, 1, 1], [1, omega, omega**2], [1, omega**2, omega**4]], dtype=complex
    ) / np.sqrt(3)
    assert np.allclose(f, expected)
    assert np.allclose(f @ f.conj().T, np.eye(3))


def test_fourierdg_is_conjugate_transpose_of_fourier():
    f = fourier_matrix(3)
    fdg = fourierdg_matrix(3)
    assert np.allclose(fdg, f.conj().T)
    assert np.allclose(f @ fdg, np.eye(3))


def test_fourier_reduces_to_h_at_dim2():
    f = fourier_matrix(2)
    h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    assert np.allclose(f, h)
    assert np.allclose(fourierdg_matrix(2), h)


def test_default_map_has_fourier_and_fourierdg():
    m = default_matrix_implementation_map()
    got_f = m.implementation_for(ops.Fourier)(ops.Fourier, targets=_qutrit_targets(1))
    got_fdg = m.implementation_for(ops.InverseFourier)(
        ops.InverseFourier, targets=_qutrit_targets(1)
    )
    assert got_f.shape == (3, 3)
    assert got_fdg.shape == (3, 3)


def test_subspace_rx_matches_rx_block_on_dim3_subspace():
    theta = 0.5
    m = subspace_rx_matrix(3, (0, 2), theta)
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    expected = np.array([[c, 0, -1j * s], [0, 1, 0], [-1j * s, 0, c]], dtype=complex)
    assert np.allclose(m, expected)


def test_subspace_ry_matches_ry_block_on_dim3_subspace():
    theta = 0.5
    m = subspace_ry_matrix(3, (1, 2), theta)
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    expected = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=complex)
    assert np.allclose(m, expected)


def test_subspace_rz_matches_rz_block_on_dim3_subspace():
    theta = 0.5
    m = subspace_rz_matrix(3, (0, 1), theta)
    expected = np.array(
        [[np.exp(-1j * theta / 2), 0, 0], [0, np.exp(1j * theta / 2), 0], [0, 0, 1]],
        dtype=complex,
    )
    assert np.allclose(m, expected)


def test_subspace_rotations_reduce_to_qubit_rotations_at_dim2():
    # Inline the same RX/RY/RZ formulas implementation/matrices.py's _rx/_ry/_rz
    # use, matching this file's existing convention (see test_parametric_rx_reads_theta)
    # of asserting against the hand-written expected matrix rather than
    # importing the private rule function.
    theta = 0.7
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    assert np.allclose(
        subspace_rx_matrix(2, (0, 1), theta), [[c, -1j * s], [-1j * s, c]]
    )
    assert np.allclose(subspace_ry_matrix(2, (0, 1), theta), [[c, -s], [s, c]])
    assert np.allclose(
        subspace_rz_matrix(2, (0, 1), theta),
        [[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]],
    )


@pytest.mark.parametrize("op_cls", [ops.SubspaceRX, ops.SubspaceRY, ops.SubspaceRZ])
def test_default_map_has_subspace_rotations(op_cls):
    m = default_matrix_implementation_map()
    op = op_cls(0.4, (0, 2))
    got = m.implementation_for(op)(op, targets=_qutrit_targets(1))
    assert got.shape == (3, 3)


def test_cclock_matrix_qutrits():
    m = cclock_matrix((3, 3), 1)
    omega = np.exp(2j * np.pi / 3)
    # local index i*3+k; diagonal entry omega^((i*k) mod 3)
    expected_diag = [omega ** ((i * k) % 3) for i in range(3) for k in range(3)]
    assert np.allclose(np.diag(m), expected_diag)


def test_cclock_reduces_to_cz_at_dim2():
    m = cclock_matrix((2, 2), 1)
    assert np.allclose(m, np.diag([1, 1, 1, -1]))


def test_cclock_accepts_unequal_dimensions():
    m = cclock_matrix((3, 2), 1)
    assert m.shape == (6, 6)
    # unitary (diagonal, unit modulus)
    assert np.allclose(np.abs(np.diag(m)), 1.0)


def test_cclock_power_reduces_modulo_target_dim():
    assert np.allclose(cclock_matrix((3, 3), 4), cclock_matrix((3, 3), 1))


def test_default_map_has_cclock():
    m = default_matrix_implementation_map()
    got = m.implementation_for(ops.CClock(1))(ops.CClock(1), targets=_qutrit_targets(2))
    assert got.shape == (9, 9)


def test_default_map_cclock_unequal_dims_reads_correct_targets():
    # Regresses a control/target dim swap in _cclock_rule: the two orderings
    # of (d_c, d_t) both give shape (6, 6) but different diagonal values, so
    # only checking shape (as test_cclock_accepts_unequal_dimensions does on
    # the raw builder) would not catch targets[0]/targets[1] being read in
    # the wrong order.
    m = default_matrix_implementation_map()
    qt = QuantumRegister(1, dim=3)
    qb = QuantumRegister(1, dim=2)
    op = ops.CClock(1)
    got = m.implementation_for(op)(op, targets=(qt[0], qb[0]))
    assert got.shape == (6, 6)
    omega_2 = np.exp(2j * np.pi / 2)
    expected_diag = [omega_2 ** ((i * k * 1) % 2) for i in range(3) for k in range(2)]
    assert np.allclose(np.diag(got), expected_diag)


def test_batched_sweep_rule_applies_only_to_its_registered_class():
    class _SubclassRX(ops.RX):
        pass

    impl_map = default_matrix_implementation_map()
    rx_rule = impl_map.implementation_for(ops.RX)
    assert rx_rule._batch_builder(ops.RX(0.1)) is not None
    # Re-registering the keyed rule for another class keeps its kernel key but
    # not its batched twin, which may read fields the subclass redefines.
    assert rx_rule._batch_builder(_SubclassRX(0.1)) is None
    assert impl_map.implementation_for(ops.H)._batch_builder(ops.H) is None
    custom = MatrixImplementationMap()
    custom.add(ops.RX, lambda op: np.eye(2, dtype=complex))
    assert custom.implementation_for(ops.RX)._batch_builder(ops.RX(0.1)) is None
