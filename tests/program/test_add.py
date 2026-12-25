"""Tests Program.add operation insertion, target resolution, and validation."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

import fatqat as fq
from fatqat.program import Program, _AppliedOperation
import fatqat.operations as ops
from fatqat.registers import (
    ClassicalRegister,
    GridRegister,
    QuantumRegister,
    RegisterView,
)


def test_add_single_operand_int():
    p = Program(2)
    result = p.add(ops.H, 0)
    assert result is None
    assert len(p._instructions) == 1
    ao = p._instructions[0]
    assert isinstance(ao, _AppliedOperation)
    assert ao.operation is ops.H
    assert ao.targets == (p.quantum_registers[0][0],)


def test_add_multi_operand_tuple():
    p = Program(2)
    p.add(ops.CZ, (0, 1))
    ao = p._instructions[0]
    assert ao.targets == (p.quantum_registers[0][0], p.quantum_registers[0][1])


def test_add_parametric_gate():
    p = Program(1)
    p.add(ops.RX(0.2), 0)
    assert p._instructions[0].operation.theta == 0.2


def test_add_rejects_variadic_positional():
    p = Program(2)
    with pytest.raises(TypeError):
        p.add(ops.CZ, 0, 1)  # variadic not supported


def test_add_wrong_arity_raises():
    p = Program(2)
    with pytest.raises(ValueError):
        p.add(ops.CZ, 0)  # CZ needs 2 targets


def test_add_rejects_non_operation():
    p = Program(1)
    with pytest.raises(TypeError):
        p.add(ops.RX, 0)  # passed the class, not an instance


def test_add_rejects_int_target_with_multiple_quantum_registers():
    qr0 = QuantumRegister(1, name="a")
    qr1 = QuantumRegister(1, name="b")
    p = Program([qr0, qr1])

    with pytest.raises(TypeError, match="explicit RegisterRef"):
        p.add(ops.X, 0)


def test_add_rejects_duplicate_qubit_targets():
    p = Program(2)
    with pytest.raises(ValueError, match="more than once"):
        p.add(ops.CZ, (0, 0))


def test_add_accepts_explicit_refs_across_multiple_quantum_registers():
    qr0 = QuantumRegister(1, name="a")
    qr1 = QuantumRegister(1, name="b")
    p = Program([qr0, qr1])

    p.add(ops.X, qr0[0])
    p.add(ops.X, qr1[0])

    assert p._instructions[0].targets == (qr0[0],)
    assert p._instructions[1].targets == (qr1[0],)


def test_add_swap_levels_out_of_range_raises():
    qr = QuantumRegister(1, dim=3)
    p = Program([qr])
    with pytest.raises(ValueError, match="0 <= j, k < dim"):
        p.add(ops.SwapLevels(0, 5), 0)


def test_add_swap_levels_in_range_succeeds():
    qr = QuantumRegister(1, dim=3)
    p = Program([qr])
    p.add(ops.SwapLevels(0, 2), 0)
    assert p._instructions[0].operation.j == 0


@pytest.mark.parametrize("op_cls", [ops.SubspaceRX, ops.SubspaceRY, ops.SubspaceRZ])
def test_add_subspace_rotation_out_of_range_raises(op_cls):
    qr = QuantumRegister(1, dim=3)
    p = Program([qr])
    with pytest.raises(ValueError, match="0 <= j, k < dim"):
        p.add(op_cls(0.3, (1, 3)), 0)


@pytest.mark.parametrize("op_cls", [ops.SubspaceRX, ops.SubspaceRY, ops.SubspaceRZ])
def test_add_subspace_rotation_in_range_succeeds(op_cls):
    qr = QuantumRegister(1, dim=3)
    p = Program([qr])
    p.add(op_cls(0.3, (1, 2)), 0)
    assert p._instructions[0].operation.subspace == (1, 2)


# ---------------------------------------------------------------------------
# RegisterView target acceptance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op",
    [
        ops.I,
        ops.H,
        ops.S,
        ops.Sdg,
        ops.SX,
        ops.T,
        ops.Tdg,
        ops.X,
        ops.Y,
        ops.Z,
        ops.RX(0.1),
        ops.RY(0.1),
        ops.RZ(0.1),
        ops.Phase(0.1),
        ops.U(0.1, 0.2, 0.3),
        ops.U1(0.1),
        ops.U2(0.1, 0.2),
        ops.U3(0.1, 0.2, 0.3),
        ops.Shift(1),
        ops.Clock(1),
        ops.SwapLevels(0, 2),
        ops.Fourier,
        ops.InverseFourier,
        ops.SubspaceRX(0.1, (0, 2)),
        ops.SubspaceRY(0.1, (0, 2)),
        ops.SubspaceRZ(0.1, (0, 2)),
    ],
)
def test_add_accepts_view_for_unary_gates(op):
    # Program.add is dimension-agnostic for ordinary matrix gates; dim=3 also
    # accommodates the level-selective gates in this shared contract table.
    qudits = GridRegister(2, 2, name="qudits", dim=3)
    p = Program([qudits])
    p.add(op, qudits.row(0))
    ao = p._instructions[0]
    assert ao.targets == (qudits.row(0),)


@pytest.mark.parametrize(
    "op",
    [
        ops.CX,
        ops.CZ,
        ops.Swap,
        ops.CY,
        ops.CS,
        ops.iSwap,
        ops.CPhase(0.1),
        ops.Sum,
        ops.CClock(1),
    ],
)
def test_add_accepts_view_pair_for_binary_gates(op):
    qudits = GridRegister(2, 2, name="qudits", dim=3)
    p = Program([qudits])
    p.add(op, (qudits.row(0), qudits.row(1)))
    ao = p._instructions[0]
    assert ao.targets == (qudits.row(0), qudits.row(1))


@pytest.mark.parametrize("op", [ops.CCX, ops.CSwap])
def test_add_accepts_views_for_ternary_gates(op):
    qubits = GridRegister(3, 2, name="qubits")
    p = Program([qubits])
    views = tuple(qubits.row(row) for row in range(3))
    p.add(op, views)
    assert p._instructions[0].targets == views


def test_accepts_views_is_deprecated_and_has_no_effect():
    with pytest.warns(DeprecationWarning, match="accepts_views is deprecated"):
        assert ops.X.accepts_views
    with pytest.warns(DeprecationWarning, match="accepts_views is deprecated"):

        class Refusing(ops.CustomOperation):
            name = "Refusing"
            accepts_views = False

    qubits = GridRegister(2, 2, name="qubits")
    p = Program([qubits])
    p.add(Refusing(), qubits.row(0))
    assert len(p._instructions[0]) == 2


@pytest.mark.parametrize(
    "views",
    [
        lambda q, g: (q[[0, 2]], q[[1, 3]]),
        lambda q, g: (q[[3, 1]], q[0:4:2]),
        lambda q, g: (g.row(0), q[[0, 1, 2]]),
        lambda q, g: (g.row(1), g[[2, 1, 0]]),
        lambda q, g: (g.column(0), g[[1, 4]]),
        lambda q, g: (g.block((0, 1), (0, 3)), g.block((1, 2), (0, 3))),
    ],
)
def test_add_accepts_disjoint_equal_length_views_of_any_kind(views):
    qubits = QuantumRegister(4, name="q")
    grid = GridRegister(2, 3, name="g")
    p = Program([qubits, grid])
    targets = views(qubits, grid)
    p.add(ops.CZ, targets)
    assert p._instructions[0].targets == targets


@pytest.mark.parametrize(
    ("views", "match"),
    [
        (lambda q, g: (q[[0, 1]], q[[1, 2]]), "appears more than once"),
        (lambda q, g: (g.row(0), g[[3, 4, 0]]), "appears more than once"),
        (lambda q, g: (q.all(), q.all()), "appears more than once"),
        (
            lambda q, g: (g.block((0, 2), (0, 1)), g.block((1, 2), (0, 2))),
            "appears more than once",
        ),
        (lambda q, g: (q[[0, 2]], q[[1]]), "unequal length"),
        (lambda q, g: (g.row(0), q.all()), "unequal length"),
        (lambda q, g: (q[0], q[[1, 3]]), "mixes a scalar target with a view"),
    ],
)
def test_add_rejects_incompatible_views(views, match):
    qubits = QuantumRegister(4, name="q")
    grid = GridRegister(2, 3, name="g")
    p = Program([qubits, grid])
    with pytest.raises(ValueError, match=match):
        p.add(ops.CZ, views(qubits, grid))


@pytest.mark.parametrize(
    ("select", "expected"),
    [(lambda q: q.all(), (0, 1, 2)), (lambda q: q[[2, 0]], (2, 0))],
)
@pytest.mark.parametrize("op", [ops.Put, ops.Reset, ops.Barrier])
def test_add_expands_sole_view_for_variable_arity_operation(op, select, expected):
    qubits = QuantumRegister(3)
    p = Program([qubits])
    p.add(op, select(qubits))
    (step,) = p._instructions
    assert step.targets == tuple(qubits[i] for i in expected)


def test_add_barrier_without_targets_covers_every_quantum_slot():
    first = QuantumRegister(2, name="a")
    second = GridRegister(1, 2, name="b")
    p = Program([first, second])
    p.add(ops.Barrier)
    p.add(type(ops.Barrier)())
    every_slot = (first[0], first[1], second[0], second[1])
    assert [step.targets for step in p._instructions] == [every_slot, every_slot]
    with pytest.raises(ValueError, match="at least one target"):
        p.add(ops.Reset)
    with pytest.raises(ValueError, match="at least one target"):
        Program(0).add(ops.Barrier)


def test_add_rejects_multiple_views_for_variable_arity_operation():
    qubits = GridRegister(2, 2)
    p = Program([qubits])
    with pytest.raises(ValueError, match="sole target expression"):
        p.add(ops.Put, (qubits.row(0), qubits.row(1)))


def _broadcast_cases():
    vector = fq.ParameterVector("a", 2)
    return [
        (fq.broadcast(ops.RY, [0.1, 0.2]), [ops.RY(0.1), ops.RY(0.2)]),
        (fq.broadcast(ops.RY, theta=[0.1, 0.2]), [ops.RY(0.1), ops.RY(0.2)]),
        (
            fq.broadcast(ops.RY, np.array([0.1, vector[1]])),
            [ops.RY(0.1), ops.RY(vector[1])],
        ),
        (fq.broadcast(ops.RY, np.array([1, 2])), [ops.RY(1), ops.RY(2)]),
        (fq.broadcast(ops.RY, [1, 2]), [ops.RY(1), ops.RY(2)]),
        (fq.broadcast(ops.RY, [1, 0.5]), [ops.RY(1), ops.RY(0.5)]),
        (fq.broadcast(ops.RY, vector), [ops.RY(vector[0]), ops.RY(vector[1])]),
        (
            fq.broadcast(ops.U, [0.1, 0.2], 0.3, lam=np.array([0.4, 0.5])),
            [ops.U(0.1, 0.3, 0.4), ops.U(0.2, 0.3, 0.5)],
        ),
    ]


@pytest.mark.parametrize(("broadcast", "expected"), _broadcast_cases())
def test_add_broadcast_gives_element_i_entry_i_of_each_value(broadcast, expected):
    qubits = QuantumRegister(3)
    p = Program([qubits])
    p.add(broadcast, qubits[[2, 0]])
    (step,) = p._instructions
    operations = [element.operation for element in step.elements()]
    assert operations == expected
    assert [type(operation.theta) for operation in operations] == [
        type(operation.theta) for operation in expected
    ]


@pytest.mark.parametrize(
    ("broadcast", "targets", "match"),
    [
        (
            lambda: fq.broadcast(ops.RY, [0.1, 0.2]),
            lambda q: q[[0, 1, 2]],
            "length 2 for views of length 3",
        ),
        (
            lambda: fq.broadcast(ops.CPhase, [0.1]),
            lambda q: (q[0:2], q[2:4]),
            "length 1 for",
        ),
        (lambda: fq.broadcast(ops.RY, [0.1]), lambda q: q[0], "single targets"),
        (lambda: fq.broadcast(_Move, [(0.0, 1.0)]), lambda q: q[[0]], "variable"),
        (lambda: fq.broadcast(ops.U, [0.1], [0.2, 0.3], 0.0), None, "lengths"),
        (lambda: fq.broadcast(ops.RY, 0.1), None, "no value per element"),
        (lambda: fq.broadcast(ops.RY, []), None, "no elements"),
        (lambda: fq.broadcast(ops.SwapLevels, [0, 1], [1, 1]), None, "j != k"),
        (
            lambda: fq.broadcast(ops.SwapLevels, np.array([0, 1]), np.array([1, 1])),
            None,
            "j != k",
        ),
        (
            lambda: fq.broadcast(ops.SwapLevels, [0, 0], [1, 5]),
            lambda q: q[0:2],
            "invalid for target dimension",
        ),
    ],
)
def test_add_rejects_a_broadcast_that_does_not_fit(broadcast, targets, match):
    qubits = QuantumRegister(4)
    p = Program([qubits])
    with pytest.raises(ValueError, match=match):
        p.add(broadcast(), targets(qubits))
    assert not p._instructions


@pytest.mark.parametrize(
    ("operation_type", "arguments", "match"),
    [
        (ops.RY(0.1), ([0.1],), "takes an Operation subclass"),
        (list, ([0.1],), "takes an Operation subclass"),
        (ops.RY, ([0.1], [0.2]), "too many positional arguments"),
        (ops.RY, ([0.1, True],), "must be a real number"),
        (ops.RY, (np.array([False, True]),), "must be a real number"),
        (ops.RY, (np.array([0.1, 0.2j]),), "must be a real number"),
        (ops.RY, (np.array([[0.1], [0.2]]),), "must be a real number"),
    ],
)
def test_broadcast_rejects_what_does_not_fit_a_constructor(
    operation_type, arguments, match
):
    with pytest.raises(TypeError, match=match):
        fq.broadcast(operation_type, *arguments)


@dataclass(frozen=True)
class _Label(ops.CustomOperation):
    name = "Label"
    num_subsystems = 1
    value: object


@dataclass(frozen=True)
class _Move(ops.CustomOperation):
    name = "Move"
    num_subsystems = None
    positions: object


@dataclass(frozen=True)
class _Place(ops.CustomOperation):
    name = "Place"
    position: tuple[float, float]
    zone: str

    def __post_init__(self):
        if not (isinstance(self.position, tuple) and len(self.position) == 2):
            raise ValueError(f"Place.position must be (x, y), got {self.position!r}")


@dataclass(frozen=True, init=False)
class _Scaled(ops.CustomOperation):
    name = "Scaled"
    value: float

    def __init__(self, value, scale):
        object.__setattr__(self, "value", value * scale)


def test_add_broadcast_of_custom_operations_gives_each_element_its_entry():
    qubits = QuantumRegister(3)
    p = Program([qubits])
    p.add(fq.broadcast(_Place, [(0.0, 167.5), (14.0, 167.5)], "E1"), qubits[[0, 2]])
    p.add(fq.broadcast(_Scaled, [1, 2, 3], scale=10), qubits.all())
    p.add(fq.broadcast(_Label, [(1, 2), [3]]), qubits[[1, 0]])
    p.add(fq.broadcast(_Place, (1.0, 2.0), ["E1", "E2"]), qubits[[0, 1]])
    p.add(_Label((1, 2)), qubits[[1, 0]])
    elements = [
        element.operation for step in p._instructions for element in step.elements()
    ]
    assert elements == [
        _Place((0.0, 167.5), "E1"),
        _Place((14.0, 167.5), "E1"),
        _Scaled(1, 10),
        _Scaled(2, 10),
        _Scaled(3, 10),
        _Label((1, 2)),
        _Label([3]),
        _Place((1.0, 2.0), "E1"),
        _Place((1.0, 2.0), "E2"),
        _Label((1, 2)),
        _Label((1, 2)),
    ]
    with pytest.raises(ValueError, match="must be \\(x, y\\), got 0.0"):
        p.add(fq.broadcast(_Place, [0.0, (1.0, 2.0)], "E1"), qubits[[0, 2]])
    with pytest.raises(ValueError, match="got 0.0"):
        fq.broadcast(_Place, [(1.0, 2.0), 0.0], "E1")
    with pytest.raises(TypeError, match="real number"):
        fq.broadcast(ops.RY, [0.1, "a"])


def test_instructions_give_the_broadcast_as_the_operation():
    qubits = QuantumRegister(3)
    p = Program([qubits])
    p.add(fq.broadcast(ops.U, [0.1, 0.2], phi=0.3, lam=[0.4, 0.5]), qubits[[2, 0]])
    (instruction,) = p.instructions
    broadcast = instruction.operation
    assert isinstance(broadcast, fq.Broadcast)
    assert not isinstance(broadcast, ops.Operation)
    assert broadcast.operation_type is ops.U
    assert len(broadcast) == 2
    assert broadcast.element(1) == ops.U(0.2, 0.3, 0.5)
    assert instruction.targets == (qubits[[2, 0]],)


def test_add_view_runs_target_dependent_validation():
    qudits = GridRegister(1, 2, name="qudits", dim=3)
    p = Program([qudits])
    with pytest.raises(ValueError, match="invalid for target dimension 3"):
        p.add(ops.SwapLevels(0, 3), qudits.row(0))


def test_add_rejects_view_from_foreign_program():
    qubits = GridRegister(2, 2, name="qubits")
    p = Program([qubits])
    foreign_qubits = GridRegister(2, 2, name="foreign")  # not in p.quantum_registers
    with pytest.raises(ValueError):
        p.add(ops.RX(0.1), foreign_qubits.row(0))


def test_add_rejects_classical_view_as_target_or_condition():
    qubits = QuantumRegister(2)
    bits = ClassicalRegister(2)
    p = Program([qubits], [bits])
    with pytest.raises(TypeError, match="outputs of Program.measure"):
        p.add(ops.X, bits[0:2])
    with pytest.raises(TypeError, match="must be int or RegisterRef"):
        p.add(ops.X, 0, condition=(bits[0:2], 1))


def test_add_view_target_is_not_treated_as_scalar_ref():
    qubits = GridRegister(1, 2, name="qubits")
    p = Program([qubits])
    p.add(ops.RX(0.1), qubits.row(0))
    ao = p._instructions[0]
    assert isinstance(ao.targets[0], RegisterView)


def test_add_rejects_scalar_view_mixture_for_two_target_op():
    qubits = GridRegister(2, 2, name="qubits")
    p = Program([qubits])
    with pytest.raises(ValueError, match="mixes a scalar target with a view"):
        p.add(ops.CX, (qubits.row(1), qubits[0]))


def test_add_targets_optional_for_zero_arity_operation():
    @dataclass(frozen=True)
    class _ZeroArityProbe(ops.Operation):
        name: ClassVar[str] = "ZeroArityProbe"
        num_subsystems: ClassVar[int] = 0

    p = Program(1)
    p.add(_ZeroArityProbe())
    assert p._instructions[0].targets == ()


def test_add_accepts_list_targets():
    p = Program(2)
    p.add(ops.CZ, [0, 1])
    assert p._instructions[0].targets == (
        p.quantum_registers[0][0],
        p.quantum_registers[0][1],
    )


def test_measure_accepts_list_operands():
    p = Program(2, 2)
    p.measure([0, 1], [0, 1])
    m = p._instructions[0]
    assert m.targets == (p.quantum_registers[0][0], p.quantum_registers[0][1])
    assert m.outputs == (p.classical_registers[0][0], p.classical_registers[0][1])


def test_integer_operand_with_no_registers_names_the_real_fix():
    p = Program(0, 2)
    with pytest.raises(TypeError, match="has no quantum register"):
        p.add(ops.H, 0)
    p2 = Program(1, 0)
    with pytest.raises(TypeError, match="has no classical register"):
        p2.add(ops.X, 0, condition=(0, 1))


def test_add_measurement_points_to_program_measure():
    from fatqat.operations import Measurement

    p = Program(1, 1)
    with pytest.raises(TypeError, match="program.measure"):
        p.add(Measurement)
    with pytest.raises(TypeError, match="program.measure"):
        p.add(
            Measurement(
                targets=(p.quantum_registers[0][0],),
                outputs=(p.classical_registers[0][0],),
            )
        )
