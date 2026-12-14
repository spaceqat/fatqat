"""Tests the applied-operation records and Measurement value object validation."""

from dataclasses import dataclass
from typing import ClassVar

import pytest

from fatqat import broadcast
from fatqat.registers import GridRegister, QuantumRegister, ClassicalRegister
import fatqat.operations as ops
from fatqat.operations import Measurement
from fatqat.program import _AppliedOperation, _AppliedOperationArray


def test_applied_operation_accepts_correct_arity():
    qr = QuantumRegister(2)
    ao = _AppliedOperation(operation=ops.CX, targets=(qr[0], qr[1]))
    assert ao.operation is ops.CX
    assert ao.targets == (qr[0], qr[1])
    assert ao.condition is None


def test_applied_operation_wrong_arity_raises():
    qr = QuantumRegister(2)
    with pytest.raises(ValueError):
        _AppliedOperation(operation=ops.X, targets=(qr[0], qr[1]))  # X is 1-qubit
    with pytest.raises(ValueError):
        _AppliedOperation(operation=ops.CX, targets=(qr[0],))  # CX is 2-qubit


def test_applied_operation_rejects_duplicate_targets():
    qr = QuantumRegister(1)
    with pytest.raises(ValueError, match="appears more than once"):
        _AppliedOperation(operation=ops.CX, targets=(qr[0], qr[0]))


def test_measurement_fields():
    qr = QuantumRegister(1)
    cr = ClassicalRegister(1)
    m = Measurement(targets=(qr[0],), outputs=(cr[0],))
    assert m.targets == (qr[0],)
    assert m.outputs == (cr[0],)


def test_validate_targets_default_is_noop():
    qr = QuantumRegister(2)
    ao = _AppliedOperation(operation=ops.CX, targets=(qr[0], qr[1]))
    assert ao.operation is ops.CX  # constructing did not raise


def test_validate_targets_hook_is_called_with_resolved_targets():
    @dataclass(frozen=True)
    class _Probe(ops.Operation):
        name: ClassVar[str] = "Probe"
        num_subsystems: ClassVar[int] = 1

        def validate_targets(self, targets):
            raise ValueError(f"probe saw dim {targets[0].register.dim}")

    qr = QuantumRegister(1, dim=3)
    with pytest.raises(ValueError, match="probe saw dim 3"):
        _AppliedOperation(operation=_Probe(), targets=(qr[0],))


# ---------------------------------------------------------------------------
# Operation on views: _AppliedOperationArray
# ---------------------------------------------------------------------------


def test_applied_operation_array_accepts_view_for_view_capable_operation():
    qubits = GridRegister(2, 2, name="qubits")
    ao = _AppliedOperationArray(operation=ops.RX(0.1), targets=(qubits.row(0),))
    assert ao.targets == (qubits.row(0),)


def test_applied_operation_array_elements_take_entry_i_on_member_i():
    qubits = QuantumRegister(4)
    condition = ((ClassicalRegister(1)[0], 1),)
    array = _AppliedOperationArray(
        operation=broadcast(ops.CPhase, [0.1, 0.2]),
        targets=(qubits[[3, 0]], qubits[[1, 2]]),
        condition=condition,
    )
    assert len(array) == 2
    assert array.elements() == (
        _AppliedOperation(ops.CPhase(0.1), (qubits[3], qubits[1]), condition),
        _AppliedOperation(ops.CPhase(0.2), (qubits[0], qubits[2]), condition),
    )


def test_applied_operation_array_rejects_view_for_structural_operation():
    qubits = GridRegister(2, 2, name="qubits")
    with pytest.raises(ValueError):
        _AppliedOperationArray(operation=ops.Reset, targets=(qubits.row(0),))


def test_applied_operation_array_view_arity_checked_before_scalar_validation():
    # CX/CZ expect exactly 2 target *expressions*; a view counts as one
    # expression regardless of how many members it selects.
    qubits = GridRegister(2, 2, name="qubits")
    with pytest.raises(ValueError):
        _AppliedOperationArray(operation=ops.CX, targets=(qubits.row(0),))


def test_applied_operation_array_validates_targets_once_on_first_element():
    qubits = GridRegister(2, 2, name="qubits")
    calls = []

    @dataclass(frozen=True)
    class _Probe(ops.Operation):
        name: ClassVar[str] = "ProbeCX"
        num_subsystems: ClassVar[int] = 2
        _accepts_views: ClassVar[bool] = True

        def validate_targets(self, targets):
            calls.append(targets)

    ao = _AppliedOperationArray(
        operation=_Probe(), targets=(qubits.row(0), qubits.row(1))
    )
    assert ao.targets == (qubits.row(0), qubits.row(1))
    assert calls == [(qubits[0], qubits[2])]


# ---------------------------------------------------------------------------
# View compatibility (equal length, no element repeated across the views) is
# checked once at construction, not deferred to backend expansion.
# ---------------------------------------------------------------------------


def test_applied_operation_array_rejects_same_view_repeated():
    qubits = GridRegister(2, 2, name="qubits")
    with pytest.raises(ValueError, match="appears more than once"):
        _AppliedOperationArray(operation=ops.CX, targets=(qubits.row(0), qubits.row(0)))


def test_applied_operation_array_accepts_disjoint_views_of_different_kinds():
    qubits = GridRegister(3, 3, name="qubits")
    other = QuantumRegister(3, name="other")
    targets = (qubits.row(0), qubits.block((1, 2), (0, 3)), other.all())
    ao = _AppliedOperationArray(operation=ops.CCX, targets=targets)
    assert ao.targets == targets


def test_applied_operation_array_rejects_unequal_cardinality_across_registers():
    small = GridRegister(2, 3, name="small")
    large = GridRegister(2, 5, name="large")
    with pytest.raises(ValueError, match="unequal length"):
        _AppliedOperationArray(operation=ops.CX, targets=(small.row(0), large.row(0)))


def test_applied_operation_array_accepts_disjoint_rows_same_register():
    qubits = GridRegister(2, 2, name="qubits")
    ao = _AppliedOperationArray(
        operation=ops.CX, targets=(qubits.row(0), qubits.row(1))
    )
    assert ao.targets == (qubits.row(0), qubits.row(1))


def test_applied_operation_array_validates_nonfirst_ternary_view_pair():
    first = GridRegister(1, 2, name="first")
    other = GridRegister(2, 2, name="other")
    with pytest.raises(ValueError, match="appears more than once"):
        _AppliedOperationArray(
            operation=ops.CCX,
            targets=(first.row(0), other.row(0), other.row(0)),
        )


def test_applied_operation_array_rejects_scalar_view_mixture_for_ternary_gate():
    qubits = GridRegister(3, 2, name="qubits")
    with pytest.raises(ValueError, match="mixes a scalar target with a view"):
        _AppliedOperationArray(
            operation=ops.CCX,
            targets=(qubits.row(0), qubits.row(1), qubits[4]),
        )


def test_applied_operation_array_rejects_overlapping_blocks():
    qubits = GridRegister(2, 3, name="qubits")
    first = qubits.block(rows=(0, 2), cols=(0, 2))
    second = qubits.block(rows=(0, 2), cols=(1, 3))  # shares column 1
    with pytest.raises(ValueError, match="appears more than once"):
        _AppliedOperationArray(operation=ops.CX, targets=(first, second))


def test_applied_operation_array_accepts_non_overlapping_equal_size_blocks():
    qubits = GridRegister(2, 4, name="qubits")
    first = qubits.block(rows=(0, 2), cols=(0, 2))
    second = qubits.block(rows=(0, 2), cols=(2, 4))
    ao = _AppliedOperationArray(operation=ops.CX, targets=(first, second))
    assert ao.targets == (first, second)


def test_applied_operation_array_rejects_all_paired_with_all():
    qubits = GridRegister(2, 2, name="qubits")
    with pytest.raises(ValueError, match="appears more than once"):
        _AppliedOperationArray(operation=ops.CX, targets=(qubits.all(), qubits.all()))


def test_zero_arity_operation_class_is_legal():
    @dataclass(frozen=True)
    class _ZeroArityProbe(ops.Operation):
        name: ClassVar[str] = "ZeroArityProbe"
        num_subsystems: ClassVar[int] = 0

    ao = _AppliedOperation(operation=_ZeroArityProbe(), targets=())
    assert ao.targets == ()


def test_zero_arity_operation_rejects_any_target():
    @dataclass(frozen=True)
    class _ZeroArityProbe2(ops.Operation):
        name: ClassVar[str] = "ZeroArityProbe2"
        num_subsystems: ClassVar[int] = 0

    qr = QuantumRegister(1)
    with pytest.raises(ValueError, match="expects 0 target"):
        _AppliedOperation(operation=_ZeroArityProbe2(), targets=(qr[0],))


def test_negative_arity_operation_class_rejected():
    with pytest.raises(ValueError, match="non-negative int or None"):

        @dataclass(frozen=True)
        class _NegativeArityProbe(ops.Operation):
            name: ClassVar[str] = "NegativeArityProbe"
            num_subsystems: ClassVar[int] = -1
