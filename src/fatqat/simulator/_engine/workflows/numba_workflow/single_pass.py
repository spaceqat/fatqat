"""Compiled single-pass evolution of a statevector parameter batch.

A noiseless plan evolves once and samples its terminal measurements from the
final state. For a parameter batch the plan is packed once by
`trajectories._compile_dynamic_plan`; the kernel fills each entry's
parametric gate matrices from its parameter values. The worker pool handles
either independent entries or gates within one entry. Sampling stays with
the Python single-pass workflow.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from math import prod
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from ....._backends.steps import (
    ApplyMatrixStep,
    ApplyParametricMatrixStep,
    BuiltinKernelKey,
    ResolvedStep,
)
from ...._execution_contract import _RunContext
from .....parameters import Parameter
from ...state import EvolutionState
from ...numerics._gate_matrices import _DENSE, _DIAGONAL, _KERNEL_SPECS
from ...numerics.numba_kernels._expectation import (
    _QubitObservables,
    _contract_qubit_observables,
    _pack_qubit_observables,
    _parallel_qubit_expectations,
)
from ...numerics.numba_kernels._parametric import _FORMULAS, _fill_parametric_matrix
from ...optimization import fusion
from ..python_workflow import _PythonExecution
from .trajectories import (
    _NumbaTrajectoryExecution,
    _apply_matrix_step,
    _compile_dynamic_plan,
    _start_template,
)


class _SVBatch(NamedTuple):
    """A packed plan plus the parametric gates the kernel fills per entry.

    Each factor names its gate slot. Formulas read fields from columns of
    ``values`` or constants. Negative formula ids select fixed matrices in
    the same product, starting at ``-1`` for the first matrix.
    """

    packed: _NumbaTrajectoryExecution
    gate: np.ndarray
    formula: np.ndarray  # negative ids select fixed qubit matrices
    fixed: np.ndarray  # (fixed factors, 2, 2)
    column: np.ndarray  # (gates, 3) value-table column per field, -1 if constant
    constant: np.ndarray  # (gates, 3) value of each constant field
    levels: np.ndarray  # (gates, 2) subspace levels, (0, 1) otherwise
    # Zero binds a matrix, a physical stride scales an earlier gate's rows,
    # and a negative local bit mask selects a pair for a parity phase.
    phase_operand: np.ndarray
    values: np.ndarray  # (entries, columns) parameter values, float64
    gate_workers: int | None  # None when the entry loop owns the pool


class _NumbaSinglePassExecution(NamedTuple):
    """Packed evolution plus the Python payload that samples evolved states."""

    batch: _SVBatch
    sampling: _PythonExecution


def _placeholder_plan(
    plan: Sequence[ResolvedStep], dims: tuple[int, ...]
) -> tuple[ResolvedStep, ...]:
    """Stand in for each parametric gate with an identity matrix step.

    The same immutable placeholder can reserve several independent slots.
    Each occurrence still gets its own formula fields and matrix storage.
    """

    @cache
    def placeholder(targets, condition, key):
        return ApplyMatrixStep(
            matrix=np.eye(prod(dims[i] for i in targets), dtype=complex),
            target_indices=targets,
            condition=condition,
            kernel_key=key,
        )

    return tuple(
        (
            placeholder(
                step.target_indices,
                step.condition,
                step.implementation._kernel_key(step.operation, targets=step.targets),
            )
            if isinstance(step, ApplyParametricMatrixStep)
            else step
        )
        for step in plan
    )


def _formula_inputs(
    step: ApplyParametricMatrixStep,
    fields: tuple[str, ...],
    columns: dict[int, int],
    tables: list[np.ndarray],
) -> tuple[list[int], list[float]]:
    """Map each field to a shared value column or a constant."""
    given = dict(step.values)
    column, constant = [-1, -1, -1], [0.0, 0.0, 0.0]
    for index, name in enumerate(fields):
        value = getattr(step.operation, name)
        if isinstance(value, Parameter):
            if id(given[name]) not in columns:
                columns[id(given[name])] = len(tables)
                tables.append(given[name])
            column[index] = columns[id(given[name])]
        else:
            constant[index] = float(value)
    return column, constant


def _parity_operands(
    plan: Sequence[ResolvedStep], group: Sequence[int]
) -> tuple[tuple[int, ...], list[tuple[int, int]]]:
    """Map each CX-RZ-CX phase to a pair of bits in the shared diagonal."""
    pairs = [plan[i].target_indices for i in group[::3]]
    targets = tuple(sorted({q for pair in pairs for q in pair}, reverse=True))
    bits = {q: 1 << j for j, q in enumerate(reversed(targets))}
    masks = [
        (i, bits[control] | bits[target])
        for i, (control, target) in zip(group[1::3], pairs, strict=True)
    ]
    return targets, masks


def _pack_sv_batch(
    plan: Sequence[ResolvedStep],
    template: Sequence[ResolvedStep],
    dims: tuple[int, ...],
    build_apply_layout: Callable[[tuple[int, ...]], tuple],
    resolve_structure: Callable[[ApplyMatrixStep], tuple],
    *,
    blocks: Sequence[Sequence[int]] | None,
    gate_workers: int | None,
) -> _SVBatch:
    """Pack ``template``, ``plan``'s placeholder plan, once for the kernel.

    Each formula retains its own fields. Grouped formulas point to the same
    packed matrix and the kernel composes them in order for each entry.
    """
    assert len(plan) == len(template)
    rows: list[tuple] = []
    columns: dict[int, int] = {}
    tables: list[np.ndarray] = []
    fixed: list[np.ndarray] = []
    packed: list[ResolvedStep] = []
    gate = 0

    def structure(step: ApplyMatrixStep) -> int:
        return resolve_structure(step)[0]

    def add_fixed_factor(matrix: np.ndarray) -> None:
        fixed.append(matrix)
        rows.append((gate, -len(fixed), (-1,) * 3, (0.0,) * 3, (0, 1), 0))

    def add_formula(index: int, operand: int) -> None:
        step = plan[index]
        assert isinstance(step, ApplyParametricMatrixStep)
        formula, fields = _FORMULAS[template[index].kernel_key]
        column, constant = _formula_inputs(step, fields, columns, tables)
        levels = getattr(step.operation, "subspace", (0, 1))
        slot = gate - 1 if operand > 0 else gate
        rows.append((slot, formula, column, constant, levels, operand))

    @cache
    def parity_slot(targets: tuple[int, ...]) -> ApplyMatrixStep:
        return ApplyMatrixStep(
            matrix=np.eye(1 << len(targets), dtype=complex),
            target_indices=targets,
        )

    groups = blocks if blocks is not None else ((i,) for i in range(len(plan)))
    for group in groups:
        first = group[0]
        packed_step = template[first]
        stride = 0
        if (
            blocks is not None
            and packed
            and len(group) == 1
            and isinstance(plan[first], ApplyParametricMatrixStep)
        ):
            target = fusion.foldable_phase_target(packed_step, packed[-1], structure)
            if target is not None:
                # Physical strides survive reordering of the local basis.
                stride = prod(dims[:target])
        if len(group) > 1 and isinstance(plan[first], ApplyMatrixStep):
            if isinstance(plan[group[1]], ApplyMatrixStep):
                # Multiply the fixed prefix once, even when a formula follows.
                # Keep the original dense slot if the product itself is sparse.
                end = 2
                while end < len(group) and isinstance(
                    plan[group[end]], ApplyMatrixStep
                ):
                    end += 1
                product = fusion.fuse_block(plan, group[:end], dims)
                if end == len(group):
                    packed.append(product)
                    gate += 1
                    continue
                assert isinstance(product, ApplyMatrixStep)
                add_fixed_factor(product.matrix)
                group = group[end:]
            elif plan[first].kernel_key is BuiltinKernelKey.CX:
                targets, masks = _parity_operands(plan, group)
                for i, mask in masks:
                    add_formula(i, -mask)
                packed.append(parity_slot(targets))
                gate += 1
                continue
        for i in group:
            step = plan[i]
            if not isinstance(step, ApplyParametricMatrixStep):
                if len(group) > 1:
                    # A fixed dense factor supplies a slot that stays valid
                    # even when the other factors are all diagonal.
                    assert isinstance(step, ApplyMatrixStep)
                    add_fixed_factor(step.matrix)
                    packed_step = step
                continue
            key = template[i].kernel_key
            # A diagonal placeholder is valid only if all factors are diagonal.
            if i != first and _KERNEL_SPECS[key] == _DENSE:
                packed_step = template[i]
            add_formula(i, stride)
        if stride > 0:
            continue
        packed.append(packed_step)
        if isinstance(packed_step, ApplyMatrixStep):
            gate += 1
    return _SVBatch(
        packed=_compile_dynamic_plan(
            packed,
            dims,
            build_apply_layout,
            resolve_structure,
            formula_gates={row[0] for row in rows if not row[5]},
        ),
        gate=np.array([row[0] for row in rows], dtype=np.int64),
        formula=np.array([row[1] for row in rows], dtype=np.int64),
        fixed=np.asarray(fixed, dtype=np.complex128).reshape(-1, 2, 2),
        column=np.array([row[2] for row in rows], dtype=np.int64).reshape(-1, 3),
        constant=np.array([row[3] for row in rows], dtype=np.float64).reshape(-1, 3),
        levels=np.array([row[4] for row in rows], dtype=np.int64).reshape(-1, 2),
        phase_operand=np.array([row[5] for row in rows], dtype=np.int64),
        values=(
            np.column_stack([np.asarray(t, dtype=np.float64) for t in tables])
            if tables
            else np.empty((1, 0), dtype=np.float64)
        ),
        gate_workers=gate_workers,
    )


_NO_OBSERVABLES = _pack_qubit_observables((), ())


def _evolve_sv_batch(
    batch: _SVBatch,
    entries: slice,
    context: _RunContext,
    *,
    initial_state: EvolutionState[np.ndarray],
    observables: _QubitObservables = _NO_OBSERVABLES,
) -> np.ndarray | list[np.ndarray]:
    """Return one row of amplitudes or exact expectations per entry.

    Measurement steps are skipped: a single-pass plan defers them to sampling.
    """
    arrays = batch.packed.plan_arrays
    state_size = prod(context.system_dims) if context.system_dims else 1
    start, custom_start, start_index = _start_template(
        initial_state, context.system_dims
    )
    # Keep one compiled signature for both result types. Only the requested
    # output has storage, so an exact sweep never allocates a batch of states.
    values = batch.values[entries]
    count = observables.offsets.size - 1
    expectations = np.empty((len(values), count), dtype=np.float64)
    # Return one owned state per row. Exact gate-parallel energies reuse one
    # state, while row-parallel energies use private worker storage.
    n_states = len(values) if not count else int(batch.gate_workers is not None)
    # Let the first gate touch a large, zeroed allocation directly instead of
    # forcing one thread to write every page before the gate starts.
    zeroed = np.zeros(
        state_size if n_states == 1 and not custom_start else 0, dtype=np.complex128
    )
    # Positions follow `_compile_dynamic_plan`'s ``plan_arrays`` order: the step
    # sequencer (0-1) and the gate table with its backing pools (6-17).
    run = _run_sv_rows if batch.gate_workers is None else _run_sv_gates
    states = run(
        *arrays[0:2],
        *arrays[6:18],
        batch.gate,
        batch.formula,
        batch.fixed,
        batch.column,
        batch.constant,
        batch.levels,
        batch.phase_operand,
        values,
        start,
        state_size,
        custom_start,
        start_index,
        observables,
        expectations,
        batch.gate_workers,
        n_states,
        zeroed,
    )
    return expectations if count else states


def _run_sv_batch(
    step_kind,  # 0=gate; every other kind is a deferred measurement here
    step_data,  # gate index into the gate table
    ap_mat_ptr,  # gate table, as packed by `_compile_dynamic_plan`
    ap_dim,
    ap_off_ptr,
    ap_comp_ptr,
    ap_comp_len,
    ap_code,
    mat_flat,  # parametric slots hold placeholders until filled per entry
    off_flat,
    col_flat,
    val_flat,
    comp_stride_flat,
    comp_dim_flat,
    pg_gate,  # parametric gates: gate index, formula, and field sources
    pg_formula,
    pg_fixed,
    pg_column,
    pg_constant,
    pg_levels,
    pg_phase_operand,
    values,  # (entries, columns) parameter values of these entries
    start,  # custom-state template; empty when a basis state is requested
    state_size,
    custom_start,
    start_index,  # basis state built when `custom_start` is false
    observables,
    expectations,
    gate_workers,
    n_states,
    zeroed,
) -> list[np.ndarray]:  # pragma: no cover - compiled by Numba
    """Bind each entry's parametric gates, then evolve it.

    Each entry owns the matrix pool and row multipliers it fills. A phase
    assigned to a previous gate scales its output rows directly.
    """
    n_entries = values.shape[0]
    # Fixed matrices stay in the shared table. Allocate private storage only
    # for slots actually filled by a formula, once per slot in a fused product.
    private_ptr = np.empty(ap_dim.size, dtype=np.int64)
    private_ptr.fill(-1)
    private_size = 0
    for p in range(pg_gate.size):
        gate = pg_gate[p]
        if not pg_phase_operand[p] and private_ptr[gate] < 0:
            private_ptr[gate] = private_size
            private_size += ap_dim[gate] ** 2
    states = (
        [zeroed]
        if zeroed.size
        else [np.empty(state_size, dtype=np.complex128) for _ in range(n_states)]
    )
    for entry in prange(n_entries):  # pylint: disable=not-an-iterable
        matrices = np.empty(private_size, dtype=np.complex128)
        gate_values = val_flat.copy()
        args = np.empty(3, dtype=np.float64)
        factor = np.empty((2, 2), dtype=np.complex128)
        for p in range(pg_gate.shape[0]):
            gate = pg_gate[p]
            d = ap_dim[gate]
            first = private_ptr[gate]
            compose = p > 0 and pg_gate[p - 1] == gate
            operand = pg_phase_operand[p]
            matrix = (
                factor if operand else matrices[first : first + d * d].reshape(d, d)
            )
            output = factor if compose or operand else matrix
            if pg_formula[p] < 0:
                output[:, :] = pg_fixed[-pg_formula[p] - 1]
            else:
                for f in range(3):
                    column = pg_column[p, f]
                    args[f] = (
                        values[entry, column] if column >= 0 else pg_constant[p, f]
                    )
                _fill_parametric_matrix(
                    pg_formula[p],
                    args[0],
                    args[1],
                    args[2],
                    pg_levels[p, 0],
                    pg_levels[p, 1],
                    output,
                )
            if operand < 0:
                offset = ap_off_ptr[gate]
                mask = -operand
                for r in range(d):
                    pair = r & mask
                    digit = int(pair not in (0, mask))
                    gate_values[offset + r] *= factor[digit, digit]
                continue
            if operand:
                offset = ap_off_ptr[gate]
                for r in range(offset, offset + d):
                    digit = (off_flat[r] // operand) % 2
                    gate_values[r] *= factor[digit, digit]
                continue
            if compose:
                # Only qubit formulas share a slot. Update one column at a
                # time so the next product can reuse the same matrix.
                for c in range(2):
                    x, y = matrix[0, c], matrix[1, c]
                    matrix[0, c] = factor[0, 0] * x + factor[0, 1] * y
                    matrix[1, c] = factor[1, 0] * x + factor[1, 1] * y
            if ap_code[gate] == _DIAGONAL:
                offset = ap_off_ptr[gate]
                for r in range(d):
                    gate_values[offset + r] = matrix[r, r]
        if not expectations.shape[1]:
            state = states[entry]
        elif gate_workers is None:
            state = np.empty(state_size, dtype=np.complex128)
        else:
            state = states[0]
        if custom_start:
            state[:] = start
        else:
            if not zeroed.size or entry:
                state.fill(0j)
            state[start_index] = 1.0 + 0.0j
        for st in range(step_kind.shape[0]):
            if step_kind[st] == 0:
                gate = step_data[st]
                private = private_ptr[gate] >= 0
                _apply_matrix_step(
                    state,
                    gate,
                    None,
                    private_ptr if private else ap_mat_ptr,
                    ap_dim,
                    ap_off_ptr,
                    ap_comp_ptr,
                    ap_comp_len,
                    ap_code,
                    matrices if private else mat_flat,
                    off_flat,
                    col_flat,
                    gate_values,
                    comp_stride_flat,
                    comp_dim_flat,
                    state_size,
                    gate_workers,
                )
        if expectations.shape[1]:
            if gate_workers is None or observables.masks.shape[0] <= 1:
                _contract_qubit_observables(state, observables, expectations[entry])
            else:
                expectations[entry] = _parallel_qubit_expectations(state, observables)
    return states


# Only one level owns the pool. Without parallel=True, prange is a serial
# loop and the threaded kernels can partition one state across the workers.
_run_sv_rows = njit(cache=True, parallel=True)(_run_sv_batch)
_run_sv_gates = njit(cache=True)(_run_sv_batch)
