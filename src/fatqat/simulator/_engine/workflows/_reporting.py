"""Classical measurement reporting for the shared Python workflow.

Physical collapse stays with the numerical component. These helpers map physical
outcomes to reported digits, apply readout confusion, and retain last-writer
semantics for deferred measurements.
"""

from __future__ import annotations

from collections.abc import Sequence
from math import prod
from typing import TYPE_CHECKING

import numpy as np

from ...._backends.steps import MeasurementStep, ResolvedStep
from ...._index_allocation import _radix_strides
from ....result import _decode_engine_indices_to_clbit_rows, reduce_to_counts
from ..._execution_contract import _RunContext
from ..state import EvolutionState

if TYPE_CHECKING:
    from .python_workflow import _PythonExecution

ERASURE_DIGIT = 2


def _reported_digits(
    step: MeasurementStep,
    physical: tuple[int, ...],
    occupied: set[int] | None,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    """Map physical digits before readout noise, skipping draws for empty sites."""
    maps = step.reported_digit_maps
    confusions = step.confusions
    if occupied is None and maps is None and confusions is None:
        return physical
    reported = []
    for i, target in enumerate(step.measured_indices):
        if occupied is not None and target not in occupied:
            reported.append(ERASURE_DIGIT)
            continue
        digit = physical[i]
        if maps is not None:
            digit = maps[i][digit]
        if confusions is not None:
            digit = _report_digit(digit, confusions[i], rng)
        reported.append(digit)
    return tuple(reported)


def _report_digit(reported_digit: int, confusion, rng: np.random.Generator) -> int:
    """Optionally resample one reported digit through readout confusion.

    ``confusion`` is column-stochastic (``C[i, j] = P(report i | mapped j)``)
    or ``None`` for an error-free readout. Only the reported classical value
    is affected; the caller's collapsed state keeps the physical outcome.
    """
    if confusion is None:
        return reported_digit
    return int(rng.choice(confusion.shape[0], p=confusion[:, reported_digit]))


def _reporting_by_clbit(
    plan: Sequence[ResolvedStep],
) -> dict[int, tuple[tuple[int, ...] | None, np.ndarray | None]]:
    """Map each clbit to the reporting contract of its last writer.

    A later measurement replaces the digit, its reporting map and its
    readout confusion, including when the later readout is error-free.
    """
    by_clbit: dict[int, tuple[tuple[int, ...] | None, np.ndarray | None]] = {}
    for step in plan:
        if isinstance(step, MeasurementStep):
            confusions = step.confusions or (None,) * len(step.classical_indices)
            maps = step.reported_digit_maps or (None,) * len(step.classical_indices)
            for clbit, reported_map, confusion in zip(
                step.classical_indices, maps, confusions
            ):
                by_clbit[clbit] = (reported_map, confusion)
    return by_clbit


def _apply_measurement_reporting(
    rows: np.ndarray,
    by_clbit: dict[int, tuple[tuple[int, ...] | None, np.ndarray | None]],
    rng: np.random.Generator,
) -> None:
    """Map physical decoded columns, then apply readout confusion in place."""
    for clbit, (reported_map, confusion) in by_clbit.items():
        if reported_map is not None:
            rows[:, clbit] = np.asarray(reported_map, dtype=int)[rows[:, clbit]]
        if confusion is None:
            continue
        dim = confusion.shape[0]
        reported_column = rows[:, clbit].copy()
        for reported_digit in range(dim):
            mask = reported_column == reported_digit
            hits = int(mask.sum())
            if hits:
                rows[mask, clbit] = rng.choice(
                    dim, size=hits, p=confusion[:, reported_digit]
                )


def _partial_counts(
    indices: np.ndarray,
    weights: np.ndarray | None,
    measurements: Sequence[tuple[int, int]],
    context: _RunContext,
    clbits: Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Bin only measured digits, in classical order with the last write winning."""
    writers = {c: q for q, c in measurements}
    columns = sorted(writers)
    dims = context.system_dims
    shape = tuple(dims[writers[c]] for c in columns)
    if prod(shape) > len(indices):
        return None

    strides = _radix_strides(dims)
    codes = np.zeros_like(indices)
    for c in columns:
        q = writers[c]
        codes *= dims[q]
        codes += (indices // strides[q]) % dims[q]
    counts = np.bincount(codes, weights=weights)
    keys = np.flatnonzero(counts)
    rows = np.zeros((len(keys), context.n_clbits), dtype=int)
    if clbits is not None:
        rows[:] = clbits
    rows[:, columns] = np.asarray(np.unravel_index(keys, shape)).T
    return rows, counts[keys].astype(int, copy=False)


def _terminal_counts(
    indices: np.ndarray,
    execution: _PythonExecution,
    state: EvolutionState,
    context: _RunContext,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert sampled basis indices to ordered classical counts."""
    measurements = execution.deferred_measurements
    reporting = _reporting_by_clbit(execution.plan)
    levels = execution.measurement.levels if execution.measurement else None
    clbits = state.classical.clbits
    width = len(context.system_dims)
    direct_digits = levels is None and all(
        mapping is None for mapping, _ in reporting.values()
    )

    # Without readout confusion, decode each distinct index only once.
    # Bound the histogram by the shot count, even on a large state.
    index_counts = None
    if all(confusion is None for _map, confusion in reporting.values()):
        if prod(context.system_dims) <= len(indices):
            histogram = np.bincount(indices)
            indices = np.flatnonzero(histogram)
            index_counts = histogram[indices]
        if direct_digits and 0 < len(reporting) < width:
            partial = _partial_counts(
                indices, index_counts, measurements, context, clbits
            )
            if partial is not None:
                return partial
        if index_counts is None:
            indices, index_counts = np.unique(indices, return_counts=True)

    if levels is None or not measurements:
        rows = _decode_engine_indices_to_clbit_rows(
            indices, measurements, context.system_dims, context.n_clbits
        )
    else:
        rows = np.zeros((len(indices), context.n_clbits), dtype=int)
        measured = levels(state.quantum, indices, [q for q, _ in measurements])
        # In program order, so a later write to a clbit replaces an earlier one.
        for column, (_subsystem, clbit) in enumerate(measurements):
            rows[:, clbit] = measured[:, column]
    if clbits is not None:
        for clbit, digit in enumerate(clbits):
            if clbit not in reporting:
                rows[:, clbit] = digit
    _apply_measurement_reporting(rows, reporting, rng)

    # A full readout in public order maps sorted basis indices directly to
    # distinct, lexicographically ordered rows, including mixed radices.
    if (
        index_counts is not None
        and direct_digits
        and len(reporting) == width
        and all(q + c == width - 1 for q, c in measurements)
    ):
        return rows, index_counts
    # Indices differing only in unmeasured subsystems report the same key;
    # weighting by index counts merges them.
    return reduce_to_counts(rows, index_counts)
