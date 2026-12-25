"""Host sampling for seeded sweeps and ideal qubit measurements."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from ...._backends.steps import MeasurementStep, ResolvedStep
from ....observable import _Factors
from ..._execution_contract import _RunContext
from ..numerics.numpy_kernels._expectation import _term_masks
from ..numerics.numpy_kernels._measurement import _strides
from ..state import EvolutionState
from .python_workflow import _PythonExecution


def _row_rng(
    count: int, first_seed: int | None
) -> Callable[[int | None], np.random.Generator]:
    """Restart a seeded stream for immediate use by one row at a time."""
    if count == 1 or first_seed is None:
        return np.random.default_rng
    rng = np.random.default_rng(first_seed)
    starts = {first_seed: rng.bit_generator.state}

    def restart(seed):
        if seed is None:
            return np.random.default_rng()
        if seed not in starts:
            starts[seed] = np.random.default_rng(seed).bit_generator.state
        rng.bit_generator.state = starts[seed]
        return rng

    return restart


class _BasisGroup(NamedTuple):
    """One set of rotations and the terms sampled from its distribution."""

    rotations: tuple[ResolvedStep, ...]
    # Output position, seed, sign mask and the two projector masks.
    terms: list[tuple[int, int | None, int, int, int]]


def _group_qubit_terms(
    terms: Sequence[tuple[_Factors, tuple[ResolvedStep, ...], _RunContext]],
    dims: Sequence[int],
) -> tuple[_BasisGroup, ...] | None:
    """Group ideal readouts by basis, leaving other cases to the full workflow."""
    if any(d != 2 for d in dims):
        return None
    strides = _strides(dims)
    groups = {}
    for i, (factors, tail, request) in enumerate(terms):
        readout = tail[-1]
        assert isinstance(readout, MeasurementStep)
        if readout.confusions is not None or readout.reported_digit_maps is not None:
            return None
        x, z, zero, one = _term_masks(factors, strides)
        # X and Y both flip a bit. Only Y also changes its sign.
        basis = x, x & z
        if basis not in groups:
            groups[basis] = _BasisGroup(tail[:-1], [])
        groups[basis].terms.append((i, request.seed, x | z, zero, one))
    return tuple(groups.values())


def _sample_qubit_terms(
    states: Sequence[EvolutionState[np.ndarray]],
    groups: tuple[_BasisGroup, ...],
    context: _RunContext,
    payload: _PythonExecution,
    sample_moments: Callable[..., tuple[int, int]],
) -> list[list[tuple[int, int]]]:
    """Consume each base state and return sampled moments in original term order."""
    measure = payload.measurement
    row_rng = _row_rng(len(states), context.seed)
    n_terms = sum(len(group.terms) for group in groups)
    results = []
    for state in states:
        rotated = None
        row = [(0, 0)] * n_terms
        for position, group in enumerate(groups, 1):
            last = position == len(groups)
            # Only the last basis can consume the original. Refill a disposable
            # rotation buffer for earlier bases, keeping the original intact.
            if not group.rotations or last:
                rotated = state.quantum
            elif rotated is None:
                rotated = state.quantum.copy()
            else:
                rotated[:] = state.quantum
            for gate in group.rotations:
                rotated = payload.apply_matrix(rotated, gate, context.system_dims)
            if (group.rotations or last) and measure.consume_distribution is not None:
                basis = measure.consume_distribution(rotated)
            else:
                basis = measure.distribution(rotated)
                rotated = None
            for i, seed, sign, zero, one in group.terms:
                row[i] = sample_moments(
                    basis, row_rng(seed), context.shots, sign, zero, one
                )
            del basis
        results.append(row)
    return results
