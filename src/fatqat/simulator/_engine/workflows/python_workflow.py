"""Shared Python state and operator sequencing for matrix-family numerical runtimes.

Functions receive explicit evolution state and execution data. Gates, channels,
measurement, and reset use numerical functions carried by the Python execution.
The engine owns initialization and export. This workflow never inspects or
converts quantum arrays. NumPy handles host randomness and results.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import prod
from typing import Generic, NamedTuple

import numpy as np

from ...._backends.steps import (
    ApplyChannelStep,
    ApplyMatrixStep,
    CustomOperationStep,
    LossStep,
    MeasurementStep,
    PutStep,
    ResetStep,
    ResolvedStep,
)
from ..._execution_contract import _RunContext
from ...custom_operations import ExecutionContext
from ..state import EvolutionState, QuantumDataT
from ._reporting import _reported_digits, _terminal_counts


@dataclass(frozen=True, slots=True)
class _MeasurementKernels(Generic[QuantumDataT]):
    """Runtime functions shared across evolutions, with no engine or state binding.

    A collapse consumes the shot's stream and returns updated native storage
    and one index encoding the measured digits. Only those digits are defined.
    Repeated sampling can prepare a distribution once, optionally consuming
    disposable storage. Compiled workflows call their kernels directly.

    Sampled outcomes are flat little-endian basis indices unless ``levels`` is
    given: then they are the representation's own indices, and ``levels``
    returns the measured subsystems' levels, one row per outcome.
    """

    distribution: Callable[[QuantumDataT], np.ndarray]
    collapse: Callable[
        [QuantumDataT, Sequence[int], Sequence[int], np.random.Generator],
        tuple[QuantumDataT, int],
    ]
    sample: Callable[[np.ndarray, np.random.Generator, int | None], int | np.ndarray]
    levels: Callable[[QuantumDataT, np.ndarray, Sequence[int]], np.ndarray] | None = (
        None
    )
    consume_distribution: Callable[[QuantumDataT], np.ndarray] | None = None

    @classmethod
    def from_projection(cls, distribution, project, sample, levels=None):
        """Bind a collapse for representations that sample before projecting."""

        def collapse(quantum, indices, dims, rng):
            index = int(sample(distribution(quantum), rng, None))
            return project(quantum, index, indices, dims), index

        return cls(distribution, collapse, sample, levels)


# Reset consumes randomness only for statevectors. The numerical function owns
# projection/shift or channel arithmetic; the workflow owns when reset happens.
_ResetKernel = Callable[
    [QuantumDataT, Sequence[int], Sequence[int], np.random.Generator], QuantumDataT
]


_MatrixKernel = Callable[[QuantumDataT, ApplyMatrixStep, Sequence[int]], QuantumDataT]


_ChannelKernel = Callable[
    [QuantumDataT, ApplyChannelStep, Sequence[int], np.random.Generator], QuantumDataT
]


class _PythonExecution(NamedTuple):
    # pylint: disable-next=fixme
    # TODO: Consider separate the kernels from the plan
    """Plan and numerical bindings used only by Python sequencing.

    Callables receive native state explicitly and never retain an engine.
    Bound numerical resources, including target layouts, live with this payload;
    preparing another execution cannot replace its layouts or scheduling choices.
    Compiled workflows use their own packed data without these bindings.
    """

    plan: tuple[ResolvedStep, ...]
    deferred_measurements: tuple[tuple[int, int], ...]
    apply_matrix: _MatrixKernel
    apply_channel: _ChannelKernel | None
    measurement: _MeasurementKernels | None
    reset: _ResetKernel | None


# --- physical measurement sequencing ---


def _sample_indices(
    state: EvolutionState[QuantumDataT],
    kernels: _MeasurementKernels[QuantumDataT] | None,
    shots: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample final outcomes when the caller no longer needs the state."""
    if kernels is None:
        raise NotImplementedError("operator execution has no basis-state distribution")
    distribution = kernels.consume_distribution or kernels.distribution
    return kernels.sample(distribution(state.quantum), rng, shots)


def _collapse(
    state: EvolutionState[QuantumDataT],
    kernels: _MeasurementKernels[QuantumDataT] | None,
    dims: Sequence[int],
    indices: Sequence[int],
    rng: np.random.Generator,
) -> int:
    """Sample a physical outcome and replace the state with its projection."""
    if kernels is None:
        raise NotImplementedError("operator execution cannot represent a measurement")
    state.quantum, index = kernels.collapse(state.quantum, indices, dims, rng)
    return index


def _measure(
    state: EvolutionState[QuantumDataT],
    kernels: _MeasurementKernels[QuantumDataT] | None,
    dims: Sequence[int],
    step: MeasurementStep,
    rng: np.random.Generator,
) -> tuple[int, ...]:
    """Collapse one group and return its reported values in operand order.

    Only the physical outcome affects the quantum state. The caller assigns
    the reports to classical storage for later conditions and results.
    """
    indices = step.measured_indices
    assert indices, "measurement requires at least one index"
    flat = _collapse(state, kernels, dims, indices, rng)
    if kernels.levels is not None:
        digits = tuple(
            int(level) for level in kernels.levels(state.quantum, [flat], indices)[0]
        )
    else:
        digits = tuple((flat // prod(dims[:index])) % dims[index] for index in indices)
    return _reported_digits(step, digits, state.classical.occupied, rng)


def _reset_subsystems(
    state: EvolutionState[QuantumDataT],
    kernel: _ResetKernel[QuantumDataT] | None,
    dims: Sequence[int],
    indices: Sequence[int],
    rng: np.random.Generator,
) -> None:
    """Replace quantum storage after a reset selected by the workflow."""
    if kernel is None:
        raise NotImplementedError("this representation cannot execute reset")
    state.quantum = kernel(state.quantum, indices, dims, rng)


# --- plan sequencing ---


def _condition_matches(
    condition: tuple[tuple[int, int], ...] | None, clbits: list[int] | None
) -> bool:
    """Return whether a lowered feedforward condition passes."""
    if not condition:
        return True
    assert clbits is not None, "feedforward requires initialized classical digits"
    return all(clbits[c] == v for c, v in condition)


def _run_single_pass(
    execution: _PythonExecution,
    state: EvolutionState[QuantumDataT],
    context: _RunContext,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Evolve initialized storage once and return requested outcome counts.

    The ``ResetStep`` and ``ApplyChannelStep`` branches are only reachable
    under density-matrix semantics, where both are deterministic channels;
    statevector semantics routes every plan bearing them to the dynamic
    path.
    """
    for step in execution.plan:
        if isinstance(step, ApplyMatrixStep):
            state.quantum = execution.apply_matrix(
                state.quantum, step, context.system_dims
            )
        elif isinstance(step, ApplyChannelStep):
            state.quantum = execution.apply_channel(
                state.quantum, step, context.system_dims, rng
            )
        elif isinstance(step, ResetStep):
            _reset_subsystems(
                state, execution.reset, context.system_dims, step.reset_indices, rng
            )

    measurements = execution.deferred_measurements
    collapsed_index: int | None = None
    if context.request.final_state and measurements:
        collapsed_index = _collapse(
            state,
            execution.measurement,
            context.system_dims,
            [q for q, _ in measurements],
            rng,
        )

    if not context.request.counts:
        return None
    if not measurements:
        indices = np.zeros(context.shots, dtype=int)
    elif collapsed_index is not None:
        indices = np.array([collapsed_index], dtype=int)
    else:
        indices = _sample_indices(state, execution.measurement, context.shots, rng)
    return _terminal_counts(indices, execution, state, context, rng)


def _run_one_shot(
    execution: _PythonExecution,
    state: EvolutionState[QuantumDataT],
    context: _RunContext,
    rng: np.random.Generator,
) -> EvolutionState[QuantumDataT]:
    """Run one dynamic-path shot and return its final evolution state.

    Shared by local and process-worker batches. Custom implementations may
    replace the state; built-in operations use the execution's numerical functions.

    Classical storage was initialized with the quantum state. Allocate
    report digits only when a measurement or condition needs them.
    """
    classical = state.classical
    clbits = classical.clbits
    occupied = classical.occupied
    for step in execution.plan:
        if clbits is None and (
            isinstance(step, (MeasurementStep, CustomOperationStep))
            or step.condition is not None
        ):
            clbits = [0] * context.n_clbits
            classical.clbits = clbits
        if isinstance(step, CustomOperationStep):
            if _condition_matches(step.condition, clbits):
                custom_context = ExecutionContext(
                    targets=step.target_indices,
                    system_dims=context.system_dims,
                    rng=rng,
                )
                state = step.implementation.execute(
                    step.operation, state, custom_context
                )
                # Returned containers can replace every field; do not keep stale aliases.
                classical = state.classical
                clbits = classical.clbits
                occupied = classical.occupied
        elif isinstance(step, ApplyMatrixStep) and (
            occupied is None or all(t in occupied for t in step.target_indices)
        ):
            if _condition_matches(step.condition, clbits):
                state.quantum = execution.apply_matrix(
                    state.quantum, step, context.system_dims
                )
        elif isinstance(step, ApplyChannelStep) and (
            occupied is None or all(t in occupied for t in step.target_indices)
        ):
            if _condition_matches(step.condition, clbits):
                state.quantum = execution.apply_channel(
                    state.quantum, step, context.system_dims, rng
                )
        elif isinstance(step, LossStep):
            if _condition_matches(step.condition, clbits):
                if occupied is None:
                    occupied = set(range(len(context.system_dims)))
                    classical.occupied = occupied
                for index in step.target_indices:
                    if index in occupied and rng.random() < step.p:
                        occupied.discard(index)
                        _reset_subsystems(
                            state, execution.reset, context.system_dims, (index,), rng
                        )
        elif isinstance(step, PutStep):
            if _condition_matches(step.condition, clbits) and occupied is not None:
                for index in step.target_indices:
                    if index not in occupied:
                        occupied.add(index)
                        _reset_subsystems(
                            state, execution.reset, context.system_dims, (index,), rng
                        )
        elif isinstance(step, MeasurementStep):
            assert clbits is not None, "measurement requires classical digits"
            digits = _measure(
                state, execution.measurement, context.system_dims, step, rng
            )
            for c, digit in zip(step.classical_indices, digits):
                clbits[c] = digit
        elif isinstance(step, ResetStep):
            if _condition_matches(step.condition, clbits) and (
                occupied is None or all(t in occupied for t in step.reset_indices)
            ):
                _reset_subsystems(
                    state, execution.reset, context.system_dims, step.reset_indices, rng
                )
    return state


def _run_operator_plan(
    execution: _PythonExecution,
    state: EvolutionState[QuantumDataT],
    dims: Sequence[int],
    rng: np.random.Generator,
) -> None:
    """Apply an operator plan to already-initialized native storage."""
    for step in execution.plan:
        assert not isinstance(
            step, MeasurementStep
        ), "operator execution cannot represent a measurement"
        assert (
            step.condition is None
        ), "operator execution cannot represent a feedforward condition"
        if isinstance(step, ApplyMatrixStep):
            state.quantum = execution.apply_matrix(state.quantum, step, dims)
        elif isinstance(step, ApplyChannelStep):
            state.quantum = execution.apply_channel(state.quantum, step, dims, rng)
        elif isinstance(step, ResetStep):
            _reset_subsystems(state, execution.reset, dims, step.reset_indices, rng)
        else:
            raise TypeError(f"unknown resolved execution step {type(step).__name__}")
