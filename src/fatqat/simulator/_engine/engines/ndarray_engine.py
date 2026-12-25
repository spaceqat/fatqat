"""Shared engine lifecycle for NumPy-backed state buffers.

NumPy and Numba share storage. Concrete engines select workflows, allocate
their representation, and bind their own numerical functions, expectation
kernels included.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Sequence

import numpy as np

from ...._backends.steps import MeasurementStep, ResolvedStep
from ....observable import _Factors
from ..._execution_contract import _RunContext, _SimulationConfig
from .._execution_policy import _ExecutionPolicy as ExecutionPolicy
from ..state import EvolutionState, _LoweredBasisState, _copy_classical_state
from ..numerics.numpy_kernels._measurement import _strides
from ..numerics.numpy_kernels._expectation import _term_masks
from .base import MatrixEngine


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


class _NdarrayEngine(MatrixEngine[np.ndarray]):
    """Initialization and expectation evaluation on owned ndarray state."""

    # Each concrete engine binds the kernels of its own runtime.
    _expectation_kernel: Callable[..., float]
    _sample_qubit_moments: Callable[..., tuple[int, int]]

    def initialize(
        self,
        system_dims: Sequence[int],
        n_clbits: int = 0,
        *,
        initial_state: EvolutionState[np.ndarray] | None = None,
    ) -> None:
        self.configure_system(system_dims, n_clbits)
        operator = self.capabilities.quantum.is_operator
        if initial_state is None:
            # Direct callers get the same start Simulator would pass.
            ground = None if operator else _LoweredBasisState((0,) * len(self._dims))
            initial_state = EvolutionState(ground)
        # Operator allocators check their own side: no initial state.
        assert (
            operator or initial_state.quantum is not None
        ), "state methods start from a lowered basis state or an array"
        quantum = self._allocate(self._dims, initial_state.quantum)
        classical = _copy_classical_state(initial_state.classical)
        self._evolution_state = EvolutionState(quantum, classical)

    def sample_term_statistics(
        self,
        states: Sequence[EvolutionState[np.ndarray]],
        terms: Sequence[tuple[_Factors, tuple[ResolvedStep, ...], _RunContext]],
        simulation_config: _SimulationConfig,
    ) -> list[list[tuple[int, int]]] | None:
        """Reduce ideal qubit measurements directly from sampled basis indices."""
        context = terms[0][2]
        dims = context.system_dims
        if any(d != 2 for d in dims):
            return None
        strides = _strides(dims)
        groups = {}
        for i, (factors, tail, request) in enumerate(terms):
            readout = tail[-1]
            assert isinstance(readout, MeasurementStep)
            if (
                readout.confusions is not None
                or readout.reported_digit_maps is not None
            ):
                return None
            x, z, zero, one = _term_masks(factors, strides)
            # X and Y sites determine the basis change. Only Y flips and
            # changes sign. Each occurrence still gets its own random stream.
            _, members = groups.setdefault((x, x & z), (tail[:-1], []))
            members.append((i, request.seed, x | z, zero, one))
        rotations = tuple(step for gates, _ in groups.values() for step in gates)
        policy = self._select_policy(
            rotations,
            context=context,
            simulation_config=simulation_config,
            initial_state=states[0],
        )
        if policy.execution_path != "single_pass":
            return None
        payload = self.prepare_payload(
            rotations, system_dims=dims, n_clbits=context.n_clbits, policy=policy
        )
        measure = payload.measurement
        row_rng = _row_rng(len(states), context.seed)

        def sample_row(state):
            rotated = None
            row = [(0, 0)] * len(terms)
            for group, (gates, members) in enumerate(groups.values(), 1):
                last = group == len(groups)
                # Keep the original for later bases. A consumed rotation's
                # buffer can be filled again instead of allocating another.
                if not gates or last:
                    rotated = state
                elif rotated is None:
                    rotated = state.copy()
                else:
                    rotated[:] = state
                for gate in gates:
                    rotated = payload.apply_matrix(rotated, gate, dims)
                if (gates or last) and measure.consume_distribution is not None:
                    basis = measure.consume_distribution(rotated)
                else:
                    basis = measure.distribution(rotated)
                    rotated = None
                for i, seed, sign, zero, one in members:
                    row[i] = self._sample_qubit_moments(
                        basis,
                        row_rng(seed),
                        context.shots,
                        sign,
                        zero,
                        one,
                    )
                del basis
            return row

        with self._execution_scope(policy):
            return [sample_row(state.quantum) for state in states]

    def _expectation_values(
        self,
        state: np.ndarray,
        observables: Sequence[tuple[tuple[float, _Factors], ...]],
        *,
        policy: ExecutionPolicy,
    ) -> tuple[float, ...]:
        kernel = self._expectation_kernel
        dims = tuple(self._dims)
        strides = _strides(dims)  # the engine is little-endian
        values = []
        # Related Hamiltonians often share terms. Lists of individual
        # readouts usually have distinct factors and need no lookup table.
        shared = None
        if len(observables) > 1 and any(len(terms) > 1 for terms in observables):
            shared = {}
        with self._execution_scope(policy):
            for terms in observables:
                values.append(kernel(state, terms, dims, strides, shared))
        return tuple(values)

    @abstractmethod
    def _allocate(
        self, dims: Sequence[int], start: np.ndarray | _LoweredBasisState | None
    ) -> np.ndarray:
        """Return a fresh owned state over ``dims`` from the engine's start."""
