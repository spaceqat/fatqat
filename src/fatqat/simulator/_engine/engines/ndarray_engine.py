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
from ..numerics.numpy_kernels._expectation import _term_masks, _weights
from .base import MatrixEngine


class _NdarrayEngine(MatrixEngine[np.ndarray]):
    """Initialization and expectation evaluation on owned ndarray state."""

    # ``(state, terms, dims, strides) -> float``; each concrete engine binds the
    # statevector or density-matrix kernel of its own runtime.
    _expectation_kernel: Callable[..., float]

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
        for _, tail, _ in terms:
            readout = tail[-1]
            assert isinstance(readout, MeasurementStep)
            if (
                readout.confusions is not None
                or readout.reported_digit_maps is not None
            ):
                return None
        # All tails end in one ideal measurement. Prepare the basis changes
        # together for layout reuse, but apply each to its own copy.
        rotations = tuple(step for _, tail, _ in terms for step in tail[:-1])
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
        strides = _strides(dims)
        prepared = [
            (tail[:-1], _term_masks(factors, strides), request.seed)
            for factors, tail, request in terms
        ]
        measure = payload.measurement

        def distribution(state, gates):
            if gates:
                state = state.copy()
                for gate in gates:
                    state = payload.apply_matrix(state, gate, dims)
            return measure.probabilities(state)

        def sample_row(state):
            diagonal = None
            row = []
            for gates, (x, z, zero, one), seed in prepared:
                if not gates and diagonal is None:
                    diagonal = distribution(state, gates)
                indices = measure.sample(
                    distribution(state, gates) if gates else diagonal,
                    np.random.default_rng(seed),
                    context.shots,
                )
                # X and Y have been rotated into Z. Projectors can zero a
                # shot, so the second moment counts the surviving samples.
                weights = _weights(indices, x | z, zero, one)
                row.append((int(weights.sum()), int(np.count_nonzero(weights))))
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
        with self._execution_scope(policy):
            for terms in observables:
                values.append(kernel(state, terms, dims, strides))
        return tuple(values)

    @abstractmethod
    def _allocate(
        self, dims: Sequence[int], start: np.ndarray | _LoweredBasisState | None
    ) -> np.ndarray:
        """Return a fresh owned state over ``dims`` from the engine's start."""
