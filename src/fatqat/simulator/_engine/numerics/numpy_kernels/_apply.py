"""NumPy matrix application for states and operator columns."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from math import prod

import numpy as np

from ....._backends.steps import ApplyMatrixStep


@lru_cache(maxsize=256)
def _axis_order(
    ndim: int, axes: tuple[int, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Move the targets to the front in gate order, and restore them afterward."""
    order = axes + tuple(i for i in range(ndim) if i not in axes)
    return order, tuple(order.index(i) for i in range(ndim))


def _contract_local(
    matrix: np.ndarray, tensor: np.ndarray, axes: tuple[int, ...]
) -> np.ndarray:
    """Apply a local matrix to ordered axes, preserving the tensor layout."""
    if len(axes) == 1:
        axis = axes[0]
        width = matrix.shape[1]
        if axis == tensor.ndim - 1:
            return (tensor.reshape(-1, width) @ matrix.T).reshape(tensor.shape)
        # A wide block amortizes each batched multiply. For many narrow
        # blocks, pack the target rows below and issue one matrix multiply.
        tail = prod(tensor.shape[axis + 1 :])
        if prod(tensor.shape[:axis]) <= tail:
            blocks = tensor.reshape(-1, width, tail)
            return (matrix @ blocks).reshape(tensor.shape)
    order, restore = _axis_order(tensor.ndim, axes)
    moved = tensor.transpose(order)
    result = matrix @ moved.reshape(matrix.shape[1], -1)
    return result.reshape(moved.shape).transpose(restore)


def _apply_statevector(
    state: np.ndarray,
    matrix: np.ndarray,
    targets: Sequence[int],
    dims: Sequence[int],
) -> np.ndarray:
    """Apply a local matrix to a flat, little-endian statevector."""
    m = np.asarray(matrix, dtype=complex)
    if len(targets) == 1:
        # Group amplitudes by the digits above and below the target.
        stride = prod(dims[: targets[0]])
        width = m.shape[1]
        if stride == 1:
            return (state.reshape(-1, width) @ m.T).reshape(-1)
        blocks = state.reshape(-1, width, stride)
        return _contract_local(m, blocks, (1,)).reshape(-1)
    n = len(dims)
    psi = state.reshape(tuple(reversed(dims)))
    target_axes = tuple(n - 1 - q for q in targets)
    return _contract_local(m, psi, target_axes).reshape(-1)


def _apply_density_matrix(
    rho: np.ndarray,
    matrix: np.ndarray,
    targets: Sequence[int],
    dims: Sequence[int],
    reversed_dims: tuple[int, ...],
) -> np.ndarray:
    """Return the local sandwich M rho M-adjoint using prepared dimensions."""
    n = len(dims)
    tensor = rho.reshape(reversed_dims * 2)
    m = np.asarray(matrix, dtype=complex)
    ket_axes = tuple(n - 1 - q for q in targets)
    bra_axes = tuple(2 * n - 1 - q for q in targets)
    tensor = _contract_local(m, tensor, ket_axes)
    tensor = _contract_local(m.conj(), tensor, bra_axes)
    return tensor.reshape(rho.shape)


def _apply_unitary(
    state: np.ndarray,
    matrix: np.ndarray,
    targets: Sequence[int],
    dims: Sequence[int],
    reversed_dims: tuple[int, ...],
) -> np.ndarray:
    """Apply a local matrix to every unitary column."""
    n = len(dims)
    columns = state.shape[1]
    tensor = state.reshape(reversed_dims + (columns,))
    m = np.asarray(matrix, dtype=complex)
    target_axes = tuple(n - 1 - q for q in targets)
    return _contract_local(m, tensor, target_axes).reshape(state.shape)


def _apply_superoperator(
    rho: np.ndarray,
    matrix: np.ndarray,
    targets: Sequence[int],
    dims: Sequence[int],
    reversed_dims: tuple[int, ...],
) -> np.ndarray:
    """Apply a local matrix sandwich to every superoperator column."""
    n = len(dims)
    columns = rho.shape[1]
    tensor = rho.reshape(reversed_dims * 2 + (columns,))
    m = np.asarray(matrix, dtype=complex)
    ket_axes = tuple(n - 1 - q for q in targets)
    bra_axes = tuple(2 * n - 1 - q for q in targets)
    tensor = _contract_local(m, tensor, ket_axes)
    tensor = _contract_local(m.conj(), tensor, bra_axes)
    return tensor.reshape(rho.shape)


# --- Python-facing matrix operations ---
# pylint: disable-next=fixme
# TODO: Reuse reversed dimensions instead of rebuilding them per gate.


def _apply_matrix_statevector(
    state: np.ndarray,
    step: ApplyMatrixStep,
    dims: Sequence[int],
) -> np.ndarray:
    """Apply one gate to a statevector from Python workflow operands."""
    return _apply_statevector(state, step.matrix, step.target_indices, dims)


def _apply_matrix_density_matrix(
    state: np.ndarray,
    step: ApplyMatrixStep,
    dims: Sequence[int],
) -> np.ndarray:
    """Apply one gate to a density matrix from Python workflow operands."""
    return _apply_density_matrix(
        state, step.matrix, step.target_indices, dims, tuple(reversed(dims))
    )


def _apply_matrix_unitary(
    state: np.ndarray,
    step: ApplyMatrixStep,
    dims: Sequence[int],
) -> np.ndarray:
    """Apply one gate to a unitary operator from Python workflow operands."""
    return _apply_unitary(
        state, step.matrix, step.target_indices, dims, tuple(reversed(dims))
    )


def _apply_matrix_superoperator(
    state: np.ndarray,
    step: ApplyMatrixStep,
    dims: Sequence[int],
) -> np.ndarray:
    """Apply one gate to a superoperator from Python workflow operands."""
    return _apply_superoperator(
        state, step.matrix, step.target_indices, dims, tuple(reversed(dims))
    )
