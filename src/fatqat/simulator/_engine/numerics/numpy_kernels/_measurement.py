"""NumPy probabilities, physical projection, and categorical sampling."""

from collections.abc import Sequence

import numpy as np


def _strides(dims: Sequence[int]) -> list[int]:
    """Little-endian place values: ``stride[q] = prod(dims[:q])``."""
    strides = [1] * len(dims)
    for q in range(1, len(dims)):
        strides[q] = strides[q - 1] * dims[q - 1]
    return strides


def _measured_slice(
    idx: int, subsystems: Sequence[int], dims: Sequence[int]
) -> tuple[slice, ...]:
    """Select the sampled digits in a tensor shaped like ``reversed(dims)``."""
    selection = [slice(None)] * len(dims)
    strides = _strides(dims)
    for q in subsystems:
        digit = (idx // strides[q]) % dims[q]
        selection[-1 - q] = slice(digit, digit + 1)
    return tuple(selection)


def _statevector_probabilities(state: np.ndarray) -> np.ndarray:
    """Return normalized basis probabilities, preserving an all-zero input."""
    probabilities = np.abs(state) ** 2
    total = probabilities.sum()
    return probabilities / total if total > 0 else probabilities


def _project_statevector(
    state: np.ndarray,
    idx: int,
    measured_subsystems: Sequence[int],
    dims: Sequence[int],
) -> np.ndarray:
    """Return a normalized physical projection without modifying the input."""
    shape = tuple(reversed(dims))
    selection = _measured_slice(idx, measured_subsystems, dims)
    branch = state.reshape(shape)[selection]
    norm = np.linalg.norm(branch)
    projected = np.zeros(state.shape, dtype=state.dtype)
    projected.reshape(shape)[selection] = branch / norm if norm > 0 else branch
    return projected


def _density_matrix_probabilities(rho: np.ndarray) -> np.ndarray:
    """Return normalized diagonal probabilities with round-off clipped."""
    # A valid rho's diagonal is real and non-negative; clip tiny round-off so
    # the values stay a valid sampling distribution.
    probabilities = np.clip(np.real(np.diagonal(rho)), 0.0, None)
    total = probabilities.sum()
    return probabilities / total if total > 0 else probabilities


def _project_density_matrix(
    rho: np.ndarray,
    idx: int,
    measured_subsystems: Sequence[int],
    dims: Sequence[int],
) -> np.ndarray:
    """Return a normalized physical projection without modifying the input."""
    shape = tuple(reversed(dims))
    selection = _measured_slice(idx, measured_subsystems, dims)
    trace = rho.diagonal().reshape(shape)[selection].real.sum()
    # Fix the same measured digits on the ket and bra axes.
    block = selection * 2
    branch = rho.reshape(shape * 2)[block]
    projected = np.zeros(rho.shape, dtype=rho.dtype)
    projected.reshape(shape * 2)[block] = branch / trace if trace > 0 else branch
    return projected


def _sample_basis_indices(
    probabilities: np.ndarray, rng: np.random.Generator, shots: int | None
) -> int | np.ndarray:
    """Sample using NumPy's categorical algorithm and the supplied stream."""
    return rng.choice(len(probabilities), size=shots, p=probabilities)
