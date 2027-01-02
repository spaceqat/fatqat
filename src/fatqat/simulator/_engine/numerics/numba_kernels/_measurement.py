"""Physical measurement and reset-shift primitives for Numba states."""

from __future__ import annotations

from collections.abc import Sequence
from math import sqrt

import numpy as np
from numba import njit

from ._layouts import _build_apply_layout, _build_measurement_layout, _spread_base

# --- shared sampling ---


@njit(cache=True)
def _inverse_cdf_pick(
    probabilities: np.ndarray, u: float
) -> int:  # pragma: no cover - compiled by Numba
    """Pick an index from ``probabilities`` by inverse CDF at uniform ``u``.

    Accumulates the cdf, normalizes it by its last entry, and returns the
    first entry strictly greater than ``u`` - the exact two steps
    ``rng.choice(n, p=...)`` performs internally, so one ``rng.random()`` fed
    here consumes the caller's stream identically. A zero-probability entry
    has a zero-width interval and is therefore never returned. Callers pass
    the same ``p`` their NumPy counterpart passes to ``rng.choice``, already
    normalized or not, so the arithmetic matches term for term.

    The normalization makes ``cdf[-1]`` exactly 1.0 and ``u < 1.0``, so the
    search cannot run off the end; the clamp holds that invariant explicitly
    because callers use the result to index memory.

    The cdf is never materialized: it is accumulated twice instead, once for
    its total and once to find the crossing. Same additions and same division
    per entry, and a cdf is non-decreasing, so this is bit-identical to
    bisecting the array.

    Basis-index sampling below uses a materialized CDF. Keep the two algorithms
    separate here to preserve their existing arithmetic and seeded behavior.
    """
    n = probabilities.shape[0]
    total = 0.0
    for i in range(n):
        total += probabilities[i]

    running = 0.0
    for i in range(n):
        running += probabilities[i]
        if running / total > u:
            return i
    return n - 1


@njit(cache=True)
def _accumulate_cdf(
    weights: np.ndarray, total: float
) -> float:  # pragma: no cover - compiled by Numba
    """Normalize before summing and return the final CDF normalization."""
    running = 0.0
    for i in range(weights.size):
        running += weights[i] / total
        weights[i] = running
    return running


@njit(cache=True)
def _cdf_inplace(
    weights: np.ndarray, total: float
) -> np.ndarray:  # pragma: no cover - compiled by Numba
    """Apply both divisions once for a reusable sampling distribution."""
    running = _accumulate_cdf(weights, total)
    for i in range(weights.size):
        weights[i] /= running
    return weights


@njit(cache=True)
def _searchsorted_right(
    cdf: np.ndarray, u: float, total: float = 1.0
) -> int:  # pragma: no cover - compiled by Numba
    """Index of the first normalized CDF entry strictly greater than ``u``."""
    lo = 0
    hi = cdf.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[mid] / total <= u:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _sample_indices_kernel(
    cdf: np.ndarray, uniforms: np.ndarray
) -> np.ndarray:  # pragma: no cover - compiled by Numba
    """Draw one flat index per uniform in ``uniforms`` (built cdf reused)."""
    out = np.empty(uniforms.shape[0], dtype=np.int64)
    for j in range(uniforms.shape[0]):
        out[j] = _searchsorted_right(cdf, uniforms[j])
    return out


# --- statevector ---


@njit(cache=True)
def _sv_cdf(
    state: np.ndarray,
    probabilities: np.ndarray | None = None,
) -> np.ndarray:  # pragma: no cover - compiled by Numba
    """Computational-basis CDF of a flat statevector.

    Mirrors ``np.abs(state) ** 2`` normalized by its sum: ``abs`` of a complex
    value is ``sqrt(re^2 + im^2)``, squared back to the Born probability.
    """
    size = state.shape[0]
    if probabilities is None:
        probabilities = np.empty(size, dtype=np.float64)
    total = 0.0
    for i in range(size):
        magnitude = abs(state[i])
        probabilities[i] = magnitude * magnitude
        total += probabilities[i]
    return _cdf_inplace(probabilities, total)


# A full CDF saves a second read of the amplitudes. Beyond 1 MiB per shot
# concurrent readers benefit from storing only the ends of small blocks.
_DIRECT_CDF_LIMIT = 1 << 17
_CDF_BLOCK = 512


@njit(cache=True, inline="always")
def _sum_sv_weights(
    state, running, divisor, weights=None
) -> float:  # pragma: no cover - compiled by Numba
    """Continue the flat sum, optionally retaining each weight."""
    previous = 0j
    weight = 0.0
    for i in range(state.size):
        value = state[i]
        if value != previous:
            previous = value
            magnitude = abs(value)
            weight = magnitude * magnitude / divisor
        if weights is not None:
            weights[i] = weight
        running += weight
    return running


@njit(cache=True)
def _draw_sv_index(
    state: np.ndarray, u: float
) -> int:  # pragma: no cover - compiled by Numba
    """Sample once, preserving both normalization steps at CDF boundaries."""
    if state.size <= _DIRECT_CDF_LIMIT:
        cdf = np.empty(state.size, dtype=np.float64)
        total = _sum_sv_weights(state, 0.0, 1.0, cdf)
        scale = _accumulate_cdf(cdf, total)
        return _searchsorted_right(cdf, u, scale)

    # Carry the running sum across blocks without regrouping additions.
    total = _sum_sv_weights(state, 0.0, 1.0)
    blocks = (state.size + _CDF_BLOCK - 1) // _CDF_BLOCK
    cdf = np.empty(blocks, dtype=np.float64)
    scale = 0.0
    for i in range(blocks):
        start = i * _CDF_BLOCK
        scale = _sum_sv_weights(state[start : start + _CDF_BLOCK], scale, total)
        cdf[i] = scale

    # Replay only the selected block from the preceding exact partial sum.
    block = _searchsorted_right(cdf, u, scale)
    running = cdf[block - 1] if block else 0.0
    start = block * _CDF_BLOCK
    for i in range(start, min(start + _CDF_BLOCK, state.size)):
        magnitude = abs(state[i])
        running += magnitude * magnitude / total
        if running / scale > u:
            return i
    return state.size - 1


def _consume_sv_cdf(state: np.ndarray) -> np.ndarray:
    """Reuse a disposable ket for its terminal sampling distribution."""
    # The forward pass reads complex element i before writing real element i,
    # so the compact CDF never overwrites an unread amplitude.
    return _sv_cdf(state, state.view(np.float64)[: state.size])


@njit(cache=True)
def _project_statevector_strided(
    state: np.ndarray,
    measured_strides: np.ndarray,
    measured_dims: np.ndarray,
    index: int,
    reset: bool,
    start: int,
    stop: int,
) -> tuple[int, int]:  # pragma: no cover - compiled by Numba
    """Project an owned ket in place, optionally shifting the branch to zero."""
    digits = np.empty(measured_strides.size, dtype=np.int64)
    binary = True
    extent = 0
    offset = 0
    for j in range(measured_strides.size):
        stride, dim = measured_strides[j], measured_dims[j]
        digits[j] = (index // stride) % dim
        offset += digits[j] * stride
        extent += (dim - 1) * stride
        if dim != 2 or stride & (stride - 1):
            binary = False

    # Only unmeasured digits can vary. The selected branch ranges from
    # offset to offset plus the largest possible unmeasured contribution.
    lo, hi = max(start, offset), min(stop, state.size - extent + offset)
    if lo > start:
        state[start:lo] = 0.0
    if hi < stop:
        state[hi:stop] = 0.0

    # All survivors have the same measured digits. Subtracting their common
    # offset moves each to an already visited position, preserving flat order.
    shift = offset if reset else 0
    norm_sq = 0.0
    for flat in range(lo, hi):
        if binary:
            # For qubits the maximum contribution is also the digit mask.
            keep = (flat & extent) == offset
        else:
            keep = True
            for j in range(measured_strides.size):
                stride, dim = measured_strides[j], measured_dims[j]
                if (flat // stride) % dim != digits[j]:
                    keep = False
                    break
        if keep:
            amplitude = state[flat]
            norm_sq += amplitude.real * amplitude.real + amplitude.imag * amplitude.imag
            if shift:
                state[flat - shift] = amplitude
                state[flat] = 0.0
        else:
            state[flat] = 0.0
    norm = sqrt(norm_sq)
    if norm > 0.0 and norm != 1.0:
        for flat in range(lo - shift, hi - shift):
            if state[flat] != 0.0:
                state[flat] = state[flat] / norm
    return lo - shift, hi - shift


@njit(cache=True)
def _collapse_statevector(
    state: np.ndarray,
    strides: np.ndarray,
    dims: np.ndarray,
    u: float,
    reset: bool,
    bounds: tuple[int, int] | None = None,
) -> tuple[int, tuple[int, int]]:  # pragma: no cover - compiled by Numba
    """Return the measured digits as a flat index and the new nonzero bounds."""
    # Previous measurements often leave exactly zero prefixes or suffixes.
    # Dropping them changes neither cumulative sums nor flat sampling order.
    start, stop = (0, state.size) if bounds is None else bounds
    while start + 1 < stop and state[start] == 0.0:
        start += 1
    while start + 1 < stop and state[stop - 1] == 0.0:
        stop -= 1

    # If no measured digit can change inside the span, all populated basis
    # states give the same outcome. The caller still consumes the draw.
    fixed = True
    for stride in strides:
        if start // stride != (stop - 1) // stride:
            fixed = False
            break
    index = start
    # A fixed digit still needs nonzero probability mass. Preserve the
    # sampler's handling of an empty or underflowed distribution.
    if not fixed or abs(state[start]) ** 2 == 0.0:
        index += _draw_sv_index(state[start:stop], u)
    return index, _project_statevector_strided(
        state, strides, dims, index, reset, start, stop
    )


# --- density matrix ---


@njit(cache=True)
def _dm_cdf(
    rho: np.ndarray,
) -> np.ndarray:  # pragma: no cover - compiled by Numba
    """Computational-basis CDF from the diagonal of ``rho``.

    Mirrors ``clip(real(diag(rho)), 0, None)`` normalized by its sum: a valid
    density matrix has a real, non-negative diagonal, so tiny negative round-off
    is clamped before normalizing into a sampling distribution.
    """
    size = rho.shape[0]
    probabilities = np.empty(size, dtype=np.float64)
    total = 0.0
    for i in range(size):
        value = rho[i, i].real
        value = max(value, 0.0)
        probabilities[i] = value
        total += value
    return _cdf_inplace(probabilities, total)


@njit(cache=True)
def _project_density_matrix_strided(
    rho: np.ndarray,
    measured_strides: np.ndarray,
    measured_dims: np.ndarray,
    index: int,
) -> np.ndarray:  # pragma: no cover - compiled by Numba
    """Project ``rho`` onto the measured digits of ``index`` and renormalize.

    Keeps the block of basis states whose measured subsystem digits match those
    of the sampled ``index`` (both row and column must match), zeros the rest,
    then divides by the surviving trace - exactly the trace-normalized
    projective collapse ``rho * keep[:, None] * keep[None, :] / Tr``.
    """
    size = rho.shape[0]
    m = measured_strides.shape[0]
    index_digits = np.empty(m, dtype=np.int64)
    for j in range(m):
        index_digits[j] = (index // measured_strides[j]) % measured_dims[j]

    keep = np.empty(size, dtype=np.bool_)
    for i in range(size):
        match = True
        for j in range(m):
            if (i // measured_strides[j]) % measured_dims[j] != index_digits[j]:
                match = False
                break
        keep[i] = match

    trace = 0.0
    for i in range(size):
        if keep[i]:
            trace += rho[i, i].real
    # Mirror ``new / trace if trace > 0 else new``: on a zero-trace branch leave
    # the (already all-zero) kept block unscaled instead of dividing by zero.
    scale = 1.0 / trace if trace > 0.0 else 1.0

    out = np.zeros((size, size), dtype=np.complex128)
    for i in range(size):
        if keep[i]:
            for j in range(size):
                if keep[j]:
                    out[i, j] = rho[i, j] * scale
    return out


@njit(cache=True)
def _dm_reset_kernel(
    rho: np.ndarray,
    offsets: np.ndarray,
    comp_strides: np.ndarray,
    comp_dims: np.ndarray,
    count: int,
) -> np.ndarray:
    """Trace equal target digits and write the surviving block at target zero."""
    bases = np.empty(count, dtype=np.int64)
    digits = np.empty_like(comp_dims)
    for i in range(count):
        bases[i] = _spread_base(i, comp_strides, comp_dims, digits)

    out = np.zeros_like(rho)
    for row in bases:
        for col in bases:
            # The first offset is zero. Each other offset adds one trace branch.
            value = rho[row, col]
            for k in range(1, len(offsets)):
                offset = offsets[k]
                value += rho[row + offset, col + offset]
            out[row, col] = value
    return out


# --- Runtime-facing measurement functions ---


def _measure_statevector(
    state: np.ndarray,
    indices: Sequence[int],
    dims: Sequence[int],
    rng: np.random.Generator,
    *,
    inplace: bool = False,
    reset: bool = False,
) -> tuple[np.ndarray, int]:
    """Return the collapsed ket and an index encoding the measured digits.

    Only a private shot buffer may be consumed. A custom operation can
    return replacement storage that is shared or read-only.
    """
    strides, measured_dims = _build_measurement_layout(dims, indices)
    if not inplace:
        state = np.array(state, dtype=np.complex128, order="C", copy=True)
    # Pass the same scalar as compiled trajectories. Crossing the JIT boundary
    # with a Generator on every draw is costly for small states.
    index, _ = _collapse_statevector(state, strides, measured_dims, rng.random(), reset)
    return state, index


def _project_density_matrix(
    state: np.ndarray, index: int, indices: Sequence[int], dims: Sequence[int]
) -> np.ndarray:
    strides, measured_dims = _build_measurement_layout(dims, indices)
    return _project_density_matrix_strided(
        np.ascontiguousarray(state), strides, measured_dims, index
    )


def _sample_basis_indices(
    cdf: np.ndarray, rng: np.random.Generator, shots: int | None
) -> int | np.ndarray:
    """Draw uniforms from the workflow's stream and invert the CDF in Numba."""
    if shots is None:
        return int(_searchsorted_right(cdf, float(rng.random())))
    return _sample_indices_kernel(cdf, rng.random(shots))


def _reset_statevector(
    state: np.ndarray,
    indices: Sequence[int],
    dims: Sequence[int],
    rng: np.random.Generator,
    *,
    inplace: bool = False,
) -> np.ndarray:
    """Reset one sampled branch using the fused Numba projection/shift kernel."""
    assert len(indices) >= 1, "reset_subsystems requires at least one index"
    state, _ = _measure_statevector(
        state, indices, dims, rng, inplace=inplace, reset=True
    )
    return state


def _reset_density_matrix(
    rho: np.ndarray,
    indices: Sequence[int],
    dims: Sequence[int],
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Reset deterministically using the physical layout on both matrix axes."""
    assert len(indices) >= 1, "reset_subsystems requires at least one index"
    offsets, strides, sizes, count, _ = _build_apply_layout(dims, indices)
    return _dm_reset_kernel(rho, offsets, strides, sizes, count)
