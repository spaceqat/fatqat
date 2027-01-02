"""Tiled Numba matrix products over independent cosets.

A contiguous run uses adjacent state entries directly. Gathered tiles copy
scattered inputs first so the same vectorized loop can visit every row.
All scratch belongs to the worker processing the range.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .._gate_matrices import _DIAGONAL, _PERMUTATION
from ._layouts import _advance_base, _contiguous_run, _spread_base

# Both walks cap their main scratch array at 128 KiB per worker.
# Contiguous tiles can narrow to fit. Gathered products keep a fixed
# width and leave oversized matrices to the direct walk.
_TILE_SCRATCH = 8192
_PRODUCT_TILE = 32
_RUN_TILE = 256
_MIN_RUN_LENGTH = 8
_RUN_SMALL_SCRATCH = 256  # 4 KiB


@njit(cache=True, inline="always")
def _run_tile(scratch_rows, run_length, count) -> int:
    """Return the contiguous tile width or zero for a short run or range."""
    tile = min(run_length, _RUN_TILE, _TILE_SCRATCH // max(1, scratch_rows))
    small = scratch_rows * tile <= _RUN_SMALL_SCRATCH
    # Larger contiguous buffers need at least two tiles to amortize setup.
    shortest = _MIN_RUN_LENGTH if small else 2 * tile
    return tile if tile >= _MIN_RUN_LENGTH and count >= shortest else 0


@njit(cache=True, inline="always")
def _apply_dense_tile(
    state, matrix, offsets, scratch, first, width
) -> None:  # pragma: no cover - compiled by Numba
    """Apply a 2-, 3- or 4-row matrix to consecutive cosets starting at ``first``.

    Each output row is summed from zero in column order, like
    `_apply_dense_range`, so both walks give bit-identical results.
    """
    local_dim = offsets.shape[0]
    # Unroll the same sums over contiguous views so LLVM can vectorize
    # across cosets and write each scratch element only once.
    if local_dim == 2:
        x = state[first + offsets[0] : first + offsets[0] + width]
        y = state[first + offsets[1] : first + offsets[1] + width]
        for r in range(2):
            a, b = matrix[r, 0], matrix[r, 1]
            for j in range(width):
                scratch[r, j] = 0j + a * x[j] + b * y[j]
    elif local_dim == 3:
        x = state[first + offsets[0] : first + offsets[0] + width]
        y = state[first + offsets[1] : first + offsets[1] + width]
        z = state[first + offsets[2] : first + offsets[2] + width]
        for r in range(3):
            a, b, c = matrix[r, 0], matrix[r, 1], matrix[r, 2]
            for j in range(width):
                scratch[r, j] = 0j + a * x[j] + b * y[j] + c * z[j]
    elif local_dim == 4:
        x = state[first + offsets[0] : first + offsets[0] + width]
        y = state[first + offsets[1] : first + offsets[1] + width]
        z = state[first + offsets[2] : first + offsets[2] + width]
        w = state[first + offsets[3] : first + offsets[3] + width]
        for r in range(4):
            a, b = matrix[r, 0], matrix[r, 1]
            c, d = matrix[r, 2], matrix[r, 3]
            for j in range(width):
                scratch[r, j] = 0j + a * x[j] + b * y[j] + c * z[j] + d * w[j]
    for r in range(local_dim):
        row = scratch[r]
        target = first + offsets[r]
        for j in range(width):
            state[target + j] = row[j]


@njit(cache=True, inline="always")
def _apply_diagonal_tile(
    state, diagonal, offsets, first, width
) -> None:  # pragma: no cover - compiled by Numba
    """Apply a diagonal matrix to ``width`` consecutive cosets."""
    for r in range(offsets.shape[0]):
        factor = diagonal[r]
        target = first + offsets[r]
        for j in range(width):
            state[target + j] *= factor


@njit(cache=True, inline="always")
def _apply_permutation_tile(
    state, columns, values, offsets, scratch, first, width
) -> None:  # pragma: no cover - compiled by Numba
    """Apply a phased permutation to ``width`` consecutive cosets.

    The inputs are copied to ``scratch`` first, since outputs overwrite them.
    """
    local_dim = offsets.shape[0]
    for c in range(local_dim):
        row = scratch[c]
        source = first + offsets[c]
        for j in range(width):
            row[j] = state[source + j]
    for r in range(local_dim):
        row = scratch[columns[r]]
        factor = values[r]
        target = first + offsets[r]
        for j in range(width):
            state[target + j] = factor * row[j]


@njit(cache=True)
def _try_apply_contiguous_range(
    state,
    code,
    matrix,
    columns,
    values,
    offsets,
    comp_strides,
    comp_dims,
    start,
    end,
) -> bool:  # pragma: no cover - compiled by Numba
    """Apply a diagonal, permutation or small dense matrix if runs are long enough.

    Coset ``k`` sits ``k % run_length`` positions after the start of run
    ``k // run_length``. The odometer only steps over the complement subsystems
    above the run. ``start`` and ``end`` may fall inside a run, so the result
    does not depend on how the cosets are split between threads. ``tile`` comes
    from `_run_tile` and is narrowed further to the range.
    """
    run_subsystems, run_length = _contiguous_run(comp_strides, comp_dims)
    scratch_rows = 0 if code == _DIAGONAL else offsets.size
    tile = _run_tile(scratch_rows, run_length, end - start)
    if not tile:
        return False

    outer_strides = comp_strides[run_subsystems:]
    outer_dims = comp_dims[run_subsystems:]
    counter = np.empty(outer_strides.shape[0], dtype=np.int64)
    tile = min(tile, end - start)
    scratch = np.empty((scratch_rows, tile), state.dtype)
    outer = start // run_length
    position = start - outer * run_length
    base = _spread_base(outer, outer_strides, outer_dims, counter)
    remaining = end - start
    while remaining > 0:
        stop = min(run_length, position + remaining)
        while position < stop:
            width = min(tile, stop - position)
            first = base + position
            if code == _DIAGONAL:
                _apply_diagonal_tile(state, values, offsets, first, width)
            elif code == _PERMUTATION:
                _apply_permutation_tile(
                    state, columns, values, offsets, scratch, first, width
                )
            else:
                _apply_dense_tile(state, matrix, offsets, scratch, first, width)
            position += width
            remaining -= width
        if remaining > 0:
            base = _advance_base(base, outer_strides, outer_dims, counter)
            position = 0
    return True


@njit(cache=True, inline="always")
def _apply_dense_eight_tile(
    state, matrix, offsets, scratch, first, width
) -> None:  # pragma: no cover - compiled by Numba
    """Compute eight-term dots across contiguous cosets in column order."""
    # Separate contiguous views let LLVM vectorize across cosets. Preserve
    # the scalar sum order and buffer every row before overwriting inputs.
    x0 = state[first + offsets[0] : first + offsets[0] + width]
    x1 = state[first + offsets[1] : first + offsets[1] + width]
    x2 = state[first + offsets[2] : first + offsets[2] + width]
    x3 = state[first + offsets[3] : first + offsets[3] + width]
    x4 = state[first + offsets[4] : first + offsets[4] + width]
    x5 = state[first + offsets[5] : first + offsets[5] + width]
    x6 = state[first + offsets[6] : first + offsets[6] + width]
    x7 = state[first + offsets[7] : first + offsets[7] + width]
    for r in range(8):
        a0, a1 = matrix[r, 0], matrix[r, 1]
        a2, a3 = matrix[r, 2], matrix[r, 3]
        a4, a5 = matrix[r, 4], matrix[r, 5]
        a6, a7 = matrix[r, 6], matrix[r, 7]
        for j in range(width):
            scratch[r, j] = (
                0j
                + a0 * x0[j]
                + a1 * x1[j]
                + a2 * x2[j]
                + a3 * x3[j]
                + a4 * x4[j]
                + a5 * x5[j]
                + a6 * x6[j]
                + a7 * x7[j]
            )
    for r in range(8):
        target = first + offsets[r]
        for j in range(width):
            state[target + j] = scratch[r, j]


@njit(cache=True)
def _try_apply_dense_eight_range(
    state, matrix, offsets, comp_strides, comp_dims, start, end
) -> bool:  # pragma: no cover - compiled by Numba
    """Apply the unrolled eight-row product if runs are long enough.

    Combining this loop with the smaller products slowed both four-row
    density maps and eight-row products on short contiguous runs.
    """
    count, run = _contiguous_run(comp_strides, comp_dims)
    tile = _run_tile(8, run, end - start)
    if not tile:
        return False
    strides, dims = comp_strides[count:], comp_dims[count:]
    counter = np.empty(strides.size, dtype=np.int64)
    scratch = np.empty((8, tile), state.dtype)
    first_run = start // run
    base = _spread_base(first_run, strides, dims, counter)
    # A worker can start and stop inside a run.
    for outer in range(first_run, (end - 1) // run + 1):
        lo = max(0, start - outer * run)
        hi = min(run, end - outer * run)
        for position in range(lo, hi, tile):
            width = min(tile, hi - position)
            _apply_dense_eight_tile(
                state, matrix, offsets, scratch, base + position, width
            )
        base = _advance_base(base, strides, dims, counter)
    return True


@njit(cache=True, inline="always")
def _product_tile(state, operands, indptr, layout, scratch, base, width):
    """Gather one tile, update its rows in column order, then advance the base."""
    matrix, columns, values = operands
    offsets, strides, dims = layout
    counter, gathered, out, bases = scratch
    d = offsets.size
    for j in range(width):
        bases[j] = base
        for k in range(d):
            gathered[k, j] = state[base + offsets[k]]
        base = _advance_base(base, strides, dims, counter)
    for r in range(d):
        left = 0 if indptr is None else indptr[r]
        right = d if indptr is None else indptr[r + 1]
        for j in range(width):
            out[j] = 0j
        for k in range(left, right):
            source = k if indptr is None else columns[k]
            factor = matrix[r, k] if indptr is None else values[k]
            row = gathered[source]
            for j in range(width):
                out[j] += factor * row[j]
        for j in range(width):
            state[bases[j] + offsets[r]] = out[j]
    return base


@njit(cache=True)
def _try_apply_product_tiles(
    state, matrix, columns, values, indptr, offsets, strides, dims, start, end
) -> bool:  # pragma: no cover - compiled by Numba
    """Apply a dense or CSR product if at least one full input tile fits.

    Gather each input row contiguously, even for scattered targets. The inner
    loop can then vectorize across cosets without changing the order of any
    dot product. All inputs are private before the first output overwrites one.
    """
    d = offsets.size
    if end - start < _PRODUCT_TILE or d * _PRODUCT_TILE > _TILE_SCRATCH:
        return False
    stop = end - (end - start) % _PRODUCT_TILE
    gathered = np.empty((d, _PRODUCT_TILE), dtype=np.complex128)
    out = np.empty(_PRODUCT_TILE, dtype=np.complex128)
    bases = np.empty(_PRODUCT_TILE, dtype=np.int64)
    counter = np.empty(strides.size, dtype=np.int64)
    base = _spread_base(start, strides, dims, counter)
    operands = matrix, columns, values
    layout = offsets, strides, dims
    scratch = counter, gathered, out, bases
    # Keep the full width constant for vectorization. The same buffers
    # handle a short final tile without restarting the direct walk.
    for _ in range(start, stop, _PRODUCT_TILE):
        base = _product_tile(
            state, operands, indptr, layout, scratch, base, _PRODUCT_TILE
        )
    if stop < end:
        _product_tile(state, operands, indptr, layout, scratch, base, end - stop)
    return True
