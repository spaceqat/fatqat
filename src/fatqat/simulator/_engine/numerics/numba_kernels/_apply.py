"""Shared coset arithmetic for Numba matrix engines."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .._gate_matrices import _DENSE, _DIAGONAL, _PERMUTATION

# CSR is selected during operand preparation, not by `_classify_matrix`.
# `_SPARSE` extends the structure codes in `_gate_matrices`; values must stay distinct.
_SPARSE = 3


@njit(cache=True)
def _classify_matrix(
    matrix: np.ndarray, columns: np.ndarray, values: np.ndarray
) -> int:  # pragma: no cover - compiled by Numba
    """Classify ``matrix`` and fill the single-nonzero-per-row description.

    For each row ``r`` records the column ``columns[r]`` of its (sole) nonzero and
    the value ``values[r]`` there. Returns ``_DIAGONAL`` if every nonzero is on
    the diagonal, ``_PERMUTATION`` if each row has exactly one nonzero (off the
    diagonal somewhere), else ``_DENSE`` (``columns`` / ``values`` unused). Gate
    matrices are analytic, so structural zeros are exact - no tolerance needed.
    """
    d = matrix.shape[0]
    is_diagonal = True
    for r in range(d):
        count = 0
        column = 0
        for c in range(d):
            if matrix[r, c].real != 0.0 or matrix[r, c].imag != 0.0:
                count += 1
                column = c
        if count != 1:
            return _DENSE
        columns[r] = column
        values[r] = matrix[r, column]
        if column != r:
            is_diagonal = False
    return _DIAGONAL if is_diagonal else _PERMUTATION


@njit(cache=True)
def _spread_base(
    start: int, comp_strides: np.ndarray, comp_dims: np.ndarray, counter: np.ndarray
) -> int:  # pragma: no cover - compiled by Numba
    """Spread coset index ``start`` into odometer ``counter``; return its flat base."""
    base = 0
    remainder = start
    for i in range(comp_strides.shape[0]):
        digit = remainder % comp_dims[i]
        remainder = remainder // comp_dims[i]
        counter[i] = digit
        base += digit * comp_strides[i]
    return base


@njit(cache=True, inline="always")
def _advance_base(
    base: int, comp_strides: np.ndarray, comp_dims: np.ndarray, counter: np.ndarray
) -> int:  # pragma: no cover - compiled by Numba
    """Advance the odometer one coset, returning the next flat base."""
    for i in range(comp_strides.shape[0]):
        counter[i] += 1
        base += comp_strides[i]
        if counter[i] < comp_dims[i]:
            return base
        counter[i] = 0
        base -= comp_strides[i] * comp_dims[i]
    return base


@njit(cache=True)
def _apply_dense_range(
    state, matrix, offsets, comp_strides, comp_dims, start, end
) -> None:  # pragma: no cover - compiled by Numba
    """Dense ``D x D`` application to cosets ``[start, end)``: ``D``-term dot per row.

    Cosets partition the amplitudes by non-target ("complement") digits; within a
    coset the ``D`` target amplitudes sit at ``base + offsets[c]`` and the matrix
    maps them among themselves. ``base`` is spread from ``start`` once, then the
    range is walked with a division-free odometer; disjoint cosets keep the result
    independent of how the range is split.
    """
    local_dim = offsets.shape[0]
    counter = np.empty(comp_strides.shape[0], dtype=np.int64)
    base = _spread_base(start, comp_strides, comp_dims, counter)
    # Unroll the qubit, qutrit and two-qubit dot products in column order.
    # Local inputs let us write in place without scratch.
    if local_dim == 2:
        a, b = offsets[0], offsets[1]
        for _ in range(start, end):
            x, y = state[base + a], state[base + b]
            state[base + a] = 0j + matrix[0, 0] * x + matrix[0, 1] * y
            state[base + b] = 0j + matrix[1, 0] * x + matrix[1, 1] * y
            base = _advance_base(base, comp_strides, comp_dims, counter)
        return
    if local_dim == 3:
        a, b, c = offsets[0], offsets[1], offsets[2]
        for _ in range(start, end):
            x, y, z = state[base + a], state[base + b], state[base + c]
            for r in range(3):
                state[base + offsets[r]] = (
                    0j + matrix[r, 0] * x + matrix[r, 1] * y + matrix[r, 2] * z
                )
            base = _advance_base(base, comp_strides, comp_dims, counter)
        return
    if local_dim == 4:
        a, b, c, d = offsets[0], offsets[1], offsets[2], offsets[3]
        for _ in range(start, end):
            x, y = state[base + a], state[base + b]
            z, w = state[base + c], state[base + d]
            for r in range(4):
                state[base + offsets[r]] = (
                    0j
                    + matrix[r, 0] * x
                    + matrix[r, 1] * y
                    + matrix[r, 2] * z
                    + matrix[r, 3] * w
                )
            base = _advance_base(base, comp_strides, comp_dims, counter)
        return
    # Gather the target amplitudes once and reuse them for each output.
    inputs = np.empty(local_dim, dtype=np.complex128)
    for _ in range(start, end):
        for c in range(local_dim):
            inputs[c] = state[base + offsets[c]]
        for r in range(local_dim):
            acc = 0.0 + 0.0j
            for c in range(local_dim):
                acc += matrix[r, c] * inputs[c]
            state[base + offsets[r]] = acc
        base = _advance_base(base, comp_strides, comp_dims, counter)


@njit(cache=True)
def _apply_diagonal_range(
    state, diagonal, offsets, comp_strides, comp_dims, start, end
) -> None:  # pragma: no cover - compiled by Numba
    """Diagonal application: scale each amplitude in place (no gather, no dot)."""
    local_dim = offsets.shape[0]
    counter = np.empty(comp_strides.shape[0], dtype=np.int64)
    base = _spread_base(start, comp_strides, comp_dims, counter)
    for _ in range(start, end):
        for r in range(local_dim):
            state[base + offsets[r]] *= diagonal[r]
        base = _advance_base(base, comp_strides, comp_dims, counter)


@njit(cache=True)
def _apply_permutation_range(
    state, columns, values, offsets, comp_strides, comp_dims, start, end
) -> None:  # pragma: no cover - compiled by Numba
    """Permutation application: one gather then one scaled scatter per coset."""
    local_dim = offsets.shape[0]
    counter = np.empty(comp_strides.shape[0], dtype=np.int64)
    base = _spread_base(start, comp_strides, comp_dims, counter)
    gathered = np.empty(local_dim, dtype=np.complex128)
    for _ in range(start, end):
        for c in range(local_dim):
            gathered[c] = state[base + offsets[c]]
        for r in range(local_dim):
            state[base + offsets[r]] = values[r] * gathered[columns[r]]
        base = _advance_base(base, comp_strides, comp_dims, counter)


# --- contiguous-run walk (diagonal, permutation, and small dense gates) ---
#
# Subsystem 0 varies fastest in the flat layout. If the gate does not act on
# any subsystem below its lowest target, consecutive cosets sit at consecutive
# flat positions. A run of such cosets can then be applied as plain array loops:
# the odometer advances once per run instead of once per coset, and LLVM
# vectorizes the inner loops.
#
# - `_MIN_RUN_LENGTH`: shorter tiles leave too little work to vectorize.
# - `_MAX_RUN_DENSE_DIM`: a dense row costs ``D`` multiply-adds per amplitude
#   in either walk, so for larger ``D`` the arithmetic dominates and the extra
#   scratch traffic no longer pays off. Eight-row products have a separate
#   vectorized walk in `_apply_dense_eight_range`.
# - `_RUN_TILE`: runs are split into tiles of at most this many cosets.
# - `_RUN_ORDER_MIN_SIZE`: permutations are relabelled into address order
#   (`_run_walk_order`) only for states of at least this many amplitudes
#   (1 MiB). Larger states stream from memory, where in-order rows of adjacent
#   multi-qubit targets were up to 1.7x faster; at 16384 amplitudes and below
#   the order made no difference.
#
# The walk is chosen per range, since each thread allocates and touches its own
# scratch; the per-range cost of these checks is a few integer operations.
#
# - `_RUN_SCRATCH`: a tile's ``D`` scratch rows hold at most this many
#   amplitudes (128 KiB), so wider permutations use narrower tiles. A gate too
#   wide for a tile of `_MIN_RUN_LENGTH`, more than 1024 rows (over 10 qubits),
#   keeps the coset walk: its scratch would not fit, and short ranges of such
#   gates lost to the coset walk in benchmarks. Diagonal gates have no
#   scratch and are not narrowed.
# - `_RUN_SMALL_SCRATCH`: a tile whose scratch exceeds this many amplitudes
#   (4 KiB) needs a range of at least two tiles to pay for it. One-tile ranges
#   with 32 KiB of scratch, such as a three-qubit gate on 14 qubits split over
#   eight threads, were slower than the coset walk in benchmarks.
_MIN_RUN_LENGTH = 8
_MIN_QUBIT_TILE_STRIDE = 32
_MAX_RUN_DENSE_DIM = 6
_RUN_TILE = 256
_PRODUCT_TILE = 32  # 8 KiB of gathered amplitudes for a 16-row map
_RUN_ORDER_MIN_SIZE = 1 << 16
_RUN_SCRATCH = 8192
_RUN_SMALL_SCRATCH = 256


@njit(cache=True)
def _contiguous_run(
    comp_strides: np.ndarray, comp_dims: np.ndarray
) -> tuple[int, int]:  # pragma: no cover - compiled by Numba
    """Return how many complement subsystems form the run, and its length.

    Complement subsystems are ordered by stride. The leading ones lie below
    every target exactly as long as each stride equals the product of the
    dimensions before it; their cosets are then consecutive flat positions.
    """
    run = 1
    count = 0
    while count < comp_strides.shape[0] and comp_strides[count] == run:
        run *= comp_dims[count]
        count += 1
    return count, run


@njit(cache=True, inline="always")
def _run_tile(
    scratch_rows, run_length
) -> tuple[int, int]:  # pragma: no cover - compiled by Numba
    """Return the run walk's tile width and the shortest range that may use it.

    ``scratch_rows`` is ``D``, or 0 for a diagonal gate. Both values are in
    cosets; a tile below `_MIN_RUN_LENGTH` means the run walk is not used.
    Kept branch-free: computing the tile under an ``if`` made LLVM
    compile the tile loops about twice as slow for runs of 8.
    """
    tile = min(run_length, _RUN_TILE, _RUN_SCRATCH // max(1, scratch_rows))
    small = scratch_rows * tile <= _RUN_SMALL_SCRATCH
    return tile, _MIN_RUN_LENGTH if small else 2 * tile


@njit(cache=True, inline="always")
def _apply_dense_tile(
    state, matrix, offsets, scratch, first, width
) -> None:  # pragma: no cover - compiled by Numba
    """Apply a dense matrix to ``width`` consecutive cosets starting at ``first``.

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
    else:
        for r in range(local_dim):
            row = scratch[r]
            coefficient = matrix[r, 0]
            source = first + offsets[0]
            for j in range(width):
                row[j] = (0.0 + 0.0j) + coefficient * state[source + j]
            for c in range(1, local_dim):
                coefficient = matrix[r, c]
                source = first + offsets[c]
                for j in range(width):
                    row[j] += coefficient * state[source + j]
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
def _apply_contiguous_range(
    state,
    code,
    matrix,
    columns,
    values,
    offsets,
    comp_strides,
    comp_dims,
    run_subsystems,
    run_length,
    tile,
    start,
    end,
) -> None:  # pragma: no cover - compiled by Numba
    """Apply cosets ``[start, end)``, walking them in runs of ``run_length``.

    Coset ``k`` sits ``k % run_length`` positions after the start of run
    ``k // run_length``. The odometer only steps over the complement subsystems
    above the run. ``start`` and ``end`` may fall inside a run, so the result
    does not depend on how the cosets are split between threads. ``tile`` comes
    from `_run_tile` and is narrowed further to the range.
    """
    outer_strides = comp_strides[run_subsystems:]
    outer_dims = comp_dims[run_subsystems:]
    counter = np.empty(outer_strides.shape[0], dtype=np.int64)
    tile = min(tile, end - start)
    scratch_rows = 0 if code == _DIAGONAL else offsets.shape[0]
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
def _apply_dense_eight_range(
    state, matrix, offsets, comp_strides, comp_dims, start, end
) -> None:  # pragma: no cover - compiled by Numba
    """Apply an eight-row matrix in tiles when the cosets are contiguous.

    Keep the unrolled dot out of `_apply_contiguous_range`. Inlining it
    there also slowed the four-row density-matrix path in benchmarks.
    """
    count, run = _contiguous_run(comp_strides, comp_dims)
    tile, shortest = _run_tile(8, run)
    if tile < _MIN_RUN_LENGTH or end - start < shortest:
        _apply_dense_range(state, matrix, offsets, comp_strides, comp_dims, start, end)
        return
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


@njit(cache=True)
def _permutation_swaps(
    columns, values, offsets
) -> np.ndarray | None:  # pragma: no cover - compiled by Numba
    """Decompose an unphased permutation into swaps of physical offsets."""
    # A sweep can fold a varying phase into a permutation at binding time.
    for value in values:
        if value != 1:
            return None
    # Classification checks rows. A repeated column would overwrite an
    # input that another row still needs, so keep the gather path for it.
    pending = np.zeros(columns.shape[0], dtype=np.bool_)
    for col in columns:
        if pending[col]:
            return None
        pending[col] = True

    # Follow each cycle in output-to-input order. A cycle of length k
    # needs k - 1 exchanges, so fixed points cost no state accesses.
    swaps = np.empty((columns.shape[0], 2), dtype=np.int64)
    count = 0
    for first in range(columns.shape[0]):
        if not pending[first]:
            continue
        row = first
        while True:
            pending[row] = False
            col = columns[row]
            if col == first:
                break
            swaps[count, 0] = offsets[row]
            swaps[count, 1] = offsets[col]
            count += 1
            row = col
    return swaps[:count]


@njit(cache=True)
def _apply_swap_range(
    state, swaps, comp_strides, comp_dims, start, end
) -> None:  # pragma: no cover - compiled by Numba
    """Apply the swaps in place, traversing each thread's cosets once."""
    count, run = _contiguous_run(comp_strides, comp_dims)
    strides = comp_strides[count:]
    dims = comp_dims[count:]
    counter = np.empty(strides.shape[0], dtype=np.int64)
    base = _spread_base(start // run, strides, dims, counter)
    if run == 1:
        for _ in range(start, end):
            for i in range(swaps.shape[0]):
                a, b = base + swaps[i, 0], base + swaps[i, 1]
                state[a], state[b] = state[b], state[a]
            base = _advance_base(base, strides, dims, counter)
        return

    position = start % run
    while start < end:
        width = min(run - position, end - start)
        first = base + position
        for i in range(swaps.shape[0]):
            left, right = first + swaps[i, 0], first + swaps[i, 1]
            x = state[left : left + width]
            y = state[right : right + width]
            for j in range(width):
                x[j], y[j] = y[j], x[j]
        start += width
        position = 0
        base = _advance_base(base, strides, dims, counter)


@njit(cache=True)
def _apply_qubit_pairs(
    state, matrix, stride, start, end
) -> None:  # pragma: no cover - compiled by Numba
    """Insert the target bit directly when a short run cannot amortize a tile."""
    a, b, c, d = matrix[0, 0], matrix[0, 1], matrix[1, 0], matrix[1, 1]
    for i in range(start, end):
        # Duplicate the high part of i, opening a zero at the target bit.
        left = i + (i & -stride)
        right = left + stride
        x, y = state[left], state[right]
        state[left] = 0j + a * x + b * y
        state[right] = 0j + c * x + d * y


@njit(cache=True)
def _apply_product_tiles(
    state, matrix, columns, values, indptr, offsets, strides, dims, start, end
) -> None:  # pragma: no cover - compiled by Numba
    """Apply a dense or CSR product to a tile of independent cosets.

    Gather each input row contiguously, even for scattered targets. The inner
    loop can then vectorize across cosets without changing the order of any
    dot product. All inputs are private before the first output overwrites one.
    """
    d = offsets.size
    gathered = np.empty((d, _PRODUCT_TILE), dtype=np.complex128)
    out = np.empty(_PRODUCT_TILE, dtype=np.complex128)
    bases = np.empty(_PRODUCT_TILE, dtype=np.int64)
    counter = np.empty(strides.size, dtype=np.int64)
    base = _spread_base(start, strides, dims, counter)
    for first in range(start, end, _PRODUCT_TILE):
        width = min(_PRODUCT_TILE, end - first)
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


# --- coset-range dispatch ---


@njit(cache=True, inline="always")
def _use_product_tiles(code, local_dim, count, indptr) -> bool:
    # Two-qubit density maps amortize a gather across 16 output rows.
    if local_dim != 16 or count < _PRODUCT_TILE:
        return False
    if code == _DENSE:
        return True
    # Keep the direct two-term walk when every row qualifies.
    return (
        code == _SPARSE and indptr is not None and not _has_two_entries_per_row(indptr)
    )


@njit(cache=True, inline="always")
def _apply_resolved_range(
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
    indptr=None,
) -> None:  # pragma: no cover - compiled by Numba
    """Route one coset range to the structure-specialized kernel.

    Dense uses the full ``matrix``; diagonal uses ``values[row]`` only.
    Permutation uses one source ``columns[row]`` and multiplier ``values[row]``
    per output row. CSR uses ``columns`` and ``values`` for its nonzero entries,
    with ``indptr`` delimiting rows. Non-CSR representations omit ``indptr``;
    each kernel ignores operands it does not use. Diagonal, permutation, and
    small dense gates use `_apply_contiguous_range` for long enough runs.
    Eight-row dense matrices have their own walk with the same tile rules.
    """
    if code == _DENSE and offsets.size == 2:
        stride = offsets[1]
        if stride < _MIN_QUBIT_TILE_STRIDE and stride & (stride - 1) == 0:
            _apply_qubit_pairs(state, matrix, stride, start, end)
            return
    # Controlled phases leave the leading basis states unchanged. Keep
    # the full coset layout and visit just the suffix in both walks.
    if code == _DIAGONAL and values[0] == 1:
        first = 1
        while first < values.size and values[first] == 1:
            first += 1
        if first == values.size:
            return
        values = values[first:]
        offsets = offsets[first:]
    if code == _PERMUTATION:
        swaps = _permutation_swaps(columns, values, offsets)
        if swaps is not None:
            _apply_swap_range(state, swaps, comp_strides, comp_dims, start, end)
            return
    if (
        code in (_DIAGONAL, _PERMUTATION)
        or code == _DENSE
        and offsets.shape[0] <= _MAX_RUN_DENSE_DIM
    ):
        run_subsystems, run_length = _contiguous_run(comp_strides, comp_dims)
        scratch_rows = 0 if code == _DIAGONAL else offsets.shape[0]
        tile, shortest = _run_tile(scratch_rows, run_length)
        if tile >= _MIN_RUN_LENGTH and end - start >= shortest:
            _apply_contiguous_range(
                state,
                code,
                matrix,
                columns,
                values,
                offsets,
                comp_strides,
                comp_dims,
                run_subsystems,
                run_length,
                tile,
                start,
                end,
            )
            return
    if _use_product_tiles(code, offsets.size, end - start, indptr):
        _apply_product_tiles(
            state,
            matrix,
            columns,
            values,
            indptr,
            offsets,
            comp_strides,
            comp_dims,
            start,
            end,
        )
    elif code == _SPARSE and indptr is not None:
        _apply_sparse_range(
            state, indptr, columns, values, offsets, comp_strides, comp_dims, start, end
        )
    elif code == _DIAGONAL:
        _apply_diagonal_range(
            state, values, offsets, comp_strides, comp_dims, start, end
        )
    elif code == _PERMUTATION:
        _apply_permutation_range(
            state, columns, values, offsets, comp_strides, comp_dims, start, end
        )
    elif offsets.shape[0] == 8:
        _apply_dense_eight_range(
            state, matrix, offsets, comp_strides, comp_dims, start, end
        )
    else:
        _apply_dense_range(state, matrix, offsets, comp_strides, comp_dims, start, end)


@njit(cache=True)
def _apply_occupied_coset(
    state, code, matrix, columns, values, offsets, strides, dims, index
) -> tuple[int, int]:  # pragma: no cover - compiled by Numba
    """Apply a gate when only one basis amplitude can be nonzero."""
    # Invert _spread_base on the complement digits of the occupied index.
    base = coset = 0
    for k in range(dims.size - 1, -1, -1):
        digit = (index // strides[k]) % dims[k]
        base += digit * strides[k]
        coset = coset * dims[k] + digit
    _apply_resolved_range(
        state, code, matrix, columns, values, offsets, strides, dims, coset, coset + 1
    )
    # Even a matrix with one nonzero per row can duplicate a column.
    lo, hi = state.size, 0
    for offset in offsets:
        i = base + offset
        if state[i] != 0j:
            lo = min(lo, i)
            hi = max(hi, i + 1)
    if hi:
        return lo, hi
    return 0, state.size


@njit(cache=True)
def _apply_resolved_serial(
    state,
    code,
    matrix,
    columns,
    values,
    offsets,
    comp_strides,
    comp_dims,
    num_cosets,
    indptr=None,
) -> np.ndarray:  # pragma: no cover - compiled by Numba
    """Single-threaded application of an already-classified gate."""
    _apply_resolved_range(
        state,
        code,
        matrix,
        columns,
        values,
        offsets,
        comp_strides,
        comp_dims,
        0,
        num_cosets,
        indptr,
    )
    return state


@njit(cache=True, parallel=True)
def _apply_resolved_parallel(
    state,
    code,
    matrix,
    columns,
    values,
    offsets,
    comp_strides,
    comp_dims,
    num_cosets,
    n_chunks,
    indptr=None,
) -> np.ndarray:  # pragma: no cover - compiled by Numba
    """Parallel application of an already-classified gate over coset chunks."""
    for chunk in prange(n_chunks):  # pylint: disable=not-an-iterable
        start = chunk * num_cosets // n_chunks
        end = (chunk + 1) * num_cosets // n_chunks
        if start < end:
            _apply_resolved_range(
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
                indptr,
            )
    return state


# --- sparse coset kernel (density-matrix channel super-operators) ---
#
# A channel super-operator ``sum_i kron(K_i, conj(K_i))`` is often mostly zero
# even when neither diagonal nor a permutation (two-qubit depolarizing fills
# ``2 d**2 - d`` of ``d**4`` entries), which `_classify_matrix` calls dense.
# These kernels walk a CSR of the exact nonzeros in column order - bit-identical
# to the dense walk, at a fraction of the multiplies.


@njit(cache=True)
def _has_two_entries_per_row(indptr) -> bool:  # pragma: no cover - compiled by Numba
    """Check the CSR row lengths, since a total of 2D can hide empty rows."""
    for r in range(indptr.size - 1):
        if indptr[r + 1] - indptr[r] != 2:
            return False
    return True


@njit(cache=True)
def _apply_sparse_range(
    state, indptr, indices, data, offsets, comp_strides, comp_dims, start, end
) -> None:  # pragma: no cover - compiled by Numba
    """Sparse ``D x D`` (CSR) application to cosets ``[start, end)``."""
    local_dim = offsets.shape[0]
    counter = np.empty(comp_strides.shape[0], dtype=np.int64)
    base = _spread_base(start, comp_strides, comp_dims, counter)
    # Qubit relaxation transfers population from |1> to |0> and scales
    # both coherences. Match the exact CSR pattern, including row breaks.
    if (
        local_dim == 4
        and indices.size == 5
        and indptr[1] == 2
        and indptr[2] == 3
        and indptr[3] == 4
        and indices[0] == 0
        and indices[1] == 3
        and indices[2] == 1
        and indices[3] == 2
        and indices[4] == 3
    ):
        a, b, c, d = offsets[0], offsets[1], offsets[2], offsets[3]
        for _ in range(start, end):
            excited = state[base + d]
            state[base + a] = data[0] * state[base + a] + data[1] * excited
            state[base + b] *= data[2]
            state[base + c] *= data[3]
            state[base + d] = data[4] * excited
            base = _advance_base(base, comp_strides, comp_dims, counter)
        return
    # Pauli noise after a permutation can leave two entries per row.
    # Resolve both offsets once per range and skip the input gather.
    if indices.size == 2 * local_dim and _has_two_entries_per_row(indptr):
        updated = np.empty(local_dim, dtype=np.complex128)
        sources = offsets[indices]
        for _ in range(start, end):
            for r in range(local_dim):
                k = 2 * r
                x = state[base + sources[k]]
                y = state[base + sources[k + 1]]
                updated[r] = 0j + data[k] * x + data[k + 1] * y
            for r in range(local_dim):
                state[base + offsets[r]] = updated[r]
            base = _advance_base(base, comp_strides, comp_dims, counter)
        return
    gathered = np.empty(local_dim, dtype=np.complex128)
    for _ in range(start, end):
        for c in range(local_dim):
            gathered[c] = state[base + offsets[c]]
        for r in range(local_dim):
            acc = 0.0 + 0.0j
            for k in range(indptr[r], indptr[r + 1]):
                acc += data[k] * gathered[indices[k]]
            state[base + offsets[r]] = acc
        base = _advance_base(base, comp_strides, comp_dims, counter)


# --- run-walk preparation (host side, once per gate and layout) ---


def _run_walk_order(layout: tuple, cosets_per_range: int) -> np.ndarray | None:
    """Return the row order that puts a permutation's offsets in address order.

    Qubit targets give bit-reversed offsets (0, 128, 64, ...), which make a
    run-walk tile jump back and forth through memory. Returns ``None`` when the
    state is smaller than `_RUN_ORDER_MIN_SIZE`, when the offsets are already in
    order, or when ranges of ``cosets_per_range`` cannot take the run walk
    (`_apply_resolved_range` applies the same rule), so callers skip
    relabelling that cannot help. Gates are relabelled when they are prepared,
    never per application.
    """
    offsets, comp_strides, comp_dims, num_cosets = layout[:4]
    if offsets.shape[0] * num_cosets < _RUN_ORDER_MIN_SIZE:
        return None
    _, run_length = _contiguous_run(comp_strides, comp_dims)
    tile, shortest = _run_tile(offsets.shape[0], run_length)
    if tile < _MIN_RUN_LENGTH or cosets_per_range < shortest:
        return None
    if np.all(offsets[1:] > offsets[:-1]):
        return None
    return np.argsort(offsets)


def _reorder_permutation(
    order: np.ndarray, offsets: np.ndarray, columns: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Relabel a permutation's rows in ``order``.

    Each output is still the same factor times the same input, so either walk
    gives unchanged results. Only permutations are relabelled: dense rows sum
    their columns in a fixed order, and the single-pass batch kernel writes
    diagonal values in matrix row order.
    """
    rank = np.empty_like(order)
    rank[order] = np.arange(order.shape[0])
    return offsets[order], rank[columns[order]], values[order]


# --- Python-facing matrix operations ---


def _apply_matrix(
    state: np.ndarray,
    matrix: np.ndarray,
    layout: tuple,
    code: int,
    columns: np.ndarray,
    values: np.ndarray,
    *,
    sparse: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Apply a classified matrix to native storage using a precomputed layout.

    The layout describes flat storage, including column-batched operators and
    vectorized density matrices. Buffer conversion and flattening belong here;
    callers supply numerical operands without managing the kernel's flat view.
    Contiguous complex128 input is updated in place, with its shape preserved.
    CSR operands select sparse execution; otherwise ``code`` selects dense,
    diagonal, or permutation arithmetic. The layout controls kernel threading.
    """
    state = np.ascontiguousarray(state, dtype=np.complex128)
    flat = state if state.ndim == 1 else state.reshape(-1)
    offsets, comp_strides, comp_dims, num_cosets, n_chunks = layout
    indptr = None
    if sparse is not None:
        code = _SPARSE
        indptr, columns, values = sparse
    else:
        matrix = np.ascontiguousarray(matrix, dtype=np.complex128)
    if n_chunks <= 1:
        result = _apply_resolved_serial(
            flat,
            code,
            matrix,
            columns,
            values,
            offsets,
            comp_strides,
            comp_dims,
            num_cosets,
            indptr,
        )
    else:
        result = _apply_resolved_parallel(
            flat,
            code,
            matrix,
            columns,
            values,
            offsets,
            comp_strides,
            comp_dims,
            num_cosets,
            n_chunks,
            indptr,
        )
    return result if state.ndim == 1 else result.reshape(state.shape)
