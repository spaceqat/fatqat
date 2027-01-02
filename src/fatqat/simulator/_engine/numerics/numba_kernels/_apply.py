"""Shared coset arithmetic for Numba matrix engines."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .._gate_matrices import _DENSE, _DIAGONAL, _PERMUTATION
from ._apply_tiles import (
    _try_apply_product_tiles,
    _run_tile,
    _try_apply_contiguous_range,
    _try_apply_dense_eight_range,
)
from ._layouts import _advance_base, _contiguous_run, _spread_base

# CSR is selected during operand preparation, not by `_classify_matrix`.
# `_SPARSE` extends the structure codes in `_gate_matrices`; values must stay distinct.
_SPARSE = 3
_MIN_QUBIT_TILE_STRIDE = 32
# Relabelling permutation rows in address order pays off for large states.
_RUN_ORDER_MIN_SIZE = 1 << 16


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


# --- coset-range dispatch ---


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

    Try exact structure-specific shortcuts first. Small dense matrices,
    diagonals and permutations can walk contiguous runs. Larger dense
    matrices and CSR maps can gather tiles. Direct kernels handle short
    ranges and products that exceed the tile scratch limit.
    """
    if code == _DENSE and offsets.size == 2:
        stride = offsets[1]
        if stride < _MIN_QUBIT_TILE_STRIDE and stride & (stride - 1) == 0:
            _apply_qubit_pairs(state, matrix, stride, start, end)
            return
    elif code == _DENSE and offsets.size == 8:
        if _try_apply_dense_eight_range(
            state, matrix, offsets, comp_strides, comp_dims, start, end
        ):
            return
    elif code == _DIAGONAL and values[0] == 1:
        # Visit only the changed suffix, keeping the full coset layout.
        first = 1
        while first < values.size and values[first] == 1:
            first += 1
        if first == values.size:
            return
        values = values[first:]
        offsets = offsets[first:]
    elif code == _PERMUTATION:
        swaps = _permutation_swaps(columns, values, offsets)
        if swaps is not None:
            _apply_swap_range(state, swaps, comp_strides, comp_dims, start, end)
            return
    elif code == _SPARSE and indptr is not None:
        if _try_apply_relaxation(
            state, indptr, columns, values, offsets, comp_strides, comp_dims, start, end
        ):
            return

    if code in (_DIAGONAL, _PERMUTATION) or (
        code == _DENSE and offsets.size in (2, 3, 4)
    ):
        if _try_apply_contiguous_range(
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
        ):
            return
    elif _try_apply_product_tiles(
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
    ):
        return

    if code == _SPARSE and indptr is not None:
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
def _try_apply_relaxation(
    state, indptr, indices, data, offsets, comp_strides, comp_dims, start, end
) -> bool:  # pragma: no cover - compiled by Numba
    """Apply a qubit relaxation map in place if the CSR pattern matches."""
    if not (
        offsets.size == 4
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
        return False
    counter = np.empty(comp_strides.size, dtype=np.int64)
    base = _spread_base(start, comp_strides, comp_dims, counter)
    a, b, c, d = offsets[0], offsets[1], offsets[2], offsets[3]
    for _ in range(start, end):
        excited = state[base + d]
        state[base + a] = data[0] * state[base + a] + data[1] * excited
        state[base + b] *= data[2]
        state[base + c] *= data[3]
        state[base + d] = data[4] * excited
        base = _advance_base(base, comp_strides, comp_dims, counter)
    return True


@njit(cache=True)
def _apply_sparse_range(
    state, indptr, indices, data, offsets, comp_strides, comp_dims, start, end
) -> None:  # pragma: no cover - compiled by Numba
    """Sparse ``D x D`` (CSR) application to cosets ``[start, end)``."""
    local_dim = offsets.shape[0]
    counter = np.empty(comp_strides.shape[0], dtype=np.int64)
    base = _spread_base(start, comp_strides, comp_dims, counter)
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
    if not _run_tile(offsets.size, run_length, cosets_per_range):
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
