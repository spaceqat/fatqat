"""Numba kernels for expectation values.

Both runtimes use the same term masks and mixed-dimension tables. Compiled
qubit sweeps pack the observables once and contract each state in its worker.
Large qubit states can instead distribute the terms across workers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from .....observable import _Factors
from .._observable_terms import (
    KIND_X,
    KIND_Y,
    KIND_Z,
    KIND_PROJECTOR,
    KIND_NUMBER,
    _layout,
    _sum_terms,
    _table,
    _term_masks,
    _y_count,
)
from ._layouts import _advance_base, _contiguous_run, _spread_base
from ._measurement import _searchsorted_right


@njit(cache=True, inline="always")
def _odd_parity(value: int) -> bool:
    """Whether ``value`` has an odd number of set bits.

    The kernels only ever need ``popcount(...) & 1``, and parity folds in six
    XOR-shifts without counting anything. Written out rather than called from
    NumPy because ``np.bitwise_count`` is not available in nopython mode - and
    would return ``uint8``, the trap the NumPy kernel documents.
    """
    folded = value
    folded ^= folded >> 32
    folded ^= folded >> 16
    folded ^= folded >> 8
    folded ^= folded >> 4
    folded ^= folded >> 2
    folded ^= folded >> 1
    return (folded & 1) == 1


def sample_qubit_moments(cdf, rng, shots, sign, zero, one):
    """Draw the basis sampler's uniform stream in at most 512 KiB batches."""
    total = surviving = 0
    while shots:
        count = min(shots, 1 << 16)
        value, kept = _qubit_moments_kernel(cdf, rng.random(count), sign, zero, one)
        total += value
        surviving += kept
        shots -= count
    return total, surviving


@njit(cache=True)
def _qubit_moments_kernel(cdf, uniforms, sign, zero, one):
    """Accumulate both raw sums without storing a sample array."""
    total = surviving = 0
    for u in uniforms:
        index = _searchsorted_right(cdf, u)
        if (index & one) == one and (index & zero) == 0:
            total += -1 if _odd_parity(index & sign) else 1
            # Each outcome is +1 or -1 unless a projector rejects it.
            surviving += 1
    return total, surviving


# Summation block length. A flat running sum accumulates rounding error as
# O(N * eps), which at N = 2**20 is a real loss next to what `np.vdot` gives:
# NumPy sums pairwise, growing as O(log N * eps). Summing per block and then
# summing the blocks bounds the growth by O((N/B + B) * eps), which at B = 1024
# is ~2e3 instead of ~1e6 - close enough to pairwise that the compiled kernel
# is not the less accurate option. It also gives the inner loop an accumulator
# the compiler can keep in a register across the block.
_BLOCK = 1024

# The mixed-dimension kernels flush their running sum after this many odometer
# steps; the inner sweeps along a contiguous run are blocked by `_BLOCK`.
_BLOCK_STEPS = 256


@njit(cache=True)
def _projected_term(data, x_mask, z_mask, zero_mask, one_mask):
    """Walk only basis indices admitted by a qubit projector product."""
    fixed = zero_mask | one_mask
    i = one_mask
    total = 0j
    while i < data.shape[0]:
        # Retain the original block boundaries and summation order.
        stop = min((i // _BLOCK + 1) * _BLOCK, data.shape[0])
        block = 0j
        while i < stop:
            partner = i ^ x_mask
            if data.ndim == 1:
                value = np.conj(data[i]) * data[partner]
                sign_index = partner
            else:
                value = data[i, partner]
                sign_index = i
            if _odd_parity(sign_index & z_mask):
                block -= value
            else:
                block += value
            # Carry through fixed bits, then restore their required values.
            i = (((i | fixed) + 1) & ~fixed) | one_mask
        total += block
    return total


@njit(cache=True)
def qubit_statevector_term(
    state: np.ndarray,
    x_mask: int,
    z_mask: int,
    zero_mask: int,
    one_mask: int,
) -> complex:
    """Return ``<psi|T|psi>`` for one term, given its masks.

    Mirrors the NumPy form, including which index the diagonal masks are
    evaluated on: ``sum_i conj(psi_i) * weight(i XOR x) * psi_{i XOR x}``.
    """
    if x_mask:
        # XOR pairs the amplitudes. Fix one flipped bit to visit each
        # pair once. Its reverse is the conjugate, negated for odd Y parity.
        pivot = x_mask & -x_mask
        half = _projected_term(state, x_mask, z_mask, zero_mask | pivot, one_mask)
        if _odd_parity(x_mask & z_mask):
            return half - np.conj(half)
        return half + np.conj(half)
    if zero_mask or one_mask:
        return _projected_term(state, x_mask, z_mask, zero_mask, one_mask)
    size = state.shape[0]
    total = 0.0
    if size >= 4 * _BLOCK:
        # Within each power-of-two block the parity pattern is identical
        # up to one overall sign given by the remaining high bits.
        signs = np.empty(_BLOCK, dtype=np.float64)
        for i in range(_BLOCK):
            signs[i] = -1.0 if _odd_parity(i & z_mask) else 1.0
        for start in range(0, size, _BLOCK):
            block = 0.0
            for i in range(min(_BLOCK, size - start)):
                value = state[start + i]
                block += signs[i] * (value.real * value.real + value.imag * value.imag)
            total += -block if _odd_parity(start & z_mask) else block
        return complex(total)
    for start in range(0, size, _BLOCK):
        stop = min(start + _BLOCK, size)
        block = 0.0
        for i in range(start, stop):
            value = state[i]
            contribution = value.real * value.real + value.imag * value.imag
            if _odd_parity(i & z_mask):
                block -= contribution
            else:
                block += contribution
        total += block
    return complex(total)


# Largest digit table the mixed-dimension kernels build. Rows are 24 bytes, so
# this caps the table at 1.5 MiB. A term that names more combinations than this
# (many Paulis or number operators) leaves few subsystems to sweep, so the
# table would save little and could grow as large as the state itself; such a
# term is evaluated by the streaming kernels instead.
TABLE_ROWS = 1 << 16


@njit(cache=True)
def _digit_partner_and_weight(
    j: int,
    strides: np.ndarray,
    dims: np.ndarray,
    kinds: np.ndarray,
    levels: np.ndarray,
) -> tuple[int, float]:
    """Return basis state ``j``'s flip partner and the term's weight on ``j``."""
    partner = j
    weight = 1.0
    for f in range(kinds.shape[0]):
        digit = (j // strides[f]) % dims[f]
        kind = kinds[f]
        if kind in (KIND_X, KIND_Y):
            partner += strides[f] * (1 - 2 * digit)
        if kind in (KIND_Y, KIND_Z):
            if digit == 1:
                weight = -weight
        elif kind == KIND_PROJECTOR:
            if digit != levels[f]:
                return partner, 0.0
        elif kind == KIND_NUMBER:
            weight *= digit
    return partner, weight


@njit(cache=True)
def streaming_statevector_term(
    state: np.ndarray,
    strides: np.ndarray,
    dims: np.ndarray,
    kinds: np.ndarray,
    levels: np.ndarray,
) -> complex:
    """Return ``<psi|T|psi>`` decoding each basis state's digits in turn.

    The fallback for a term whose table would exceed :data:`TABLE_ROWS`. It
    needs no memory beyond the state.
    """
    size = state.shape[0]
    total = 0.0 + 0.0j
    for start in range(0, size, _BLOCK):
        stop = min(start + _BLOCK, size)
        block = 0.0 + 0.0j
        for k in range(start, stop):
            partner, weight = _digit_partner_and_weight(k, strides, dims, kinds, levels)
            if weight != 0.0:
                block += weight * np.conj(state[partner]) * state[k]
        total += block
    return total


@njit(cache=True)
def streaming_density_matrix_term(
    rho: np.ndarray,
    strides: np.ndarray,
    dims: np.ndarray,
    kinds: np.ndarray,
    levels: np.ndarray,
) -> complex:
    """Return ``Tr(rho T)`` decoding each basis state's digits in turn."""
    size = rho.shape[0]
    total = 0.0 + 0.0j
    for start in range(0, size, _BLOCK):
        stop = min(start + _BLOCK, size)
        block = 0.0 + 0.0j
        for j in range(start, stop):
            partner, weight = _digit_partner_and_weight(j, strides, dims, kinds, levels)
            if weight != 0.0:
                block += weight * rho[j, partner]
        total += block
    return total


@njit(cache=True)
def statevector_term(
    state: np.ndarray,
    offsets: np.ndarray,
    partners: np.ndarray,
    weights: np.ndarray,
    rest_strides: np.ndarray,
    rest_dims: np.ndarray,
) -> complex:
    """Return ``<psi|T|psi>`` for one term on a mixed-dimension state.

    Mirrors ``table_term`` in the NumPy module, and reads the same table:
    ``sum_k conj(psi_{p(k)}) * weight(k) * psi_k``, one row of ``offsets``,
    ``partners`` and ``weights`` per combination of the named digits. The
    remaining subsystems, ``rest_strides`` and ``rest_dims`` in ascending stride
    order, are walked with the coset odometer, and the leading run of them that
    is contiguous in memory is swept as an inner loop.
    """
    run_count, run_length = _contiguous_run(rest_strides, rest_dims)
    outer_strides = rest_strides[run_count:]
    outer_dims = rest_dims[run_count:]
    n_outer = 1
    for r in range(outer_dims.shape[0]):
        n_outer *= outer_dims[r]
    counter = np.empty(outer_strides.shape[0], dtype=np.int64)
    base = _spread_base(0, outer_strides, outer_dims, counter)
    total = 0.0 + 0.0j
    block = 0.0 + 0.0j
    for step in range(n_outer):
        for row in range(offsets.shape[0]):
            ket = base + offsets[row]
            bra = base + partners[row]
            for first in range(0, run_length, _BLOCK):
                partial = 0.0 + 0.0j
                for k in range(first, min(first + _BLOCK, run_length)):
                    partial += np.conj(state[bra + k]) * state[ket + k]
                block += weights[row] * partial
        if (step + 1) % _BLOCK_STEPS == 0:
            total += block
            block = 0.0 + 0.0j
        base = _advance_base(base, outer_strides, outer_dims, counter)
    return total + block


@njit(cache=True)
def density_matrix_term(
    rho: np.ndarray,
    offsets: np.ndarray,
    partners: np.ndarray,
    weights: np.ndarray,
    rest_strides: np.ndarray,
    rest_dims: np.ndarray,
) -> complex:
    """Return ``Tr(rho T)`` for one term on a mixed-dimension state.

    Mirrors ``table_term`` in the NumPy module: ``sum_j rho[j, p(j)] * weight(j)``,
    walked as in :func:`statevector_term`.
    """
    run_count, run_length = _contiguous_run(rest_strides, rest_dims)
    outer_strides = rest_strides[run_count:]
    outer_dims = rest_dims[run_count:]
    n_outer = 1
    for r in range(outer_dims.shape[0]):
        n_outer *= outer_dims[r]
    counter = np.empty(outer_strides.shape[0], dtype=np.int64)
    base = _spread_base(0, outer_strides, outer_dims, counter)
    total = 0.0 + 0.0j
    block = 0.0 + 0.0j
    for step in range(n_outer):
        for row in range(offsets.shape[0]):
            ket = base + offsets[row]
            bra = base + partners[row]
            for first in range(0, run_length, _BLOCK):
                partial = 0.0 + 0.0j
                for k in range(first, min(first + _BLOCK, run_length)):
                    partial += rho[ket + k, bra + k]
                block += weights[row] * partial
        if (step + 1) % _BLOCK_STEPS == 0:
            total += block
            block = 0.0 + 0.0j
        base = _advance_base(base, outer_strides, outer_dims, counter)
    return total + block


@njit(cache=True)
def qubit_density_matrix_term(
    rho: np.ndarray,
    x_mask: int,
    z_mask: int,
    zero_mask: int,
    one_mask: int,
) -> complex:
    """Return ``Tr(rho T)`` for one term, given its masks.

    The term selects one shifted diagonal, ``rho[j, j XOR x_mask]``, so this
    reads ``2**n`` entries rather than the full ``4**n`` matrix - the same
    access pattern as the NumPy form, without gathering it into a temporary.
    """
    if zero_mask or one_mask:
        return _projected_term(rho, x_mask, z_mask, zero_mask, one_mask)
    size = rho.shape[0]
    total = 0.0 + 0.0j
    for start in range(0, size, _BLOCK):
        stop = min(start + _BLOCK, size)
        block = 0.0 + 0.0j
        for j in range(start, stop):
            entry = rho[j, j ^ x_mask]
            if _odd_parity(j & z_mask):
                block -= entry
            else:
                block += entry
        total += block
    return total


class _QubitObservables(NamedTuple):
    """Each weighted term refers to one distinct set of qubit masks."""

    offsets: np.ndarray
    masks: np.ndarray
    indices: np.ndarray
    weights: np.ndarray


def _pack_qubit_observables(
    observables: Sequence[tuple[tuple[float, _Factors], ...]], strides: Sequence[int]
) -> _QubitObservables:
    offsets = [0]
    masks = {}
    indices = []
    weights = []
    for terms in observables:
        for coefficient, factors in terms:
            if coefficient:
                key = _term_masks(factors, strides)
                indices.append(masks.setdefault(key, len(masks)))
                weights.append(coefficient * (1j ** _y_count(factors)))
        offsets.append(len(weights))
    return _QubitObservables(
        np.asarray(offsets, dtype=np.int64),
        np.asarray(list(masks), dtype=np.int64).reshape(-1, 4),
        np.asarray(indices, dtype=np.int64),
        np.asarray(weights, dtype=np.complex128),
    )


@njit(cache=True, inline="always")
def _evaluate_qubit_terms(state, observables, out):
    """Contract each term once, then accumulate in the original order."""
    masks = observables.masks
    values = np.empty(masks.shape[0], dtype=np.complex128)
    for t in prange(values.size):  # pylint: disable=not-an-iterable
        values[t] = qubit_statevector_term(
            state, masks[t, 0], masks[t, 1], masks[t, 2], masks[t, 3]
        )
    offsets = observables.offsets
    for i in range(out.size):
        total = 0.0 + 0.0j
        for t in range(offsets[i], offsets[i + 1]):
            total += observables.weights[t] * values[observables.indices[t]]
        out[i] = total.real


@njit(cache=True)
def _contract_qubit_observables(state, observables, out):
    """Sweep workers already run in parallel, so run the term loop serially."""
    _evaluate_qubit_terms(state, observables, out)


@njit(cache=True, parallel=True)
def _parallel_qubit_expectations(state, observables):
    """Share one state across workers for the term loop."""
    out = np.empty(observables.offsets.size - 1, dtype=np.float64)
    _evaluate_qubit_terms(state, observables, out)
    return out


def _expectation(
    data: np.ndarray,
    terms: tuple[tuple[float, _Factors], ...],
    dims: Sequence[int],
    strides: Sequence[int],
    *,
    density: bool,
    shared: dict[_Factors, complex] | None,
) -> float:
    qubits = all(dim == 2 for dim in dims)
    qubit_kernel = qubit_density_matrix_term if density else qubit_statevector_term
    table_kernel = density_matrix_term if density else statevector_term
    streaming_kernel = (
        streaming_density_matrix_term if density else streaming_statevector_term
    )

    def term_value(factors: _Factors) -> complex:
        if qubits:
            return qubit_kernel(data, *_term_masks(factors, strides))
        term = _layout(factors, dims, strides)
        if term.rows > TABLE_ROWS:
            return streaming_kernel(
                data, term.strides, term.dims, term.kinds, term.levels
            )
        return table_kernel(data, *_table(term), term.rest_strides, term.rest_dims)

    return _sum_terms(terms, term_value, shared)


def expectation_statevector(
    state: np.ndarray,
    terms: tuple[tuple[float, _Factors], ...],
    dims: Sequence[int],
    strides: Sequence[int],
    shared: dict[_Factors, complex] | None = None,
) -> float:
    """Return ``<psi|O|psi>`` with the compiled kernels (see the NumPy form)."""
    return _expectation(state, terms, dims, strides, density=False, shared=shared)


def expectation_density_matrix(
    rho: np.ndarray,
    terms: tuple[tuple[float, _Factors], ...],
    dims: Sequence[int],
    strides: Sequence[int],
    shared: dict[_Factors, complex] | None = None,
) -> float:
    """Return ``Tr(rho O)`` with the compiled kernels (see the NumPy form)."""
    return _expectation(rho, terms, dims, strides, density=True, shared=shared)
