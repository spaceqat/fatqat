"""Observable term encoding and summation shared by both array runtimes.

On qubits each Pauli product is a bit permutation with a signed weight.
X and Y flip bits, Y and Z change signs, and projectors select allowed bits.
With Y = i X Z the term acts on a basis index j as

    T|j> = i**n_y * (-1)**popcount(j & z_mask) * keep(j) * |j XOR x_mask>

Each subsystem has at most one factor, so the projector bits are disjoint
from the flipped bits. They can be tested on either index of a pair.

For mixed dimensions, a term's layout records the digits it acts on and
the strides of the remaining subsystems. Each runtime chooses how to walk
the state from this layout.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from ....observable import NumberOperator, Projector, _Factors, _Pauli

# Digit-kernel factor kinds. Y flips like X and signs like Z.
KIND_X, KIND_Y, KIND_Z, KIND_PROJECTOR, KIND_NUMBER = range(5)

_FLIPS = frozenset({"X", "Y"})
_SIGNS = frozenset({"Y", "Z"})


def _term_masks(factors: _Factors, strides: Sequence[int]) -> tuple[int, int, int, int]:
    """Pack one qubit term's factors into bit masks.

    Returns ``(x_mask, z_mask, zero_mask, one_mask)``. Only the qubits the term
    actually names are visited, so this is O(factors), not O(num_qubits). A
    qubit's place value is its bit, so the masks follow whatever order the
    caller's ``strides`` describe. On a qubit the number operator is the
    ``ONE`` projector.
    """
    x_mask = z_mask = zero_mask = one_mask = 0
    for qubit, factor in factors:
        bit = strides[qubit]
        if isinstance(factor, _Pauli):
            if factor.letter in _FLIPS:
                x_mask |= bit
            if factor.letter in _SIGNS:
                z_mask |= bit
        elif isinstance(factor, NumberOperator):
            one_mask |= bit
        elif isinstance(factor, Projector) and factor.level == 1:
            one_mask |= bit
        elif isinstance(factor, Projector) and factor.level == 0:
            zero_mask |= bit
        else:
            raise ValueError(f"factor {factor!r} has no qubit form")
    return x_mask, z_mask, zero_mask, one_mask


class _Layout(NamedTuple):
    """One term as the digit and table kernels read it.

    ``strides``, ``dims``, ``kinds`` and ``levels`` describe the named
    subsystems, one entry per factor. ``rest_strides`` and ``rest_dims`` are
    the subsystems the term does not name, in ascending stride order, with
    each run of them that is contiguous in the flat index merged into one.
    ``rows`` counts the digit combinations the term's table enumerates.
    """

    strides: np.ndarray
    dims: np.ndarray
    kinds: np.ndarray
    levels: np.ndarray
    rest_strides: np.ndarray
    rest_dims: np.ndarray
    rows: int


def _layout(factors: _Factors, dims: Sequence[int], strides: Sequence[int]) -> _Layout:
    """Encode one term for the digit and table kernels.

    Each factor's stride and dimension come from the caller's per-subsystem
    ``dims`` and ``strides``. A projector admits a single digit, so it does not
    multiply ``rows``.
    """
    factor_strides = []
    factor_dims = []
    kinds = []
    levels = []
    rows = 1
    for axis, factor in factors:
        factor_strides.append(strides[axis])
        factor_dims.append(dims[axis])
        level = 0
        if isinstance(factor, _Pauli):
            kind = {"X": KIND_X, "Y": KIND_Y, "Z": KIND_Z}[factor.letter]
        elif isinstance(factor, Projector):
            kind = KIND_PROJECTOR
            level = factor.level
        else:
            kind = KIND_NUMBER
        if kind != KIND_PROJECTOR:
            rows *= dims[axis]
        kinds.append(kind)
        levels.append(level)
    named = {axis for axis, _factor in factors}
    rest: list[list[int]] = []
    for stride, dim in sorted(
        (strides[axis], dims[axis]) for axis in range(len(dims)) if axis not in named
    ):
        if rest and rest[-1][0] * rest[-1][1] == stride:
            rest[-1][1] *= dim  # continues the previous run
        else:
            rest.append([stride, dim])
    return _Layout(
        np.array(factor_strides, dtype=np.int64),
        np.array(factor_dims, dtype=np.int64),
        np.array(kinds, dtype=np.int64),
        np.array(levels, dtype=np.int64),
        np.array([stride for stride, _dim in rest], dtype=np.int64),
        np.array([dim for _stride, dim in rest], dtype=np.int64),
        rows,
    )


def _table(term: _Layout) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a term's ``(offsets, partners, weights)`` with zero weights dropped.

    One row per combination of the named digits: the flat offset of the
    combination, the offset of its flip partner, and the term's weight there.
    Projectors are fixed at their level, so they contribute to every offset
    and never add rows.
    """
    fixed = term.kinds == KIND_PROJECTOR
    base = int(np.sum(term.levels[fixed] * term.strides[fixed]))
    offsets = np.array([base], dtype=np.int64)
    partners = offsets.copy()
    weights = np.ones(1)
    free = ~fixed
    for stride, dim, kind in zip(term.strides[free], term.dims[free], term.kinds[free]):
        digit = np.arange(dim)
        partner_digit = 1 - digit if kind in (KIND_X, KIND_Y) else digit
        if kind in (KIND_Y, KIND_Z):
            weight = np.where(digit == 1, -1.0, 1.0)
        elif kind == KIND_NUMBER:
            weight = digit.astype(float)
        else:
            weight = np.ones(dim)
        offsets = (offsets[:, None] + digit * stride).ravel()
        partners = (partners[:, None] + partner_digit * stride).ravel()
        weights = (weights[:, None] * weight).ravel()
    keep = weights != 0.0
    return offsets[keep], partners[keep], weights[keep]


def _y_count(factors: _Factors) -> int:
    """Count the Y factors, each of which contributes a phase of i."""
    return sum(
        isinstance(factor, _Pauli) and factor.letter == "Y" for _axis, factor in factors
    )


def _sum_terms(
    terms: tuple[tuple[float, _Factors], ...],
    term_value: Callable[[_Factors], complex],
    shared: dict[_Factors, complex] | None,
) -> float:
    """Sum one observable's terms, each evaluated by ``term_value``.

    ``term_value`` evaluates one term's factors against an already-bound
    state, without the ``i**n_y`` phase of its Y factors, which is applied
    here; each runtime supplies its own.
    """
    total = 0.0 + 0.0j
    for coefficient, factors in terms:
        if coefficient == 0.0:
            continue  # a zero coefficient contributes nothing; skip the pass
        # Only the built-in factors have known equality and hashing. Keep
        # the coefficient and phase on each occurrence, in its original order.
        if shared is None or any(
            type(f) not in (_Pauli, NumberOperator, Projector) for _, f in factors
        ):
            value = term_value(factors)
        else:
            value = shared.get(factors)
            if value is None:
                value = shared[factors] = term_value(factors)
        total += coefficient * value * (1j ** _y_count(factors))
    return float(total.real)
