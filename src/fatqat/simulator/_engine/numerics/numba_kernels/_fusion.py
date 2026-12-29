"""Compose local density-matrix channels and Numba operator payloads.

The shared step planner has already handled gate/channel pairs. Here the
operator engine sees actual matrix structure and row dimensions, including
both halves of a superoperator. It can compose wide monomials without
densifying them and leave sparse payloads intact.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod

import numpy as np
from numba import njit

from ....._backends.steps import ApplyChannelStep, ApplyMatrixStep, ResolvedStep
from .._gate_matrices import _embed_dense, _local_places
from ._apply import _DENSE, _DIAGONAL, _PERMUTATION
from ._matrix_cache import _LocalSuperoperator, _SuperoperatorCache


def _channel_blocks(plan: tuple[ResolvedStep, ...]) -> list[list[ResolvedStep]]:
    """Join local operations only across steps on disjoint wires."""
    blocks: list[list[ResolvedStep]] = []
    latest: dict[int, list[ResolvedStep]] = {}
    for step in plan:
        if (
            not isinstance(step, (ApplyMatrixStep, ApplyChannelStep))
            or step.condition is not None
            or len(step.target_indices) not in (1, 2)
        ):
            latest.clear()
            blocks.append([step])
            continue
        targets = step.target_indices
        block = latest.get(targets[0])
        if block is None or any(latest.get(t) is not block for t in targets[1:]):
            block = []
            # Pull a pending one-wire prefix into its first two-wire gate.
            for t in targets:
                previous = latest.get(t)
                if previous and all(s.target_indices == (t,) for s in previous):
                    block.extend(previous)
                    previous.clear()
            blocks.append(block)
        block.append(step)
        for t in targets:
            latest[t] = block
    return blocks


def _fuse_density_channels(
    plan: tuple[ResolvedStep, ...], dims: tuple[int, ...], cache: _SuperoperatorCache
) -> tuple[ResolvedStep, ...]:
    """Compose local maps without expanding a Cartesian product of Kraus lists."""
    # Below eight qubits, constructing wider products can cost more
    # than the passes they replace.
    if (
        len(dims) < 8
        or any(d != 2 for d in dims)
        or not any(isinstance(step, ApplyChannelStep) for step in plan)
    ):
        return plan
    result = []
    n = len(dims)
    for block in _channel_blocks(plan):
        if len(block) < 2 or not any(isinstance(s, ApplyChannelStep) for s in block):
            result.extend(block)
            continue
        targets = tuple(sorted({t for s in block for t in s.target_indices}))
        if len(targets) == 2 and len(block) < 3:
            result.extend(block)
            continue
        # The local basis is ket first, then bra, even for reversed targets.
        wide = tuple(n + t for t in targets) + targets
        product = None
        for step in block:
            matrix = cache.resolve(step)[0]
            local = tuple(n + t for t in step.target_indices) + step.target_indices
            if local != wide:
                matrix = _embed_dense(matrix, local, wide, dims + dims)
            product = matrix if product is None else matrix @ product
        result.append(_LocalSuperoperator(product, targets))
    return tuple(result)


# --- operator fusion policy and state ---
#
# Merging adjacent steps into one wider step trades passes for arithmetic. The
# dense kernel's cost is ~linear in the local dimension, while the diagonal and
# permutation kernels are flat in it, and monomial matrices (at most one nonzero
# per row - `_classify_matrix`'s _DIAGONAL/_PERMUTATION) are closed under
# multiplication. So a run of phase or permutation gates collapses into one pass
# at any width, while dense runs merge only while `_pass_cost` says the wider
# pass is cheaper. Fusion multiplies matrices together, so it equals the unfused
# plan to floating-point tolerance, not bit for bit.

# Local dimension at which dense compute overtakes memory, setting `_pass_cost`.
_DENSE_COST_KNEE = 6.0
# Operator size below which fusion's plan-preparation cost outweighs the passes
# it saves.
_MIN_SIZE_TO_FUSE = 1 << 18
# Widest merged operator, per structure. Monomials are capped by the bookkeeping
# each merge rebuilds; dense is a backstop the cost model stops well short of.
_MAX_FUSED_MONOMIAL_DIM = 1 << 12
_MAX_FUSED_DENSE_DIM = 1 << 6


def _pass_cost(code: int, local_dim: int) -> float:
    """Relative cost of one pass, normalized to a 1-qubit dense pass."""
    if code == _DENSE:
        return max(1.0, local_dim / _DENSE_COST_KNEE)
    return 1.0


@dataclass
class _FusionBlock:
    """A run of adjacent payloads accumulated into one operator.

    ``code`` is the accumulated structure: monomial while every merged step was
    monomial, dense from the first dense one onwards.
    """

    targets: tuple[int, ...]
    code: int
    columns: np.ndarray | None
    values: np.ndarray | None
    matrix: np.ndarray | None
    merged: int

    @property
    def local_dim(self) -> int:
        return len(self.columns) if self.code != _DENSE else len(self.matrix)

    def cost(self) -> float:
        return _pass_cost(self.code, self.local_dim)


# --- operator embedding and composition ---


def _monomial_operand(
    targets: tuple[int, ...], union: tuple[int, ...], dims: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Descriptor letting `_compose_monomials` embed ``targets`` into ``union``.

    Returns ``(positions, places, offsets)``: where each subsystem sits in
    ``union``, its own place values, and the wide offset of each narrow index.
    """
    narrow_dims = [dims[t] for t in targets]
    places = _local_places(narrow_dims)
    positions = [union.index(t) for t in targets]
    to_places = _local_places([dims[t] for t in union])
    narrow = np.arange(prod(narrow_dims), dtype=np.int64)
    offsets = np.zeros_like(narrow)
    for i, position in enumerate(positions):
        offsets += ((narrow // places[i]) % narrow_dims[i]) * to_places[position]
    return (
        np.asarray(positions, dtype=np.int64),
        np.asarray(places, dtype=np.int64),
        offsets,
    )


@njit(cache=True)
def _compose_monomials(
    b_columns,
    b_values,
    b_positions,
    b_places,
    b_offsets,
    s_columns,
    s_values,
    s_positions,
    s_places,
    s_offsets,
    to_places,
    to_dims,
) -> tuple:  # pragma: no cover - compiled by Numba
    """Embed two monomials onto a shared index space and multiply them.

    ``b`` runs first and ``s`` second, so this builds ``s . b``.
    """
    size = 1
    for i in range(to_dims.shape[0]):
        size *= to_dims[i]
    out_columns = np.empty(size, dtype=np.int64)
    out_values = np.empty(size, dtype=np.complex128)
    for x in range(size):
        row_s = 0
        for i in range(s_positions.shape[0]):
            p = s_positions[i]
            row_s += ((x // to_places[p]) % to_dims[p]) * s_places[i]
        # Clear this operand's digits from x, then set the ones it maps to.
        y = x - s_offsets[row_s] + s_offsets[s_columns[row_s]]
        row_b = 0
        for i in range(b_positions.shape[0]):
            p = b_positions[i]
            row_b += ((y // to_places[p]) % to_dims[p]) * b_places[i]
        out_columns[x] = y - b_offsets[row_b] + b_offsets[b_columns[row_b]]
        out_values[x] = s_values[row_s] * b_values[row_b]
    return out_columns, out_values


def _widen_dense(
    block: _FusionBlock, union: tuple[int, ...], dims: Sequence[int]
) -> np.ndarray:
    """A block's dense matrix on ``union``, materializing a monomial if needed."""
    if block.code == _DENSE:
        matrix = block.matrix
    else:
        matrix = np.zeros((len(block.columns),) * 2, dtype=np.complex128)
        matrix[np.arange(len(block.columns)), block.columns] = block.values
    if block.targets == union:
        return matrix
    return _embed_dense(matrix, block.targets, union, dims)


# --- operator fusion assembly ---


def _payload_block(payload: tuple) -> _FusionBlock:
    """Start a block from one payload."""
    matrix, code, columns, values, _sparse, targets = payload
    monomial = code in (_DIAGONAL, _PERMUTATION)
    local_dim = len(columns) if monomial else len(matrix)
    return _FusionBlock(
        targets=targets,
        code=code,
        columns=np.asarray(columns[:local_dim], dtype=np.int64) if monomial else None,
        values=(
            np.asarray(values[:local_dim], dtype=np.complex128) if monomial else None
        ),
        matrix=None if monomial else np.asarray(matrix, dtype=np.complex128),
        merged=1,
    )


def _block_payload(block: _FusionBlock, original: tuple) -> tuple:
    """Convert a block back into a payload, or hand back the untouched original."""
    if block.merged == 1:
        return original
    if block.code == _DENSE:
        return (block.matrix, _DENSE, None, None, None, block.targets)
    # A monomial whose columns never move reaches the cheaper in-place kernel.
    identity = np.array_equal(block.columns, np.arange(len(block.columns)))
    code = _DIAGONAL if identity else _PERMUTATION
    return (None, code, block.columns, block.values, None, block.targets)


def _merge_block(
    block: _FusionBlock, payload: tuple, dims: Sequence[int]
) -> _FusionBlock | None:
    """Merge ``payload`` after ``block``, or return ``None`` to keep them apart.

    Accepted only when the combined pass is strictly cheaper than the two it
    replaces. Caps are checked before anything is materialized.
    """
    _matrix, code, _columns, _values, _sparse, targets = payload
    # Sorting defines a new private embedding space only. The helpers below
    # re-embed each original positional target tuple into that union, so the
    # union never replaces a local matrix's target order.
    union = tuple(sorted(set(block.targets) | set(targets)))
    local_dim = prod(dims[t] for t in union)
    monomial = block.code != _DENSE and code in (_DIAGONAL, _PERMUTATION)
    merged_code = _PERMUTATION if monomial else _DENSE
    cap = _MAX_FUSED_MONOMIAL_DIM if monomial else _MAX_FUSED_DENSE_DIM
    if local_dim > cap:
        return None
    apart = block.cost() + _pass_cost(code, prod(dims[t] for t in targets))
    if _pass_cost(merged_code, local_dim) >= apart:
        return None

    step = _payload_block(payload)
    if monomial:
        to_dims = np.asarray([dims[t] for t in union], dtype=np.int64)
        to_places = np.asarray(_local_places(list(to_dims)), dtype=np.int64)
        columns, values = _compose_monomials(
            block.columns,
            block.values,
            *_monomial_operand(block.targets, union, dims),
            step.columns,
            step.values,
            *_monomial_operand(step.targets, union, dims),
            to_places,
            to_dims,
        )
        return _FusionBlock(
            targets=union,
            code=_PERMUTATION,
            columns=columns,
            values=values,
            matrix=None,
            merged=block.merged + 1,
        )
    return _FusionBlock(
        targets=union,
        code=_DENSE,
        columns=None,
        values=None,
        matrix=_widen_dense(step, union, dims) @ _widen_dense(block, union, dims),
        merged=block.merged + 1,
    )


def _fuse_operator_payloads(payloads: list[tuple], dims: Sequence[int]) -> list[tuple]:
    """Merge adjacent operator payloads into wider ones where that is cheaper.

    A greedy left-to-right pass over payloads in execution order; only adjacent
    payloads merge, so no commutation analysis is involved. A CSR step is a
    barrier on both sides, since `_pass_cost` cannot see its skipped zeros.
    """
    fused: list[tuple] = []
    block: _FusionBlock | None = None
    source: tuple | None = None
    for payload in payloads:
        if payload[4] is not None:
            if block is not None:
                fused.append(_block_payload(block, source))
                block = source = None
            fused.append(payload)
            continue
        if block is None:
            block, source = _payload_block(payload), payload
            continue
        merged = _merge_block(block, payload, dims)
        if merged is None:
            fused.append(_block_payload(block, source))
            block, source = _payload_block(payload), payload
        else:
            block = merged
    if block is not None:
        fused.append(_block_payload(block, source))
    return fused
