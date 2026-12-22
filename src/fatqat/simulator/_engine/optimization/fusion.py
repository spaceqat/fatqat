"""Schedule adjacent operations once per execution, before numerical packing.

Scheduling uses only step metadata, so binding a parameter cannot change the
partition. Fixed products survive across sweep rows. A varying product gets
one output position even when several of its gates depend on parameters.
The compiled operator kernels can further combine their numerical payloads.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from math import prod
from typing import TypeGuard, cast

from ...._backends.steps import (
    ApplyChannelStep,
    ApplyMatrixStep,
    ApplyParametricMatrixStep,
    ResolvedStep,
)
from ..._execution_contract import _GateFusionLimits, _KernelCapabilities
from ..numerics._gate_matrices import _DENSE, _KERNEL_SPECS, _embed_dense


@dataclass(frozen=True, slots=True)
class FusionPlan:
    """One schedule and the output positions to rebuild after each binding."""

    blocks: tuple[range, ...]
    varying: tuple[int, ...]

    def apply_fixed(
        self, plan: Sequence[ResolvedStep], system_dims: Sequence[int]
    ) -> tuple[ResolvedStep, ...]:
        """Apply a fixed-only schedule, leaving formula slots for kernel binding."""
        assert all(len(self.blocks[i]) == 1 for i in self.varying)
        return tuple(_fuse_block(plan, block, system_dims) for block in self.blocks)

    def apply(
        self,
        rows: Iterator[tuple[ResolvedStep, ...]],
        system_dims: Sequence[int],
    ) -> Iterator[tuple[ResolvedStep, ...]]:
        """Reuse fixed steps by identity so their kernel resolutions stay valid."""
        current = None
        for row in rows:
            if current is None:
                current = list(fuse_blocks(row, self.blocks, system_dims))
            else:
                for index in self.varying:
                    current[index] = _fuse_block(row, self.blocks[index], system_dims)
            yield tuple(current)


def prepare(
    plan: Sequence[ResolvedStep],
    system_dims: Sequence[int],
    kernels: _KernelCapabilities,
    *,
    repetitions: int = 1,
    fixed_only: bool = False,
) -> FusionPlan | None:
    """Plan the enabled rewrites, skipping work below the engine's threshold.

    Repeated trajectories amortize one product across all shots. A compiled
    sweep that binds inside its kernel can share only fixed products and must
    preserve every parametric gate as a separate formula slot.
    """
    limits = kernels.gate_fusion
    channels = kernels.fuse_gate_channels and any(
        isinstance(step, ApplyChannelStep) for step in plan
    )
    if limits is None and not channels:
        return None
    blocks = schedule(
        plan,
        system_dims,
        limits,
        fuse_channels=channels,
        repetitions=repetitions,
        fixed_only=fixed_only,
    )
    if len(blocks) == len(plan):
        return None
    varying = tuple(
        index
        for index, block in enumerate(blocks)
        if any(isinstance(plan[i], ApplyParametricMatrixStep) for i in block)
    )
    return FusionPlan(blocks, varying)


def schedule(
    plan: Sequence[ResolvedStep],
    system_dims: Sequence[int],
    limits: _GateFusionLimits | None,
    *,
    fuse_channels: bool = False,
    repetitions: int = 1,
    fixed_only: bool = False,
) -> tuple[range, ...]:
    """Partition a lowered plan into consecutive blocks in execution order.

    Reserve eligible gate/channel pairs before growing gate runs. This keeps
    the gate's original target order and avoids widening a Kraus channel.
    Gates otherwise merge within the engine's width, structure and cost
    limits. Every other step closes the open block, even on disjoint targets.
    """
    merge_gates = (
        limits is not None and prod(system_dims) * repetitions >= limits.min_size
    )
    if not merge_gates and not fuse_channels:
        return tuple(range(i, i + 1) for i in range(len(plan)))
    cost = (
        dict(limits.cost_by_dim) if limits and limits.cost_by_dim is not None else None
    )
    blocks: list[range] = []
    start: int | None = None
    union: frozenset[int] = frozenset()
    dense = False
    index = 0
    while index < len(plan):
        step = plan[index]
        pair = (
            fuse_channels
            and index + 1 < len(plan)
            and _is_channel_pair(step, plan[index + 1], system_dims, limits, fixed_only)
        )
        if pair or not merge_gates or not _is_gate(step, fixed_only):
            if start is not None:
                blocks.append(range(start, index))
                start = None
            stop = index + (2 if pair else 1)
            blocks.append(range(index, stop))
            index = stop
            continue
        assert limits is not None
        targets = frozenset(step.target_indices)
        step_dense = not limits.structure_aware or _structure(step) == _DENSE
        if start is not None:
            merged = union | targets
            if dense == step_dense and _worth_merging(
                union,
                targets,
                merged,
                system_dims,
                limits.max_dim,
                cost if dense else None,
            ):
                union = merged
                index += 1
                continue
            blocks.append(range(start, index))
        start, union, dense = index, targets, step_dense
        index += 1
    if start is not None:
        blocks.append(range(start, len(plan)))
    return tuple(blocks)


def fuse_blocks(
    plan: Sequence[ResolvedStep],
    blocks: Sequence[range],
    system_dims: Sequence[int],
) -> tuple[ResolvedStep, ...]:
    """Replace each block of ``plan`` with one step.

    Singletons keep their identity. Gate runs produce an unkeyed matrix
    on the sorted union of their targets. Gate/channel pairs keep the
    original channel's ordered targets.

    Raises:
        RuntimeError: ``plan`` holds a parametric step. The check covers the
            whole plan, not only multi-step blocks.
    """
    if any(isinstance(step, ApplyParametricMatrixStep) for step in plan):
        raise RuntimeError(
            "Gate fusion requires a bound plan. "
            "Bind every parametric step before fusion."
        )
    return tuple(_fuse_block(plan, block, system_dims) for block in blocks)


def _is_gate(
    step: ResolvedStep,
    fixed_only: bool,
) -> TypeGuard[ApplyMatrixStep | ApplyParametricMatrixStep]:
    """Whether ``step`` is an unconditional matrix step that fusion may merge."""
    return (
        isinstance(step, ApplyMatrixStep)
        or (not fixed_only and isinstance(step, ApplyParametricMatrixStep))
    ) and step.condition is None


def _is_channel_pair(
    step: ResolvedStep,
    channel: ResolvedStep,
    system_dims: Sequence[int],
    limits: _GateFusionLimits | None,
    fixed_only: bool,
) -> bool:
    """Only unconditional pairs in the same local basis can share Kraus operators."""
    return (
        isinstance(channel, ApplyChannelStep)
        and channel.condition is None
        and _is_gate(step, fixed_only)
        and step.target_indices == channel.target_indices
        and (
            limits is None
            or _local_dim(step.target_indices, system_dims) <= limits.max_dim
        )
    )


def _structure(step: ApplyMatrixStep | ApplyParametricMatrixStep) -> int:
    """Declared structure code of a gate step. An undeclared key is dense.

    A parametric step derives its key with the expression that binding uses,
    so binding does not change the code.
    """
    if isinstance(step, ApplyParametricMatrixStep):
        key = step.implementation._kernel_key(step.operation, targets=step.targets)
    else:
        key = step.kernel_key
    return _DENSE if key is None else _KERNEL_SPECS.get(key, _DENSE)


def _local_dim(targets: Iterable[int], system_dims: Sequence[int]) -> int:
    """Local Hilbert dimension spanned by ``targets``."""
    return prod(system_dims[target] for target in targets)


def _worth_merging(
    block: frozenset[int],
    gate: frozenset[int],
    merged: frozenset[int],
    dims: Sequence[int],
    max_dim: int,
    cost: dict[int, float] | None,
) -> bool:
    """Enforce the width cap and any estimate for the cost of a dense pass."""
    width = _local_dim(merged, dims)
    if width > max_dim:
        return False
    if cost is None:
        return True
    left, right = _local_dim(block, dims), _local_dim(gate, dims)
    if width not in cost or left not in cost or right not in cost:
        return False
    return cost[width] < cost[left] + cost[right]


def _fuse_block(
    plan: Sequence[ResolvedStep], block: range, system_dims: Sequence[int]
) -> ResolvedStep:
    """Compose a scheduled block with later operations on the left."""
    first = plan[block.start]
    if len(block) == 1:
        return first
    last = plan[block.stop - 1]
    if isinstance(last, ApplyChannelStep):
        # K (M rho M†) K† = (K M) rho (K M)† for every Kraus operator K.
        assert isinstance(first, ApplyMatrixStep) and len(block) == 2
        return ApplyChannelStep(
            kraus_ops=tuple(kraus @ first.matrix for kraus in last.kraus_ops),
            target_indices=last.target_indices,
        )
    gates = cast("Sequence[ApplyMatrixStep]", plan[block.start : block.stop])
    union = tuple(sorted({target for gate in gates for target in gate.target_indices}))
    product = None
    for gate in gates:
        matrix = gate.matrix
        if gate.target_indices != union:
            matrix = _embed_dense(matrix, gate.target_indices, union, system_dims)
        product = matrix if product is None else matrix @ product
    return ApplyMatrixStep(matrix=product, target_indices=union)
