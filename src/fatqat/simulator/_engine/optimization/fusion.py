"""Schedule gate and channel products once per execution, before numerical packing.

Scheduling uses the lowered steps, including which gates depend on parameters.
Every sweep row uses the same partition and shares fixed products. A varying
product gets one output position even when several gates contribute to it.
The compiled operator kernels can further combine their numerical payloads.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from math import prod
from typing import TypeGuard, TypeVar, cast

from ...._backends.steps import (
    ApplyChannelStep,
    ApplyMatrixStep,
    ApplyParametricMatrixStep,
    BuiltinKernelKey,
    ResolvedStep,
)
from ..._execution_contract import _GateFusionLimits, _KernelCapabilities
from ..numerics._gate_matrices import _DENSE, _DIAGONAL, _KERNEL_SPECS, _embed_dense

_Block = TypeVar("_Block")
_Step = TypeVar(
    "_Step", bound=ApplyMatrixStep | ApplyParametricMatrixStep | ApplyChannelStep
)

# Each pass admits different operations, but a classical guard always
# prevents regrouping, even on otherwise disjoint wires.
_GATES = (ApplyMatrixStep, ApplyParametricMatrixStep)
_BOUND_MAPS = (ApplyMatrixStep, ApplyChannelStep)


def _can_group(
    step: ResolvedStep, kinds: type[_Step] | tuple[type[_Step], ...]
) -> TypeGuard[_Step]:
    return isinstance(step, kinds) and step.condition is None


def _last_common_block(
    latest: dict[int, _Block], targets: tuple[int, ...]
) -> _Block | None:
    """A step may move back only if one block last touched all its wires."""
    if not targets:
        return None
    block = latest.get(targets[0])
    if block is None or len(targets) == 1:
        return block
    for target in targets[1:]:
        if latest.get(target) is not block:
            return None
    return block


@dataclass(frozen=True, slots=True)
class FusionPlan:
    """One schedule and the output positions to rebuild after each binding."""

    # Each block lists source positions in order, possibly with gaps.
    blocks: tuple[tuple[int, ...], ...]
    varying_positions: tuple[int, ...]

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
                for index in self.varying_positions:
                    current[index] = fuse_block(row, self.blocks[index], system_dims)
            yield tuple(current)


def prepare(
    plan: Sequence[ResolvedStep],
    system_dims: Sequence[int],
    kernels: _KernelCapabilities,
    *,
    repetitions: int = 1,
) -> FusionPlan | None:
    """Plan products for host binding, amortizing repeated trajectories."""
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
    )
    if blocks is None or len(blocks) == len(plan):
        return None
    varying_positions = tuple(
        index
        for index, block in enumerate(blocks)
        if any(isinstance(plan[i], ApplyParametricMatrixStep) for i in block)
    )
    return FusionPlan(blocks, varying_positions)


@dataclass(slots=True, eq=False)
class _GateBlock:
    """A mutable group of source indices during the scheduling scan."""

    indices: list[int]
    targets: frozenset[int]
    dense: bool
    varying: bool

    def merged_targets(
        self,
        gate: frozenset[int],
        dims: Sequence[int],
        max_dim: int,
        cost: dict[int, float] | None,
    ) -> frozenset[int] | None:
        """Return the target union only if it fits and saves a pass."""
        merged = self.targets | gate
        width = _local_dim(merged, dims)
        if width > max_dim:
            return None
        if cost is None:
            return merged
        left = width if merged == self.targets else _local_dim(self.targets, dims)
        right = width if merged == gate else _local_dim(gate, dims)
        if width not in cost or left not in cost or right not in cost:
            return None
        return merged if cost[width] < cost[left] + cost[right] else None

    def can_mix_fixed_and_varying(
        self,
        index: int,
        targets: frozenset[int],
        plan: Sequence[ResolvedStep],
        compiled: bool,
    ) -> bool:
        """Keep fixed products reusable and respect compiled matrix slots."""
        if compiled:
            # A dense qubit slot can seed a formula with a fixed product.
            # Never widen the slot when adding another factor.
            if self.targets != targets:
                return False
            fixed = plan[index if self.varying else self.indices[0]]
            return _is_fixed_factor(fixed)
        if self.indices[0] + len(self.indices) == index:
            return True
        # A varying block is rebuilt anyway. A fixed singleton has no
        # product to reuse. In either case, avoid widening across a gap.
        return targets <= self.targets and (self.varying or len(self.indices) == 1)


def _is_fixed_factor(step: ResolvedStep) -> bool:
    """Whether this matrix provides a dense qubit slot for a compiled product."""
    return (
        isinstance(step, ApplyMatrixStep)
        and step.matrix.shape == (2, 2)
        and _KERNEL_SPECS.get(step.kernel_key) == _DENSE
    )


def schedule(
    plan: Sequence[ResolvedStep],
    system_dims: Sequence[int],
    limits: _GateFusionLimits | None,
    *,
    fuse_channels: bool = False,
    repetitions: int = 1,
    formula_max_dim: int | None = None,
) -> tuple[tuple[int, ...], ...] | None:
    """Group compatible gates while preserving the order on each subsystem.

    Return ``None`` when no pass is enabled at this size, without building
    a singleton block for every step.

    A gate can join a previous block if that block was the last to touch
    every target. This moves the gate only across disjoint operations and
    never widens an earlier block. Only the trailing block can grow wider.
    Non-gate steps, conditions, and reserved gate/channel pairs clear all
    dependencies.

    With ``formula_max_dim``, the kernel binds formulas and fixed dense qubit
    factors together. Only products with a formula are eligible below the
    threshold for fixed gates. Adjacent CX–phase–CX triples can share a
    diagonal because each pair of CX gates restores its input bits.
    """
    physical_size = prod(system_dims)
    size = physical_size * repetitions
    merge_gates = limits is not None and size >= limits.min_size
    merge_formulas = limits is not None and formula_max_dim is not None
    if not merge_gates and not fuse_channels:
        # A qudit-only sweep cannot use a qubit formula kernel.
        if not merge_formulas or all(dim > formula_max_dim for dim in system_dims):
            return None
    cost = (
        dict(limits.cost_by_dim) if limits and limits.cost_by_dim is not None else None
    )
    blocks: list[list[int]] = []
    latest: dict[int, _GateBlock] = {}
    trailing: _GateBlock | None = None
    parity = _parity_phases(plan) if merge_formulas else {}
    phase_targets: frozenset[int] = frozenset()
    index = 0
    while index < len(plan):
        step = plan[index]
        if index in parity:
            if group := parity[index]:
                latest.clear()
                trailing = None
                assert limits is not None
                combined = phase_targets.union(step.target_indices)
                if (
                    phase_targets
                    and _local_dim(combined, system_dims) <= limits.max_parity_dim
                ):
                    blocks[-1].extend(group)
                    phase_targets = combined
                else:
                    blocks.append(group)
                    phase_targets = frozenset(step.target_indices)
            index += 1
            continue
        if phase_targets:
            phase_targets = frozenset()
        pair = (
            fuse_channels
            and index + 1 < len(plan)
            and _is_channel_pair(
                step, plan[index + 1], system_dims, limits, physical_size
            )
        )
        varying = isinstance(step, ApplyParametricMatrixStep)
        formula = merge_formulas and (
            varying or (not merge_gates and _is_fixed_factor(step))
        )
        if pair or not (merge_gates or formula) or not _can_group(step, _GATES):
            latest.clear()
            trailing = None
            blocks.append([index, index + 1] if pair else [index])
            index += 2 if pair else 1
            continue

        assert limits is not None
        targets = frozenset(step.target_indices)
        dense = formula or not limits.structure_aware or _structure(step) == _DENSE
        # At most one earlier block can own every target. If it cannot
        # absorb this gate, the ordinary adjacent merge is still available.
        previous = _last_common_block(latest, step.target_indices)
        candidates = (trailing,)
        if previous is not None and previous is not trailing:
            candidates = (previous, trailing)

        for block in candidates:
            if block is None or not (merge_gates or block.varying or varying):
                continue
            # An earlier block already covers all targets and cannot grow.
            # Folding a phase into the trailing block could let the next
            # dense rotation widen that product.
            if block.targets != targets and (
                (block.dense != dense and (block is trailing or dense))
                or (dense and size < limits.min_size_to_widen_dense)
            ):
                continue
            if block.varying != varying and not block.can_mix_fixed_and_varying(
                index, targets, plan, merge_formulas
            ):
                continue
            merged = block.merged_targets(
                targets,
                system_dims,
                formula_max_dim if formula else limits.max_dim,
                cost if block.dense or dense else None,
            )
            if merged is None:
                continue
            block.indices.append(index)
            block.targets = merged
            block.dense |= dense
            block.varying |= varying
            break
        else:
            block = trailing = _GateBlock([index], targets, dense, varying)
            blocks.append(block.indices)
        for target in targets:
            latest[target] = block
        index += 1
    return tuple(tuple(block) for block in blocks)


def fuse_blocks(
    plan: Sequence[ResolvedStep],
    blocks: Sequence[Sequence[int]],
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
    return tuple(fuse_block(plan, block, system_dims) for block in blocks)


def _parity_phases(plan: Sequence[ResolvedStep]) -> dict[int, list[int] | None]:
    """Find CX–phase–CX triples, including across gates on disjoint wires.

    At the closing CX the opening CX must be the last gate on the control
    and the penultimate gate on the target. Reserve the triple at its first
    position and mark the other positions as consumed.
    """
    groups: dict[int, list[int] | None] = {}
    last: dict[int, int] = {}
    previous: dict[int, int | None] = {}
    for index, step in enumerate(plan):
        if not _can_group(step, _GATES):
            last.clear()
            previous.clear()
            continue
        if isinstance(step, ApplyMatrixStep) and step.kernel_key is BuiltinKernelKey.CX:
            control, target = step.target_indices
            start = last.get(control)
            if (
                start is not None
                and target in last
                and previous.get(target) == start
                and _is_parity_phase(
                    plan[start], plan[last[target]], step.target_indices
                )
            ):
                phase = last[target]
                groups[start] = [start, phase, index]
                groups[phase] = groups[index] = None
                del last[control], last[target]
                continue
        for wire in step.target_indices:
            previous[wire] = last.get(wire)
            last[wire] = index
    return groups


def _is_parity_phase(
    first: ResolvedStep, phase: ResolvedStep, targets: tuple[int, ...]
) -> bool:
    """Check the CX direction and require a diagonal formula on its target."""
    return (
        isinstance(first, ApplyMatrixStep)
        and first.kernel_key is BuiltinKernelKey.CX
        and first.target_indices == targets
        and isinstance(phase, ApplyParametricMatrixStep)
        and phase.target_indices == targets[1:]
        and _structure(phase) == _DIAGONAL
    )


def foldable_phase_target(
    phase: ResolvedStep,
    previous: ResolvedStep,
    structure: Callable[[ApplyMatrixStep], int],
) -> int | None:
    """Find the wire whose phase can scale the preceding product's rows.

    The product may be a permutation even when its factors were dense.
    Ask the runtime for its resolved structure only after checking the wires.
    """
    if (
        _can_group(phase, ApplyMatrixStep)
        and phase.matrix.shape[0] == 2
        and _KERNEL_SPECS.get(phase.kernel_key) == _DIAGONAL
        and _can_group(previous, ApplyMatrixStep)
        and phase.target_indices[0] in previous.target_indices
        and structure(previous) != _DENSE
    ):
        return phase.target_indices[0]
    return None


def density_channel_blocks(
    plan: tuple[ResolvedStep, ...],
) -> list[list[ResolvedStep]]:
    """Group a bound qubit plan into one- and two-wire channel products.

    A one-wire prefix can move forward to its first shared gate. A later
    operation can move back only across steps on disjoint wires.
    """
    blocks: list[list[ResolvedStep]] = []
    latest: dict[int, list[ResolvedStep]] = {}
    for step in plan:
        if not _can_group(step, _BOUND_MAPS) or not 1 <= len(step.target_indices) <= 2:
            latest.clear()
            blocks.append([step])
            continue
        targets = step.target_indices
        block = _last_common_block(latest, targets)
        if block is None:
            block = []
            for t in targets:
                previous = latest.get(t)
                if previous and all(s.target_indices == (t,) for s in previous):
                    block.extend(previous)
                    previous.clear()
            blocks.append(block)
        block.append(step)
        for t in targets:
            latest[t] = block
    # Require at least three steps to justify a wider two-qubit application.
    groups = []
    for block in blocks:
        if (
            len(block) >= 2
            and any(isinstance(s, ApplyChannelStep) for s in block)
            and (len(block) >= 3 or all(len(s.target_indices) == 1 for s in block))
        ):
            groups.append(block)
        else:
            groups.extend([step] for step in block)
    return groups


def _is_channel_pair(
    step: ResolvedStep,
    channel: ResolvedStep,
    system_dims: Sequence[int],
    limits: _GateFusionLimits | None,
    physical_size: int,
) -> bool:
    """Only unconditional pairs in the same local basis can share Kraus operators."""
    if not (
        _can_group(channel, ApplyChannelStep)
        and _can_group(step, _GATES)
        and step.target_indices == channel.target_indices
    ):
        return False
    if limits is None:
        return True
    # Rebuilding a channel per row can outweigh the saved pass on small
    # systems. One four-level target costs as much as a pair of qubits.
    local_dim = _local_dim(step.target_indices, system_dims)
    if local_dim > limits.max_dim:
        return False
    if local_dim <= 2 or not isinstance(step, ApplyParametricMatrixStep):
        return True
    # Saving a dense qutrit pass pays off earlier than saving a phase pass.
    minimum = limits.min_size_dense_qutrit_channel
    if local_dim == 3 and minimum is not None and _structure(step) == _DENSE:
        return physical_size >= minimum
    return physical_size >= limits.min_size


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


def fuse_block(
    plan: Sequence[ResolvedStep], block: Sequence[int], system_dims: Sequence[int]
) -> ResolvedStep:
    """Compose a scheduled block with later operations on the left."""
    first = plan[block[0]]
    if len(block) == 1:
        return first
    last = plan[block[-1]]
    if isinstance(last, ApplyChannelStep):
        # K (M rho M†) K† = (K M) rho (K M)† for every Kraus operator K.
        assert isinstance(first, ApplyMatrixStep) and len(block) == 2
        return ApplyChannelStep(
            kraus_ops=tuple(kraus @ first.matrix for kraus in last.kraus_ops),
            target_indices=last.target_indices,
        )
    gates = cast("list[ApplyMatrixStep]", [plan[i] for i in block])
    union = tuple(sorted({target for gate in gates for target in gate.target_indices}))
    product = None
    for gate in gates:
        matrix = gate.matrix
        if gate.target_indices != union:
            matrix = _embed_dense(matrix, gate.target_indices, union, system_dims)
        product = matrix if product is None else matrix @ product
    return ApplyMatrixStep(matrix=product, target_indices=union)
