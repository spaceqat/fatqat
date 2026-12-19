"""Shared private split of operations on register views into their elements."""

from __future__ import annotations

from collections.abc import Iterable

from ..operations import Measurement
from ..program import _AppliedOperation, _AppliedOperationArray

ProgramInstruction = _AppliedOperation | _AppliedOperationArray | Measurement


def _break_grouped_operations(
    operations: Iterable[ProgramInstruction],
) -> tuple[_AppliedOperation | Measurement, ...]:
    """Return the instructions with each operation on views split into elements.

    The program is not mutated.
    """
    broken: list[_AppliedOperation | Measurement] = []
    for step in operations:
        if isinstance(step, Measurement):
            broken.append(step)
        else:
            broken.extend(step.elements())
    return tuple(broken)
