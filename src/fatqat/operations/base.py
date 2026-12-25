"""Operation base class shared by every gate and instruction."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import ClassVar

from ..registers import RegisterRef


@dataclass(frozen=True)
class Operation:
    """Base value for operations accepted by `fatqat.Program.add`.

    Parameter-free gates and structural operations are ready-to-use values such
    as ``ops.H`` and ``ops.Reset``; do not call them. Construct parameterized
    values such as ``ops.RX(0.2)`` before adding them.

    ``Operation`` is also the extension base for custom operations. An
    ordinary subclass declares ``num_subsystems`` and may declare a public
    ``name``; without one, the operation is named after its class. A
    non-negative integer gives the exact number of logical target
    expressions; ``None`` gives variable arity with a minimum of one target.
    A custom operation also needs a compatible backend implementation;
    subclassing alone does not make it executable.

    Attributes:
        name: Stable name used in diagnostics and user-facing displays.
            Defaults to the class name. A subclass of an operation that sets
            a name inherits that name.
        num_subsystems: Exact non-negative number of logical targets, or
            ``None`` for variable arity.

    Raises:
        ValueError: At subclass definition if ``num_subsystems`` is negative,
            boolean, or not an integer or ``None``.

    Examples:
        >>> import fatqat.operations as ops
        >>> (ops.H.num_subsystems, ops.CX.num_subsystems)
        (1, 2)
        >>> ops.RX(0.2).name
        'RX'
    """

    name: ClassVar[str] = "OP"
    _name_given: ClassVar[bool] = False
    num_subsystems: ClassVar[int | None] = 1
    _min_subsystems: ClassVar[int] = 1
    _is_direct_control: ClassVar[bool] = False
    """Whether the operation is a direct physical-control block."""

    def __init_subclass__(cls, **kwargs) -> None:
        # Validate the arity class constant once, at class-definition time,
        # where a bad value is actually a developer error - rather than on
        # every instantiation of an already-correct class.
        super().__init_subclass__(**kwargs)
        for retired_name in ("num_targets", "_num_subsystems"):
            if retired_name in cls.__dict__:
                raise TypeError(
                    f"{retired_name} is no longer supported on Operation "
                    "subclasses; declare num_subsystems instead"
                )
        if "name" in cls.__dict__:
            cls._name_given = True
        elif not cls._name_given:
            cls.name = cls.__name__
        if "accepts_views" in cls.__dict__:
            _warn_accepts_views_deprecated()
        n = cls.num_subsystems
        minimum = cls._min_subsystems
        if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 0:
            raise ValueError(
                f"_min_subsystems must be a non-negative int, got {minimum!r}"
            )
        if n is not None and (not isinstance(n, int) or isinstance(n, bool) or n < 0):
            raise ValueError(
                f"num_subsystems must be a non-negative int or None, got {n!r}"
            )

    @property
    def min_targets(self) -> int:
        """Return the minimum accepted target count.

        This is the exact count for fixed-arity operations. Public built-in
        variable-arity operations require at least one target.
        """
        fixed = self.num_subsystems
        return type(self)._min_subsystems if fixed is None else fixed

    @property
    def accepts_views(self) -> bool:
        """Return whether `fatqat.Program.add` accepts `fatqat.RegisterView` targets.

        Deprecated: every operation accepts views, so this is always true and
        overriding it has no effect. An operation with a fixed number of
        targets is applied to each selected member: a unary operation takes
        one view, and a multi-target operation one view per operand, applied
        position by position. An operation with a variable number of targets
        takes one view as its complete target collection.
        """
        _warn_accepts_views_deprecated()
        return True

    def validate_targets(self, targets: tuple[RegisterRef, ...]) -> None:
        """Validate parameters against resolved scalar targets.

        The base implementation accepts every target tuple. Override this hook
        when an operation parameter depends on a target property such as local
        dimension. Scalar-target errors arise from `fatqat.Program.add`.
        For fixed-arity views, the hook runs on the targets at the first
        position; every position of a view lies in the same register. With a
        `fatqat.Broadcast` it runs at every position. A variable-arity view
        is expanded first and validated once as its complete scalar target
        tuple.

        Args:
            targets: Resolved scalar `fatqat.RegisterRef` values in operand order.

        Raises:
            ValueError: If the operation's parameters are incompatible with
                the targets.
        """
        return


class CustomOperation(Operation):
    """Base description for user-defined steps that are not a matrix.

    A custom operation can change the quantum state and the classical data of
    a shot together. For a gate that is a matrix, inherit from `Operation`
    and register a matrix rule instead.

    Define any parameters and ``num_subsystems``: a positive target count,
    ``0`` for classical-only operations, or ``None`` for one or more targets.
    If omitted, ``num_subsystems`` defaults to ``1``. The operation is named
    after its class unless it sets ``name``.

    Examples:
        Describe a classical-only operation with a parameter:

        >>> from dataclasses import dataclass
        >>> import fatqat.operations as ops
        >>> @dataclass(frozen=True)
        ... class RecordValue(ops.CustomOperation):
        ...     num_subsystems = 0
        ...     value: int
        >>> record = RecordValue(value=3)
        >>> record.name
        'RecordValue'

        Reuse one instance for a parameter-free operation, like ``ops.X``,
        and give it the name of the instance:

        >>> import fatqat as fq
        >>> class MyOperationGate(ops.CustomOperation):
        ...     name = "MyOperation"
        ...     num_subsystems = 1
        >>> MyOperation = MyOperationGate()
        >>> program = fq.Program(2)
        >>> program.add(MyOperation, 0)
        >>> program.add(MyOperation, 1)
    """


def _warn_accepts_views_deprecated() -> None:
    warnings.warn(
        "accepts_views is deprecated: every operation accepts register views, "
        "so it is always true and overriding it has no effect",
        DeprecationWarning,
        stacklevel=3,
    )
