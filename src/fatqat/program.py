"""Device-independent quantum program construction."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Iterable
from typing import Any, Mapping, TypeVar

import numpy as np

from ._broadcast import Broadcast, _element_operation
from ._parameter_binding import (
    _normalize_parameter_mapping,
    _replace_parameterized_instructions,
)
from ._serialization import _add_program_type, _from_json, _to_json
from .operations import Barrier, Measurement, Operation
from .parameters import Parameter, ParameterVector
from .registers import (
    QuantumRegister,
    RegisterRef,
    RegisterView,
    ClassicalRegister,
    _has_repeats,
    _view_indices,
    _view_members,
)

__all__ = ["Program", "OperationInstruction"]

ConditionTerm = tuple[RegisterRef, int]
Condition = tuple[ConditionTerm, ...] | None
ConditionOperand = tuple[int | RegisterRef, int]
ConditionInput = (
    ConditionOperand | tuple[ConditionOperand, ...] | list[ConditionOperand] | None
)
RegisterT = TypeVar("RegisterT", QuantumRegister, ClassicalRegister)

# A frontend target expression: either a resolved scalar reference, or a
# structured `RegisterView` selecting multiple members of one
# `QuantumRegister`.
# See `_AppliedOperationArray.targets` and `Program.add`.
QuantumTarget = RegisterRef | RegisterView


@dataclass(frozen=True)
class OperationInstruction:
    """A read-only operation record from `Program.instructions`.

    Attributes:
        operation: The operation to apply, or the `fatqat.Broadcast` that
            gives each element of the views its own operation.
        targets: Targets in operand order. A `RegisterRef` selects one slot;
            a `RegisterView` selects a group. An operation such as `Put`
            that takes one view as its entire target collection is recorded
            with the individual refs in selection order. Direct pulse
            operations have no targets in this tuple.
        condition: ``None`` for an unconditional operation, or a tuple of
            ``(classical_ref, value)`` pairs. All pairs must match when the
            operation is reached.
    """

    operation: Operation | Broadcast
    targets: tuple[RegisterRef | RegisterView, ...]
    condition: Condition = None


@dataclass(frozen=True)
class _AppliedOperation:
    """Store one application of an operation to single targets.

    ``Program.add()`` is the supported construction boundary. It resolves
    targets, verifies register kind and ownership, normalizes the condition,
    and supplies immutable containers. `_AppliedOperationArray.elements` is
    the only other internal construction path and preserves those invariants.

    This record checks operation arity, duplicate targets, and
    operation-specific target constraints. It trusts its callers for target
    element types, register ownership, container shape, and condition
    normalization.
    """

    operation: Operation
    targets: tuple[RegisterRef, ...]
    condition: Condition = None

    def __post_init__(self) -> None:
        expected = self.operation.num_subsystems
        if expected is None:
            minimum = self.operation.min_targets
            if len(self.targets) < minimum:
                if minimum == 1:
                    raise ValueError(
                        f"{self.operation.name} expects at least one target"
                    )
                raise ValueError(
                    f"{self.operation.name} expects at least {minimum} targets"
                )
        elif len(self.targets) != expected:
            raise ValueError(
                f"{self.operation.name} expects {expected} target(s), "
                f"got {len(self.targets)}"
            )
        _raise_for_repeated_target(self.operation, self.targets)
        _validate_targets(self.operation, self.targets)

    def elements(self) -> tuple[_AppliedOperation, ...]:
        """Return this application as its only element."""
        return (self,)


@dataclass(frozen=True)
class _AppliedOperationArray:
    """Store one operation applied to every element of register views.

    ``operation`` is the operation of every element, or a `Broadcast` that
    gives element ``i`` its own operation. Element ``i`` is one
    `_AppliedOperation`: that operation on member ``i`` of each view, under
    the same condition. ``Program.add()`` is the construction boundary, as
    for `_AppliedOperation`.

    This record checks what concerns the group without building every
    element: the operation accepts views, the number of views fits the
    operation, the views have equal length, no element appears twice across
    the views, and a `Broadcast` has one entry per element. All elements of a
    view are in the same register, so building the first element runs every
    check of one application, including the operation's own construction and
    target checks, for all of them.
    """

    operation: Operation | Broadcast
    targets: tuple[RegisterView, ...]
    condition: Condition = None

    def __post_init__(self) -> None:
        first = _element_operation(self.operation, 0)
        name = first.name
        if not all(isinstance(target, RegisterView) for target in self.targets):
            raise ValueError(
                f"{name} mixes a scalar target with a view target; a grouped "
                "gate needs every operand scalar or every operand a view"
            )
        expected = first.num_subsystems
        if expected is None and isinstance(self.operation, Broadcast):
            raise ValueError(
                f"{name} takes a variable number of targets; broadcast needs "
                "an operation with a fixed number of targets"
            )
        if len(self.targets) != expected:
            raise ValueError(
                f"{name} expects {expected} target(s), got {len(self.targets)}"
            )
        indices = [_view_indices(view) for view in self.targets]
        lengths = tuple(len(view_indices) for view_indices in indices)
        if len(set(lengths)) != 1:
            raise ValueError(
                f"{name} uses views of unequal length {lengths}; views used "
                "together must have the same length"
            )
        # Views of one register must not share an element.
        registers = {id(view.register): view.register for view in self.targets}
        for register in registers.values():
            shared = [
                view_indices
                for view, view_indices in zip(self.targets, indices)
                if view.register is register
            ]
            if len(shared) > 1 and _has_repeats(np.concatenate(shared), register.size):
                members = (ref for target in self.targets for ref in target)
                _raise_for_repeated_target(first, members)
        if isinstance(self.operation, Broadcast) and len(self.operation) != lengths[0]:
            raise ValueError(
                f"broadcast of {name} has length {len(self.operation)} for "
                f"views of length {lengths[0]}"
            )
        targets = tuple(
            view.register[int(view_indices[0])]
            for view, view_indices in zip(self.targets, indices)
        )
        _AppliedOperation(operation=first, targets=targets, condition=self.condition)
        if isinstance(self.operation, Broadcast):
            self.elements()

    def __len__(self) -> int:
        """Return the number of elements."""
        return len(self.targets[0])

    def elements(self) -> tuple[_AppliedOperation, ...]:
        """Return one single application per element, in order."""
        members = zip(*(_view_members(view) for view in self.targets))
        return tuple(
            _AppliedOperation(
                operation=_element_operation(self.operation, index),
                targets=targets,
                condition=self.condition,
            )
            for index, targets in enumerate(members)
        )


_Instruction = _AppliedOperation | _AppliedOperationArray | Measurement


def _raise_for_repeated_target(
    operation: Operation, targets: Iterable[RegisterRef]
) -> None:
    """Raise for the first target that appears more than once."""
    seen: set[tuple[int, int]] = set()
    for target in targets:
        key = (id(target.register), target.index)
        if key in seen:
            raise ValueError(
                f"{operation.name}: target qubit {target!r} appears more than once"
            )
        seen.add(key)


def _validate_targets(operation: Operation, targets: tuple[RegisterRef, ...]) -> None:
    """Run an operation's target checks once every target dimension is known.

    A dimensionless `ModeRegister` target defers dimension-dependent checks to
    the backend that resolves its dimension and rebuilds the instruction.
    """
    if any(target.register.dim is None for target in targets):
        return
    operation.validate_targets(targets)


class Program:
    """Record a quantum workload without choosing a device.

    A program keeps its registers, operations, measurements, conditions, and
    metadata together. FATQAT checks their structure as instructions are added;
    the selected backend later checks whether it supports the requested
    operations, dimensions, and execution behavior.

    `Program.add`, `Program.measure`, and `Program.measure_all` append in place.
    ``metadata`` remains mutable. Use `Program.copy` to create an independent
    branch.

    Attributes:
        quantum_registers: Quantum registers in declaration order.
        classical_registers: Classical registers in declaration order.
        metadata: Mutable dictionary of application metadata. FATQAT does not
            define or interpret its keys.

    Examples:
        Prepare a Bell state and measure both qubits:

        >>> import fatqat as fq
        >>> import fatqat.operations as ops
        >>> program = fq.Program(2, 2)
        >>> program.add(ops.H, 0)
        >>> program.add(ops.CX, (0, 1))
        >>> program.measure_all()
    """

    def __init__(
        self,
        quantum_registers: int | list[QuantumRegister] | tuple[QuantumRegister, ...],
        classical_registers: (
            int | list[ClassicalRegister] | tuple[ClassicalRegister, ...]
        ) = 0,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Create a program from register counts or explicit register collections.

        Explicit register objects are kept in the order supplied.

        Args:
            quantum_registers: Non-negative exact integer subsystem count, or
                a list or tuple of `QuantumRegister` objects. A positive count
                creates one dimension-2 register named ``"q"``; zero creates
                no quantum register.
            classical_registers: Non-negative exact integer slot count, or a
                list or tuple of `ClassicalRegister` objects. A positive count
                creates one dimension-2 register named ``"c"``. The default
                ``0`` creates no classical register.
            metadata: Application metadata with string keys. FATQAT reserves
                no keys. The mapping is copied into a mutable dictionary;
                ``None`` creates an empty dictionary.

        Raises:
            TypeError: If a count is not an exact integer (booleans are not
                counts), if a register specification is not an integer, list,
                or tuple, if a collection contains the wrong register type, or
                if ``metadata`` cannot be copied into a dictionary.
            ValueError: If an integer register count is negative, or a
                collection contains the same register object more than once.
        """
        self.quantum_registers: tuple[QuantumRegister, ...] = tuple(
            self._coerce_registers(quantum_registers, QuantumRegister, "q")
        )
        self.classical_registers: tuple[ClassicalRegister, ...] = tuple(
            self._coerce_registers(classical_registers, ClassicalRegister, "c")
        )
        self._operations: list[_Instruction] = []
        self._operations_view: tuple[_Instruction, ...] | None = ()
        # `is not None` (not truthiness): a falsy non-mapping like 0 or ""
        # must fail the dict copy below, exactly as Register.__post_init__
        # does, instead of silently becoming {}.
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}

    @property
    def instructions(self) -> tuple[OperationInstruction | Measurement, ...]:
        """Return instructions in insertion order as a read-only snapshot."""
        return tuple(
            (
                instruction
                if isinstance(instruction, Measurement)
                else OperationInstruction(
                    operation=instruction.operation,
                    targets=instruction.targets,
                    condition=instruction.condition,
                )
            )
            for instruction in self._instructions
        )

    @property
    def _instructions(self) -> tuple[_Instruction, ...]:
        """Return the cached instruction snapshot in insertion order.

        A previously returned tuple remains unchanged after later mutation.
        """
        if self._operations_view is None:
            self._operations_view = tuple(self._operations)
        return self._operations_view

    def draw(
        self,
        renderer: str = "matplotlib",
        **kwargs: Any,
    ) -> Any:
        """Render this program as a circuit diagram.

        Drawing uses one wire per quantum or classical slot. Register
        dimensions are not depicted. Built-in gates use native QuTiP-QIP
        symbols where available; other operations are labeled boxes. Direct
        `fatqat.operations.PulseOperation` controls cannot be represented by
        the circuit renderer.

        Args:
            renderer: ``"matplotlib"`` (default) for a matplotlib ``Figure``,
                ``"text"`` for a returned terminal-diagram string, or another
                renderer name supported by QuTiP-QIP.
            **kwargs: Renderer options forwarded to QuTiP-QIP. Matplotlib
                also accepts ``ax`` to draw on an existing axis. Pass
                ``theme`` to use a QuTiP-QIP theme. Without an explicit
                theme, colors follow a custom Matplotlib ``axes.prop_cycle``
                if set, or use the FatQat palette.

        Returns:
            A matplotlib ``Figure`` for ``"matplotlib"``, a string for
            ``"text"``, or the selected QuTiP-QIP renderer's return value.

        Raises:
            ImportError: If QuTiP-QIP is unavailable.
            TypeError: If ``view`` is passed. Use
                ``program.interaction_frequency().draw()`` for an interaction graph.
            UnsupportedOperationError: If the program contains a
                ``PulseOperation``.
        """
        if "view" in kwargs:
            raise TypeError(
                "Program.draw() only draws circuits; use "
                "program.interaction_frequency().draw() for the "
                "interaction frequency graph"
            )

        from .visualization.qutip_circuit import _draw_program

        return _draw_program(self, renderer, **kwargs)

    def dag(self):
        """Return a dependency graph with one node per source instruction.

        Instructions that share a quantum target appear in source order,
        including ``Put``, ``Pair``, ``Unpair``, and barriers. A condition
        reads the classical value before a later measurement can overwrite it.
        Direct pulse blocks keep their position relative to every other instruction.
        """
        from ._program_graph import _build_instruction_dag

        return _build_instruction_dag(self)

    def interaction_frequency(self):
        """Return the logical-qubit interaction frequency graph.

        Each undirected edge counts the two-target operations on that pair in
        the program, including conditional operations. A gate applied to
        two views contributes once per paired slot. Device directives such as
        ``Put``, ``Pair``, and ``Unpair`` and direct pulse controls are excluded.
        Call ``program.interaction_frequency().draw()`` to render the graph.
        """
        from ._program_graph import _build_interaction_frequency_graph

        return _build_interaction_frequency_graph(self)

    @staticmethod
    def _coerce_registers(
        spec: int | list[RegisterT] | tuple[RegisterT, ...],
        cls: type[RegisterT],
        default_name: str,
    ) -> list[RegisterT]:
        """Normalize an integer count or explicit register collection to a list."""
        if type(spec) is int:
            if spec < 0:
                raise ValueError(f"register count must be >= 0, got {spec}")
            return [cls(spec, name=default_name)] if spec > 0 else []
        if not isinstance(spec, (list, tuple)):
            raise TypeError(
                f"registers must be an int count or a list or tuple of "
                f"{cls.__name__}, "
                f"got {type(spec).__name__!r}"
            )
        seen: set[int] = set()
        for r in spec:
            if not isinstance(r, cls):
                raise TypeError(
                    f"register collection must contain {cls.__name__} instances, "
                    f"got {type(r).__name__!r}"
                )
            # The same object twice would collide in the slot-allocation maps
            # and silently mis-map every later slot.
            if id(r) in seen:
                raise ValueError(
                    f"register collection contains the same {cls.__name__} "
                    f"object (name={r.name!r}) more than once; create a "
                    "separate register for each entry"
                )
            seen.add(id(r))
        return list(spec)

    def _resolve_ref(
        self,
        operand: int | RegisterRef,
        regs: list[RegisterT],
        kind_cls: type[RegisterT],
        kind_name: str,
    ) -> RegisterRef:
        """Resolve an integer or explicit ref against one register kind.

        Bare integers are only accepted when there is exactly one register of
        the relevant kind; multiple registers require an explicit RegisterRef.
        """
        if isinstance(operand, RegisterRef):
            if not isinstance(operand.register, kind_cls):
                raise TypeError(f"expected a {kind_name} ref")
            if not any(operand.register is r for r in regs):
                raise ValueError(f"ref does not belong to this program's {kind_name}s")
            return operand
        if type(operand) is not int:
            raise TypeError(
                f"operand must be int or RegisterRef, got {type(operand)!r}"
            )
        if len(regs) == 0:
            raise TypeError(
                f"this program has no {kind_name}; declare one before "
                "referring to its slots"
            )
        if len(regs) != 1:
            raise TypeError(
                "integer operands are only allowed when there is exactly one "
                "register of the relevant kind; pass an explicit RegisterRef "
                "(e.g. quantum_registers[0] or classical_registers[0]) instead"
            )
        # Bounds and negative-index checks are delegated to Register.__getitem__,
        # which raises IndexError.
        return regs[0][operand]

    def _resolve_quantum_ref(self, operand: int | RegisterRef) -> RegisterRef:
        return self._resolve_ref(
            operand, self.quantum_registers, QuantumRegister, "quantum register"
        )

    def _resolve_quantum_target(
        self, operand: int | RegisterRef | RegisterView
    ) -> QuantumTarget:
        """Resolve one ``Program.add()`` operand, accepting a ``RegisterView``
        in addition to everything ``_resolve_quantum_ref`` accepts.

        This is deliberately a separate path from ``_resolve_quantum_ref``:
        that helper also resolves the members of a view in ``measure``, where
        a view stands for its members rather than for a group.
        """
        if isinstance(operand, RegisterView):
            if not isinstance(operand.register, QuantumRegister):
                raise TypeError(
                    "a view of a classical register is accepted only as the "
                    "outputs of Program.measure"
                )
            if not any(operand.register is r for r in self.quantum_registers):
                raise ValueError(
                    "view's register does not belong to this program's quantum registers"
                )
            return operand
        return self._resolve_quantum_ref(operand)

    def _resolve_classical_ref(self, operand: int | RegisterRef) -> RegisterRef:
        return self._resolve_ref(
            operand, self.classical_registers, ClassicalRegister, "classical register"
        )

    def add(
        self,
        op: Operation | Broadcast,
        targets: (
            int
            | RegisterRef
            | RegisterView
            | tuple[int | RegisterRef | RegisterView, ...]
        ) = (),
        *,
        condition: ConditionInput = None,
    ) -> None:
        """Append one operation to the program.

        FatQat validates targets and conditions when you add the operation.
        The backend checks support when you run the program.

        Args:
            op: `fatqat.operations.Operation` instance to append. Fixed gates
                are ready-to-use values such as ``ops.X``;
                parametric gates should be instantiated, such as
                ``ops.RX(0.2)``. A `fatqat.Broadcast` from `fatqat.broadcast`
                gives each element of register views its own values; it needs
                views of an operation with a fixed number of targets, with one
                entry per position of the views.
            targets: A single operand, or a tuple or list in operand order.

                - ``int``: Zero-based index into the program's only quantum
                  register. Use a built-in integer.
                - `RegisterRef`: A slot from one of the program's quantum
                  registers. Use this form when there are multiple registers.
                - `RegisterView`: One view per operand. A single-target
                  operation acts on each selected slot. A multi-target
                  operation acts on the slots at each position of its views
                  together. Its views must have the same length, no slot may
                  appear more than once across them, and views cannot be
                  mixed with scalar operands in one operation. A
                  variable-arity operation, such as ``Reset``, takes one
                  view as its complete target collection.

                ``Barrier`` without targets covers every slot of every
                quantum register.

                For a `fatqat.operations.PulseOperation`, omit ``targets``.
                Each `fatqat.emulator.PulseControl` channel specifies the
                physical resources to drive. The emulator validates those
                addresses when the program runs.
            condition: ``None`` (default) for an unconditional operation,
                one ``(classical_slot, literal)`` pair, or a non-empty tuple or
                list of such pairs. Every pair is required (logical AND). A
                slot may be an exact built-in ``int`` only when exactly one
                classical register exists, or an explicit classical
                ``RegisterRef`` from the program. A literal must be a Python
                ``int`` in ``[0, slot_dimension)``; booleans are also accepted.
                Each condition reads the slot when the operation is reached.
                The simulators start classical slots at zero by default;
                measurements can update their values.

        Returns:
            ``None``.

        Raises:
            TypeError: If ``op`` is not an ``Operation`` or a `Broadcast`, if a
                target or
                condition has an unsupported type or register kind, if an
                integer operand is ambiguous, or if a condition literal is not
                an integer.
            ValueError: If target arity is wrong, a target is repeated, a ref
                or view does not come from the program, views used together
                differ in length or share a slot, a
                `Broadcast` is not applied to views of a fixed-arity operation
                or its length differs from theirs, an operation-specific
                target constraint fails, a condition is empty or a term does
                not contain exactly two items, or a condition literal is out
                of range.
            IndexError: If an integer operand is outside the relevant register.

        Examples:
            Apply a rotation to a slot in a specific register:

            >>> import fatqat as fq
            >>> import fatqat.operations as ops
            >>> data = fq.QuantumRegister(2, name="data")
            >>> ancilla = fq.QuantumRegister(1, name="ancilla")
            >>> program = fq.Program([data, ancilla])
            >>> program.add(ops.RX(0.2), data[1])

            Apply one CX per column, with the top row as controls:

            >>> grid = fq.GridRegister(2, 3, name="grid")
            >>> program = fq.Program([grid])
            >>> program.add(ops.CX, (grid.row(0), grid.row(1)))

            Measure qubit 0 into classical slot 0, then apply X to qubit 1
            only if the measurement returns 1:

            >>> program = fq.Program(2, 1)
            >>> program.add(ops.H, 0)
            >>> program.measure(0, 0)
            >>> program.add(ops.X, 1, condition=(0, 1))
        """
        if not isinstance(op, (Operation, Broadcast)):
            # Measurement lives in the operations namespace but is not an
            # Operation; the generic parametric-gate hint would mislead here.
            if op is Measurement or isinstance(op, Measurement):
                raise TypeError(
                    "Measurement cannot be added with Program.add; use "
                    "program.measure(targets, outputs) instead"
                )
            raise TypeError(
                f"op must be an Operation instance, got {type(op)!r} "
                "(did you forget to call a parametric gate, e.g. ops.RX(0.2)?)"
            )
        # Lists are accepted alongside tuples, matching `condition`.
        if isinstance(targets, (tuple, list)):
            operands = tuple(targets)
        else:
            operands = (targets,)
        target_refs = tuple(self._resolve_quantum_target(o) for o in operands)
        if isinstance(op, type(Barrier)) and not operands:
            target_refs = tuple(
                ref
                for register in self.quantum_registers
                for ref in _view_members(register.all())
            )
        views = tuple(t for t in target_refs if isinstance(t, RegisterView))
        if isinstance(op, Broadcast):
            if not views:
                raise ValueError(
                    f"broadcast of {op.operation_type.name} gives values per "
                    "element of register views; give single targets one value"
                )
        elif op.num_subsystems is None and views:
            if len(target_refs) != 1:
                raise ValueError(
                    f"{op.name} accepts a RegisterView only as its sole target "
                    "expression"
                )
            target_refs, views = _view_members(views[0]), ()
        normalized = self._normalize_condition(condition)
        # Any view makes an operation on views; that record rejects a mixture.
        record = _AppliedOperationArray if views else _AppliedOperation
        self._operations.append(
            record(operation=op, targets=target_refs, condition=normalized)
        )
        self._operations_view = None

    def _normalize_condition(self, condition: Any) -> Condition:
        """Normalize user conditions to an AND tuple of classical refs and values."""
        if condition is None:
            return None
        # Check the container shape first: a Mapping would otherwise fail
        # below with a bare KeyError (condition[0] is a key lookup), and a
        # set with an unsubscriptable error.
        if not isinstance(condition, (tuple, list)):
            raise TypeError(
                "condition must be a (slot, literal) pair or a tuple/list of "
                f"such pairs, got {type(condition).__name__!r}"
            )
        if len(condition) == 0:
            raise ValueError(
                "condition is empty; pass None or omit the argument for an unconditional operation"
            )
        # Discriminate single term `(slot, lit)` from a sequence of terms.
        terms = condition if isinstance(condition[0], tuple) else (condition,)
        normalized: list[ConditionTerm] = []
        for slot, literal in terms:
            ref = self._resolve_classical_ref(slot)
            # bool is deliberately accepted here (not just tolerated): a
            # condition literal is itself boolean in spirit for a dim=2 clbit,
            # so `condition=(c, True)` is a legitimate spelling of `(c, 1)`,
            # unlike the strict int-only fields elsewhere (size, dim, index).
            if not isinstance(literal, int):
                raise TypeError(
                    f"condition literal must be int, got {type(literal).__name__!r}"
                )
            value = int(literal)
            if ref.register.dim is None:
                # A CountRegister's range is chosen per run by the backend.
                if value < 0:
                    raise ValueError(f"condition literal {value} must be non-negative")
            elif not 0 <= value < ref.register.dim:
                raise ValueError(
                    f"condition literal {value} out of range for clbit dim "
                    f"{ref.register.dim} (must be 0 <= literal < dim)"
                )
            normalized.append((ref, value))
        return tuple(normalized)

    def measure(
        self,
        targets: int | RegisterRef | RegisterView | tuple[int | RegisterRef, ...],
        outputs: int | RegisterRef | RegisterView | tuple[int | RegisterRef, ...],
    ) -> None:
        """Append a computational-basis measurement in place.

        Targets and outputs are paired positionally, and each pair must have
        the same register dimension. Repeated operands are accepted and
        processed in pair order, so a repeated output keeps the later value.

        Args:
            targets: Quantum operand(s) to measure, as a built-in ``int``,
                explicit `RegisterRef`, non-empty tuple or list of those
                operands, or a `RegisterView`, which stands for its members
                in order. Bare integers require exactly one quantum register.
            outputs: Classical operand(s) to write, in the same forms, with
                as many operands as ``targets``. Bare integers require exactly
                one classical register.

        Returns:
            ``None``.

        Raises:
            TypeError: If operands have the wrong register kind, integer
                operands are ambiguous, a tuple or list contains a view, or an
                unsupported container is passed.
            ValueError: If ``targets``/``outputs`` have mismatched or zero
                length, an explicit ref does not come from the program, or a
                quantum/classical pair has different dimensions.
            IndexError: If an integer operand is outside the relevant register.

        Examples:
            Measure two qubits into two classical slots:

            >>> import fatqat as fq
            >>> program = fq.Program(2, 2)
            >>> program.measure((0, 1), (0, 1))
        """
        # Lists are accepted alongside tuples, matching `Program.add`; a view
        # stands for its members in order.
        sequences = (tuple, list, RegisterView)
        q_operands = tuple(targets) if isinstance(targets, sequences) else (targets,)
        c_operands = tuple(outputs) if isinstance(outputs, sequences) else (outputs,)
        target_refs = tuple(self._resolve_quantum_ref(q) for q in q_operands)
        output_refs = tuple(self._resolve_classical_ref(c) for c in c_operands)
        # Length, non-empty, and per-pair dim invariants are enforced once in
        # Measurement.__post_init__.
        self._operations.append(Measurement(targets=target_refs, outputs=output_refs))
        self._operations_view = None

    def measure_all(
        self,
        outputs: (
            int
            | RegisterRef
            | RegisterView
            | tuple[int | RegisterRef, ...]
            | list[int | RegisterRef]
            | None
        ) = None,
    ) -> None:
        """Append one measurement pairing all quantum slots with classical outputs.

        Quantum registers and their members are flattened in declaration order. By
        default, the first N classical slots are used, where N is the number of
        quantum slots.

        Args:
            outputs: Optional classical output position(s). If None, use the
                first N classical slots in declaration order. Explicit outputs
                follow measure() operand rules: bare integers require exactly
                one classical register; otherwise use explicit RegisterRef
                objects or a view of a classical register.

        Returns:
            ``None``.

        Raises:
            TypeError: If explicit output operands have invalid types or are
                ambiguous.
            ValueError: If either side is empty, the counts differ, or any
                paired quantum and classical positions have different dimensions.
            IndexError: If an integer output position is out of range.
        """
        targets = tuple(
            ref
            for reg in self.quantum_registers
            for ref in (reg[i] for i in range(reg.size))
        )

        if outputs is None:
            classical_refs = tuple(
                ref
                for reg in self.classical_registers
                for ref in (reg[i] for i in range(reg.size))
            )
            outputs = classical_refs[: len(targets)]

        self.measure(targets, outputs)

    def copy(self) -> "Program":
        """Return a copy that can be edited independently.

        Later ``add()`` and ``measure()`` calls and top-level metadata changes
        are independent. Values nested inside metadata remain shared.

        Returns:
            A new program with the same instructions.
        """
        return self._copy_with_operations(self._operations)

    def _copy_with_operations(
        self,
        operations: tuple[_Instruction, ...] | list[_Instruction],
    ) -> "Program":
        """Copy program structure and metadata around trusted instructions.

        Callers already own instruction validation. The fresh list and
        metadata dictionary keep the returned program independent without
        rebuilding registers through the public constructor.
        """
        new = self._new_copy()
        new.quantum_registers = tuple(self.quantum_registers)
        new.classical_registers = tuple(self.classical_registers)
        new._operations = list(operations)
        new._operations_view = tuple(new._operations)
        new.metadata = dict(self.metadata)
        return new

    def _new_copy(self) -> "Program":
        """Create an uninitialized instance for the trusted copy path."""
        return Program.__new__(Program)

    def to_json(self, *, indent: int | None = None) -> str:
        """Save this program as JSON text.

        The text keeps registers, operations, conditions, measurements,
        unbound parameters, and metadata. Read it back with
        `Program.from_json`. Custom operations need no setup: they are saved
        by module and class name, so the class must be a dataclass defined at
        module level. The format is experimental and may change between
        releases.

        Args:
            indent: Indentation for the JSON text. The default ``None`` writes
                compact text.

        Returns:
            The JSON text.

        Raises:
            TypeError: If a value in the program cannot be saved, such as an
                object that is not a dataclass or a class defined inside a
                function, or if the program is a `Program` subclass other than
                `LogicalProgram`. The message says where the value is.

        Examples:
            >>> import fatqat as fq
            >>> import fatqat.operations as ops
            >>> program = fq.Program(2, 2)
            >>> program.add(ops.H, 0)
            >>> program.add(ops.CX, (0, 1))
            >>> program.measure_all()
            >>> loaded = fq.Program.from_json(program.to_json())
            >>> len(loaded.instructions)
            3
        """
        return _to_json(self, indent)

    @classmethod
    def from_json(
        cls,
        text: str | bytes,
        *,
        parameters: Iterable[Parameter | ParameterVector] = (),
    ) -> "Program":
        """Load a program from text written by `Program.to_json`.

        The loaded program goes through the same checks as one built in
        Python. Loading imports the modules that define custom operations, so
        their packages must be installed, and you should only load text from
        sources you trust. A field added to a custom operation after the text
        was written takes its default value.

        Parameters that were the same object when saved are the same object
        after loading. They are new `Parameter` objects unless you supply your
        own through ``parameters``.

        Args:
            text: JSON text produced by `Program.to_json`.
            parameters: `Parameter` and `ParameterVector` objects to reuse,
                matched by name. An element of a vector matches by its name,
                such as ``"angles[0]"``. The default supplies none.

        Returns:
            A new program of the saved type: a `LogicalProgram` if one was
            saved, otherwise a `Program`.

        Raises:
            TypeError: If ``parameters`` contains something other than a
                `Parameter` or `ParameterVector`.
            ValueError: If the text is not a FatQat program this release can
                read, a custom operation cannot be imported or no longer
                matches its saved fields, a supplied parameter name is
                ambiguous, ``LogicalProgram.from_json`` is given a plain
                `Program`, or the loaded program fails validation. The message
                says where the problem is.

        Examples:
            Bind a loaded program with the parameter that built it:

            >>> import fatqat as fq
            >>> import fatqat.operations as ops
            >>> theta = fq.Parameter("theta")
            >>> program = fq.Program(1)
            >>> program.add(ops.RX(theta), 0)
            >>> loaded = fq.Program.from_json(program.to_json(), parameters=[theta])
            >>> loaded.assign_parameters({theta: 0.5}).instructions[0].operation
            RX(theta=0.5)
        """
        return _from_json(text, cls, parameters)

    def assign_parameters(
        self,
        values: Mapping[Parameter | ParameterVector, object],
    ) -> "Program":
        """Return a copy with selected parameter objects replaced by numbers.

        Matching uses object identity rather than names. Binding may be partial
        or empty and never mutates the template. Parameters left unbound remain
        symbolic and are rejected by numeric execution or export. Parameters
        nested inside another container are not binding targets, except the
        values of a `fatqat.Broadcast`. Replacement values still undergo the
        operation's normal validation.

        Args:
            values: Mapping with these accepted key/value forms:

                - `Parameter` key (built-in ``int`` or ``float``, or NumPy
                  integer or floating scalar): Replaces every direct use of
                  that same object. Booleans, strings, complex numbers, and
                  other numeric classes are not accepted.
                - `ParameterVector` key (one-dimensional NumPy array or a
                  non-string, non-bytes, non-mapping iterable of the scalar
                  types above): The iterable is consumed once in its own
                  iteration order and paired with vector index order. Its
                  length must match the vector, and every vector element must
                  be used directly by an operation. Bind individual elements
                  instead when only part of a vector is present.

                String keys and positional assignments are not accepted. A
                vector and one of its elements cannot both be assigned.

        Returns:
            A new program containing the selected numeric values.

        Raises:
            TypeError: If the mapping, a key, a value container, or a scalar
                has the wrong type.
            ValueError: If a parameter identity is absent, a vector is empty or
                not fully present, an element is assigned twice, or a vector
                value has the wrong rank or length. Operation-specific
                validation errors propagate unchanged.

        Examples:
            Bind a vector at once while leaving the template unchanged:

            >>> import fatqat as fq
            >>> import fatqat.operations as ops
            >>> angles = fq.ParameterVector("angles", 2)
            >>> program = fq.Program(2)
            >>> program.add(ops.RX(angles[0]), 0)
            >>> program.add(ops.RY(angles[1]), 1)
            >>> bound = program.assign_parameters({angles: [0.1, 0.2]})
            >>> bound is program
            False
        """
        normalized = _normalize_parameter_mapping(self._instructions, values)
        operations = _replace_parameterized_instructions(self._instructions, normalized)
        return self._copy_with_operations(operations)

    def _assign_normalized_parameters(
        self,
        values: Mapping[Parameter, object],
    ) -> "Program":
        """Bind one trusted sweep row without repeating public validation.

        ``_normalize_parameter_batch`` and ``_parameter_batch_rows`` guarantee
        complete identity-keyed scalar rows before this method is called. Keeping this seam separate
        prevents every sweep point from rechecking the same batch contract.
        """
        operations = _replace_parameterized_instructions(self._instructions, values)
        return self._copy_with_operations(operations)


_add_program_type(Program)
