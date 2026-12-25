"""Register / RegisterRef value objects (frozen)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Iterator, Mapping, NoReturn

import numpy as np


@dataclass(frozen=True, eq=False)
class Register:
    """Base class for a fixed-size resource register.

    Use `QuantumRegister` or `ClassicalRegister` for registers passed to a
    `Program`; a plain `Register` does not identify either resource kind.
    Indexing with one integer creates an immutable `RegisterRef`; indexing
    with several indices creates a `RegisterView`.

    Names are labels and need not be unique. Two separately constructed
    registers are distinct even if their fields match, so keep and index the
    same register passed to `Program`. ``metadata`` is copied into a mutable
    dictionary for application data.

    Args:
        size: Positive number of slots. Must be an integer, not ``bool``.
        name: Optional display label. It does not determine register identity.
        metadata: Mapping with string keys and arbitrary application values
            (default empty). FATQAT does not inspect or reserve any key.
        dim: Local dimension of every slot. ``2`` (the default) represents a
            qubit or bit; values greater than ``2`` represent qudits or
            d-ary classical digits. Must be an integer, not ``bool``.

    Raises:
        TypeError: If ``size`` or ``dim`` is not an integer, or ``metadata``
            cannot be copied into a dictionary.
        ValueError: If ``size`` is not positive or ``dim`` is less than ``2``.

    Examples:
        Index a concrete register to get a `RegisterRef`:

        >>> import fatqat as fq
        >>> qreg = fq.QuantumRegister(2, name="q")
        >>> qreg[0]
        RegisterRef(register=QuantumRegister(size=2, name='q', metadata={}, dim=2), index=0)
        >>> qutrit = fq.QuantumRegister(1, dim=3)
        >>> qutrit.dim
        3
    """

    size: int
    name: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    dim: int | None = 2

    # Dimensionless registers (`ModeRegister`, `CountRegister`) leave the
    # local dimension to the backend that runs them.
    _fixed_dim: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if not isinstance(self.size, int) or isinstance(self.size, bool):
            raise TypeError(f"register size must be int, got {type(self.size)!r}")
        if self.size <= 0:
            raise ValueError(f"register size must be positive, got {self.size}")
        if self._fixed_dim:
            if not isinstance(self.dim, int) or isinstance(self.dim, bool):
                raise TypeError(f"register dim must be int, got {type(self.dim)!r}")
            if self.dim < 2:
                raise ValueError(
                    f"register dim must be >= 2 (a nontrivial system), got {self.dim}"
                )
        # Copy metadata so a caller's later mutation can't reach into this frozen
        # value object.
        object.__setattr__(self, "metadata", dict(self.metadata))

    def __getitem__(self, index: Any) -> "RegisterRef | RegisterView":
        """Return a reference to one slot, or a view of several slots.

        One integer returns a `RegisterRef`; each call creates an equal
        immutable reference for the same register object and index. A
        selection of several indices returns a `RegisterView` whose members
        are the selected slots in order. A view of one slot, such as
        ``reg[[3]]``, is still a view. On a `GridRegister` the indices are
        flat indices.

        Args:
            index: One of:

                - ``int``: One zero-based slot index, not ``bool``. Negative
                  indexing is not supported.
                - ``slice``: Python slice rules apply, including open ends,
                  negative bounds, and a step.
                - ``range`` or ``list`` of ``int``: Slot indices in the order
                  given.
                - ``list`` of ``bool``: A mask with one entry per slot; the
                  selected slots are in increasing order.
                - One-dimensional NumPy array of integers or booleans: As the
                  corresponding list.

        Returns:
            A `RegisterRef` for an integer, otherwise a `RegisterView`.

        Raises:
            TypeError: If ``index`` is a tuple or another unsupported type,
                a selected index is not an integer, a list mixes booleans and
                integers, or an array has another data type.
            IndexError: If an integer index is outside ``0 <= index < size``.
            ValueError: If a selection is empty, repeats an index, or is a
                mask of the wrong length, or an array is not one-dimensional.
        """
        if isinstance(index, (slice, range, list, np.ndarray)):
            indices = _selected_indices(index, self.size)
            return RegisterView(register=self, selector=IndexSelector(indices))
        if isinstance(index, tuple):
            # Reserved for one index per axis on a register of higher rank.
            raise TypeError(
                "a tuple is not a register index; use a list to select several slots"
            )
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError(f"register index must be int, got {type(index)!r}")
        if not 0 <= index < self.size:
            raise IndexError(
                f"register index {index} out of range for size {self.size} "
                "(negative indexing is not supported)"
            )
        return RegisterRef(register=self, index=index)

    def __len__(self) -> int:
        """Return ``size``, so ``len(reg)`` matches iteration over its refs."""
        return self.size


@dataclass(frozen=True, eq=False)
class QuantumRegister(Register):
    """Fixed-size register whose refs name quantum operation targets.

    Individual operations and backends may support only a subset of valid
    register dimensions.

    Index the register with one integer to get a `RegisterRef` for one slot,
    or with a slice, a list, or a mask to get a `RegisterView` of several
    slots.

    Args:
        size: Positive number of quantum slots. Must be an integer, not
            ``bool``.
        name: Optional display label; it does not determine register identity.
        metadata: String-keyed application metadata (default empty).
        dim: Local dimension of every slot. ``2`` (the default) creates
            qubits; a larger value creates qudits. Must be an integer, not
            ``bool``.

    Raises:
        TypeError: If ``size`` or ``dim`` is not an integer, or ``metadata``
            cannot be copied into a dictionary.
        ValueError: If ``size`` is not positive or ``dim`` is less than ``2``.

    Examples:
        >>> import fatqat as fq
        >>> atoms = fq.QuantumRegister(6, name="atoms")
        >>> [ref.index for ref in atoms[1::2]]
        [1, 3, 5]
        >>> [ref.index for ref in atoms[[4, 0, 2]]]
        [4, 0, 2]
    """

    def all(self) -> "RegisterView":
        """Return a view selecting every member in increasing index order."""
        return RegisterView(register=self, selector=AllSelector())


@dataclass(frozen=True, eq=False)
class ModeRegister(QuantumRegister):
    """Register of optical modes.

    Call ``ModeRegister(size, name=None, metadata=...)``. Omit ``metadata``
    to start with an empty dictionary. The constructor does not take ``dim``.

    Each slot is one mode, and its level is the number of photons in it. A
    mode can hold any number of photons, so ``dim`` is ``None``; the
    simulator limits it per run (`fatqat.simulator.LOSimulator` takes
    ``execution_config["cutoff"]``). Run mode Programs on
    `fatqat.simulator.LOSimulator`; the general
    `fatqat.simulator.Simulator` rejects them. Measure a mode into a
    `CountRegister`.

    Args:
        size: Positive number of modes. Must be an integer, not ``bool``.
        name: Optional display label; it does not determine register identity.
        metadata: String-keyed application metadata (default empty).

    Raises:
        TypeError: If ``size`` is not an integer, or ``metadata`` cannot be
            copied into a dictionary.
        ValueError: If ``size`` is not positive.

    Examples:
        >>> import fatqat as fq
        >>> modes = fq.ModeRegister(2, name="modes")
        >>> modes.dim is None
        True
    """

    dim: None = field(default=None, init=False, repr=False)
    _fixed_dim: ClassVar[bool] = False


@dataclass(frozen=True, eq=False)
class ClassicalRegister(Register):
    """Fixed-size register for measurement results and conditions.

    A slot stores a digit from ``0`` through ``dim - 1``. Measuring a quantum
    slot into a classical slot requires equal dimensions. Indexing with
    several indices, such as ``bits[0:2]``, gives a `RegisterView` for the
    outputs of `fatqat.Program.measure`.

    Args:
        size: Positive number of classical slots. Must be an integer, not
            ``bool``.
        name: Optional display label; it does not determine register identity.
        metadata: String-keyed application metadata (default empty).
        dim: Number of possible values in each slot. ``2`` (the default)
            creates bits; a larger value creates d-ary digits. Must be an
            integer, not ``bool``.

    Raises:
        TypeError: If ``size`` or ``dim`` is not an integer, or ``metadata``
            cannot be copied into a dictionary.
        ValueError: If ``size`` is not positive or ``dim`` is less than ``2``.
    """


@dataclass(frozen=True, eq=False)
class CountRegister(ClassicalRegister):
    """Register for photon counts.

    Call ``CountRegister(size, name=None, metadata=...)``. Omit ``metadata``
    to start with an empty dictionary. The constructor does not take ``dim``.

    Measuring a `ModeRegister` slot writes its photon count here, from ``0``
    up to the run's cutoff, so ``dim`` is ``None``. Modes measure only into
    a `CountRegister`, and a `CountRegister` records only mode measurements.

    Args:
        size: Positive number of count slots. Must be an integer, not
            ``bool``.
        name: Optional display label; it does not determine register identity.
        metadata: String-keyed application metadata (default empty).

    Raises:
        TypeError: If ``size`` is not an integer, or ``metadata`` cannot be
            copied into a dictionary.
        ValueError: If ``size`` is not positive.
    """

    dim: None = field(default=None, init=False, repr=False)
    _fixed_dim: ClassVar[bool] = False


@dataclass(frozen=True)
class RegisterRef:
    """Immutable, hashable reference to one slot in a register.

    Obtain refs by indexing a register, which checks the index and rejects
    negative indexing. Direct construction is unsupported. Refs from different
    register objects remain distinct and can be used as dictionary keys.

    Attributes:
        register: The register that owns this member.
        index: The member's zero-based index in that register.
    """

    register: Register
    index: int


def _validate_range(value: Any, limit: int, label: str) -> tuple[int, int]:
    """Validate a zero-based, half-open ``(start, stop)`` range.

    Args:
        value: Candidate ``(start, stop)`` pair.
        limit: Exclusive upper bound that ``stop`` must not exceed.
        label: Human-readable name used in error messages.

    Returns:
        The validated ``(start, stop)`` pair.

    Raises:
        TypeError: If ``value`` is not a two-element pair of ints.
        ValueError: If ``start >= stop`` (a malformed range).
        IndexError: If the range extends outside ``0 <= start < stop <= limit``.
    """
    try:
        start, stop = value
    except (TypeError, ValueError):
        raise TypeError(
            f"{label} must be a (start, stop) pair, got {value!r}"
        ) from None
    for part_name, part_value in (("start", start), ("stop", stop)):
        if not isinstance(part_value, int) or isinstance(part_value, bool):
            raise TypeError(
                f"{label} {part_name} must be int, got {type(part_value)!r}"
            )
    if start >= stop:
        raise ValueError(
            f"{label} range must satisfy start < stop, got ({start}, {stop})"
        )
    if start < 0 or stop > limit:
        # Out-of-bounds coordinates raise IndexError, matching row()/column().
        raise IndexError(
            f"{label} range ({start}, {stop}) out of range for limit {limit} "
            f"(must satisfy 0 <= start < stop <= {limit})"
        )
    return start, stop


class Selector:
    """Base of the immutable values that say which members a view selects.

    Each kind gives the flat indices of its members with ``indices``. A view
    takes its length, its members, and its equality from these indices, so
    every kind of view behaves the same.
    """

    def indices(self, register: Register) -> np.ndarray:
        """Return the flat indices selected in ``register``, in member order.

        Args:
            register: The register of the view.

        Returns:
            A one-dimensional integer array.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class AllSelector(Selector):
    """Immutable value selecting every member of a quantum register.

    Normally created by ``QuantumRegister.all`` rather than directly. Members
    follow increasing flat-index order, which is row-major for a
    ``GridRegister``.
    """

    def indices(self, register: Register) -> np.ndarray:
        return np.arange(register.size, dtype=np.intp)


@dataclass(frozen=True)
class RowSelector(Selector):
    """Immutable value selecting one row of a grid in increasing column order.

    Args:
        row: Zero-based row index.
    """

    row: int

    def indices(self, register: Register) -> np.ndarray:
        return self.row * register.cols + np.arange(register.cols, dtype=np.intp)


@dataclass(frozen=True)
class ColumnSelector(Selector):
    """Immutable value selecting one column of a grid in increasing row order.

    Args:
        col: Zero-based column index.
    """

    col: int

    def indices(self, register: Register) -> np.ndarray:
        return np.arange(register.rows, dtype=np.intp) * register.cols + self.col


@dataclass(frozen=True)
class BlockSelector(Selector):
    """Immutable value selecting a rectangular sub-block of a grid.

    Members are in row-major order inside the selected rectangle. Ranges are
    zero-based and half-open.

    Args:
        rows: ``(start, stop)`` row range.
        cols: ``(start, stop)`` column range.
    """

    rows: tuple[int, int]
    cols: tuple[int, int]

    def indices(self, register: Register) -> np.ndarray:
        rows = np.arange(*self.rows, dtype=np.intp)[:, np.newaxis]
        return (rows * register.cols + np.arange(*self.cols, dtype=np.intp)).ravel()


@dataclass(frozen=True, eq=False)
class IndexSelector(Selector):
    """Immutable value selecting members by flat index, in the order given.

    Normally created by indexing a register with a slice, a list, a
    ``range``, or an array rather than directly. Selectors compare and hash
    by their indices.

    Args:
        indices: Distinct zero-based flat indices in member order, as a
            read-only one-dimensional NumPy integer array.
    """

    selected: np.ndarray

    def indices(self, register: Register) -> np.ndarray:
        return self.selected

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IndexSelector):
            return NotImplemented
        return np.array_equal(self.selected, other.selected)

    def __hash__(self) -> int:
        return hash(self.selected.tobytes())


def _selected_indices(index: Any, size: int) -> np.ndarray:
    """Return the flat indices chosen by a slice, range, list, or array.

    The result is a read-only integer array. Valid selections are checked on
    the whole array; an invalid one is reported by `_raise_for_invalid_items`.
    """
    if isinstance(index, slice):
        indices = np.arange(size)[index]
    elif isinstance(index, range):
        indices = np.arange(index.start, index.stop, index.step)
    elif isinstance(index, np.ndarray):
        if index.ndim != 1:
            raise ValueError(
                f"an index array must be one-dimensional, got shape {index.shape}"
            )
        if index.dtype.kind not in "biu":
            raise TypeError(
                f"an index array must hold integers or booleans, got {index.dtype}"
            )
        indices = index
    elif index and all(isinstance(item, (bool, np.bool_)) for item in index):
        indices = np.array(index, dtype=bool)
    elif all(_is_index(item) for item in index):
        try:
            indices = np.array(index, dtype=np.intp)
        except OverflowError:
            _raise_for_invalid_items(index, size)
    else:
        _raise_for_invalid_items(index, size)
    if indices.size and indices.dtype == bool:
        if len(indices) != size:
            raise ValueError(
                f"a boolean mask must have one entry per slot ({size}), "
                f"got {len(indices)}"
            )
        indices = np.flatnonzero(indices)
    if not indices.size:
        raise ValueError("a register selection must select at least one slot")
    if indices.min() < 0 or indices.max() >= size or _has_repeats(indices, size):
        _raise_for_invalid_items(indices.tolist(), size)
    indices = indices.astype(np.intp)
    indices.flags.writeable = False
    return indices


def _has_repeats(indices: np.ndarray, size: int) -> bool:
    """Return whether any of ``indices``, all in ``range(size)``, repeats."""
    selected = np.zeros(size, dtype=bool)
    selected[indices] = True
    return np.count_nonzero(selected) != indices.size


def _is_index(item: Any) -> bool:
    """Return whether ``item`` is a Python or NumPy integer and not a boolean."""
    return isinstance(item, (int, np.integer)) and not isinstance(item, bool)


def _raise_for_invalid_items(items: Any, size: int) -> NoReturn:
    """Raise the error for the first invalid item of a selection, in order."""
    seen: set[int] = set()
    for item in items:
        if isinstance(item, (bool, np.bool_)):
            raise TypeError("a register selection cannot mix booleans and integers")
        if not _is_index(item):
            raise TypeError(f"register index must be int, got {type(item)!r}")
        if not 0 <= item < size:
            raise IndexError(
                f"register index {item} out of range for size {size} "
                "(negative indexing is not supported)"
            )
        if item in seen:
            raise ValueError(f"register index {item} is selected more than once")
        seen.add(item)
    raise AssertionError("no invalid item in the selection")  # pragma: no cover


@dataclass(frozen=True, eq=False, init=False)
class GridRegister(QuantumRegister):
    """Quantum register arranged as a rectangular, row-major grid.

    The flat slot at coordinate ``(row, col)`` has index
    ``row * cols + col``. Coordinates organize logical targets; they do not
    choose physical sites or require a backend to preserve the grid.

    `GridRegister.all`, `GridRegister.row`, `GridRegister.column`, and
    `GridRegister.block` create immutable `RegisterView` targets in
    deterministic member order.

    Args:
        rows: Positive number of rows. Must be an integer, not ``bool``.
        cols: Positive number of columns. Must be an integer, not ``bool``.
        name: Optional display label; it does not determine register identity.
        metadata: String-keyed application metadata, or ``None`` for an empty
            mapping.
        dim: Local dimension of every grid member. ``2`` (the default)
            creates qubits; a larger value creates qudits. Must be an integer,
            not ``bool``.

    Raises:
        TypeError: If ``rows``, ``cols``, or ``dim`` is not an integer, or
            ``metadata`` cannot be copied into a dictionary.
        ValueError: If ``rows`` or ``cols`` is not positive or ``dim`` is less
            than ``2``.

    Examples:
        >>> import fatqat as fq
        >>> qubits = fq.GridRegister(2, 3, name="qubits")
        >>> qubits.size
        6
        >>> qubits[4]
        RegisterRef(register=GridRegister(size=6, name='qubits', metadata={}, dim=2, rows=2, cols=3), index=4)
    """

    rows: int
    cols: int

    def __init__(
        self,
        rows: int,
        cols: int,
        name: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        dim: int = 2,
    ) -> None:
        if not isinstance(rows, int) or isinstance(rows, bool):
            raise TypeError(f"rows must be int, got {type(rows)!r}")
        if rows <= 0:
            raise ValueError(f"rows must be positive, got {rows}")
        if not isinstance(cols, int) or isinstance(cols, bool):
            raise TypeError(f"cols must be int, got {type(cols)!r}")
        if cols <= 0:
            raise ValueError(f"cols must be positive, got {cols}")
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "cols", cols)
        object.__setattr__(self, "size", rows * cols)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "metadata", metadata if metadata is not None else {})
        object.__setattr__(self, "dim", dim)
        # Reuses Register.__post_init__'s size/dim validation and defensive
        # metadata copy.
        self.__post_init__()

    def row(self, row: int) -> "RegisterView":
        """Return a view selecting one row, in increasing column order.

        Args:
            row: Zero-based row index. Must be an integer, not ``bool``.

        Returns:
            An immutable view bound to this register.

        Raises:
            TypeError: If ``row`` is not an integer.
            IndexError: If ``row`` is outside ``0 <= row < self.rows``.
        """
        if not isinstance(row, int) or isinstance(row, bool):
            raise TypeError(f"row must be int, got {type(row)!r}")
        if not 0 <= row < self.rows:
            raise IndexError(f"row {row} out of range for {self.rows} rows")
        return RegisterView(register=self, selector=RowSelector(row=row))

    def column(self, col: int) -> "RegisterView":
        """Return a view selecting one column, in increasing row order.

        Args:
            col: Zero-based column index. Must be an integer, not ``bool``.

        Returns:
            An immutable view bound to this register.

        Raises:
            TypeError: If ``col`` is not an integer.
            IndexError: If ``col`` is outside ``0 <= col < self.cols``.
        """
        if not isinstance(col, int) or isinstance(col, bool):
            raise TypeError(f"col must be int, got {type(col)!r}")
        if not 0 <= col < self.cols:
            raise IndexError(f"col {col} out of range for {self.cols} cols")
        return RegisterView(register=self, selector=ColumnSelector(col=col))

    def block(self, rows: tuple[int, int], cols: tuple[int, int]) -> "RegisterView":
        """Return a view selecting a rectangular sub-block.

        Members are in row-major order inside the selected rectangle.

        Args:
            rows: Zero-based, half-open ``(start, stop)`` row range. Endpoints
                must be integers, not ``bool``.
            cols: Zero-based, half-open ``(start, stop)`` column range.
                Endpoints must be integers, not ``bool``.

        Returns:
            An immutable view bound to this register.

        Raises:
            TypeError: If either range is not a two-element pair of ints.
            ValueError: If either range has ``start >= stop``.
            IndexError: If either range extends outside the register's
                row/column count, matching :meth:`row` and :meth:`column`.
        """
        row_range = _validate_range(rows, self.rows, "rows")
        col_range = _validate_range(cols, self.cols, "cols")
        return RegisterView(
            register=self,
            selector=BlockSelector(rows=row_range, cols=col_range),
        )


@dataclass(frozen=True, eq=False)
class RegisterView:
    """Immutable, hashable selection of members of one register.

    Obtain a view by indexing a register with several indices, such
    as ``reg[0:4]`` or ``reg[[3, 1]]``, or from `QuantumRegister.all`; grid
    registers also provide `GridRegister.row`, `GridRegister.column`, and
    `GridRegister.block`. Direct construction is unsupported. Views compare
    and hash by their register and their members: two views of one register
    are equal when they select the same slots in the same order, however
    each was made. A view from a helper such as ``all()`` or ``row()``
    computes its indices when they are needed.

    ``len(view)`` is the number of members, and iterating over a view gives
    its members as `RegisterRef` values in order.

    A unary operation acts once on each member. A multi-target operation
    takes one view per operand and acts on the members at each position
    together. An operation with a variable number of targets, such as
    `fatqat.operations.Put`, takes one view as its complete target
    collection.

    `Program.add` requires the view's register to be one of the program's
    quantum registers. Views used together in one operation must have the
    same length, and no member may appear more than once across them. Invalid
    combinations raise `ValueError` when the operation is added.
    `Program.measure` accepts a view as its targets or its outputs; a view of
    a classical register is accepted nowhere else.

    Member order is deterministic: a list, ``range``, or slice keeps its own
    order, a mask selects in increasing order, ``all()`` uses increasing
    flat-index order, ``block()`` uses row-major order, ``row()`` uses
    increasing column order, and ``column()`` uses increasing row order.

    """

    register: Register
    selector: Selector

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RegisterView):
            return NotImplemented
        if self.register != other.register:
            return False
        # Equal selectors need no indices; other kinds compare by members.
        return self.selector == other.selector or np.array_equal(
            _view_indices(self), _view_indices(other)
        )

    def __hash__(self) -> int:
        return hash((self.register, _view_indices(self).tobytes()))

    def __len__(self) -> int:
        """Return the number of selected members."""
        return len(_view_indices(self))

    def __iter__(self) -> Iterator[RegisterRef]:
        """Iterate over the selected members in order."""
        return iter(_view_members(self))


def _view_indices(view: RegisterView) -> np.ndarray:
    """Return the flat indices of a view in its documented member order."""
    return view.selector.indices(view.register)


def _view_members(view: RegisterView) -> tuple[RegisterRef, ...]:
    """Enumerate a view in its documented deterministic member order."""
    register = view.register
    return tuple(register[index] for index in _view_indices(view).tolist())
