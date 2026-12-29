"""Host-side matrix classification and superoperator caches for Numba.

Matrix resolutions are retained across trajectories and pruned when the
effective plan changes.
"""

from __future__ import annotations

import numpy as np

from ....._backends.steps import (
    ApplyChannelStep,
    ApplyMatrixStep,
    ResolvedStep,
)
from ._channel import _kraus_stack, _kraus_superop_kernel
from ._apply import (
    _DENSE,
    _DIAGONAL,
    _PERMUTATION,
    _RUN_ORDER_MIN_SIZE,
    _classify_matrix,
    _reorder_permutation,
    _run_walk_order,
)
from .._gate_matrices import _KERNEL_SPECS


def _prepared_operands(
    prepared: dict[int, tuple],
    step: ResolvedStep,
    layout: tuple,
    code: int,
    columns: np.ndarray,
    values: np.ndarray,
) -> tuple[tuple, np.ndarray, np.ndarray]:
    """Prepare operands once per step and layout, pinning both objects.

    Permutations can visit rows in address order. Diagonal superoperators
    use only offsets and factors, so unchanged rows can be omitted.
    """
    cached = prepared.get(id(step))
    if cached is not None and cached[0] is step and cached[1] is layout:
        return cached[2]
    offsets, _, _, num_cosets, n_chunks = layout
    operands = (layout, columns, values)
    if code == _DIAGONAL:
        # Equal ket and bra phases can leave scattered rows unchanged.
        # Only filter exact ones. An identity retains the kernel's fast path.
        active = (values != 1).nonzero()[0]
        if 0 < active.size < values.size:
            operands = ((offsets[active], *layout[1:]), columns, values[active])
    else:
        order = _run_walk_order(layout, num_cosets // max(1, n_chunks))
        if order is not None:
            offsets, columns, values = _reorder_permutation(
                order, offsets, columns, values
            )
            operands = ((offsets, *layout[1:]), columns, values)
    prepared[id(step)] = (step, layout, operands)
    return operands


class _MatrixStructureCache:
    """Resolve frozen gate matrices independently of workflow packing.

    Per-step resolutions (code/columns/values) are keyed by ``id(step)`` and
    pin the source step so a recycled identity can never alias another entry.
    Structure depends only on the step's frozen matrix, not system dimensions;
    `prepare` adds layout-dependent run-walk operands for permutations.
    Trajectory initialization deliberately keeps these entries: the dynamic
    workflow initializes each shot and must reuse its once-per-plan resolutions.
    Preparing the next payload prunes steps it no longer uses through ``retain``.
    """

    def __init__(self):
        self._entries: dict[int, tuple] = {}
        self._prepared: dict[int, tuple] = {}

    def retain(self, plan: tuple[ResolvedStep, ...]) -> None:
        """Keep only resolutions used by the next effective plan."""
        active_ids = {id(step) for step in plan}
        self._entries = {
            step_id: entry
            for step_id, entry in self._entries.items()
            if step_id in active_ids
        }
        self._prepared = {
            step_id: entry
            for step_id, entry in self._prepared.items()
            if step_id in active_ids
        }

    def resolve(self, step: ApplyMatrixStep) -> tuple[int, np.ndarray, np.ndarray]:
        """Resolve a step's kernel structure once: the standard-path front end.

        `_classify_matrix` is the single classification rule. A kernel_key
        declared ``_DENSE`` skips the scan entirely (dense handles any matrix
        and its columns/values are never read); every other step - declared
        diagonal/permutation or un-keyed - takes one scan here, at plan
        preparation, cached per step (id-keyed, identity-pinned) instead of
        once per application. For declared codes the scan reproduces the
        declaration (guaranteed for every parameter value by the
        spec-vs-content test); content is always the executable truth.
        """
        cached = self._entries.get(id(step))
        if cached is not None and cached[0] is step:
            return cached[1]
        matrix = np.ascontiguousarray(step.matrix, dtype=np.complex128)
        d = matrix.shape[0]
        columns = np.empty(d, dtype=np.int64)
        values = np.empty(d, dtype=np.complex128)
        if _KERNEL_SPECS.get(step.kernel_key) == _DENSE:
            code = _DENSE  # declared dense: nothing to extract, no scan
        else:
            code = int(_classify_matrix(matrix, columns, values))
        resolved = (code, columns, values)
        self._entries[id(step)] = (step, resolved)
        return resolved

    def prepare(
        self, step: ApplyMatrixStep, layout: tuple
    ) -> tuple[int, tuple, np.ndarray, np.ndarray]:
        """Return a step's code with the layout and operands to apply it with.

        Adds the run walk's row order to a resolved permutation, once per step
        and layout rather than per application (`_prepared_operands`). Other
        structures are applied with the layout as it is.
        """
        code, columns, values = self.resolve(step)
        if code == _PERMUTATION:
            layout, columns, values = _prepared_operands(
                self._prepared, step, layout, code, columns, values
            )
        return code, layout, columns, values


class _LocalSuperoperator(ApplyMatrixStep):
    """A product acting directly on the vectorized local density matrix."""


class _SuperoperatorCache:
    """Prepare gate/channel superoperators independently of workflow packing.

    Per-step resolutions (matrix/code/columns/values/sparse) are keyed by
    ``id(step)`` and pin the source step so recycled identities cannot alias.
    Resolutions depend only on frozen gate/channel payloads, not system dimensions;
    `prepare` also caches layout-dependent permutation and diagonal operands.
    Trajectory initialization deliberately keeps them so each shot reuses the
    once-per-plan construction and classification. Preparing the next payload
    prunes steps it no longer uses through ``retain``.
    """

    def __init__(self):
        self._entries: dict[int, tuple] = {}
        self._prepared: dict[int, tuple] = {}

    def retain(self, plan: tuple[ResolvedStep, ...]) -> None:
        """Keep only resolutions used by the next effective plan."""
        active_ids = {id(step) for step in plan}
        self._entries = {
            step_id: entry
            for step_id, entry in self._entries.items()
            if step_id in active_ids
        }
        self._prepared = {
            step_id: entry
            for step_id, entry in self._prepared.items()
            if step_id in active_ids
        }

    def resolve(
        self, step: ApplyMatrixStep | ApplyChannelStep
    ) -> tuple[np.ndarray, int, np.ndarray, np.ndarray, tuple | None]:
        """Build and classify a step's super-operator once per plan.

        For a gate the super-operator is ``kron(M, conj(M))``; the Kronecker
        product preserves structure, so a kernel_key declared ``_DENSE`` skips
        the scan and every other gate takes one `_classify_matrix` scan of the
        super-operator. A channel's ``sum_i kron(K_i, conj(K_i))``
        (`_channel._kraus_superop_kernel`) carries no key and is always
        scanned - which is what lets a diagonal channel (phase damping) reach
        the diagonal kernel.

        A dense-classified but mostly-zero super-operator (e.g. depolarizing)
        additionally gets a CSR (`_superop_csr`) so the pass can skip its zeros;
        the returned ``sparse`` is that CSR or ``None``. Cached per step
        (id-keyed, identity-pinned), resolved once per plan, not per trajectory.
        """
        cached = self._entries.get(id(step))
        if cached is not None and cached[0] is step:
            return cached[1]
        if isinstance(step, _LocalSuperoperator):
            superop = step.matrix
            declared_dense = False
        elif isinstance(step, ApplyMatrixStep):
            m = np.ascontiguousarray(step.matrix, dtype=np.complex128)
            # Interleave the ket and bra indices of these square gates to
            # form kron(M, conj(M)) without the general np.kron setup.
            size = m.shape[0] ** 2
            superop = (m[:, None, :, None] * m.conj()[None, :, None, :]).reshape(
                size, size
            )
            declared_dense = _KERNEL_SPECS.get(step.kernel_key) == _DENSE
        else:
            superop = _kraus_superop_kernel(_kraus_stack(step.kraus_ops))
            declared_dense = False
        d = superop.shape[0]
        columns = np.empty(d, dtype=np.int64)
        values = np.empty(d, dtype=np.complex128)
        if declared_dense:
            code = _DENSE  # declared dense: nothing to extract, no scan
        else:
            code = int(_classify_matrix(superop, columns, values))
        sparse = _superop_csr(superop) if code == _DENSE else None
        resolved = (superop, code, columns, values, sparse)
        self._entries[id(step)] = (step, resolved)
        return resolved

    def prepare(
        self, step: ApplyMatrixStep | ApplyChannelStep, layout: tuple
    ) -> tuple[np.ndarray, int, tuple, np.ndarray, np.ndarray, tuple | None]:
        """Return a step's super-operator resolution with the layout to apply it.

        Reorder permutations and omit unchanged rows of diagonal operators
        once per step and layout. The original coset count stays valid.
        """
        superop, code, columns, values, sparse = self.resolve(step)
        # As for row reordering, allocating new offsets only pays off
        # when the state is large enough.
        if code == _PERMUTATION or (
            code == _DIAGONAL and values.size * layout[3] >= _RUN_ORDER_MIN_SIZE
        ):
            layout, columns, values = _prepared_operands(
                self._prepared, step, layout, code, columns, values
            )
        return superop, code, layout, columns, values, sparse


# Walk a super-operator sparsely only when its nonzero fraction is below this,
# where skipping zeros beats the CSR indirection (two-qubit depolarizing sits
# near 0.11, one-qubit near 0.375; a dense gate super-operator is 1.0).
_SPARSE_SUPEROP_FRACTION = 0.5


def _superop_csr(matrix: np.ndarray) -> tuple | None:
    """CSR of ``matrix``'s exact nonzeros, or ``None`` if it is too dense.

    Lists each row's nonzeros in increasing column order, so a sparse walk
    reproduces the dense dot bit for bit - a skipped entry is an exact zero the
    dense sum would have added as ``0.0``, in the same column order. Returns
    ``(indptr, indices, data)``; ``None`` when the nonzero fraction is above
    `_SPARSE_SUPEROP_FRACTION`, where the indirection would not pay off.
    """
    # CSR stores only the local gate/channel super-operator. The evolving
    # density matrix or accumulated full-system super-operator stays dense;
    # these arrays let application kernels skip zeros in the local operation.
    limit = _SPARSE_SUPEROP_FRACTION * matrix.size
    # For a single qubit (4x4), finding the nonzeros costs less than a
    # separate count. Avoid allocating dense coordinates for larger targets.
    if matrix.size > 16 and np.count_nonzero(matrix) > limit:
        return None
    rows, columns = matrix.nonzero()
    if columns.size > limit:
        return None
    # nonzero() emits row-major coordinates, including for strided views.
    indptr = rows.searchsorted(np.arange(matrix.shape[0] + 1))
    return (
        indptr.astype(np.int64, copy=False),
        columns.astype(np.int64, copy=False),
        matrix[rows, columns].astype(np.complex128, copy=False),
    )
