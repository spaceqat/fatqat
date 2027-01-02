"""Compiled statevector trajectory sequencing with direct Numba numerical calls.

Each shot owns its quantum state, classical register, and carrier occupancy.
The workflow interprets the packed plan, applies conditions and occupancy
guards, records measurement reports, and advances the random-draw cursor;
numerical modules manipulate the quantum buffer.
"""

from collections.abc import Callable, Sequence
from functools import cache
from math import prod
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from ....._backends.steps import (
    ApplyChannelStep,
    ApplyMatrixStep,
    ApplyParametricMatrixStep,
    LossStep,
    MeasurementStep,
    PutStep,
    ResetStep,
    ResolvedStep,
)
from .....noise.base import _sampled_unitary_branches
from ._reporting import _report_digit_kernel
from ._rng import _trajectory_uniforms
from .._reporting import ERASURE_DIGIT
from ...._execution_contract import (
    _RunContext,
)
from ...numerics.numba_kernels._apply import (
    _DENSE,
    _PERMUTATION,
    _apply_occupied_coset,
    _apply_resolved_parallel,
    _apply_resolved_range,
    _reorder_permutation,
    _run_walk_order,
)
from ...numerics.numba_kernels._channel import _apply_channel_step, _kraus_stack
from ...numerics.numba_kernels._measurement import _collapse_statevector
from ...state import (
    EvolutionState,
    NumbaClassicalState,
    NumbaEvolutionState,
    _LoweredBasisState,
)
from ...numerics.numpy_kernels._state import _basis_index


class _NumbaTrajectoryExecution(NamedTuple):
    """Packed arrays and per-shot draw budget for the compiled SV workflow.

    This record stays on the host; the compiled entry receives the original
    positional arrays and scalar budget. Array references are retained as-is.
    """

    plan_arrays: tuple[np.ndarray, ...]
    max_draws: int
    # Per gate: its layout offsets and run-walk row order (or None), kept so a
    # sweep patch can repack a gate without rebuilding its layout.
    gate_rows: tuple[tuple[np.ndarray, np.ndarray | None], ...]


def _plan_compilable(plan: Sequence[ResolvedStep]) -> bool:
    """Whether every step can be packed after parameter binding.

    Host binding resolves custom matrix rules before trajectory packing.
    Single-pass batches check for compiled formulas separately.
    The workflow supports matrix, channel, measurement (including readout
    confusion), reset, loss, and Put steps. It does not yet encode non-identity
    physical-to-reported measurement maps. An unsupported
    step or map must not reach ``_compile_dynamic_plan``; the caller falls back
    to the Python per-shot workflow with the selected numerical runtime.
    """
    # pylint: disable-next=fixme
    # TODO: Compile non-identity ``reported_digit_maps`` into the measurement
    # table and apply them after physical collapse but before readout confusion.
    # Until then, keep routing such plans through the semantics-complete Python
    # per-shot workflow rather than silently reporting the physical digit.
    return all(
        isinstance(
            step,
            (
                ApplyMatrixStep,
                ApplyParametricMatrixStep,
                ApplyChannelStep,
                MeasurementStep,
                ResetStep,
                LossStep,
                PutStep,
            ),
        )
        and not (
            isinstance(step, MeasurementStep)
            and step.reported_digit_maps is not None
            and any(
                reported_map != tuple(range(len(reported_map)))
                for reported_map in step.reported_digit_maps
            )
        )
        for step in plan
    )


def _channel_payload(kraus_ops: Sequence[np.ndarray]) -> tuple:
    """Prepare the numerical data shared by occurrences of one channel."""
    branches = _sampled_unitary_branches(tuple(kraus_ops))
    if branches is None:
        stack = _kraus_stack(kraus_ops)
        sampling = None
    else:
        probabilities, unitaries, identities = branches
        stack = _kraus_stack(unitaries)
        # Match the running sums and division in _inverse_cdf_pick.
        cumulative = np.cumsum(probabilities)
        sampling = cumulative / cumulative[-1], identities

    mmat = stack.conj().swapaxes(1, 2) @ stack
    # Count exactly, including any tiny off-diagonal contribution.
    diagonal = np.diagonal(mmat, axis1=1, axis2=2)
    is_diagonal = np.count_nonzero(mmat) == np.count_nonzero(diagonal)
    return stack, mmat, is_diagonal, sampling


def _compile_channel_table(entries: Sequence[tuple]) -> tuple:
    """Flatten a plan's channel occurrences for the compiled multi-shot kernel.

    Each entry is ``(kraus_ops, offsets, comp_strides, comp_dims)``: the
    step's resolved Kraus tuple plus the coset layout its target tuple got
    from the caller's apply-plan cache. Channels keep their own flat pools
    (they are the only steps carrying a stack of matrices rather than one), so
    the returned arrays are self-contained and independent of the gate table.

    Alongside each Kraus operator this precomputes ``M_i = K_i^dagger K_i``
    (same ``(num, d, d)`` layout, indexed by the same per-channel pointer),
    the local operator the compiled kernel needs for the branch weight: the
    quantum-jump probability ``<psi|K_i^dagger K_i|psi>`` is ``Tr(M_i rho_T)``
    over the target subsystems' reduced density matrix, so the kernel weighs
    every branch from one ``O(size)`` reduced density matrix and these ``d x d``
    operators, never by materializing and norming ``num`` full branches.

    A channel of scaled unitaries (`_sampled_unitary_branches`) needs neither.
    Its branch probabilities go into ``cdf_flat`` already accumulated and
    normalized, its operators into ``kra_flat`` already divided by their own
    scale, and ``ident_flat`` marks the branches that are the identity - so
    the kernel's per-occurrence work is a search, and usually nothing else.
    ``cdf_ptr`` is the channel's offset into ``cdf_flat`` and ``ident_flat``
    alike, or ``-1`` for a channel weighed against the state. ``mmat_diag``
    marks a channel whose ``M_i`` are all diagonal, weighable from the target
    marginal alone.

    ``mmat_flat`` is taken of whatever ``kra_flat`` holds, so
    ``M_i = K_i^dagger K_i`` is true of the stored operators either way.

    Returns the kernel's positional channel arrays: per-channel pointers and
    flags, then the pools themselves (the Kraus stack, the ``M_i`` stack, and
    the offset / complement / cdf / identity backings).
    """
    kra_ptr: list[int] = []
    num_kraus: list[int] = []
    local_dim: list[int] = []
    off_ptr: list[int] = []
    comp_ptr: list[int] = []
    comp_len: list[int] = []
    cdf_ptr: list[int] = []
    mmat_diag: list[int] = []
    kra_flat: list[np.ndarray] = []
    mmat_flat: list[np.ndarray] = []
    kra_size = 0
    off_flat: list[int] = []
    comp_stride_flat: list[int] = []
    comp_dim_flat: list[int] = []
    cdf_flat: list[float] = []
    ident_flat: list[int] = []

    payloads: dict[tuple, int] = {}
    for kraus_ops, offsets, comp_strides, comp_dims in entries:
        assert (
            kraus_ops[0].shape[0] == offsets.shape[0]
        ), "Kraus dimension must equal the coset layout's local dimension"
        num_kraus.append(len(kraus_ops))
        local_dim.append(offsets.shape[0])
        off_ptr.append(len(off_flat))
        off_flat.extend(int(o) for o in offsets)
        comp_ptr.append(len(comp_stride_flat))
        comp_len.append(comp_strides.shape[0])
        comp_stride_flat.extend(int(s) for s in comp_strides)
        comp_dim_flat.extend(int(d) for d in comp_dims)

        # Lowering may copy the same channel for different occurrences.
        # Share only identical operators in order, never the target layout.
        key = offsets.size, tuple((op.dtype, op.tobytes()) for op in kraus_ops)
        previous = payloads.get(key)
        if previous is not None:
            kra_ptr.append(kra_ptr[previous])
            cdf_ptr.append(cdf_ptr[previous])
            mmat_diag.append(mmat_diag[previous])
            continue
        payloads[key] = len(kra_ptr)
        stack, mmat, diagonal, sampling = _channel_payload(kraus_ops)
        if sampling is None:
            cdf_ptr.append(-1)
        else:
            cdf, identities = sampling
            cdf_ptr.append(len(cdf_flat))
            cdf_flat.extend(float(c) for c in cdf)
            ident_flat.extend(int(flag) for flag in identities)
        kra_ptr.append(kra_size)
        kra_size += stack.size
        kra_flat.append(stack)
        mmat_flat.append(mmat)
        mmat_diag.append(int(diagonal))

    payloads.clear()  # Release cached byte keys before joining the buffers.

    def i64(values):
        return np.asarray(values, dtype=np.int64)

    def c128(arrays):
        if not arrays:
            return np.empty(0, dtype=np.complex128)
        return np.concatenate(arrays, axis=None)

    return (
        i64(kra_ptr),
        i64(num_kraus),
        i64(local_dim),
        i64(off_ptr),
        i64(comp_ptr),
        i64(comp_len),
        i64(cdf_ptr),
        i64(mmat_diag),
        c128(kra_flat),
        c128(mmat_flat),
        i64(off_flat),
        i64(comp_stride_flat),
        i64(comp_dim_flat),
        np.asarray(cdf_flat, dtype=np.float64),
        i64(ident_flat),
    )


def _compile_readout_table(entries: Sequence[tuple]) -> tuple:
    """Flatten readout confusion matrices for the compiled multi-shot kernel.

    Each entry is one measurement step's ``(num_subsystems, confusions)``,
    where ``confusions`` is the step's per-subsystem tuple (entries may be
    ``None``) or ``None`` for an error-free measurement. Entries must arrive in
    the order the caller flattened its measured subsystems, because the
    returned pointers are indexed by that same flat subsystem position.

    A confusion's side length is not stored: lowering validates each matrix
    against its measured subsystem's dimension, so the kernel reads it from
    the measurement table's ``me_dim``.

    Returns ``(conf_ptr, conf_flat)``: ``conf_ptr[k]`` is where subsystem
    ``k``'s row-major matrix starts in ``conf_flat``, or ``-1`` when that
    subsystem reports without error (the common case, which stores nothing).
    """
    conf_ptr: list[int] = []
    conf_flat: list[float] = []
    for num_subsystems, confusions in entries:
        if confusions is None:
            conf_ptr.extend([-1] * num_subsystems)
            continue
        assert (
            len(confusions) == num_subsystems
        ), "confusions must align with the step's measured subsystems"
        for confusion in confusions:
            if confusion is None:
                conf_ptr.append(-1)
                continue
            matrix = np.ascontiguousarray(confusion, dtype=np.float64)
            conf_ptr.append(len(conf_flat))
            conf_flat.extend(matrix.ravel().tolist())
    return (
        np.asarray(conf_ptr, dtype=np.int64),
        np.asarray(conf_flat, dtype=np.float64),
    )


def _packed_gate_operands(
    code: int,
    offsets: np.ndarray,
    order: np.ndarray | None,
    columns: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | int, np.ndarray | complex]:
    """Return one gate's packed offsets, columns, and values.

    A permutation with a run-walk row ``order`` is relabelled into address
    order here, once per plan or sweep entry rather than on every shot. A dense
    gate keeps its offsets and packs zero columns and values, which the kernel
    never reads; they are returned as scalars to repeat per row.
    """
    if code == _DENSE:
        return offsets, 0, 0j
    if code == _PERMUTATION and order is not None:
        return _reorder_permutation(order, offsets, columns, values)
    return offsets, columns, values


def _compile_dynamic_plan(
    plan: Sequence[ResolvedStep],
    dims: tuple[int, ...],
    build_apply_layout: Callable[[tuple[int, ...]], tuple],
    resolve_structure: Callable[[ApplyMatrixStep], tuple],
    *,
    formula_gates: set[int] | None = None,
) -> _NumbaTrajectoryExecution:
    """Flatten a plan into typed arrays for `_run_sv_trajectories`.

    Uses the supplied numerical layout builder; measurement/reset carry their
    subsystem strides and dims for in-kernel collapse and reset-shift, while
    the two noise payloads are packed here: a channel hands its Kraus
    stack plus that same layout to `_compile_channel_table`, and each
    measurement hands its confusion tuple to `_compile_readout_table`, whose
    pointers are indexed by the measured-subsystem position built here.

    Occupancy tables follow the channel table, so the gate positions used by
    `_patch_gate_matrices` stay valid.

    For single-pass sweeps, ``formula_gates`` identifies the matrix slots
    filled in private worker storage. Only fixed dense gates need shared
    matrix data. Trajectories reserve every slot for later host binding,
    which can change a gate's structure.

    Returns a host record of positional plan arrays and the per-shot uniform-draw
    budget: one per measurement, one more per confusion-bearing measured
    subsystem, one per reset and channel, two per loss target, and one per Put
    target - the upper bound on RNG draws (a conditioned or guarded transition
    that never fires simply draws less).
    """
    strides = [prod(dims[:q]) for q in range(len(dims))]
    # Dimensions and worker settings are fixed for this packing pass. Gates
    # and channels on the same ordered targets can share read-only layouts.
    layout_for = cache(build_apply_layout)

    step_kind: list[int] = []
    step_data: list[int] = []
    step_cond_ptr: list[int] = []
    step_cond_len: list[int] = []
    cond_clbit: list[int] = []
    cond_value: list[int] = []
    ap_mat_ptr, ap_dim, ap_off_ptr, ap_comp_ptr, ap_comp_len = [], [], [], [], []
    ap_code = []
    matrices: list[np.ndarray] = []
    matrix_size = 0
    off_flat, comp_stride_flat, comp_dim_flat = [], [], []
    col_flat: list[int] = []
    val_flat: list[complex] = []
    gate_rows: list[tuple[np.ndarray, np.ndarray | None]] = []
    me_ptr, me_len, me_classical, me_stride, me_dim = [], [], [], [], []
    rs_ptr, rs_len, rs_stride, rs_dim = [], [], [], []
    # Noise payloads, flattened in one pass below by the noise package:
    # (kraus_ops, offsets, comp_strides, comp_dims) per channel occurrence,
    # and (num_subsystems, confusions) per measurement - the latter in
    # measurement order, which is the order me_* is filled in.
    channel_entries: list[tuple] = []
    readout_entries: list[tuple] = []
    num_measurements = 0
    num_resets = 0
    # Occupancy: per-step targets that must be present, each measured
    # subsystem's engine index, and the loss/Put target table.
    step_guard_ptr: list[int] = []
    step_guard_len: list[int] = []
    guard_target: list[int] = []
    me_target: list[int] = []
    cr_ptr, cr_len, cr_p = [], [], []
    cr_target, cr_stride, cr_dim = [], [], []
    carrier_draws = 0

    def add_condition(condition):
        step_cond_ptr.append(len(cond_clbit))
        step_cond_len.append(0 if condition is None else len(condition))
        for clbit, value in condition or ():
            cond_clbit.append(clbit)
            cond_value.append(value)

    def add_guard(targets):
        step_guard_ptr.append(len(guard_target))
        step_guard_len.append(len(targets))
        guard_target.extend(targets)

    for step in plan:
        if isinstance(step, ApplyMatrixStep):
            layout = layout_for(step.target_indices)
            offsets, comp_strides, comp_dims, num_cosets, _ = layout
            # Shots apply each gate serially, as one range over every coset.
            order = _run_walk_order(layout, num_cosets)
            gate_rows.append((offsets, order))
            step_kind.append(0)
            step_data.append(len(ap_dim))
            add_condition(step.condition)
            ap_dim.append(offsets.shape[0])
            ap_mat_ptr.append(matrix_size)
            # Structure resolved once at compile time (declared key or a
            # single content scan) instead of per gate per shot in-kernel.
            # col/val ride the same per-gate pointer as the offsets.
            code, columns, values = resolve_structure(step)
            if formula_gates is None or (
                code == _DENSE and step_data[-1] not in formula_gates
            ):
                # Avoid a Python complex object per element of a large gate.
                matrix = np.ascontiguousarray(step.matrix, dtype=np.complex128)
                matrices.append(matrix.ravel())
                matrix_size += matrix.size
            ap_code.append(code)
            local_dim = offsets.shape[0]
            gate_offsets, columns, values = _packed_gate_operands(
                code, offsets, order, columns, values
            )
            if code == _DENSE:
                col_flat.extend([columns] * local_dim)
                val_flat.extend([values] * local_dim)
            else:
                col_flat.extend(columns.tolist())
                val_flat.extend(values.tolist())
            ap_off_ptr.append(len(off_flat))
            off_flat.extend(gate_offsets.tolist())
            ap_comp_ptr.append(len(comp_stride_flat))
            ap_comp_len.append(comp_strides.shape[0])
            comp_stride_flat.extend(int(s) for s in comp_strides)
            comp_dim_flat.extend(int(d) for d in comp_dims)
            add_guard(step.target_indices)
        elif isinstance(step, MeasurementStep):
            step_kind.append(1)
            step_data.append(len(me_len))
            add_condition(None)
            add_guard(())
            me_ptr.append(len(me_stride))
            me_len.append(len(step.measured_indices))
            for q in step.measured_indices:
                me_stride.append(strides[q])
                me_dim.append(dims[q])
                me_target.append(q)
            me_classical.extend(step.classical_indices)
            readout_entries.append((len(step.measured_indices), step.confusions))
            num_measurements += 1
        elif isinstance(step, ApplyChannelStep):
            offsets, comp_strides, comp_dims, _, _ = layout_for(step.target_indices)
            step_kind.append(3)
            step_data.append(len(channel_entries))
            add_condition(step.condition)
            add_guard(step.target_indices)
            channel_entries.append((step.kraus_ops, offsets, comp_strides, comp_dims))
        elif isinstance(step, (LossStep, PutStep)):
            is_loss = isinstance(step, LossStep)
            step_kind.append(4 if is_loss else 5)
            step_data.append(len(cr_len))
            add_condition(step.condition)
            add_guard(())
            cr_ptr.append(len(cr_target))
            cr_len.append(len(step.target_indices))
            cr_p.append(step.p if is_loss else 0.0)
            for q in step.target_indices:
                cr_target.append(q)
                cr_stride.append(strides[q])
                cr_dim.append(dims[q])
            # A loss draw per target, plus the reset draw when it hits.
            carrier_draws += (2 if is_loss else 1) * len(step.target_indices)
        else:  # ResetStep
            step_kind.append(2)
            step_data.append(len(rs_len))
            add_condition(step.condition)
            add_guard(step.reset_indices)
            rs_ptr.append(len(rs_stride))
            rs_len.append(len(step.reset_indices))
            for q in step.reset_indices:
                rs_stride.append(strides[q])
                rs_dim.append(dims[q])
            num_resets += 1

    def i64(values):
        return np.asarray(values, dtype=np.int64)

    me_conf_ptr, conf_flat = _compile_readout_table(readout_entries)
    plan_arrays = (
        i64(step_kind),
        i64(step_data),
        i64(step_cond_ptr),
        i64(step_cond_len),
        i64(cond_clbit),
        i64(cond_value),
        i64(ap_mat_ptr),
        i64(ap_dim),
        i64(ap_off_ptr),
        i64(ap_comp_ptr),
        i64(ap_comp_len),
        i64(ap_code),
        np.concatenate(matrices) if matrices else np.empty(0, dtype=np.complex128),
        i64(off_flat),
        i64(col_flat),
        np.asarray(val_flat, dtype=np.complex128),
        i64(comp_stride_flat),
        i64(comp_dim_flat),
        i64(me_ptr),
        i64(me_len),
        i64(me_classical),
        i64(me_stride),
        i64(me_dim),
        me_conf_ptr,
        conf_flat,
        i64(rs_ptr),
        i64(rs_len),
        i64(rs_stride),
        i64(rs_dim),
        *_compile_channel_table(channel_entries),
        i64(step_guard_ptr),
        i64(step_guard_len),
        i64(guard_target),
        i64(me_target),
        i64(cr_ptr),
        i64(cr_len),
        np.asarray(cr_p, dtype=np.float64),
        i64(cr_target),
        i64(cr_stride),
        i64(cr_dim),
    )
    num_confusions = int(np.count_nonzero(me_conf_ptr >= 0))
    max_draws = (
        num_measurements
        + num_confusions
        + num_resets
        + len(channel_entries)
        + carrier_draws
    )
    return _NumbaTrajectoryExecution(plan_arrays, max_draws, tuple(gate_rows))


# Positions in `_compile_dynamic_plan`'s ``plan_arrays`` that hold gate
# matrices and their resolved structure; col/val share the offsets pointer.
_AP_MAT_PTR, _AP_DIM, _AP_OFF_PTR, _AP_CODE = 6, 7, 8, 11
_MAT_FLAT, _OFF_FLAT, _COL_FLAT, _VAL_FLAT = 12, 13, 14, 15


def _patch_gate_matrices(
    packed: _NumbaTrajectoryExecution,
    plan: Sequence[ResolvedStep],
    positions: Sequence[int],
    resolve_structure: Callable[[ApplyMatrixStep], tuple],
) -> _NumbaTrajectoryExecution:
    """Repack only the gate matrices at ``positions`` of a structurally equal plan.

    ``packed`` came from `_compile_dynamic_plan` for a plan with the same step
    kinds, targets, and conditions as ``plan``; only the gates at
    ``positions`` may hold different matrices. Their matrix entries, structure
    codes, and packed operands are written into copies of the affected arrays,
    so ``packed`` itself is never modified and every other array is shared.
    A gate with a run-walk row order also has its offsets repacked, since
    they are relabelled only while it is a permutation.
    """
    arrays = list(packed.plan_arrays)
    mat_ptr, dims, off_ptr = (arrays[i] for i in (_AP_MAT_PTR, _AP_DIM, _AP_OFF_PTR))
    codes, matrices, columns, values = (
        arrays[i].copy() for i in (_AP_CODE, _MAT_FLAT, _COL_FLAT, _VAL_FLAT)
    )
    offsets = arrays[_OFF_FLAT]  # copied only if a patched gate has a row order
    targets = set(positions)
    gate = 0
    for position, step in enumerate(plan):
        if not isinstance(step, ApplyMatrixStep):
            continue
        if position in targets:
            d = dims[gate]
            start = mat_ptr[gate]
            matrices[start : start + d * d] = np.ascontiguousarray(
                step.matrix, dtype=np.complex128
            ).ravel()
            code, step_columns, step_values = resolve_structure(step)
            codes[gate] = code
            start = off_ptr[gate]
            gate_offsets, order = packed.gate_rows[gate]
            gate_offsets, step_columns, step_values = _packed_gate_operands(
                code, gate_offsets, order, step_columns, step_values
            )
            if order is not None:
                if offsets is arrays[_OFF_FLAT]:
                    offsets = offsets.copy()
                offsets[start : start + d] = gate_offsets
            columns[start : start + d] = step_columns
            values[start : start + d] = step_values
        gate += 1
    for index, array in zip(
        (_AP_CODE, _MAT_FLAT, _OFF_FLAT, _COL_FLAT, _VAL_FLAT),
        (codes, matrices, offsets, columns, values),
    ):
        arrays[index] = array
    return packed._replace(plan_arrays=tuple(arrays))


def _execute_sv_trajectories(
    context: _RunContext,
    compiled: _NumbaTrajectoryExecution,
    *,
    initial_state: EvolutionState[np.ndarray],
) -> np.ndarray:
    """Return classical shot rows from one compiled multi-shot call."""
    max_draws = compiled.max_draws
    shots = context.shots
    uniforms = _trajectory_uniforms(context.seed, shots, max_draws)

    state_size = prod(context.system_dims) if context.system_dims else 1
    start, custom_start, start_index = _start_template(
        initial_state, context.system_dims
    )
    clbits = initial_state.classical.clbits
    clbits_start = np.asarray(clbits if clbits is not None else (), dtype=np.int64)
    # None means every carrier is present; a set lists exactly those present.
    occupied = initial_state.classical.occupied
    occupied_start = np.ones(len(context.system_dims), dtype=np.bool_)
    if occupied is not None:
        occupied_start[:] = False
        occupied_start[list(occupied)] = True

    return _run_sv_trajectories(
        *compiled.plan_arrays,
        start,
        state_size,
        custom_start,
        start_index,
        clbits_start,
        occupied_start,
        context.n_clbits,
        shots,
        uniforms,
        max_draws,
    )


@njit(cache=True)
def _targets_present(
    occupied, guard_target, start, length
) -> bool:  # pragma: no cover - compiled by Numba
    """Whether every target guarding this step is occupied."""
    for t in range(length):
        if not occupied[guard_target[start + t]]:
            return False
    return True


@njit(cache=True)
def _condition_matches(
    clbits, cond_clbit, cond_value, start, length
) -> bool:  # pragma: no cover - compiled by Numba
    """Whether the lowered feedforward condition ``clbits[c] == v`` all hold."""
    for t in range(length):
        if clbits[cond_clbit[start + t]] != cond_value[start + t]:
            return False
    return True


@njit(cache=True)
def _apply_matrix_step(
    state,
    a,
    bounds,
    ap_mat_ptr,
    ap_dim,
    ap_off_ptr,
    ap_comp_ptr,
    ap_comp_len,
    ap_code,
    mat_flat,
    off_flat,
    col_flat,
    val_flat,
    comp_stride_flat,
    comp_dim_flat,
    size,
    gate_workers=None,
) -> tuple[int, int]:  # pragma: no cover - compiled by Numba
    """Apply gate ``a`` in place and return bounds on the populated interval.

    Structure (``ap_code``/columns/values) was resolved when the plan was
    compiled - by declared kernel key or one content scan - so no per-shot
    classification happens here.
    """
    d = ap_dim[a]
    mat_start = ap_mat_ptr[a]
    # A diagonal or permutation reads only columns and row multipliers.
    side = d if ap_code[a] == _DENSE else 0
    matrix = mat_flat[mat_start : mat_start + side * side].reshape(side, side)
    off_start = ap_off_ptr[a]
    offsets = off_flat[off_start : off_start + d]
    comp_start = ap_comp_ptr[a]
    comp_end = comp_start + ap_comp_len[a]
    columns = col_flat[off_start : off_start + d]
    values = val_flat[off_start : off_start + d]
    code = ap_code[a]
    strides = comp_stride_flat[comp_start:comp_end]
    dims = comp_dim_flat[comp_start:comp_end]
    if bounds is not None and bounds[1] == bounds[0] + 1:
        return _apply_occupied_coset(
            state, code, matrix, columns, values, offsets, strides, dims, bounds[0]
        )
    cosets = size // d
    if gate_workers is None or cosets <= 1:
        _apply_resolved_range(
            state, code, matrix, columns, values, offsets, strides, dims, 0, cosets
        )
    else:
        _apply_resolved_parallel(
            state,
            code,
            matrix,
            columns,
            values,
            offsets,
            strides,
            dims,
            cosets,
            min(cosets, gate_workers),
        )
    return 0, size


@njit(cache=True)
def _measure_step(
    state,
    clbits,
    m,
    me_ptr,
    me_len,
    me_classical,
    me_stride,
    me_dim,
    me_conf_ptr,
    conf_flat,
    occupied,
    me_target,
    uniforms,
    draw,
    bounds,
):  # pragma: no cover - compiled by Numba
    """Collapse the measured subsystems, write their reported digits to ``clbits``.

    Takes the shot's uniform pool and its draw cursor rather than a single
    uniform, because the number of draws depends on the noise attached to this
    measurement: one for the Born-sampled collapse, then one more for each
    measured subsystem carrying a readout confusion. The collapse always keeps
    the *true* outcome and only the reported classical value is resampled
    (`_report_digit_kernel`), so state export and qubit reuse are untouched
    while feedforward reads the report - the same semantics, and the same draw
    order, as ``_run_one_shot``'s ``_report_digit`` on the NumPy path.

    The collapse covers the whole group even when some sites are empty. An
    empty site then reports the erasure digit and draws no confusion uniform.

    Return the updated state bounds and the advanced draw cursor.
    """
    start = me_ptr[m]
    length = me_len[m]
    index, bounds = _collapse_statevector(
        state,
        me_stride[start : start + length],
        me_dim[start : start + length],
        uniforms[draw],
        reset=False,
        bounds=bounds,
    )
    draw += 1
    for j in range(length):
        if not occupied[me_target[start + j]]:
            clbits[me_classical[start + j]] = ERASURE_DIGIT
            continue
        digit = (index // me_stride[start + j]) % me_dim[start + j]
        conf_ptr = me_conf_ptr[start + j]
        if conf_ptr >= 0:
            digit = _report_digit_kernel(
                conf_flat, conf_ptr, me_dim[start + j], digit, uniforms[draw]
            )
            draw += 1
        clbits[me_classical[start + j]] = digit
    return draw, bounds


@njit(cache=True)
def _reset_step(
    state, r, rs_ptr, rs_len, rs_stride, rs_dim, u, bounds
) -> tuple[int, int]:  # pragma: no cover - compiled by Numba
    """Collapse the reset subsystems, then shift each measured branch to |0>."""
    start = rs_ptr[r]
    length = rs_len[r]
    _, bounds = _collapse_statevector(
        state,
        rs_stride[start : start + length],
        rs_dim[start : start + length],
        u,
        reset=True,
        bounds=bounds,
    )
    return bounds


@njit(cache=True)
def _loss_step(
    state,
    occupied,
    k,
    cr_ptr,
    cr_len,
    cr_p,
    cr_target,
    cr_stride,
    cr_dim,
    uniforms,
    draw,
):  # pragma: no cover - compiled by Numba
    """Sample loss for each occupied target of carrier step ``k`` in order.

    Each occupied target takes one draw and is lost when it falls below ``p``.
    A lost target is marked empty and reset to ``|0>`` with the next draw,
    before the following target is sampled. Returns the advanced cursor.
    """
    start = cr_ptr[k]
    for i in range(start, start + cr_len[k]):
        q = cr_target[i]
        if not occupied[q]:
            continue
        lost = uniforms[draw] < cr_p[k]
        draw += 1
        if lost:
            occupied[q] = False
            _collapse_statevector(
                state,
                cr_stride[i : i + 1],
                cr_dim[i : i + 1],
                uniforms[draw],
                reset=True,
            )
            draw += 1
    return draw


@njit(cache=True)
def _put_step(
    state,
    occupied,
    k,
    cr_ptr,
    cr_len,
    cr_target,
    cr_stride,
    cr_dim,
    uniforms,
    draw,
):  # pragma: no cover - compiled by Numba
    """Load each empty target of carrier step ``k`` in order.

    A loaded target is marked occupied and reset to ``|0>`` with one draw;
    an occupied target is unchanged and draws nothing. Returns the advanced cursor.
    """
    start = cr_ptr[k]
    for i in range(start, start + cr_len[k]):
        q = cr_target[i]
        if occupied[q]:
            continue
        occupied[q] = True
        _collapse_statevector(
            state, cr_stride[i : i + 1], cr_dim[i : i + 1], uniforms[draw], reset=True
        )
        draw += 1
    return draw


def _start_template(
    initial_state: EvolutionState, system_dims: Sequence[int]
) -> tuple[np.ndarray, bool, int]:
    """Return the compiled start arguments: template, whether to copy it, index."""
    quantum = initial_state.quantum
    if isinstance(quantum, _LoweredBasisState):
        # Basis states, the ground state included, pass no O(D) template.
        index = _basis_index(quantum.levels, system_dims)
        return np.empty(0, dtype=np.complex128), False, index
    assert quantum is not None, "Simulator lowers the ground state"
    state_size = prod(system_dims) if system_dims else 1
    # The custom template is read-only: each shot takes the private copy it
    # evolves. `ascontiguousarray` therefore aliases the validated common
    # case and copies only when layout or dtype requires it.
    template = np.ascontiguousarray(quantum, dtype=np.complex128).reshape(state_size)
    return template, True, 0


@njit(cache=True, inline="always")
def _initial_ket(start, state_size, custom_start, start_index):
    """Build a private ket from a read-only template or a basis index."""
    if custom_start:
        return start.copy()
    quantum = np.zeros(state_size, dtype=np.complex128)
    quantum[start_index] = 1.0 + 0.0j
    return quantum


@njit(cache=True, parallel=True)
def _run_sv_trajectories(
    # per-step sequencer (one entry per plan step, in program order)
    step_kind,  # 0=gate, 1=measurement, 2=reset, 3=channel, 4=loss, 5=Put
    step_data,  # row index into this kind's table
    step_cond_ptr,  # start of this step's condition in the condition pool
    step_cond_len,  # number of (clbit, value) terms in the condition
    # condition pool (flat, shared by all conditioned steps)
    cond_clbit,  # clbit each feedforward term reads
    cond_value,  # value that clbit must equal for the step to fire
    # gate table (one entry per ApplyMatrixStep)
    ap_mat_ptr,  # start of the d*d matrix in mat_flat
    ap_dim,  # local dimension d (matrix is d*d, with d offsets)
    ap_off_ptr,  # start of the d local->flat offsets in off_flat
    ap_comp_ptr,  # start of the complement strides/dims in comp_*_flat
    ap_comp_len,  # number of complement (non-target) subsystems
    ap_code,  # structure code per gate, resolved at compile time
    # gate flat backing
    mat_flat,  # concatenated row-major gate matrices (complex128)
    off_flat,  # concatenated local-index -> flat-offset tables
    col_flat,  # per-row nonzero columns (aligned with off_flat; 0-pad if dense)
    val_flat,  # per-row nonzero values (aligned with off_flat; 0-pad if dense)
    comp_stride_flat,  # concatenated complement strides
    comp_dim_flat,  # concatenated complement dimensions
    # measurement table (one entry per MeasurementStep)
    me_ptr,  # start of this measurement's subsystems in me_*
    me_len,  # number of measured subsystems
    # measurement flat backing
    me_classical,  # clbit each measured subsystem's digit is written to
    me_stride,  # flat stride of each measured subsystem
    me_dim,  # dimension of each measured subsystem (also each confusion's side)
    me_conf_ptr,  # start of this subsystem's confusion in conf_flat, -1 if none
    conf_flat,  # concatenated row-major confusion matrices (float64)
    # reset table (one entry per ResetStep)
    rs_ptr,  # start of this reset's subsystems in rs_*
    rs_len,  # number of reset subsystems
    # reset flat backing
    rs_stride,  # flat stride of each reset subsystem
    rs_dim,  # dimension of each reset subsystem
    # channel table (one entry per ApplyChannelStep), built by `_compile_channel_table`
    ch_kra_ptr,  # start of this channel's Kraus stack in ch_kra_flat
    ch_num_kraus,  # number of Kraus operators in the stack
    ch_dim,  # local dimension d (each operator is d*d, with d offsets)
    ch_off_ptr,  # start of the d local->flat offsets in ch_off_flat
    ch_comp_ptr,  # start of the complement strides/dims in ch_comp_*_flat
    ch_comp_len,  # number of complement (non-target) subsystems
    ch_cdf_ptr,  # start of the fixed branch cdf, -1 if state-dependent
    ch_mmat_diag,  # 1 where every K^dagger K is diagonal: weigh from the marginal
    # channel flat backing (its own pools: a channel carries a stack, not one matrix)
    ch_kra_flat,  # concatenated row-major Kraus operators (complex128)
    ch_mmat_flat,  # concatenated K_i^dagger K_i per Kraus (complex128), for branch weights
    ch_off_flat,  # concatenated local-index -> flat-offset tables
    ch_comp_stride_flat,  # concatenated complement strides
    ch_comp_dim_flat,  # concatenated complement dimensions
    ch_cdf_flat,  # concatenated scaled-unitary branch cdfs, normalized (float64)
    ch_ident_flat,  # 1 where that branch is the identity, so the draw is a no-op
    # occupancy guards (one entry per plan step; empty for measurement/loss/Put)
    step_guard_ptr,  # start of this step's required targets in guard_target
    step_guard_len,  # number of targets that must be occupied for it to fire
    guard_target,  # concatenated engine subsystem indices of guarded targets
    me_target,  # engine subsystem of each measured subsystem (aligned with me_*)
    # carrier table (one entry per LossStep or PutStep)
    cr_ptr,  # start of this step's targets in cr_*
    cr_len,  # number of targets
    cr_p,  # loss probability per step (unused for Put)
    # carrier flat backing
    cr_target,  # engine subsystem index of each target
    cr_stride,  # flat stride of each target
    cr_dim,  # dimension of each target
    start,  # custom-state template; empty when a basis state is requested
    state_size,  # flat state width, kept explicit when `start` is empty
    custom_start,  # whether each shot must copy `start`, not build a basis state
    start_index,  # basis state each shot builds when `custom_start` is false
    clbits_start,  # initial report digits; empty for zero initialization
    occupied_start,  # initial occupancy per subsystem, copied by every shot
    n_clbits,  # classical-register width: per-shot clbits and result columns
    shots,  # number of independent trajectories - the `prange` extent
    uniforms,  # pre-drawn uniforms, shots*max_draws in execution order
    max_draws,  # per-shot uniform budget; shot s reads uniforms[s*max_draws:]
) -> np.ndarray:  # pragma: no cover - compiled by Numba
    """Run ``shots`` independent dynamic trajectories in parallel.

    Each shot (a `prange` iteration) owns a local `NumbaEvolutionState`
    and interprets the compiled plan: conditioned gate application, projective
    measurement with readout confusion, conditioned reset, conditioned channel
    noise, and conditioned carrier loss and Put. Gates, channels, and resets
    fire only when all their targets are occupied. Uniforms are pre-drawn per
    shot (slice ``uniforms[s*max_draws:]``) and consumed in execution order,
    as each step helper describes - matching the serial path's RNG stream, so
    counts are identical. Shots are
    independent, so the result is deterministic regardless of thread scheduling.
    """
    num_steps = step_kind.shape[0]
    gates = (
        ap_mat_ptr,
        ap_dim,
        ap_off_ptr,
        ap_comp_ptr,
        ap_comp_len,
        ap_code,
        mat_flat,
        off_flat,
        col_flat,
        val_flat,
        comp_stride_flat,
        comp_dim_flat,
        state_size,
    )
    results = np.zeros((shots, n_clbits), dtype=np.int64)
    # Numba may hoist the basis allocation even when every shot copies a
    # prepared start. In that case the unused allocation must be empty.
    basis_size = 0 if custom_start else state_size
    for shot in prange(shots):  # pylint: disable=not-an-iterable
        clbits = (
            clbits_start.copy()
            if clbits_start.size
            else np.zeros(n_clbits, dtype=np.int64)
        )
        evolution = NumbaEvolutionState(
            _initial_ket(start, basis_size, custom_start, start_index),
            NumbaClassicalState(clbits, occupied_start.copy()),
        )
        draw = shot * max_draws
        bounds = (0, state_size) if custom_start else (start_index, start_index + 1)

        for st in range(num_steps):
            kind = step_kind[st]
            passes = _condition_matches(
                evolution.classical.clbits,
                cond_clbit,
                cond_value,
                step_cond_ptr[st],
                step_cond_len[st],
            )
            if kind == 1:  # measurement (unconditional)
                draw, bounds = _measure_step(
                    evolution.quantum,
                    evolution.classical.clbits,
                    step_data[st],
                    me_ptr,
                    me_len,
                    me_classical,
                    me_stride,
                    me_dim,
                    me_conf_ptr,
                    conf_flat,
                    evolution.classical.occupied,
                    me_target,
                    uniforms,
                    draw,
                    bounds,
                )
                continue
            if not passes:
                continue
            if kind not in (0, 2):
                # A channel, loss or Put can change the populated interval.
                bounds = (0, state_size)
            if kind == 4:  # carrier loss
                draw = _loss_step(
                    evolution.quantum,
                    evolution.classical.occupied,
                    step_data[st],
                    cr_ptr,
                    cr_len,
                    cr_p,
                    cr_target,
                    cr_stride,
                    cr_dim,
                    uniforms,
                    draw,
                )
            elif kind == 5:  # Put
                draw = _put_step(
                    evolution.quantum,
                    evolution.classical.occupied,
                    step_data[st],
                    cr_ptr,
                    cr_len,
                    cr_target,
                    cr_stride,
                    cr_dim,
                    uniforms,
                    draw,
                )
            elif not _targets_present(
                evolution.classical.occupied,
                guard_target,
                step_guard_ptr[st],
                step_guard_len[st],
            ):
                continue
            elif kind == 0:  # gate
                bounds = _apply_matrix_step(
                    evolution.quantum, step_data[st], bounds, *gates
                )
            elif kind == 2:  # reset
                bounds = _reset_step(
                    evolution.quantum,
                    step_data[st],
                    rs_ptr,
                    rs_len,
                    rs_stride,
                    rs_dim,
                    uniforms[draw],
                    bounds,
                )
                draw += 1
            elif kind == 3:  # channel noise (applied in place)
                _apply_channel_step(
                    evolution.quantum,
                    step_data[st],
                    ch_kra_ptr,
                    ch_num_kraus,
                    ch_dim,
                    ch_off_ptr,
                    ch_comp_ptr,
                    ch_comp_len,
                    ch_cdf_ptr,
                    ch_mmat_diag,
                    ch_kra_flat,
                    ch_mmat_flat,
                    ch_off_flat,
                    ch_comp_stride_flat,
                    ch_comp_dim_flat,
                    ch_cdf_flat,
                    ch_ident_flat,
                    state_size,
                    uniforms[draw],
                )
                draw += 1

        for c in range(n_clbits):
            results[shot, c] = evolution.classical.clbits[c]
    return results
