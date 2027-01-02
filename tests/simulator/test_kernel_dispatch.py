"""Key-driven numba kernel dispatch: spec/content agreement and parity."""

import gc
import weakref
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

from fatqat.simulator._engine._execution_policy import _select_execution_path

import fatqat as fq
import fatqat.operations as ops
from fatqat.simulator import EvolutionState, Simulator
from fatqat.simulator._engine.state import _LoweredBasisState
from fatqat._backends.steps import ApplyChannelStep, ApplyMatrixStep, BuiltinKernelKey
from fatqat.implementation import default_matrix_implementation_map
from fatqat.operations import Operation
from fatqat.simulator._execution_contract import (
    _ResultRequest,
    _RunContext,
)
from fatqat.simulator._engine._execution_policy import _ExecutionPolicy

numba = pytest.importorskip("numba")

# pylint: disable=wrong-import-position  # these need the importorskip above
from fatqat.simulator._engine.engines.numba_engine import NumbaSVEngine
from fatqat.simulator._engine.numerics.numba_kernels._apply import (
    _DENSE,
    _classify_matrix,
)
from fatqat.simulator._engine.numerics.numba_kernels._matrix_cache import (
    _KERNEL_SPECS,
    _superop_csr,
)
from fatqat.simulator._engine.engines.numpy_engine import NumpySVEngine
from fatqat.noise import Depolarizing
from fatqat.noise.catalog import depolarizing_rule
from fatqat.simulator._engine.numerics.numba_kernels._channel import (
    _kraus_stack,
    _kraus_superop_kernel,
)

# pylint: enable=wrong-import-position


# One representative applied instance per default-map gate, with generic
# parameter values (structure at special angles may be *more* special than
# the declared code - RX(pi) is a permutation - which is exactly what the
# spec-vs-content comparison below is careful about).
_QUBIT = fq.QuantumRegister(3)
_QUTRIT = fq.QuantumRegister(2, dim=3)
_GATE_CASES = [
    (ops.X, (_QUBIT[0],)),
    (ops.Y, (_QUBIT[0],)),
    (ops.Z, (_QUBIT[0],)),
    (ops.H, (_QUBIT[0],)),
    (ops.I, (_QUBIT[0],)),
    (ops.S, (_QUBIT[0],)),
    (ops.Sdg, (_QUBIT[0],)),
    (ops.SX, (_QUBIT[0],)),
    (ops.T, (_QUBIT[0],)),
    (ops.Tdg, (_QUBIT[0],)),
    (ops.CX, (_QUBIT[0], _QUBIT[1])),
    (ops.CZ, (_QUBIT[0], _QUBIT[1])),
    (ops.Swap, (_QUBIT[0], _QUBIT[1])),
    (ops.CY, (_QUBIT[0], _QUBIT[1])),
    (ops.CS, (_QUBIT[0], _QUBIT[1])),
    (ops.iSwap, (_QUBIT[0], _QUBIT[1])),
    (ops.CCX, (_QUBIT[0], _QUBIT[1], _QUBIT[2])),
    (ops.CSwap, (_QUBIT[0], _QUBIT[1], _QUBIT[2])),
    (ops.RX(0.3), (_QUBIT[0],)),
    (ops.RY(0.3), (_QUBIT[0],)),
    (ops.RZ(0.3), (_QUBIT[0],)),
    (ops.Phase(0.3), (_QUBIT[0],)),
    (ops.U(0.3, 0.4, 0.5), (_QUBIT[0],)),
    (ops.U1(0.3), (_QUBIT[0],)),
    (ops.U2(0.3, 0.4), (_QUBIT[0],)),
    (ops.U3(0.3, 0.4, 0.5), (_QUBIT[0],)),
    (ops.CPhase(0.3), (_QUBIT[0], _QUBIT[1])),
    (ops.Shift(1), (_QUTRIT[0],)),
    (ops.Clock(1), (_QUTRIT[0],)),
    (ops.Sum, (_QUTRIT[0], _QUTRIT[1])),
    (ops.SwapLevels(0, 2), (_QUTRIT[0],)),
    (ops.Fourier, (_QUTRIT[0],)),
    (ops.InverseFourier, (_QUTRIT[0],)),
    (ops.SubspaceRX(0.3, (0, 1)), (_QUTRIT[0],)),
    (ops.SubspaceRY(0.3, (0, 1)), (_QUTRIT[0],)),
    (ops.SubspaceRZ(0.3, (0, 1)), (_QUTRIT[0],)),
    (ops.CClock(1), (_QUTRIT[0], _QUTRIT[1])),
    (ops.PhaseShifter(0.3), (_QUTRIT[0],)),
    (ops.BeamSplitter(0.3, 0.4), (_QUTRIT[0], _QUTRIT[1])),
]


def _content_code(matrix):
    """Classify through the single classification rule, `_classify_matrix`."""
    d = matrix.shape[0]
    columns = np.empty(d, dtype=np.int64)
    values = np.empty(d, dtype=np.complex128)
    contiguous = np.ascontiguousarray(matrix, dtype=np.complex128)
    return int(_classify_matrix(contiguous, columns, values))


def test_every_key_has_a_spec():
    assert set(_KERNEL_SPECS) == set(BuiltinKernelKey)


def test_kernel_specs_agree_with_content_classification():
    """The declared structure must match what a content scan finds.

    For generic parameters the two must agree exactly; a _DENSE declaration
    on a gate whose special parameter values are more structured is the one
    permitted (and safe) looseness, but at generic parameters a mismatch
    means either a wrong declaration or a missed specialization.
    """
    default_map = default_matrix_implementation_map()
    seen = set()
    for op, targets in _GATE_CASES:
        rule = default_map.implementation_for(type(op))
        key = rule._kernel_key(op, targets=targets)
        seen.add(key)
        matrix = np.asarray(rule(op, targets=targets), dtype=complex)
        assert _KERNEL_SPECS[key] == _content_code(matrix), type(op).__name__
    assert seen == set(BuiltinKernelKey)  # the case table covers every gate


def _counts(engine_cls, plan, dims, n_clbits, shots, seed, request):
    simulator = engine_cls()
    context = _RunContext(
        request=request,
        system_dims=tuple(dims),
        n_clbits=n_clbits,
        shots=shots,
        seed=seed,
    )
    execution_path = _select_execution_path(
        plan,
        quantum_capabilities=simulator.capabilities.quantum,
        initial_state=EvolutionState(),
    )
    policy = _ExecutionPolicy(
        execution_path=execution_path,
        shot_strategy="serial",
        kernel_strategy="serial",
        worker_limit=1,
        fusion=False,
    )
    payload = simulator.prepare_payload(
        tuple(plan),
        system_dims=context.system_dims,
        n_clbits=context.n_clbits,
        policy=policy,
    )
    raw = simulator.execute_payload(
        context,
        payload,
        policy,
        initial_state=EvolutionState(_LoweredBasisState((0,) * len(dims))),
    )
    return list(zip(raw.outcome_keys.tolist(), raw.outcome_counts.tolist()))


def _plan_and_request(program):
    backend = Simulator()
    plan, _facts = backend._lower_program(program)
    return plan, _ResultRequest(counts=True, final_state=False)


def test_keyed_dispatch_matches_numpy_across_structure_classes():
    # Diagonal (RZ, CZ), permutation (X, CX, Swap), and dense (H, RX) gates
    # in one circuit; fast path, counts identical shot-for-shot.
    program = fq.Program(3, 3)
    program.add(ops.H, 0)
    program.add(ops.RZ(0.4), 0)
    program.add(ops.CX, (0, 1))
    program.add(ops.Swap, (1, 2))
    program.add(ops.CZ, (0, 2))
    program.add(ops.RX(1.1), 2)
    program.add(ops.X, 1)
    program.measure((0, 1, 2), (0, 1, 2))
    plan, request = _plan_and_request(program)

    numpy_counts = _counts(NumpySVEngine, plan, (2, 2, 2), 3, 300, 11, request)
    numba_counts = _counts(NumbaSVEngine, plan, (2, 2, 2), 3, 300, 11, request)
    assert numpy_counts == numba_counts


def test_keyed_dispatch_matches_numpy_on_the_dynamic_path():
    program = fq.Program(2, 2)
    program.add(ops.H, 0)
    program.measure(0, 0)
    program.add(ops.X, 1, condition=(0, 1))
    program.add(ops.RZ(0.7), 1)
    program.measure(1, 1)
    plan, request = _plan_and_request(program)

    numpy_counts = _counts(NumpySVEngine, plan, (2, 2), 2, 20, 13, request)
    numba_counts = _counts(NumbaSVEngine, plan, (2, 2), 2, 20, 13, request)
    assert numpy_counts == numba_counts


def test_unkeyed_step_content_scan_matches_keyed_dispatch():
    # The same X matrix keyed and un-keyed must produce identical states:
    # the key changes where identification happens, never the numbers.
    x_matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    keyed = ApplyMatrixStep(
        matrix=x_matrix, target_indices=(0,), kernel_key=BuiltinKernelKey.X
    )
    unkeyed = ApplyMatrixStep(matrix=x_matrix, target_indices=(0,))
    states = []
    for step in (keyed, unkeyed):
        simulator = NumbaSVEngine()
        simulator.initialize((2, 2), 0)
        simulator.apply(step)
        states.append(simulator.export_state())
    assert np.array_equal(states[0], states[1])


def test_dense_declaration_stays_correct_at_special_parameters():
    # RX is declared _DENSE; at theta=pi its matrix happens to be a
    # permutation. The declaration must stay numerically correct (the dense
    # kernel handles any matrix), just without the opportunistic speedup.
    program = fq.Program(1)
    program.add(ops.RX(np.pi), 0)
    backend = Simulator()
    plan, _ = backend._lower_program(program)
    (step,) = plan
    assert _KERNEL_SPECS[step.kernel_key] == _DENSE

    simulator = NumbaSVEngine()
    simulator.initialize((2,), 0)
    simulator.apply(step)
    assert np.allclose(simulator.export_state(), [0.0, -1.0j])


def test_deterministic_channel_matches_equivalent_gate():
    # A gate and a deterministic channel implementing the same matrix agree.
    matrix = np.array([[0, 1], [1, 0]], dtype=complex)
    standard = NumbaSVEngine()
    standard.initialize((2, 2), 0)
    standard.apply(
        ApplyMatrixStep(
            matrix=matrix, target_indices=(1,), kernel_key=BuiltinKernelKey.X
        )
    )
    fallback = NumbaSVEngine()
    fallback.initialize((2, 2), 0)
    fallback.apply_channel(
        ApplyChannelStep(kraus_ops=(matrix,), target_indices=(1,)),
        np.random.default_rng(0),
    )

    assert np.array_equal(standard.export_state(), fallback.export_state())


def test_structure_cache_retains_source_until_plan_pruned():
    from fatqat.simulator._engine.numerics.numba_kernels._matrix_cache import (
        _MatrixStructureCache,
    )

    cache = _MatrixStructureCache()
    step = ApplyMatrixStep(
        matrix=np.eye(2, dtype=complex),
        target_indices=(0,),
        kernel_key=BuiltinKernelKey.I,
    )
    cache.resolve(step)
    step_ref = weakref.ref(step)
    del step
    gc.collect()
    # Pinning the source prevents recycled step identities from aliasing.
    assert step_ref() is not None
    cache.retain(())
    gc.collect()
    assert step_ref() is None


def _reconstruct(csr, d):
    """Dense matrix from a ``(indptr, indices, data)`` CSR triple."""
    indptr, indices, data = csr
    matrix = np.zeros((d, d), dtype=complex)
    for r in range(d):
        for k in range(indptr[r], indptr[r + 1]):
            matrix[r, indices[k]] = data[k]
    return matrix


def test_superop_csr_skips_dense_and_round_trips_a_sparse_channel():
    # A fully dense matrix is left to the dense kernel (no CSR).
    assert _superop_csr(np.ones((4, 4), dtype=complex)) is None

    # A two-qubit depolarizing super-operator is far from full (~28 of 256
    # nonzero, plus a little ~1e-17 residue). Its CSR lists every nonzero in
    # column order, so the round-trip reproduces it bit for bit.
    qreg = fq.QuantumRegister(2)
    kraus_ops = depolarizing_rule(Depolarizing(p=0.2), targets=(qreg[0], qreg[1]))
    superop = _kraus_superop_kernel(_kraus_stack(kraus_ops))
    csr = _superop_csr(superop)
    assert csr is not None
    assert csr[1].size < superop.size // 2  # comfortably below the sparse floor
    assert np.array_equal(_reconstruct(csr, superop.shape[0]), superop)


@pytest.mark.parametrize("dim", [4, 16])
def test_superop_csr_keeps_half_full_with_empty_rows(dim):
    matrix = np.zeros((dim, dim), dtype=complex)
    matrix[::2] = np.arange(1, dim + 1) * 1j
    view = matrix[::-1, ::-1]
    assert np.array_equal(_reconstruct(_superop_csr(view), dim), view)
    view[0, 0] = 1
    assert _superop_csr(view) is None


@pytest.mark.parametrize(("dim", "workers"), [(16, 1), (9, 2)])
def test_dense_and_sparse_products_preserve_scattered_inputs(dim, workers):
    from fatqat.simulator._engine.numerics.numba_kernels._apply import _apply_matrix
    from fatqat.simulator._engine.numerics.numba_kernels._layouts import (
        _build_apply_layout,
    )

    # The 65 inputs leave a remainder even when split across workers.
    # Empty output rows overwrite amplitudes that later rows still need.
    layout = _build_apply_layout(
        (5, dim, 13), (1,), max_workers=workers, force_parallel=True
    )
    state = np.arange(65 * dim, dtype=complex).reshape(13, dim, 5)
    matrix = np.arange(dim**2, dtype=complex).reshape(dim, dim) * 1j
    matrix[::2] = 0
    expected = np.einsum("ij,ajb->aib", matrix, state)
    csr = _superop_csr(matrix)
    assert csr is not None
    for sparse in (None, csr):
        actual = _apply_matrix(
            state.copy(), matrix, layout, _DENSE, csr[1], csr[2], sparse=sparse
        )
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "layer, workers, qubits",
    [("omp", 2, 12), ("omp", 8, 13), ("workqueue", 2, 17), ("workqueue", 8, 16)],
)
def test_single_state_gate_threading(monkeypatch, layer, workers, qubits):
    from fatqat.simulator._engine.numerics.numba_kernels import _layouts

    monkeypatch.setattr(_layouts, "threading_layer", lambda: layer)
    build = _layouts._build_unitary_apply_layout
    assert build((2,) * (qubits - 1), (0,), max_workers=workers)[-1] == 1
    assert build((2,) * qubits, (0,), max_workers=workers)[-1] == workers


def test_choose_chunk_count_floor_scales_with_thread_count():
    # The parallel floor is per-thread (`_MAX_THREADS * _GRAIN_TO_THREAD`), so a
    # state stays serial just below it and splits across threads at it - the
    # absolute crossover tracks the core count, not a fixed size.
    from fatqat.simulator._engine.numerics.numba_kernels._layouts import (
        _GRAIN_TO_THREAD,
        _MAX_THREADS,
        _MIN_SIZE_TO_THREAD,
        _choose_chunk_count,
    )

    assert _MIN_SIZE_TO_THREAD == _MAX_THREADS * _GRAIN_TO_THREAD
    cosets = _MIN_SIZE_TO_THREAD  # >> _MAX_THREADS, so the chunk count is thread-bound
    assert _choose_chunk_count(cosets, _MIN_SIZE_TO_THREAD - 1) == 1
    assert _choose_chunk_count(cosets, _MIN_SIZE_TO_THREAD) == min(_MAX_THREADS, cosets)


def test_coset_chunking_is_bit_identical_across_chunk_counts():
    # The floor only ever changes the chunk COUNT; disjoint cosets make the
    # result independent of it, which is why moving the floor never changes an
    # amplitude. A dense gate applied as one chunk equals it applied as many.
    from fatqat.simulator._engine.numerics.numba_kernels._layouts import (
        _build_apply_layout,
    )
    from fatqat.simulator._engine.numerics.numba_kernels._apply import (
        _apply_resolved_parallel,
        _apply_resolved_serial,
    )

    rng = np.random.default_rng(0)
    size = 1 << 6
    state = (rng.standard_normal(size) + 1j * rng.standard_normal(size)).astype(
        np.complex128
    )
    matrix = (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))).astype(
        np.complex128
    )
    columns = np.empty(2, dtype=np.int64)
    values = np.empty(2, dtype=np.complex128)
    code = int(_classify_matrix(matrix, columns, values))
    offsets, comp_strides, comp_dims, num_cosets, _ = _build_apply_layout(
        (2,) * 6, (0,)
    )

    args = (code, matrix, columns, values, offsets, comp_strides, comp_dims, num_cosets)
    serial = _apply_resolved_serial(state.copy(), *args)
    parallel = _apply_resolved_parallel(state.copy(), *args, 4)
    assert np.array_equal(serial, parallel)


def _phases(rng, size):
    return np.exp(1j * rng.uniform(0, 2 * np.pi, size))


@pytest.mark.parametrize(
    ("dims", "targets", "kind"),
    [
        ((2,) * 8, (3,), "dense"),  # direct qubit pairs inside a split run
        ((2,) * 8, (5,), "dense"),  # shortest qubit run that takes the run walk
        ((2,) * 8, (6, 4), "dense"),  # unordered targets, inner target between
        ((2,) * 10, (8, 3, 6), "dense"),  # eight-term dot across a split run
        ((2,) * 8, (3, 6), "diagonal"),  # bit-reversed offsets
        ((2,) * 8, (3, 6), "permutation"),  # also checked in address order
        ((2,) * 10, (3, 6, 8), "cycles"),  # disjoint cycles and fixed points
        ((256, 64), (1,), "permutation"),  # wide gate: tiles narrower than runs
        ((3, 3, 3, 2, 2), (2,), "dense"),  # qutrit dot over a mixed-radix run of 9
        ((2, 2, 2, 3, 3), (3, 4), "diagonal"),
    ],
)
def test_contiguous_run_walk_matches_coset_walk(dims, targets, kind):
    # The run walk must match the coset-by-coset walk exactly, including when
    # thread chunks start or end inside a run, and for permutations relabelled
    # into address order.
    from fatqat.simulator._engine.numerics.numba_kernels._layouts import (
        _build_apply_layout,
    )
    from fatqat.simulator._engine.numerics.numba_kernels._apply import (
        _apply_dense_range,
        _apply_diagonal_range,
        _apply_permutation_range,
        _apply_resolved_parallel,
        _apply_resolved_serial,
        _reorder_permutation,
    )

    rng = np.random.default_rng(3)
    size = int(np.prod(dims))
    local_dim = int(np.prod([dims[t] for t in targets]))
    state = rng.standard_normal(size) + 1j * rng.standard_normal(size)
    if kind == "diagonal":
        phases = _phases(rng, local_dim)
        phases[::2] = 1
        phases[1] = np.exp(1e-12j)  # Only exact identity rows can be skipped.
        matrix = np.diag(phases)
    elif kind == "cycles":
        matrix = np.eye(local_dim)[[0, 3, 5, 6, 4, 2, 7, 1]]
    elif kind == "permutation":
        matrix = np.eye(local_dim)[rng.permutation(local_dim)] * _phases(rng, local_dim)
    else:
        matrix = rng.standard_normal((local_dim,) * 2) + 1j * rng.standard_normal(
            (local_dim,) * 2
        )
    matrix = np.ascontiguousarray(matrix, dtype=np.complex128)
    columns = np.empty(local_dim, dtype=np.int64)
    values = np.empty(local_dim, dtype=np.complex128)
    code = int(_classify_matrix(matrix, columns, values))
    offsets, comp_strides, comp_dims, num_cosets, _ = _build_apply_layout(dims, targets)
    layout = (offsets, comp_strides, comp_dims)

    expected = state.copy()
    if kind == "diagonal":
        _apply_diagonal_range(expected, values, *layout, 0, num_cosets)
    elif kind in ("permutation", "cycles"):
        _apply_permutation_range(expected, columns, values, *layout, 0, num_cosets)
    else:
        _apply_dense_range(expected, matrix, *layout, 0, num_cosets)

    operand_sets = [(offsets, columns, values)]
    if kind in ("permutation", "cycles"):  # operands may arrive reordered
        order = np.argsort(offsets)
        operand_sets.append(_reorder_permutation(order, offsets, columns, values))
    for gate_offsets, gate_columns, gate_values in operand_sets:
        args = (code, matrix, gate_columns, gate_values, gate_offsets)
        args += (comp_strides, comp_dims, num_cosets)
        assert np.array_equal(_apply_resolved_serial(state.copy(), *args), expected)
        for n_chunks in (3, 7, 32):  # 32 leaves ranges too short for runs
            parallel = _apply_resolved_parallel(state.copy(), *args, n_chunks)
            assert np.array_equal(parallel, expected)


@pytest.mark.parametrize(
    ("method", "num_qubits"), [("statevector", 16), ("density_matrix", 8)]
)
def test_permutations_and_controlled_phase_match_numpy_runtime(method, num_qubits):
    # CPhase leaves nonconsecutive rows of the superoperator unchanged.
    rng = np.random.default_rng(5)
    program = fq.Program(num_qubits)
    for q in range(num_qubits):
        program.add(ops.U(*rng.uniform(0, 2 * np.pi, 3)), q)
    program.add(ops.Swap, (4, 1))
    program.add(ops.CPhase(0.37), (4, 1))
    program.add(ops.CX, (1, 4))
    program.add(ops.CCX, (0, 4, 1))
    options = {
        "shots": 0,
        "result_config": {"counts": False, "final_state": True},
        "execution_config": {"kernel_parallelism": "serial"},
    }
    results = [
        getattr(
            Simulator(method, runtime=runtime).run(program, **options).result(),
            f"get_{method}",
        )()
        for runtime in ("numpy", "numba")
    ]
    np.testing.assert_allclose(results[1], results[0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("permutation_first", [True, False])
def test_sweep_changing_gate_structure_matches_explicit_runs(permutation_first):
    # A sweep repacks only the gates that change. TwoTilt is CX at zero and
    # dense otherwise; on 16 qubits its permutation rows are reordered, so each
    # row must repack its offsets for the structure it has.
    @dataclass(frozen=True)
    class TwoTilt(Operation):
        theta: float | fq.Parameter
        name: ClassVar[str] = "TwoTilt"
        num_subsystems: ClassVar[int] = 2

    def two_tilt(op):
        cos, sin = np.cos(op.theta / 2), np.sin(op.theta / 2)
        rx = np.array([[cos, -1j * sin], [-1j * sin, cos]])
        ry = np.array([[cos, -sin], [sin, cos]])
        return np.kron(rx, ry) @ np.eye(4)[[0, 1, 3, 2]]

    tau = fq.Parameter("tau")
    program = fq.Program(16, 2)
    program.add(ops.H, 3)
    program.add(ops.RY(0.4), 6)
    program.add(TwoTilt(tau), (6, 3))
    program.measure((6, 3), (0, 1))
    impl_map = default_matrix_implementation_map()
    impl_map.add(TwoTilt, two_tilt)
    noise = fq.NoiseModel()
    noise.add(Depolarizing(p=0.05), operation=ops.H)
    backend = Simulator("SV", runtime="numba", implementation_map=impl_map, noise=noise)
    values = [0.0, 1.2, 0.0] if permutation_first else [1.2, 0.0, 0.7]
    options = {"shots": 64, "execution_config": {"seed": 3}}

    swept = backend.run_sweep(program, {tau: values}, **options).result()

    explicit = [
        backend.run(program.assign_parameters({tau: value}), **options)
        .result()
        .get_counts()
        for value in values
    ]
    assert [result.get_counts() for result in swept] == explicit
