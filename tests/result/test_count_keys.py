import json

import numpy as np
import pytest

from fatqat.result import (
    _decode_engine_indices_to_clbit_rows,
    counts_dict_from_arrays,
    format_count_key,
    reduce_to_counts,
)


def test_reduce_to_counts_key_ordering_from_clbit_rows():
    rows = np.array([[1, 0], [1, 0], [0, 1]], dtype=int)
    keys, counts = reduce_to_counts(rows)
    assert counts_dict_from_arrays(keys, counts) == {(1, 0): 2, (0, 1): 1}


def test_reduce_to_counts_agrees_with_decoded_static_case():
    via_indices = _decode_engine_indices_to_clbit_rows(
        [1, 1, 0], measurements=[(0, 0)], system_dims=(2,), n_clbits=1
    )
    keys_from_indices, counts_from_indices = reduce_to_counts(via_indices)
    keys_from_clbits, counts_from_clbits = reduce_to_counts(
        np.array([[1], [1], [0]], dtype=int)
    )
    assert counts_dict_from_arrays(keys_from_indices, counts_from_indices) == {
        (1,): 2,
        (0,): 1,
    }
    assert counts_dict_from_arrays(keys_from_clbits, counts_from_clbits) == {
        (1,): 2,
        (0,): 1,
    }


def test_reduce_to_counts_empty_rows():
    keys, counts = reduce_to_counts(np.empty((0, 2), dtype=int))
    assert keys.shape == (0, 2)
    assert counts.shape == (0,)
    assert counts_dict_from_arrays(keys, counts) == {}


def test_decode_engine_indices_to_clbit_rows_binary_tuple_keys():
    # Two engine subsystems measured into clbits 0,1; flat index 0b10 means
    # engine subsystem 1 is 1 and engine subsystem 0 is 0.
    rows = _decode_engine_indices_to_clbit_rows(
        [2, 2], measurements=[(0, 0), (1, 1)], system_dims=(2, 2), n_clbits=2
    )
    assert np.array_equal(rows, np.array([[0, 1], [0, 1]], dtype=int))


@pytest.mark.parametrize("as_input", [iter, np.asarray], ids=["iterator", "array"])
def test_decode_engine_indices_to_clbit_rows_qutrit_digit_decode(as_input):
    # One qutrit at engine subsystem 0; flat index 2 decodes to digit 2.
    rows = _decode_engine_indices_to_clbit_rows(
        as_input([2, 1, 0]), measurements=[(0, 0)], system_dims=(3,), n_clbits=1
    )
    assert np.array_equal(rows, np.array([[2], [1], [0]], dtype=int))


def test_reduce_to_counts_tuple_keys():
    rows = np.array([(0, 1), (0, 1), (2, 0)], dtype=int)
    keys, counts = reduce_to_counts(rows)
    assert counts_dict_from_arrays(keys, counts) == {(0, 1): 2, (2, 0): 1}


def test_counts_dict_from_arrays_returns_python_ints():
    keys = np.array([[1, 0]], dtype=np.int64)
    counts = np.array([3], dtype=np.int64)
    result = counts_dict_from_arrays(keys, counts)
    key = next(iter(result))
    value = result[key]
    assert key == (1, 0)
    assert all(type(part) is int for part in key)
    assert type(value) is int
    json.dumps({"counts": [(key, value)]})


def test_decode_engine_indices_unwritten_clbit_stays_zero():
    rows = _decode_engine_indices_to_clbit_rows(
        [1, 1], measurements=[(0, 0)], system_dims=(2,), n_clbits=2
    )
    assert np.array_equal(rows, np.array([[1, 0], [1, 0]], dtype=int))


def test_decode_engine_indices_last_write_wins():
    rows = _decode_engine_indices_to_clbit_rows(
        [2], measurements=[(0, 0), (1, 0)], system_dims=(2, 2), n_clbits=2
    )
    assert np.array_equal(rows, np.array([[1, 0]], dtype=int))


def test_format_count_key_uses_public_classical_order():
    assert format_count_key((1, 0), classical_dims=(2, 2)) == "10"
    assert format_count_key((0, 1), classical_dims=(2, 2)) == "01"


def test_format_count_key_delimited_when_dim_ge_10():
    assert format_count_key((3, 0, 15, 2), classical_dims=(4, 4, 16, 4)) == "3,0,15,2"


def test_format_count_key_high_quantum_dim_stays_plain():
    # classical dims are small even though a quantum register was dim 11 upstream;
    # format only sees classical_dims, so the plain string is used.
    assert format_count_key((0, 1), classical_dims=(2, 2)) == "01"


def test_delimited_key_threshold_end_to_end():
    import fatqat as fq
    import fatqat.operations as ops

    # Two classical slots so plain concatenation ("103") and the delimited
    # public-order form ("10,3") are visibly different strings -- a single
    # dim>=10 clbit can't distinguish the two formats (e.g. "10" is the same
    # string either way), so this must use >= 2 slots to actually pin the
    # delimited branch.
    qreg = fq.QuantumRegister(2, dim=11)
    creg = fq.ClassicalRegister(2, dim=11)
    program = fq.Program([qreg], [creg])
    program.add(ops.Shift(10), qreg[0])  # |0> -> |10>
    program.add(ops.Shift(3), qreg[1])  # |0> -> |3>
    program.measure((qreg[0], qreg[1]), (creg[0], creg[1]))
    result = fq.simulator.Simulator("SV").run(program, shots=4).result()
    assert result.get_counts() == {"10,3": 4}
    assert result.get_counts_as_tuples() == {(10, 3): 4}


def test_high_quantum_dim_low_classical_stays_plain():
    import fatqat as fq
    import fatqat.operations as ops

    # dim-11 quantum register measured into... impossible (dims must match);
    # instead: a dim-11 quantum register left UNMEASURED, low-dim classical slots.
    qbig = fq.QuantumRegister(1, dim=11)
    qb = fq.QuantumRegister(1, dim=2)
    cb = fq.ClassicalRegister(1, dim=2)
    program = fq.Program([qbig, qb], [cb])
    program.add(ops.X, qb[0])
    program.measure(qb[0], cb[0])
    result = fq.simulator.Simulator("SV").run(program, shots=4).result()
    assert result.get_counts() == {"1": 4}  # plain string; classical dims are all <= 9


@pytest.mark.parametrize(
    "rows",
    [
        np.random.default_rng(1).integers(0, 3, (500, 4)),  # mixed-radix digits
        np.random.default_rng(2).integers(0, 2, (200, 300)),  # many classical bits
        np.random.default_rng(3).integers(250, 260, (100, 3)),  # beyond one byte
        np.zeros((5, 0), dtype=int),  # no classical bits
    ],
    ids=["digits", "wide", "multi-byte", "empty-key"],
)
def test_reduce_to_counts_matches_row_wise_unique(rows):
    keys, counts = reduce_to_counts(rows)
    expected_keys, expected_counts = np.unique(rows, axis=0, return_counts=True)
    assert np.array_equal(keys, expected_keys)
    assert np.array_equal(counts, expected_counts)


def test_reduce_to_counts_merges_weighted_rows():
    # Distinct sampled outcomes can report the same key, e.g. when they differ
    # only in unmeasured subsystems; their shot counts must add up.
    rows = np.array([[1, 0], [0, 1], [1, 0]])
    keys, counts = reduce_to_counts(rows, np.array([3, 2, 4]))
    assert keys.tolist() == [[0, 1], [1, 0]]
    assert counts.tolist() == [2, 7]
