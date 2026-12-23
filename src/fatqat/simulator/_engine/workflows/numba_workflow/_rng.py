"""Generate the NumPy child streams for compiled statevector trajectories.

NumPy mixes the run entropy once. With its default four-word SeedSequence
pool, the only additional input for child s is the word s. Apply that final
mix and PCG64 XSL RR 128/64 in the shot loop without Python generator objects.

Algorithm references (NumPy random): bit_generator.pyx (SeedSequence),
_pcg64.pyx and src/pcg64/pcg64.h (PCG64). All arithmetic wraps at the
specified word width. No shared generator or thread-dependent seed is used.
"""

import numpy as np
from numba import config as numba_config
from numba import get_num_threads, njit, prange

# SeedSequence hashes four entropy words, then all 4 * 3 distinct ordered
# pairs. The next four hashes add the spawn key to the parent's pool.
_MIX_MULT = 0x931E8875
_SPAWN_KEY = (0x43B0D7E5 * _MIX_MULT**16) & 0xFFFFFFFF
_STATE_MULT = 0x58F38DED
_PCG_HIGH = np.uint64(0x2360ED051FC65DA4)
_PCG_LOW = np.uint64(0x4385DF649FCCF645)
_MASK32 = np.uint64(0xFFFFFFFF)


@njit(cache=True)
def _hash_word(word, key, multiplier):
    next_key = np.uint32(key * multiplier)
    value = np.uint32((word ^ key) * next_key)
    return np.uint32(value ^ (value >> 16)), next_key


@njit(cache=True)
def _child_state(pool, shot):
    """Equivalent to child.generate_state(4, dtype=np.uint64)."""
    child = np.empty(4, dtype=np.uint32)
    key = _SPAWN_KEY
    for i in range(4):
        salt, key = _hash_word(shot, key, _MIX_MULT)
        value = np.uint32(pool[i] * 0xCA01F9DD - salt * 0x4973F715)
        child[i] = value ^ (value >> 16)

    # Cycle through the pool twice, pairing low and high words explicitly.
    state = np.empty(4, dtype=np.uint64)
    key = 0x8B51F9DD
    for i in range(4):
        j = 2 * (i % 2)
        low, key = _hash_word(child[j], key, _STATE_MULT)
        high, key = _hash_word(child[j + 1], key, _STATE_MULT)
        state[i] = (np.uint64(high) << 32) | low
    return state


@njit(cache=True)
def _upper_product(a, b):
    """High half of a 64 x 64 product, using 32-bit limbs for the carry."""
    a0, a1 = a & _MASK32, a >> 32
    b0, b1 = b & _MASK32, b >> 32
    middle = a1 * b0 + ((a0 * b0) >> 32)
    return a1 * b1 + (middle >> 32) + (((middle & _MASK32) + a0 * b1) >> 32)


@njit(cache=True)
def _advance(high, low, inc_high, inc_low):
    """One PCG64 multiply-add modulo 2**128."""
    product_high = high * _PCG_LOW + low * _PCG_HIGH + _upper_product(low, _PCG_LOW)
    low = low * _PCG_LOW + inc_low
    return product_high + inc_high + np.uint64(low < inc_low), low


@njit(cache=True)
def _fill_shot(pool, shot, out):
    seed = _child_state(pool, shot)
    # PCG starts with an odd increment, adds the initial state and steps once.
    inc_high = (seed[2] << 1) | (seed[3] >> 63)
    inc_low = (seed[3] << 1) | np.uint64(1)
    low = seed[1] + inc_low
    high = seed[0] + inc_high + np.uint64(low < inc_low)
    high, low = _advance(high, low, inc_high, inc_low)
    for i in range(out.size):
        high, low = _advance(high, low, inc_high, inc_low)
        bits = high ^ low
        rotate = high >> 58
        raw = (bits >> rotate) | (bits << ((-rotate) & np.uint64(63)))
        out[i] = (raw >> 11) * (1.0 / (1 << 53))


@njit(cache=True, parallel=True)
def _fill_shots(pool, out, workers):
    # Respect the simulator's active mask. Avoid another parallel launch
    # when there is no second worker or fewer shots than workers.
    if workers == 1 or out.shape[0] < workers:
        for i in range(out.shape[0]):
            _fill_shot(pool, np.uint64(i), out[i])
        return
    for shot in prange(out.shape[0]):  # pylint: disable=not-an-iterable
        _fill_shot(pool, np.uint64(shot), out[shot])


def _trajectory_uniforms(seed: int | None, shots: int, max_draws: int) -> np.ndarray:
    """Return the same ordered draws as spawning one default_rng per shot."""
    root = np.random.SeedSequence(seed)
    out = np.empty((shots, max_draws), dtype=np.float64)
    if (
        not numba_config.DISABLE_JIT
        and root.pool_size == 4
        and root.entropy < 1 << 128
        and shots <= 1 << 32
        and type(np.random.default_rng(root).bit_generator) is np.random.PCG64
    ):
        _fill_shots(root.pool, out, get_num_threads())
    else:
        # Wider entropy or spawn keys require more mixing rounds. Use NumPy
        # for those, for non-JIT execution and for other default generators.
        for row, child in zip(out, root.spawn(shots), strict=True):
            np.random.default_rng(child).random(out=row)
    return out.ravel()
