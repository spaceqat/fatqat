"""Reproduce NumPy's spawned PCG64 streams without a Python generator per shot."""

import numpy as np
from numba import config as numba_config
from numba import get_num_threads, njit, prange

# NumPy's SeedSequence (bit_generator.pyx) has already mixed four words
# and 12 ordered pairs. Resume at hash 16 to mix in just the shot index.
_MIX_MULT = 0x931E8875
_SPAWN_KEY = (0x43B0D7E5 * _MIX_MULT**16) & 0xFFFFFFFF
_STATE_MULT = 0x58F38DED
# PCG64 XSL RR 128/64 multiplier from NumPy's random/src/pcg64/pcg64.h.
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

    # Pair words in NumPy's little-endian order on every platform.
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
    # A parallel launch costs more than it saves for underfilled batches.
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
        # Read the simulator's thread mask here so Numba can cache the kernel.
        _fill_shots(root.pool, out, get_num_threads())
    else:
        # Wider entropy or spawn keys require more mixing rounds. Use NumPy
        # for those, for non-JIT execution and for other default generators.
        for row, child in zip(out, root.spawn(shots), strict=True):
            np.random.default_rng(child).random(out=row)
    return out.ravel()
