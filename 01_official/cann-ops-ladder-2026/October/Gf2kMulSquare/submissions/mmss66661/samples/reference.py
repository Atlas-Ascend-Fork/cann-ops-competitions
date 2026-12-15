"""Exact NumPy CPU reference adapted from the supplied problem archive."""
import numpy as np

MAX_N = 1 << 20

def _tensor(x, name, rank):
    if not isinstance(x, np.ndarray) or x.dtype != np.uint8:
        raise TypeError(f"{name} must be a numpy uint8 array")
    if x.ndim != rank or not x.flags.c_contiguous:
        raise ValueError(f"{name}: expected rank {rank}, C-contiguous")
    return x

def _integer(v, name):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    return int(v)

def carryless(a, b):
    """Polynomial product over GF(2), with arbitrary precision integers."""
    z = 0
    while b:
        if b & 1:
            z ^= a
        a <<= 1
        b >>= 1
    return z

def reduce_poly(z, p):
    """Polynomial long division, NOT integer modulo."""
    if z < 0 or p <= 0:
        raise ValueError("require z >= 0 and p > 0")
    while z.bit_length() >= p.bit_length():
        z ^= p << (z.bit_length() - p.bit_length())
    return z

def gf2k_mul_square(a, b, k, operation="mul"):
    """Return c[N,k/8]. Byte j bit r is coefficient x**(8*j+r)."""
    k = _integer(k, "k")
    if k not in (8, 128) or operation not in ("mul", "square"):
        raise ValueError("invalid k or operation")
    _tensor(a, "a", 2); _tensor(b, "b", 2)
    if a.shape != b.shape or a.shape[1] != k // 8 or not 1 <= a.shape[0] <= MAX_N:
        raise ValueError("require matching [N,k/8], 1 <= N <= 2**20")
    w = k // 8
    p = {8: 0x11B, 128: (1 << 128) | 0x87}[k]
    c = np.empty_like(a)
    for i in range(a.shape[0]):
        u = int.from_bytes(a[i].tobytes(), "little")
        v = u if operation == "square" else int.from_bytes(b[i].tobytes(), "little")
        c[i] = np.frombuffer(reduce_poly(carryless(u, v), p).to_bytes(w, "little"), dtype=np.uint8)
    return c

def impl(a, b, k, operation="mul"):
    """CANNJudge input_desc + attr_desc entry point."""
    return gf2k_mul_square(a, b, k, operation)
