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

def gf2_poly(a, b, t, mod_poly, m, mode="mul_reduce"):
    """Return full carryless product or polynomial remainder; all inputs mandatory."""
    m = _integer(m, "m")
    if m not in (8, 32, 64, 128, 256) or mode not in ("mul", "reduce", "mul_reduce"):
        raise ValueError("invalid m or mode")
    for name, x in (("a", a), ("b", b), ("t", t)):
        _tensor(x, name, 2)
    _tensor(mod_poly, "mod_poly", 1)
    w = m // 8; n = a.shape[0]
    if not 1 <= n <= MAX_N or a.shape != (n, w) or b.shape != (n, w) or t.shape != (n, 2*w):
        raise ValueError("invalid a/b/t shape")
    if mod_poly.shape != (w+1,) or int(mod_poly[-1]) != 1:
        raise ValueError("mod_poly must encode a monic degree-m polynomial")
    ow = 2*w if mode == "mul" else w
    if a.nbytes+b.nbytes+t.nbytes+mod_poly.nbytes > 2**31-1 or n*ow > 2**31-1:
        raise ValueError("tensor byte limit exceeded")
    p = int.from_bytes(mod_poly.tobytes(), "little")
    y = np.empty((n, ow), dtype=np.uint8)
    for i in range(n):
        if mode == "reduce":
            z = int.from_bytes(t[i].tobytes(), "little")
        else:
            u = int.from_bytes(a[i].tobytes(), "little")
            v = int.from_bytes(b[i].tobytes(), "little")
            z = carryless(u, v)
        if mode != "mul":
            z = reduce_poly(z, p)
        y[i] = np.frombuffer(z.to_bytes(ow, "little"), dtype=np.uint8)
    return y

def impl(a, b, t, mod_poly, m, mode="mul_reduce"):
    """CANNJudge input_desc + attr_desc entry point."""
    return gf2_poly(a, b, t, mod_poly, m, mode)
