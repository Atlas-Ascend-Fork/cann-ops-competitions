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

def bit_plane_transform(x, direction="transpose", n=-1):
    """32-lane planes packed into four little-endian uint8 bytes."""
    n = _integer(n, "n")
    if direction not in ("transpose", "inverse"):
        raise ValueError("invalid direction")
    if direction == "transpose":
        _tensor(x, "x", 2)
        N, C = x.shape
        if n != -1 or not 1 <= N <= MAX_N or C not in (1, 4, 8, 16, 32):
            raise ValueError("invalid transpose shape or n")
        G = (N+31)//32
        y = np.zeros((G, 8*C, 4), dtype=np.uint8)
        # Chunked vectorization bounds temporary memory for maximum-size cases.
        for gs in range(0, G, 1024):
            ge = min(G, gs+1024)
            buf = np.zeros(((ge-gs)*32, C), dtype=np.uint8)
            valid = min(N, ge*32)-gs*32
            buf[:valid] = x[gs*32:gs*32+valid]
            bits = np.unpackbits(buf, axis=1, bitorder="little")
            planes = bits.reshape(ge-gs, 32, 8*C).transpose(0, 2, 1)
            y[gs:ge] = np.packbits(planes, axis=2, bitorder="little")
        return y
    _tensor(x, "x", 3)
    G, Q, four = x.shape
    if four != 4 or Q % 8 or Q//8 not in (1, 4, 8, 16, 32):
        raise ValueError("require [G,8*C,4]")
    if not 1 <= n <= MAX_N or G != (n+31)//32:
        raise ValueError("inverse requires n with G=ceil(n/32)")
    C = Q//8
    y = np.empty((n, C), dtype=np.uint8)
    for gs in range(0, G, 1024):
        ge = min(G, gs+1024)
        bits = np.unpackbits(x[gs:ge], axis=2, bitorder="little")
        rows = bits.transpose(0, 2, 1).reshape((ge-gs)*32, Q)
        packed = np.packbits(rows, axis=1, bitorder="little")
        valid = min(n, ge*32)-gs*32
        y[gs*32:gs*32+valid] = packed[:valid]
    return y

def impl(x, direction="transpose", n=-1):
    """CANNJudge input_desc + attr_desc entry point."""
    return bit_plane_transform(x, direction, n)
