"""Dense definitions, independent of FFT reductions and of the inverse under test."""
import math
import numpy as np

KINDS = ("complex", "real", "dct1", "dct2", "dct3", "dct4", "dst1", "dst2", "dst3", "dst4", "hartley")
NORMS = ("backward", "forward", "ortho", "none")


def dual(kind):
    if kind[-1] in "23":
        return kind[:-1] + ("3" if kind[-1] == "2" else "2")
    return kind


def logical(kind, n):
    if kind in ("complex", "real", "hartley"):
        return n
    return 2 * (n + {"dct1": -1, "dst1": 1}.get(kind, 0))


def matrix(kind, n, inverse, norm):
    """Return a matrix indexed by output frequency, then input sample."""
    k, j = np.ogrid[:n, :n]
    if inverse:
        kind = dual(kind)
    length = logical(kind, n)
    ortho = norm == "ortho"
    if kind in ("complex", "real"):
        a = np.exp((2j if inverse else -2j) * np.pi * k * j / n)
    elif kind == "hartley":
        theta = 2 * np.pi * k * j / n
        a = np.cos(theta) + np.sin(theta)
    elif kind == "dct1":
        a = 2 * np.cos(np.pi * k * j / (n - 1))
        a[:, [0, -1]] *= math.sqrt(0.5) if ortho else 0.5
        if ortho:
            a[[0, -1], :] *= math.sqrt(0.5)
    elif kind == "dst1":
        a = 2 * np.sin(np.pi * (k + 1) * (j + 1) / (n + 1))
    else:
        sine = kind.startswith("dst")
        f = np.sin if sine else np.cos
        if kind.endswith("4"):
            a = 2 * f(np.pi * (k + 0.5) * (j + 0.5) / n)
        else:
            a = 2 * f(np.pi * (k + int(sine)) * (j + 0.5) / n)
            if ortho:
                a[-int(sine)] *= math.sqrt(0.5)
            elif kind.endswith("3"):
                a[-int(sine)] *= 0.5
            if kind.endswith("3"):
                a = a.T
    if ortho:
        return a / math.sqrt(length)
    return a / length if norm == ("backward" if inverse else "forward") else a


def direct(x, shape, axes, kind, inverse, norm):
    data = x
    for axis in (axes if inverse else reversed(axes)):
        n = shape[axis]
        values = np.moveaxis(data, axis, -1)
        if kind == "real" and axis == axes[-1] and inverse:
            reflected = values[..., 1:(n + 1) // 2][..., ::-1].conj()
            values = np.concatenate([values, reflected], axis=-1)
        result = values @ matrix(kind, n, inverse, norm).T
        if kind == "real" and axis == axes[-1]:
            result = result.real if inverse else result[..., :n // 2 + 1]
        data = np.moveaxis(result, -1, axis)
    return data


def cases():
    rng = np.random.default_rng(40703)
    rows = [((n,), (0,)) for n in (1, 2, 3, 4, 5, 7, 8, 11, 16, 28, 32, 37, 64)]
    grids = [((2, 3, 5), (2, 0)), ((3, 2, 4), (0, 2)), ((2, 5, 3), (1,))]
    for bits in (32, 64):
        for kid, kind in enumerate(KINDS):
            for shape, axes in rows + grids:
                if kind == "dct1" and any(shape[a] == 1 for a in axes):
                    continue
                for inv in (False, True):
                    size = list(shape)
                    if inv and kind == "real":
                        size[axes[-1]] = shape[axes[-1]] // 2 + 1
                    x = rng.normal(size=size)
                    if kind == "complex" or (inv and kind == "real"):
                        x = x + 1j * rng.normal(size=size)
                    if inv and kind == "real" and len(axes) == 1:
                        z = np.moveaxis(x, axes[-1], -1)
                        z[..., 0] = z[..., 0].real
                        if shape[axes[-1]] % 2 == 0:
                            z[..., -1] = z[..., -1].real
                    real, cmplx = (np.float32, np.complex64) if bits == 32 else (np.float64, np.complex128)
                    x = x.astype(cmplx if np.iscomplexobj(x) else real)
                    for mid, norm in enumerate(NORMS):
                        y = direct(x, shape, axes, kind, inv, norm)
                        for inplace in (0, 1):
                            cfg = (0, kid, mid, inplace, len(shape), *shape, *axes)
                            yield cfg, bits, "inverse" if inv else "forward", x, y

        # A unit impulse plus a constant has a closed form even at the
        # large Rader prime. Adding each half-ulp to 1 serially loses all of it.
        n = 65537
        small = (1 - 1j) * 2.0 ** (-24 if bits == 32 else -53)
        x = np.full(n, small, dtype=np.complex64 if bits == 32 else np.complex128)
        x[0] = 1 - 1j
        y = np.full(n, (1 - 1j) - small)
        y[0] = (1 - 1j) + (n - 1) * small
        cfg = (0, KINDS.index("complex"), NORMS.index("backward"), 0, 1, n, 0)
        yield cfg, bits, "forward", x, y
        yield cfg, bits, "inverse", x, y / n
