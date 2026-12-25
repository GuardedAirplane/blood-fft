"""Collective slab FFTs on an mpi4py intracommunicator."""
from math import prod

import numpy as np

from blood_fft import _length


def slab(length, ranks, rank):
    """Half-open interval for one balanced consecutive slab."""
    n, extra = divmod(length, ranks)
    start = rank * n + min(rank, extra)
    return slice(start, start + n + int(rank < extra))


def _transpose(comm, local, out, send, receive, b):
    """Exchange rectangular tiles with one peer at a time, including uneven slabs."""
    rank, ranks = comm.rank, comm.size
    for turn in range(ranks):
        peer = (turn - rank) % ranks  # An involution, so every pair meets in this turn.
        cols = slab(local.shape[1], ranks, peer)
        rows = slab(out.shape[1], ranks, peer)
        if peer == rank:
            out[:, rows] = local[:, cols].T
            continue
        source = local[:, cols]
        target = out[:, rows].T
        # The partner's source is our target and vice versa. Even an empty
        # send has a matching receive at the same (i, j) on the other side.
        for i in range(0, max(source.shape[0], target.shape[0]), b):
            for j in range(0, max(source.shape[1], target.shape[1]), b):
                a = source[i:i+b, j:j+b]
                z = target[i:i+b, j:j+b]
                tx = send[:a.size].reshape(a.shape)
                rx = receive[:z.size].reshape(z.shape)
                tx[:] = a
                comm.Sendrecv(tx, dest=peer, recvbuf=rx, source=peer)
                z[:] = rx


def _together(comm, operation):
    """Propagate local errors before anyone enters the next exchange."""
    try:
        result = operation()
        error = None
    except Exception as exc:
        error = str(exc)[:256] or type(exc).__name__
    errors = comm.allgather(error)
    if any(errors):
        raise ValueError(f"collective FFT failed: {errors}")
    return result


def fftn(fft, comm, local, shape, *, tile=128, inverse=False):
    """Transform a rank-local row slab. Return a new slab in the same layout."""
    if comm.Is_inter():
        raise ValueError("expected an intracommunicator")
    ranks, rank = comm.size, comm.rank

    def configuration():
        dims = tuple(_length(n) for n in shape)
        if not 2 <= len(dims) <= 64 or ranks > min(dims[0], prod(dims[1:])):
            raise ValueError("need a nonempty slab per rank on both sides")
        return dims, _length(tile, 32767), bool(inverse)

    config = _together(comm, configuration)
    if any(other != config for other in comm.allgather(config)):
        raise ValueError("inconsistent collective FFT parameters")
    dims, b, backward = config
    rows, cols = dims[0], prod(dims[1:])
    own = slab(rows, ranks, rank)
    other = slab(cols, ranks, rank)

    def prepare():
        x = np.array(local, dtype=np.complex128, order="C", copy=True)
        if x.shape != (own.stop - own.start, *dims[1:]):
            raise ValueError("wrong input slab shape")
        fft._rows(x, backward)
        for axis in range(1, x.ndim - 1):
            view = x.swapaxes(axis, -1)
            view[:] = fft.fft(view, inverse=backward)
        y = np.empty((other.stop - other.start, rows), np.complex128)
        capacity = min(b, (rows + ranks - 1) // ranks) * min(b, (cols + ranks - 1) // ranks)
        send = np.empty(capacity if ranks > 1 else 0, np.complex128)
        return x, y, send, np.empty_like(send)

    x, y, send, receive = _together(comm, prepare)
    channel = comm.Dup()
    try:
        flat = x.reshape(x.shape[0], cols)
        _transpose(channel, flat, y, send, receive, b)
        _together(channel, lambda: fft._rows(y, backward))
        _transpose(channel, y, flat, send, receive, b)
    finally:
        channel.Free()
    return x
