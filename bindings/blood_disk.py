"""Out-of-core complex128 matrix FFT. Requires a seekable local filesystem."""
from operator import index
import os
from pathlib import Path
import tempfile

import numpy as np

from blood_fft import _length


def _transfer(operation, data):
    # Unbuffered reads and writes may finish partway through a complex value.
    view = memoryview(data).cast("B")
    while view:
        done = operation(view)
        if not done:
            raise OSError("matrix transfer made no progress")
        view = view[done:]


def _pass(fft, source, target, rows, cols, block, line, inverse):
    # Read complete rows, transform together, then write each column as
    # one contiguous segment of the transposed file. Never map a whole file.
    height = min(line.size, block.size // cols)
    for first in range(0, rows, height):
        count = min(height, rows - first)
        tile = block[:count * cols].reshape(count, cols)
        _transfer(source.readinto, tile)
        fft._rows(tile, inverse)
        for j, column in enumerate(tile.T):
            line[:count] = column
            target.seek((j * rows + first) * 16)
            _transfer(target.write, line[:count])
    target.seek(0)


def fft2_file(fft, source, destination, shape, *, buffer_bytes, inverse=False):
    """Transform a raw matrix into a new file. Budget covers the two I/O buffers."""
    rows, cols = map(_length, shape)
    if rows * cols >= 1 << 59:
        raise ValueError("matrix exceeds signed file offsets")
    capacity = index(buffer_bytes) // 16
    if capacity < max(rows, cols) + 1:
        raise ValueError("budget needs at least one longest row and one extra complex value")
    # Reserve space for a contiguous copy of the tallest possible column.
    height = min(max(rows, cols), capacity // (min(rows, cols) + 1))
    # For very rectangular matrices the longest row takes priority.
    height = min(height, capacity - max(rows, cols))
    size = min(rows * cols, capacity - height, height * max(rows, cols))
    path = Path(destination)
    if os.path.lexists(path):
        raise FileExistsError(path)
    with open(source, "rb", buffering=0) as src:
        if os.fstat(src.fileno()).st_size != 16 * rows * cols:
            raise ValueError("wrong input file length")
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            block = np.empty(size, np.complex128)
            line = np.empty(height, np.complex128)
            stage = Path(directory) / "output"
            with (Path(directory) / "transpose").open("w+b", buffering=0) as middle, \
                    stage.open("wb", buffering=0) as dst:
                _pass(fft, src, middle, rows, cols, block, line, inverse)
                _pass(fft, middle, dst, cols, rows, block, line, inverse)
                os.fsync(dst.fileno())
            os.link(stage, path)  # Publish only a complete file, never replace another file.
