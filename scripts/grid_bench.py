"""Warm-plan f64 forward timings by grid and workspace count."""
from pathlib import Path
import argparse
import ctypes as c
import math
import random
import statistics
import tempfile

from consumer import ROOT, build, consumer


def measure(source, folder):
    consumer(folder, ROOT / 'bench/grid.blood.in', source, [64])
    manifest = folder / 'probe/package.blood'
    manifest.write_text(manifest.read_text().replace('caps: []', 'caps: [.Scheduler]'))
    lib = c.CDLL(str(build(folder)))
    lib.blood_thread_enter()
    run = lib.trial_grid
    run.argtypes = [c.c_void_p, c.c_size_t, c.c_uint32, c.c_uint32, c.POINTER(c.c_double), c.c_size_t]
    run.restype = c.c_double
    randomizer = random.Random(504)
    for shape in [(256, 256), (1000, 1000), (1024, 1024), (128, 128, 128)]:
        counts = [0, 1, 2, 4, 8]
        elapsed = {key: [] for key in counts}
        dims = (c.c_uint64 * len(shape))(*shape)
        loops = max(3, 4194304 // math.prod(shape))
        sums = set()
        for _ in range(5):
            randomizer.shuffle(counts)
            for workers in counts:
                checksum = c.c_double(float("nan"))
                t = run(dims, len(shape), workers, loops, c.byref(checksum), 1)
                assert t > 0 and math.isfinite(checksum.value), (shape, workers, t)
                sums.add(checksum.value)
                elapsed[workers].append(t / loops / 1e6)
        assert len(sums) == 1
        print(shape, {k or "serial": round(statistics.median(v), 3) for k, v in elapsed.items()}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source', default=ROOT, type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix='grid-') as tmp:
        measure(args.source, Path(tmp))
