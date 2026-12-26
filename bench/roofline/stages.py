"""Measure the real library's private radix-four loops in an isolated build."""
import argparse
import ctypes as c
import hashlib
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from consumer import ROOT, workspace


def compile_probe(folder):
    folder.mkdir(parents=True)
    workspace(folder, ROOT)
    body = "namespace probe\npub fn root() -> u64 { 1 }\n"
    for bits in (32, 64):
        single = bits == 32
        module = "fft.real.single" if single else "fft.real"
        path = folder / "fft/real" / ("single" if single else ".") / "lib.blood"
        wide = (HERE / "wide.blood.in").read_text().rstrip() if single else "assert !wide"
        with path.open("a") as lib:
            lib.write((HERE / "join.blood.in").read_text().replace("WIDE", wide))
        body += f"""
@export("trial_join_{bits}")
pub fn trial_join_{bits}(span: u64, loops: u64, wide: u64, mut time: [u64]) -> u32 {{
    {module}.panel(span, loops, wide > 0, mut time)
    1
}}
"""
    (folder / "probe/main.blood").write_text(body)
    binary = folder / "stage.so"
    subprocess.run(["blood", "build", "probe.root", "--release", "--opt", "3", "--lto", "full",
                    "--emit", "cdylib", "--symbols", "-o", binary], cwd=folder, check=True)
    print("SHA256", hashlib.sha256(binary.read_bytes()).hexdigest(), file=sys.stderr)
    lib = c.CDLL(str(binary))
    lib.blood_thread_enter()
    return lib


def measure(lib, bits, lanes):
    fn = getattr(lib, f"trial_join_{bits}")
    fn.argtypes = [c.c_uint64] * 3 + [c.POINTER(c.c_uint64), c.c_size_t]
    fn.restype = c.c_uint32
    width = lanes * bits // 8
    for span in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 16384):
        loops = 4194304 // span
        samples = []
        for rep in range(10):
            elapsed = c.c_uint64()
            start = time.monotonic_ns()
            cpu = time.thread_time_ns()
            status = fn(span, loops, lanes == 8, c.byref(elapsed), 1)
            cpu = time.thread_time_ns() - cpu
            wall = time.monotonic_ns() - start
            if status != 1 or not elapsed.value or lib.blood_last_trap_code():
                raise RuntimeError((bits, lanes, span, rep, status))
            if rep:
                samples.append((elapsed.value / (loops * span), cpu / wall))
        ns = statistics.median(t for t, _ in samples)
        cpu_fraction = statistics.median(f for _, f in samples)
        print(bits, lanes, span, 14 * width * span / 1024, f"{ns:.3f}",
              f"{34 * lanes / ns:.2f}", f"{22 * width / ns:.1f}", f"{cpu_fraction:.3f}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="New workspace outside the source tree")
    args = cli.parse_args()
    dest = args.folder.resolve()
    if dest == ROOT or ROOT in dest.parents:
        cli.error("Use a new directory outside the checkout")
    probe = compile_probe(dest)
    print("bits lanes span KiB ns/iteration GFLOP/s GB/s CPU/wall")
    measure(probe, 32, 4)
    measure(probe, 64, 4)
    if platform.machine().lower() in ("x86_64", "amd64"):
        measure(probe, 32, 8)
