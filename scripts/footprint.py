"""Measure stripped release executables. The probes have no FFI or benchmark harness."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap

from consumer import ROOT, workspace

WASI = """
import { WASI } from 'node:wasi'
import { readFileSync } from 'node:fs'
const wasi = new WASI({ version: 'preview1' })
const module = new WebAssembly.Module(readFileSync(process.argv[1]))
process.exitCode = wasi.start(new WebAssembly.Instance(module, wasi.getImportObject()))
"""


def program(module, bits, kind):
    namespace = module + (".single" if bits == 32 else "")
    shape = {"Plan": "1024", "PowerOfTwoPlan": "1024", "NdPlan": "[4, 1024]",
             "ParallelPlan": "[4, 1024], 2"}[kind]
    # The unit impulse at (0, 1) has value -i at (0, 256) in either rank.
    body = f"""let p = {namespace}.{kind}.new({shape}) ?? {{ return 1 }}
let x = Vec.filled(p.len(), 0.0f{bits})
x[1] = 1.0
let z = Vec.filled(p.bins(), {namespace}.Complex {{ re: 0.0, im: 0.0 }})
p.forward(x, mut z) ?? {{ return 2 }}
if !((z[256].im + 1.0).abs() < 0.00001) {{ return 3 }}
p.inverse(z, mut x) ?? {{ return 4 }}
if (x[1] - 1.0).abs() < 0.00001 {{ 0 }} else {{ 5 }}"""
    if kind == "ParallelPlan":
        pool = "std.tasks.PoolTasks" if module == "rfft" else "fft.parallel.Pool"
        body = f"provide {{ {pool} }} {{\n" + textwrap.indent(body, "    ") + "\n}"
    return "namespace probe\n\npub fn main() -> u8 {\n" + textwrap.indent(body, "    ") + "\n}\n"


def measure(folder, source, bits, kind, args):
    module = workspace(folder, source, parallel=kind == "ParallelPlan", executable=True)
    (folder / "probe/main.blood").write_text(program(module, bits, kind))
    for wasm in ([False, True] if args.wasm else [False]):
        output = folder / ("app.wasm" if wasm else "app")
        flags = ["blood", "build", "probe.main", "--release", "--opt", args.opt]
        flags += ["--target", "wasm32-wasip1", "--lto", "thin"] if wasm else ["--lto", "full"]
        subprocess.run([*flags, "-o", output], cwd=folder, check=True)
        if sys.platform == "darwin" and not wasm:
            subprocess.run(["strip", "-x", output], check=True)
            # Stripping invalidates the linker signature required on Apple silicon.
            subprocess.run(["codesign", "--force", "--sign", "-", output], check=True)
        else:
            subprocess.run(["llvm-strip", "--strip-all", output], check=True)
        cmd = ["node", "--input-type=module", "-e", WASI, output] if wasm else [output]
        subprocess.run(cmd, check=True)
        print(folder.name, output.name, output.stat().st_size, "bytes", flush=True)
        if args.symbols:
            subprocess.run([*flags, "--symbols", "-o", str(output) + ".symbols"], cwd=folder, check=True)


def run(out, args):
    for label, source in [("before", args.before), ("after", ROOT)]:
        if source is None:
            continue
        cases = [(32, "Plan"), (64, "Plan"), (64, "NdPlan"), (64, "ParallelPlan")]
        if label == "after":
            cases += [(32, "PowerOfTwoPlan"), (64, "PowerOfTwoPlan")]
        for bits, kind in cases:
            measure(out / f"{label}-f{bits}-{kind}", source, bits, kind, args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--before", type=Path, help="Extracted rfft revision with parallel grids")
    cli.add_argument("--opt", choices=["3", "z"], default="3", help="Optimize for speed (3) or size (z)")
    cli.add_argument("--wasm", action="store_true", help="Also run WASI executables with Node")
    cli.add_argument("--out", type=Path, help="Keep workspaces and binaries in a new directory")
    cli.add_argument("--symbols", action="store_true", help="Also build unmeasured copies for inspection")
    args = cli.parse_args()
    if args.out:
        args.out.mkdir()
        run(args.out.resolve(), args)
    else:
        with tempfile.TemporaryDirectory(prefix="fft-size-") as tmp:
            run(Path(tmp).resolve(), args)
