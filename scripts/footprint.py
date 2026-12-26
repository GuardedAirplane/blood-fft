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


def program(module, bits, kind, wasm=False):
    namespace = module + (".single" if bits == 32 else "")
    shapes = {"Plan": "1024", "PowerOfTwoPlan": "1024", "NdPlan": "[4, 1024]",
              "ParallelPlan": "[4, 1024], 2"}
    if kind in ("ComplexPlan", "RealPlan", "TrigPlan"):
        arg = ", .Dct2" if kind == "TrigPlan" else ""
        data = f"{namespace}.Complex {{ re: 0.0, im: 0.0 }}" if kind == "ComplexPlan" else f"0.0f{bits}"
        size = "packed_len" if kind == "RealPlan" else "input_len"
        field = ".re" if kind == "ComplexPlan" else ""
        return f"""namespace probe

pub fn main() -> u8 {{
    let p = {namespace}.{kind}.new(1024{arg}) ?? {{ return 1 }}
    let x = Vec.filled(p.{size}(), {data})
    x[1]{field} = 1.0
    p.in_place(mut x) ?? {{ return 2 }}
    p.in_place(mut x, .Inverse) ?? {{ return 3 }}
    if (x[1]{field} - 1.0).abs() < 0.00001 {{ 0 }} else {{ 4 }}
}}
"""
    if kind in shapes:
        setup = f"let p = {namespace}.{kind}.new({shapes[kind]}) ?? {{ return 1 }}"
        quarter = 256
    else:
        # Two residual primes keep both fused and general Bluestein eligible.
        quarter = 37 * 37
        setup = f"let request = {namespace}.Planner.row({4 * quarter}) ?? {{ return 1 }}\n"
        if kind == "Search":
            if wasm:
                # Blood 0.0.22 cannot link Clock.Live on wasm32-wasip1.
                # Exercise the deterministic fallback with an injected clock.
                setup += """let initial = request.choice()
provide { std.sys.Clock.Fixed } {
    let tried = fft.tune.search(mut request, .Measured) ?? { return 1 }
    if tried < 2 || request.choice() != initial { return 1 }
}
"""
            else:
                setup += "let _ = fft.tune.search(mut request, .Measured) ?? { return 1 }\n"
        setup += """let key = fft.CacheKey { machine: 1, build: 1 }
let bytes = request.save(key)
if !request.restore(key, bytes) { return 1 }
let p = request.plan() ?? { return 1 }"""
    # A unit impulse at offset one has value -i at a quarter of the row.
    body = f"""{setup}
let x = Vec.filled(p.len(), 0.0f{bits})
x[1] = 1.0
let z = Vec.filled(p.bins(), {namespace}.Complex {{ re: 0.0, im: 0.0 }})
p.forward(x, mut z) ?? {{ return 2 }}
if !((z[{quarter}].im + 1.0).abs() < 0.00001) {{ return 3 }}
p.inverse(z, mut x) ?? {{ return 4 }}
if (x[1] - 1.0).abs() < 0.00001 {{ 0 }} else {{ 5 }}"""
    if kind == "ParallelPlan":
        pool = "std.tasks.PoolTasks" if module == "rfft" else "fft.parallel.Pool"
        body = f"provide {{ {pool} }} {{\n" + textwrap.indent(body, "    ") + "\n}"
    clock = " needs { std.sys.Clock }" if kind == "Search" and not wasm else ""
    return f"namespace probe\n\npub fn main() -> u8{clock} {{\n" + textwrap.indent(body, "    ") + "\n}\n"


def measure(folder, source, bits, kind, args):
    module = workspace(folder, source, parallel=kind == "ParallelPlan", executable=True, tune=kind == "Search")
    for wasm in ([False, True] if args.wasm else [False]):
        (folder / "probe/main.blood").write_text(program(module, bits, kind, wasm))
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
        if label == "after" or (args.planner and (source / "fft/package.blood").exists()):
            cases += [(32, "PowerOfTwoPlan"), (64, "PowerOfTwoPlan")]
        if label == "after" and args.planner:
            cases += [(64, "Planner"), (64, "Search")]
        if args.transforms:
            # Historical baselines can predate one or more transform APIs.
            for name, module in (("ComplexPlan", "complex"), ("RealPlan", "spectrum"), ("TrigPlan", "trig")):
                if label == "after" or (source / "fft/real" / f"{module}.blood").is_file():
                    cases += [(b, name) for b in (32, 64)]
        for bits, kind in cases:
            measure(out / f"{label}-f{bits}-{kind}", source, bits, kind, args)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--transforms", action="store_true", help="include selected-axis clients")
    cli.add_argument("--planner", action="store_true", help="compare compact clients and include f64 planning")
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
