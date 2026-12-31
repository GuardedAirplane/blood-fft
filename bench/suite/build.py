"""Build isolated native probes outside the source tree."""
import argparse
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from bench import ROOT, rust
from consumer import workspace, build


def teamed(template, bits):
    """Run a trial's timed body on a team that stays open for all its samples."""
    layer = "OnSingle" if bits == 32 else "On"
    head = "    provide { POOL } {\n"
    tail = "            times[k] = std.perf.now_ns() - start\n        }\n    }\n"
    if template.count(head) != 1 or template.count(tail) != 1:
        raise ValueError("update the team wrapper for measure.blood.in")
    return (template.replace(head, head + "        let done = fft.team.run(workers) { lent =>\n"
                                          f"        provide {{ fft.team.{layer}(lent) }} {{\n")
            .replace(tail, tail.removesuffix("    }\n") + "        1u32\n        } }\n"
                           "        if done == 0 { return 0 }\n    }\n"))


def adaptive(template, kind, module, bits, hot=False):
    if kind == "batch":
        workload = "batch(n, shape[0], workers"
    elif kind in ("grid", "parallel"):
        workload = "grid(shape, workers"
    else:
        workload = "row(n, workers"
    if hot and not workload.startswith("row"):
        workload += ", fft.default_profile(), true"
    planner = f"{module}.Planner.{workload}) ?? {{ return 0 }}"
    parallel = kind in ("quarters", "parallel", "batch")
    tune = "fft.tune.single" if bits == 32 else "fft.tune"
    search = tune + (".search_parallel" if parallel else ".search")
    method = "parallel" if parallel else "plan" if kind == "row" else "serial"
    # A cache hit rebuilds tables. Produce a valid record before starting the timer.
    setup = f"""let key = fft.CacheKey {{ machine: 1, build: 1 }}
        let data: Vec<u8> = []
        if cfg[5] == 3 {{
            let old = {planner}
            let _ = {search}(mut old, .Measured) ?? {{ return 0 }}
            data = old.save(key)
        }}
        let begin = std.perf.now_ns()
        let p = {planner}
        if cfg[5] == 3 {{
            if !p.restore(key, data) {{ return 0 }}
        }} else if cfg[5] > 0 {{
            let mode: fft.tune.Mode = if cfg[5] == 1 {{ .Measured }} else {{ .Exhaustive }}
            let _ = {search}(mut p, mode) ?? {{ return 0 }}
        }}"""
    return (template.replace("let begin = std.perf.now_ns()", setup)
            .replace("CONSTRUCT", f"p.{method}() ?? {{ return 0 }}")
            .replace("POOL", "POOL, std.sys.Clock.Live"))


def blood(out, source, name, planner=False):
    folder = out / (name + "-workspace")
    adaptive_build = planner and name in ("blood", "team")
    team = name == "team"
    workspace(folder, source, parallel=not team, tune=adaptive_build, team=team)
    pool = "std.tasks.PoolTasks, fft.team.Gang" if team else "fft.parallel.Pool"
    measure = (HERE / "measure.blood.in").read_text()
    code = "namespace probe\n\npub fn root() -> u64 { 1 }\n"
    for bits in (32, 64):
        module = "fft.real.single" if bits == 32 else "fft.real"
        template = teamed(measure, bits) if team else measure
        plans = [
            ("row", "Plan.new(n)"), ("quarters", "Plan.new(n)"),
            ("grid", "NdPlan.new(shape)"), ("parallel", "ParallelPlan.new(shape, workers)"),
            ("batch", "ParallelPlan.batch(n, shape[0], workers)"),
        ]
        if planner:
            plans.append(("power", "PowerOfTwoPlan.new(n)"))
        for kind, init in plans:
            trial = template
            if adaptive_build and kind != "power":
                trial = adaptive(template, kind, module, bits, team)
                if kind == "row":
                    code += (template.replace("KIND", "direct").replace("BITS", str(bits))
                             .replace("REAL", f"f{bits}").replace("MODULE", module)
                             .replace("POOL", pool)
                             .replace("CONSTRUCT", f"{module}.Plan.new(n) ?? {{ return 0 }}")
                             .replace("FORWARD", "forward").replace("INVERSE", "inverse"))
            suffix = "_parallel" if kind == "quarters" and not adaptive_build else ""
            code += (trial.replace("KIND", kind).replace("BITS", str(bits))
                     .replace("REAL", f"f{bits}").replace("MODULE", module)
                     .replace("POOL", pool)
                     .replace("CONSTRUCT", f"{module}.{init} ?? {{ return 0 }}")
                     .replace("FORWARD", "forward" + suffix).replace("INVERSE", "inverse" + suffix))
    (folder / "probe/main.blood").write_text(code)
    shutil.copyfile(build(folder), out / (name + ".so"))


def native(out, name, flags):
    for bits in (32, 64):
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-shared", *COMMON,
                        "-DUSE_" + name.upper(), f"-DBITS={bits}", HERE / "native.cpp",
                        *flags, "-o", out / f"{name}{bits}.so"], check=True)


COMMON = ["-O3", "-fPIC", "-mcpu=native" if platform.machine() in ("arm64", "aarch64")
          else "-march=native", "-pthread"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, help="new output directory")
    cli.add_argument("--planner", action="store_true", help="use Instant and include offline search probes")
    cli.add_argument("--baseline", type=Path, help="compatible previous fft source tree")
    cli.add_argument("--team", action="store_true", help="also time this checkout on fft.team as its own backend")
    # Vendor compatibility APIs can have identical library and symbol names.
    fft = cli.add_mutually_exclusive_group()
    fft.add_argument("--fftw", type=Path, help="prefix, or /usr for system FFTW with threads")
    fft.add_argument("--armpl", type=Path, help="ArmPL LP64 OpenMP prefix")
    fft.add_argument("--aocl", type=Path, help="AOCL-FFTW prefix with threads")
    fft.add_argument("--fftz", type=Path, help="AOCL-FFTZ prefix with FFTW wrappers")
    cli.add_argument("--cmsis", type=Path, help="CMSIS-DSP host prefix (NEON on arm64)")
    cli.add_argument("--mkl", type=Path, help="oneAPI MKL prefix")
    cli.add_argument("--pffft", type=Path, help="PFFFT source tree")
    cli.add_argument("--pocket", type=Path, help="PocketFFT C++ header directory")
    cli.add_argument("--vdsp", action="store_true", help="Apple Accelerate")
    args = cli.parse_args()
    out = args.out.resolve()
    out.mkdir()
    blood(out, ROOT, "blood", args.planner)
    if args.baseline:
        blood(out, args.baseline, "baseline", args.planner)
    if args.team:
        blood(out, ROOT, "team", args.planner)
    shutil.copyfile(rust(out), out / "rust.so")
    for name in ("fftw", "aocl", "fftz", "armpl"):
        prefix = getattr(args, name)
        if not prefix:
            continue
        lib = prefix.resolve() / "lib"
        if name == "armpl":
            links = ["-larmpl_lp64_mp"]
        elif name == "fftz":
            links = ["-lfftw3", "-laocl_fftz"]
        else:
            links = ["-lfftw3_threads", "-lfftw3", "-lfftw3f_threads", "-lfftw3f"]
        # A missing vendor library must never quietly select system FFTW.
        if name != "fftw":
            for link in links:
                if not any((lib / f"lib{link[2:]}.{ext}").is_file() for ext in ("a", "so", "dylib")):
                    cli.error(f"missing {link} in {lib}")
            if not (prefix / "include/fftw3.h").is_file():
                cli.error(f"missing vendor header under {prefix}")
        native(out, name, [f"-I{prefix}/include", f"-L{lib}", f"-Wl,-rpath,{lib}", *links])
    if args.cmsis:
        flags = ["-D__GNUC_PYTHON__", "-DDISABLEFLOAT16"]
        if platform.machine() in ("arm64", "aarch64"):
            flags.append("-DARM_MATH_NEON")
        native(out, "cmsis", [f"-I{args.cmsis}/include/CMSIS-DSP", *flags,
                              args.cmsis / "lib/libCMSISDSP.a"])
    if args.pocket:
        native(out, "pocket", [f"-I{args.pocket}", "-DPOCKETFFT_CACHE_SIZE=8"])
    if args.pffft:
        include = f"-I{args.pffft}/include/pffft"
        objects = []
        for stem in ("pffft", "pffft_double", "pffft_common"):
            obj = out / (stem + ".o")
            subprocess.run([os.environ.get("CC", "cc"), *COMMON, include, "-c",
                            args.pffft / "src" / (stem + ".c"), "-o", obj], check=True)
            objects.append(obj)
        native(out, "pffft", [include, *objects])
    if args.mkl:
        lib = args.mkl.resolve() / "lib"
        omp = args.mkl.resolve().parent.parent / "compiler/latest/lib"
        native(out, "mkl", [f"-I{args.mkl}/include", f"-L{lib}", f"-L{omp}",
                            f"-Wl,-rpath,{lib}:{omp.resolve()}", "-Wl,--no-as-needed",
                            "-lmkl_intel_lp64", "-lmkl_intel_thread", "-lmkl_core", "-liomp5"])
    if args.vdsp:
        native(out, "vdsp", ["-framework", "Accelerate"])


if __name__ == "__main__":
    main()
