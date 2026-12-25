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


def blood(out, source, name):
    folder = out / (name + "-workspace")
    workspace(folder, source, parallel=True)
    template = (HERE / "measure.blood.in").read_text()
    code = "namespace probe\n\npub fn root() -> u64 { 1 }\n"
    for bits in (32, 64):
        module = "fft.real.single" if bits == 32 else "fft.real"
        for kind, init in [
            ("row", "Plan.new(n)"), ("quarters", "Plan.new(n)"),
            ("grid", "NdPlan.new(shape)"), ("parallel", "ParallelPlan.new(shape, workers)"),
            ("batch", "ParallelPlan.batch(n, shape[0], workers)"),
        ]:
            suffix = "_parallel" if kind == "quarters" else ""
            code += (template.replace("KIND", kind).replace("BITS", str(bits))
                     .replace("REAL", f"f{bits}").replace("MODULE", module)
                     .replace("POOL", "fft.parallel.Pool")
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
    cli.add_argument("--baseline", type=Path, help="compatible previous fft source tree")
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
    blood(out, ROOT, "blood")
    if args.baseline:
        blood(out, args.baseline, "baseline")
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
