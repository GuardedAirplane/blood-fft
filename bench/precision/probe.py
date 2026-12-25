"""Build a native probe in a fresh downstream workspace."""
import ctypes as ct
import platform
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parents[1] / "scripts"))
from consumer import ROOT, build, workspace

STORAGE = dict(half="f16", bf="fft.precision.BFloat16", e4="fft.precision.fp8.E4M3FN",
               e5="fft.precision.fp8.E5M2")
COMPLEX = dict(q15="i16", q31="i32", arithmetic="f16", dd="fft.precision.Double")
CPU = {"x86_64": "Avx2", "arm64": "Neon", "aarch64": "Neon"}.get(platform.machine(), "Portable")
SLICE = [ct.c_void_p, ct.c_size_t]


def template(name, **fields):
    code = (HERE / (name + ".blood.in")).read_text()
    for key, value in fields.items():
        code = code.replace(key, value)
    return "\n" + code


def compile_probe(folder):
    workspace(folder, ROOT)
    shutil.copytree(ROOT / "precision", folder / "precision")
    for path, marker, value in [
        ("workspace.blood", '"probe"', '"probe", "precision"'),
        ("probe/package.blood", "deps: [", 'deps: [Dep { name: "fft.precision" }, '),
    ]:
        p = folder / path
        p.write_text(p.read_text().replace(marker, value))
    code = "namespace probe\n\npub fn root() -> u64 { 1 }\n"
    for name, kind in STORAGE.items():
        code += template("cast", NAME=name, INPUT=kind, RAW="u8" if name in ("e4", "e5") else "u16",
                         BITS="to_bits()" if name == "half" else "bits")
        for output, suffix in [("f32", ""), (kind, "_packed")]:
            code += template("mixed", NAME=name+suffix, INPUT=kind, OUTPUT=output, CPU=CPU)
    for name, kind in COMPLEX.items():
        if name == "dd":
            load = "fft.precision.Double { hi: x[4*i+J], lo: x[4*i+J+1] }"
            store = "y[4*i] = buf[i].re.hi; y[4*i+1] = buf[i].re.lo; y[4*i+2] = buf[i].im.hi; y[4*i+3] = buf[i].im.lo"
            zero = "fft.precision.Double { hi: 0.0 }"
        else:
            load = f"x[2*i+J].to_{kind}()"
            store = "y[2*i] = buf[i].re.to_f64(); y[2*i+1] = buf[i].im.to_f64()"
            zero = "0.0f32.to_f16()" if kind == "f16" else "0" + kind
        code += template("complex", NAME=name, PLAN={"dd": "DoublePlan", "arithmetic": "HalfPlan"}.get(name, "FixedPlan"),
                         METHOD=name if name.startswith("q") else "in_place", ZERO=zero,
                         LOAD_RE=load.replace("J", "0"), LOAD_IM=load.replace("J", "2" if name == "dd" else "1"),
                         STORE=store)
    (folder / "probe/main.blood").write_text(code)
    shutil.copyfile(build(folder), folder / "blood.so")


def load(folder):
    lib = ct.CDLL(str(folder / "blood.so"))
    lib.blood_thread_enter()
    return lib


def slices(*arrays):
    return [arg for a in arrays for arg in (a.ctypes.data, a.size)]


def execute(lib, name, n, inverse, x, count=1):
    cfg = np.array([n, inverse, count], dtype=np.uint64)
    info = np.zeros(3, np.uint64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    length = x.size if name in COMPLEX else n if inverse else 2*(n//2+1)
    y = np.full(length, np.nan)
    fn = getattr(lib, "trial_" + name)
    fn.argtypes = SLICE * 4
    if fn(*slices(cfg, x, y, info)) != 1 or info[2]:
        raise ValueError((name, n, inverse, lib.blood_last_trap_code(), info))
    return y, int(info[0]) / count, int(info[1])


if __name__ == "__main__":
    compile_probe(Path(sys.argv[1]).resolve())
