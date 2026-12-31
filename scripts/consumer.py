"""Build isolated downstream Blood packages, including historical rfft fixtures."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def native_profile():
    """Blood expression for probes compiled and run on the same host."""
    return "fft.host_profile(std.os.host_arch_raw())"


def workspace(folder, source_root, *, parallel=False, executable=False, tune=False, team=False):
    folder.mkdir(exist_ok=True)
    probe = folder / "probe"
    probe.mkdir()
    members = ['"probe"']
    deps = []
    if (source_root / "fft/package.blood").is_file():
        module = "fft.real"
        for name, on in [("fft", True), ("parallel", parallel), ("tune", tune), ("team", team)]:
            if not on:
                continue
            shutil.copytree(source_root / name, folder / name, ignore=shutil.ignore_patterns(".blood"))
            members.append(f'"{name}"')
        deps.append('Dep { name: "fft" }')
        if tune:
            deps.append('Dep { name: "fft.tune", caps: [.Clock] }')
        if parallel:
            deps.append('Dep { name: "fft.parallel", caps: [.Scheduler] }')
        if team:
            deps.append('Dep { name: "fft.team", caps: [.Scheduler], allow_ffi: true }')
    else:
        # Earlier archives are single-package rfft trees. Keep their original
        # namespace and grants, moving only the toolchain pin to the workspace.
        module = "rfft"
        project = folder / module
        project.mkdir()
        for source in source_root.glob("*.blood"):
            if source.name != "package.blood":
                shutil.copy(source, project)
        manifest = (source_root / "package.blood").read_text()
        (project / "package.blood").write_text(
            "\n".join(line for line in manifest.splitlines() if "toolchain:" not in line) + "\n"
        )
        members.append('"rfft"')
        parallel = ".Scheduler" in manifest
        caps = ", caps: [.Scheduler]" if parallel else ""
        deps.append('Dep { name: "rfft"' + caps + ' }')
    (folder / "workspace.blood").write_text(
        'Workspace { members: [' + ", ".join(members) + '], toolchain: "0.0.28" }\n'
    )
    entry = "main" if executable else "root"
    ffi = '' if executable else ', ffi: Ffi { symbols: ["trial_*"] }'
    caps = ", ".join(c for c, on in [(".Scheduler", parallel or team), (".Clock", tune)] if on)
    (probe / "package.blood").write_text(
        f'Package {{ name: "probe", entry: "probe.{entry}", deps: [{", ".join(deps)}], '
        f'caps: [{caps}]{ffi} }}\n'
    )
    return module


def consumer(folder, template_path, source_root=ROOT, precisions=(32, 64), *, parallel=False):
    module = workspace(folder, source_root, parallel=parallel)
    template = template_path.read_text()
    pool = "std.tasks.PoolTasks" if module == "rfft" else "fft.parallel.Pool"
    code = "namespace probe\n\npub fn root() -> u64 { 1 }\n"
    for bits in precisions:
        namespace = module + (".single" if bits == 32 else "")
        source = template.replace("MODULE", namespace).replace("POOL", pool).replace("REAL", f"f{bits}")
        code += source.replace("BITS", str(bits)).replace("WIDEN", ".to_f64()" if bits == 32 else "")
    (folder / "probe/main.blood").write_text(code)


def build(folder, wasm=False, *, cpu=None):
    path = folder / ("probe.wasm" if wasm else "probe.dylib" if sys.platform == "darwin" else "probe.so")
    args = ["blood", "build", "probe.root", "--release", "--opt", "3", "--emit", "cdylib", "-o", str(path)]
    if wasm:
        args += ["--target", "wasm32-unknown-unknown", "--lto", "thin"]
    else:
        args += ["--lto", "full"]
    env = dict(os.environ, BLOOD_CPU=cpu) if cpu else None
    subprocess.run(args, cwd=folder, check=True, env=env)
    return path


def wasm_pair(folder):
    simd = build(folder, wasm=True, cpu="-msimd128").rename(folder / "simd.wasm")
    return simd, build(folder, wasm=True, cpu="-mno-simd128")
