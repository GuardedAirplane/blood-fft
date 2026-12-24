"""Build an isolated downstream Blood package with a test-only adapter."""
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def consumer(folder, template_path, source_root=ROOT, precisions=(32, 64)):
    folder.mkdir(exist_ok=True)
    (folder / "workspace.blood").write_text(
        'Workspace { members: ["probe", "rfft"], toolchain: "0.0.22" }\n'
    )
    project = folder / "rfft"
    project.mkdir()
    for source in source_root.glob("*.blood"):
        if source.is_file() and source.name != "package.blood":
            shutil.copy(source, project)
    manifest = (source_root / "package.blood").read_text()
    (project / "package.blood").write_text(
        "\n".join(line for line in manifest.splitlines() if "toolchain:" not in line) + "\n"
    )
    probe = folder / "probe"
    probe.mkdir()
    (probe / "package.blood").write_text(
        'Package { name: "probe", entry: "probe.root", deps: [Dep { name: "rfft", caps: [.Scheduler] }], '
        'caps: [.Scheduler], ffi: Ffi { symbols: ["trial_*"] } }\n'
    )
    template = template_path.read_text()
    code = "namespace probe\n\npub fn root() -> u64 { 1 }\n"
    for bits, namespace in [("32", "rfft.single"), ("64", "rfft")]:
        if int(bits) not in precisions:
            continue
        source = template.replace("MODULE", namespace).replace("REAL", "f" + bits)
        source = source.replace("BITS", bits).replace("WIDEN", ".to_f64()" if bits == "32" else "")
        code += source
    (probe / "main.blood").write_text(code)


def build(folder, wasm=False):
    path = folder / ("probe.wasm" if wasm else "probe.dylib" if sys.platform == "darwin" else "probe.so")
    args = ["blood", "build", "probe.root", "--release", "--opt", "3", "--emit", "cdylib", "-o", str(path)]
    if wasm:
        args += ["--target", "wasm32-unknown-unknown", "--lto", "thin"]
    else:
        args += ["--lto", "full"]
    subprocess.run(args, cwd=folder, check=True)
    return path
