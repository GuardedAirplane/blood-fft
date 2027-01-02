"""Exercise the README and guides with isolated Git installs."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from consumer import ROOT

URL = "https://github.com/GuardedAirplane/blood-fft.git"
TAG = "v0.4.3"


def snapshot(repo, env):
    def git(*args):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True)

    repo.mkdir()
    shutil.copy(ROOT / "workspace.blood", repo)
    for member in ("fft", "parallel", "team", "tune", "cache", "precision", "wide", "dsp", "gpu", "special", "bridge"):
        shutil.copytree(ROOT / member, repo / member, ignore=shutil.ignore_patterns(".blood", "deps"))
    git("init", "-q", "-b", "main")
    git("add", ".")
    git("-c", "user.name=Local test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "Create an isolated dependency fixture for the README tests",
        "-m", "Expose the working packages to the consumer through the Git resolver. "
              "The temporary repository has no remote and is discarded after the tests.")
    git("tag", TAG)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, env=env, text=True).strip()
    return repo.as_uri(), commit


def run(folder, remote=False, rev=None, wide=False, gpu=False, device=None):
    env = dict(os.environ, BLOOD_PKG_CACHE=str(folder / "cache"), GIT_TERMINAL_PROMPT="0")
    url = URL
    expected = rev
    if not remote and not rev:
        # The parallel package resolves fft through its sibling workspace.
        env.update(BLOOD_PKG_ALLOW_LOCAL="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        url, expected = snapshot(folder / "blood-fft", env)
    guides = ["README.md", "docs/real-plans.md", "docs/transforms.md", "docs/precision.md",
              "docs/streaming.md", "docs/special.md", "docs/bindings.md", "docs/gpu.md"]
    readme = "\n".join((ROOT / path).read_text() for path in guides)
    blocks = re.findall(r"```blood( development)?\n(.*?)\n```", readme, re.S)
    grants = {"parallel": "Scheduler", "team": "Scheduler", "tune": "Clock", "cache": "Fs", "precision": None, "wide": None,
              "dsp": None, "special": None, "bridge": None, "gpu": None}
    groups = {}
    for development, block in blocks:
        if development and remote and not rev:
            continue  # The published tag predates these APIs.
        extras = tuple(name for name in grants if f"fft.{name}." in block)
        if ("wide" in extras and not wide) or ("gpu" in extras and not gpu and device is None):
            continue
        groups.setdefault(extras, []).append(block)
    for extras, tests in groups.items():
        app = folder / ("-".join(extras) or "serial")
        app.mkdir()
        caps = ", ".join("." + grants[name] for name in extras if grants[name])
        # Only the application may provide an extern service such as Gang.
        ffi = ", ffi: Ffi { symbols: [] }" if "team" in extras else ""
        (app / "package.blood").write_text(
            f'Package {{ name: "probe", version: "0.1.0", caps: [{caps}]{ffi} }}\n'
        )
        if "gpu" in extras and device is not None:
            tests.append((ROOT / "scripts/device.blood.in").read_text().replace("DEVICE", str(device)))
        (app / "lib.blood").write_text("namespace probe\n\n" + "\n\n".join(tests) + "\n")
        packages = [] if "wide" in extras else [["--path", "fft", "--name", "fft"]]
        for name in extras:
            flags = ["--path", name, "--name", f"fft.{name}"]
            if grants[name]:
                flags += ["--caps", grants[name]]
            if name in ("wide", "gpu", "bridge", "team"):
                flags.append("--allow-ffi")
            if name == "bridge":
                for export in ("abi", "czt", "irfft", "nufft", "rfft", "rows", "version"):
                    flags += ["--allow-callback", "bfft_" + export]
            packages.append(flags)
        for flags in packages:
            args = ["blood", "pkg", "add", URL, "--tag", TAG, *flags]
            if " ".join(args) not in readme.splitlines():
                raise ValueError(f"Missing documented install for {flags[1]} at {TAG}")
            args[3] = url
            if rev:
                args[4:6] = ["--rev", rev]
            subprocess.run(args, cwd=app, env=env, check=True)
        subprocess.run(["blood", "check"], cwd=app, env=env, check=True)
        subprocess.run(["blood", "test", "--release", "--frozen"], cwd=app, env=env, check=True)
        if "gpu" in extras:
            subprocess.run(["blood", "test", "--ubsan", "--frozen"], cwd=app, env=env, check=True)
        commits = re.findall(r'commit: "(.*?)"', (app / "package.lock").read_text())
        if len(commits) != len(packages) or len(set(commits)) != 1 or (expected and commits[0] != expected):
            raise ValueError(f"Unexpected lockfile revisions for {app.name}")
        expected = commits[0]
        print(app.name, commits, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--remote", action="store_true", help="Use the remote release tag instead of a local snapshot")
    cli.add_argument("--rev", help="Check a remote commit before tagging")
    cli.add_argument("--wide", action="store_true", help="Also test the MPFR Git dependency (system headers and libraries)")
    cli.add_argument("--gpu", action="store_true", help="Also test the OpenCL dependency (headers and loader)")
    cli.add_argument("--device", type=int, help="Also require and validate this OpenCL GPU ordinal")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="fft-examples-") as tmp:
        run(Path(tmp).resolve(), args.remote, args.rev, args.wide, args.gpu, args.device)
