"""Exercise README examples with serial and parallel Git installs."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from consumer import ROOT

URL = "https://github.com/GuardedAirplane/blood-fft.git"


def snapshot(repo, env):
    def git(*args):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True)

    repo.mkdir()
    shutil.copy(ROOT / "workspace.blood", repo)
    for member in ("fft", "parallel", "tune", "cache"):
        shutil.copytree(ROOT / member, repo / member, ignore=shutil.ignore_patterns(".blood"))
    git("init", "-q", "-b", "main")
    git("add", ".")
    git("-c", "user.name=Local test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "Create an isolated dependency fixture for the README tests",
        "-m", "Expose the working packages to the consumer through the Git resolver. "
              "The temporary repository has no remote and is discarded after the tests.")
    git("tag", "v0.1.0")
    return repo.as_uri()


def run(folder, remote=False, rev=None):
    env = dict(os.environ, BLOOD_PKG_CACHE=str(folder / "cache"), GIT_TERMINAL_PROMPT="0")
    url = URL
    if not remote and not rev:
        # The parallel package resolves fft through its sibling workspace.
        env.update(BLOOD_PKG_ALLOW_LOCAL="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        url = snapshot(folder / "blood-fft", env)
    readme = (ROOT / "README.md").read_text()
    if not remote or rev:
        readme += "\n" + (ROOT / "docs/transforms.md").read_text()
    blocks = re.findall(r"```blood\n(.*?)\n```", readme, re.S)
    grants = {"parallel": "Scheduler", "tune": "Clock", "cache": "Fs"}
    groups = {}
    for block in blocks:
        extras = tuple(name for name in grants if f"fft.{name}." in block)
        groups.setdefault(extras, []).append(block)
    for extras, tests in groups.items():
        app = folder / ("-".join(extras) or "serial")
        app.mkdir()
        caps = ", ".join("." + grants[name] for name in extras)
        (app / "package.blood").write_text(
            f'Package {{ name: "probe", version: "0.1.0", caps: [{caps}] }}\n'
        )
        (app / "lib.blood").write_text("namespace probe\n\n" + "\n\n".join(tests) + "\n")
        packages = [["--path", "fft", "--name", "fft"]]
        for name in extras:
            packages.append(["--path", name, "--name", f"fft.{name}", "--caps", grants[name]])
        for flags in packages:
            args = ["blood", "pkg", "add", URL, "--tag", "v0.1.0", *flags]
            if " ".join(args) not in readme.splitlines():
                raise ValueError("Git install command differs from README")
            args[3] = url
            if rev:
                args[4:6] = ["--rev", rev]
            subprocess.run(args, cwd=app, env=env, check=True)
        subprocess.run(["blood", "check"], cwd=app, env=env, check=True)
        subprocess.run(["blood", "test", "--release", "--frozen"], cwd=app, env=env, check=True)
        commits = re.findall(r'commit: "(.*?)"', (app / "package.lock").read_text())
        if len(commits) != len(packages) or len(set(commits)) != 1 or (rev and commits[0] != rev):
            raise ValueError(f"Unexpected lockfile revisions for {app.name}")
        print(app.name, commits, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--remote", action="store_true", help="Use the remote release tag instead of a local snapshot")
    cli.add_argument("--rev", help="Check a remote commit before tagging")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="fft-examples-") as tmp:
        run(Path(tmp).resolve(), args.remote, args.rev)
