"""Exercise README examples with serial and parallel Git installs."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from consumer import ROOT

URL = "https://git.godfreyhendrix.com/GodfreyHendrix/blood-fft.git"


def snapshot(repo, env):
    def git(*args):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True)

    repo.mkdir()
    shutil.copy(ROOT / "workspace.blood", repo)
    for member in ("fft", "parallel"):
        shutil.copytree(ROOT / member, repo / member, ignore=shutil.ignore_patterns(".blood"))
    git("init", "-q", "-b", "main")
    git("add", ".")
    git("-c", "user.name=Local test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "Create an isolated dependency fixture for the README tests",
        "-m", "Expose the working packages to the consumer through the Git resolver. "
              "The temporary repository has no remote and is discarded after the tests.")
    return repo.as_uri()


def run(folder, remote=False):
    env = dict(os.environ, BLOOD_PKG_CACHE=str(folder / "cache"), GIT_TERMINAL_PROMPT="0")
    url = URL
    if not remote:
        # The parallel package resolves fft through its sibling workspace.
        env.update(BLOOD_PKG_ALLOW_LOCAL="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        url = snapshot(folder / "blood-fft", env)
    readme = (ROOT / "README.md").read_text()
    blocks = re.findall(r"```blood\n(.*?)\n```", readme, re.S)
    for parallel in (False, True):
        app = folder / ("parallel" if parallel else "serial")
        app.mkdir()
        caps = ".Scheduler" if parallel else ""
        (app / "package.blood").write_text(
            f'Package {{ name: "probe", version: "0.1.0", caps: [{caps}] }}\n'
        )
        tests = [b for b in blocks if ("fft.parallel." in b) == parallel]
        if not tests:
            raise ValueError(f"No examples for {app.name}")
        (app / "lib.blood").write_text("namespace probe\n\n" + "\n\n".join(tests) + "\n")
        packages = [["--path", "fft", "--name", "fft"]]
        if parallel:
            packages.append(["--path", "parallel", "--name", "fft.parallel", "--caps", "Scheduler"])
        for flags in packages:
            args = ["blood", "pkg", "add", URL, "--branch", "main", *flags]
            if " ".join(args) not in readme.splitlines():
                raise ValueError("Git install command differs from README")
            args[3] = url
            subprocess.run(args, cwd=app, env=env, check=True)
        subprocess.run(["blood", "check"], cwd=app, env=env, check=True)
        subprocess.run(["blood", "test", "--release", "--frozen"], cwd=app, env=env, check=True)
        if remote:
            print(app.name, re.findall(r'commit: "(.*?)"', (app / "package.lock").read_text()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--remote", action="store_true", help="Use the private main branch instead of a local snapshot")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="fft-examples-") as tmp:
        run(Path(tmp).resolve(), args.remote)
