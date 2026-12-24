"""Check the README against a real Git dependency, including capability grants."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from consumer import ROOT


def examples():
    blocks = re.findall(r"```blood\n(.*?)\n```", (ROOT / "README.md").read_text(), re.S)
    if not blocks:
        raise ValueError("README has no examples")
    return "namespace probe\n\n" + "\n\n".join(blocks) + "\n"


def run(folder):
    repo = folder / "blood-rfft"
    app = folder / "probe"
    repo.mkdir()
    app.mkdir()
    env = dict(os.environ, BLOOD_PKG_CACHE=str(folder / "cache"), GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM="1", GIT_TERMINAL_PROMPT="0")

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True)

    def blood(*args):
        subprocess.run(["blood", *args], cwd=app, env=env, check=True)

    # Repository contents come from the working tree, including uncommitted edits.
    for source in ROOT.glob("*.blood"):
        if source.is_file():
            shutil.copy(source, repo)
    git("init", "-q", "-b", "main")
    git("add", ".")
    git("-c", "user.name=Local test", "-c", "user.email=test@example.invalid",
        "commit", "-qm", "Create an isolated dependency fixture for the README tests",
        "-m", "Expose the working package to the consumer through the Git resolver. "
              "The temporary repository has no remote and is discarded after the tests.")
    (app / "package.blood").write_text(
        'Package { name: "probe", version: "0.1.0", caps: [.Scheduler] }\n'
    )
    (app / "lib.blood").write_text(examples())
    blood("pkg", "add", repo.as_uri(), "--branch", "main", "--name", "rfft", "--caps", "Scheduler")
    blood("check")
    blood("test", "--release", "--frozen")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="rfft-examples-") as tmp:
        run(Path(tmp).resolve())
