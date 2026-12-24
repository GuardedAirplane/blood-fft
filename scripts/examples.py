"""Run every Blood example in the README as a downstream package."""
from pathlib import Path
import re
import subprocess
import tempfile

from consumer import ROOT, consumer


def examples():
    blocks = re.findall(r"```blood\n(.*?)\n```", (ROOT / "README.md").read_text(), re.S)
    if not blocks:
        raise ValueError("README has no examples")
    return "namespace probe\n\n" + "\n\n".join(blocks) + "\n"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="rfft-examples-") as tmp:
        folder = Path(tmp)
        consumer(folder, ROOT / "scripts/probe.blood.in")
        probe = folder / "probe"
        (probe / "package.blood").write_text(
            'Package { name: "probe", deps: [Dep { name: "rfft" }], caps: [], test_caps: [.Scheduler] }\n'
        )
        (probe / "main.blood").write_text(examples())
        subprocess.run(["blood", "test", "--release", "-k", "probe."], cwd=folder, check=True)
