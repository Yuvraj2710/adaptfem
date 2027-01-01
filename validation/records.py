"""Results files that say how they were produced."""

import json
import os
import platform
import re
import subprocess
from importlib.metadata import version
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "results"
ORIGIN = "seed", "versions", "hardware"


def write(name, seed, data, packages=("numpy", "scipy")):
    """Write data to results/name.json with the seed, the library versions and the hardware.

    The seed is None for results without random numbers.
    """
    versions = {"python": platform.python_version()} | {p: version(p) for p in packages}
    record = {"seed": seed, "versions": versions, "hardware": hardware(), "data": data}
    # A list of numbers stays on one line, because a mesh has thousands of them.
    lists = re.compile(r"\[([^][{}]*)\]")
    text = lists.sub(lambda m: f"[{' '.join(m[1].split())}]", json.dumps(record, indent=2))
    (FOLDER / f"{name}.json").write_text(text + "\n")


def read(name):
    """Read results/name.json, and reject it if it does not say how it was produced."""
    record = json.loads((FOLDER / f"{name}.json").read_text())
    missing = [key for key in ORIGIN if key not in record]
    if missing:
        raise ValueError(f"{name}.json does not record its {' and '.join(missing)}")
    return record


def hardware():
    """The computer, without its name or that of its user, because the results are public."""
    return {
        "processor": processor(),
        "cores": os.cpu_count(),
        "memory_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30),
        "system": platform.platform(),
    }


def processor():
    # The platform module only knows the architecture, not the model.
    if platform.system() == "Darwin":
        command = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    lines = Path("/proc/cpuinfo").read_text().splitlines()
    models = [line.split(":")[1].strip() for line in lines if line.startswith("model name")]
    return models[0] if models else platform.machine()
