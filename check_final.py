"""Final checks (Done definition in claude.md). Prints PASS or FAIL per item.

    python check_final.py          # runs the tests and executes the notebook
"""
import hashlib
import re
import subprocess
import sys

import nbformat

from src.utils import MODELS_DIR, RESULTS_DIR, ROOT, read_json

NOTEBOOK = ROOT / "notebooks" / "phishing_oel.ipynb"
REPORT = ROOT / "report" / "report.md"


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


def notebook_outputs_ok():
    cells = [c for c in nbformat.read(NOTEBOOK, as_version=4).cells if c.cell_type == "code"]
    return bool(cells) and all(
        c.outputs and not any(o.output_type == "error" for o in c.outputs) for c in cells)


def tested_once():
    log = (RESULTS_DIR / "test_eval_log.txt").read_text(encoding="utf-8").splitlines()
    saved = read_json("test_metrics.json")["checkpoint_sha256"]
    current = hashlib.sha256((MODELS_DIR / "best_model.pt").read_bytes()).hexdigest()
    return len(log) == 1 and saved == current


def sections_ok():
    found = [int(n) for n in re.findall(r"^## (\d+) ", REPORT.read_text(encoding="utf-8"), re.M)]
    return found == list(range(1, 11))


def main():
    tests = run("-m", "pytest", "-q")
    print(tests.stdout.strip().splitlines()[-1])
    execute = run("-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                  "--inplace", str(NOTEBOOK))
    checks = [
        ("pytest -q passes", tests.returncode == 0),
        ("notebook executes end to end", execute.returncode == 0),
        ("every code cell has output, no errors", notebook_outputs_ok()),
        ("results/ contains the report numbers", run("check_report.py").returncode == 0),
        ("report has sections 1-10 in order", sections_ok()),
        ("test set evaluated once, checkpoint unchanged", tested_once()),
        ("demo.py --index 0 runs", run("demo.py", "--index", "0").returncode == 0),
        ("README has setup instructions", "## Setup" in (ROOT / "README.md").read_text("utf-8")),
    ]
    print()
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
