"""Check that every number in report/report.md appears in its section's source files.

The "Table of sources" at the end of the report maps each section to files in
results/. A report number matches when a saved value, rounded to the number of
decimals written, equals it (a % number is compared with the value or 100*value).
Integers must match exactly. Long numeric lists (loss curves) and large per-row
files are excluded so that arbitrary numbers cannot match by chance.

The test results table is additionally compared cell by cell with
test_metrics.json.

Limitation: elsewhere this shows only that a number exists in the cited files, not
that the sentence around it describes it correctly.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report" / "report.md"
RESULTS = ROOT / "results"
MAX_LIST, MAX_ROWS = 20, 50

NUMBER = re.compile(r"(?<![\w.])(?:(?<!\d)-)?\d+(?:\.\d+)?(?:e-?\d+)?%?(?!\w)")
IGNORED = [
    re.compile(r"`[^`]*`"),            # code spans: file and feature names
    re.compile(r"\b[A-Za-z]+-\d+\b"),  # identifiers such as PCA-2
]


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _walk(obj, out):
    if _is_number(obj):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if re.fullmatch(r"-?\d+", key):
                out.append(float(key))
            _walk(value, out)
    elif isinstance(obj, list):
        if len(obj) > MAX_LIST and all(_is_number(v) for v in obj):
            return
        for value in obj:
            _walk(value, out)


def values_in(path):
    out = []
    if path.suffix == ".json":
        _walk(json.loads(path.read_text(encoding="utf-8")), out)
        return out
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) > MAX_ROWS:
        raise ValueError(f"{path.name} is too large to be a report source")
    for row in rows:
        for cell in row.values():
            try:
                out.append(float(cell))
            except ValueError:
                pass
    return out


def matches(token, values):
    percent = token.endswith("%")
    text = token.rstrip("%")
    mantissa, _, exponent = text.partition("e")
    decimals = len(mantissa.partition(".")[2])
    target = float(text)
    if decimals == 0 and not exponent:
        tolerance = 1e-9
    else:
        tolerance = 0.5 * 10.0 ** (int(exponent or 0) - decimals) * (1 + 1e-9)
    factors = (1.0, 100.0) if percent else (1.0,)
    return any(abs(v * k - target) <= tolerance for v in values for k in factors)


def split_report(text):
    """Return ({section number: body}, {section number: [source files]})."""
    body, marker, table = text.partition("### Table of sources")
    if not marker:
        raise ValueError("report has no 'Table of sources'")
    sources = {int(n): [f.strip() for f in files.split(",")]
               for n, files in re.findall(r"^\|\s*(\d+)\s*\|(.+?)\|\s*$", table, re.M)}
    parts = re.split(r"^## (\d+) .*$", body, flags=re.M)
    sections = {int(n): s for n, s in zip(parts[1::2], parts[2::2])}
    return sections, sources


def check_test_table(text, results=RESULTS):
    """Compare every cell of the test results table with test_metrics.json."""
    saved = json.loads((results / "test_metrics.json").read_text(encoding="utf-8"))
    columns = [saved["test_at_0.5"], saved["test_at_chosen_threshold"]]
    expected = {label: [f"{c[key]:.3f}" for c in columns] for label, key in (
        ("accuracy", "accuracy"), ("precision", "precision"), ("recall", "recall"),
        ("F1", "f1"), ("ROC-AUC", "roc_auc"))}
    expected["TP / FP / TN / FN"] = [
        " / ".join(str(c["confusion"][k]) for k in ("TP", "FP", "TN", "FN")) for c in columns]
    problems = []
    for label, values in expected.items():
        row = f"| {label} | {values[0]} | {values[1]} |"
        if row not in text:
            found = re.findall(rf"^\| {re.escape(label)} \|.*$", text, re.M)
            problems.append(f"test table: expected row {row} but found {found}")
    return problems


def check(text, results=RESULTS):
    """Return (number of values checked, list of problems)."""
    sections, sources = split_report(text)
    problems, count = [], 0
    if list(sections) != list(range(1, 11)):
        problems.append(f"expected sections 1-10 in order, found {list(sections)}")
    for number, body in sections.items():
        pool = []
        for name in sources.get(number, []):
            path = results / name
            if not path.exists():
                problems.append(f"section {number}: missing source {name}")
                continue
            pool += values_in(path)
        for pattern in IGNORED:
            body = pattern.sub(" ", body)
        body = re.sub(r"^\s*\d+\.\s", " ", body, flags=re.M)  # list markers
        for token in NUMBER.findall(body):
            count += 1
            if not matches(token, pool):
                problems.append(f"section {number}: {token} not found in {sources.get(number)}")
    problems += check_test_table(text, results)
    return count, problems


def main():
    count, problems = check(REPORT.read_text(encoding="utf-8"))
    for p in problems:
        print("FAIL", p)
    print(f"checked {count} numbers, {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
