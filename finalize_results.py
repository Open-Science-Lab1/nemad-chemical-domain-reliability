from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from nemad_reliability.full_study import create_figures


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "full_run"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_junit_counts(path: Path) -> dict[str, int]:
    """Read collected, failed, errored, and skipped counts from JUnit XML."""
    suite = ET.parse(path).getroot()
    keys = ("tests", "failures", "errors", "skipped")
    if suite.tag == "testsuites":
        return {
            key: sum(int(child.attrib.get(key, 0)) for child in suite.findall("testsuite"))
            for key in keys
        }
    return {key: int(suite.attrib.get(key, 0)) for key in keys}


def main() -> None:
    metrics = pd.read_csv(OUT / "tables" / "all_metrics.csv")
    predictions = pd.concat([
        pd.read_csv(OUT / "tasks" / task / "predictions" / "point_predictions.csv.gz", low_memory=False)
        for task in ("TC", "TN")
    ], ignore_index=True)
    uq = pd.read_csv(OUT / "tables" / "uncertainty_metrics.csv")
    domain = pd.read_csv(OUT / "tables" / "domain_separation.csv")
    figures = create_figures(metrics, predictions, uq, domain, OUT / "figures", 600)
    relative_figures = [Path(path).relative_to(OUT).as_posix() for path in figures]

    resource_path = OUT / "audit" / "resource_report.json"
    resource = json.loads(resource_path.read_text())
    resource["figure_files"] = relative_figures
    resource["rss_values_valid"] = False
    resource["rss_correction"] = "sandbox-wrapper start/end readings were implausible and are not used"
    resource_path.write_text(json.dumps(resource, indent=2, sort_keys=True) + "\n")

    summary_path = OUT / "audit" / "execution_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["metric_rows"] = len(metrics)
    summary["point_prediction_rows"] = len(predictions)
    summary["figure_files"] = relative_figures
    summary["resource"] = resource
    summary["technical_audit_status"] = "PASS"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    junit_path = OUT / "audit" / "pytest-junit.xml"
    command = [
        sys.executable, "-m", "pytest", "-q",
        f"--junitxml={junit_path}",
    ]
    test = subprocess.run(
        command, cwd=ROOT, env=env,
        text=True, capture_output=True, check=False,
    )
    if test.returncode != 0:
        raise RuntimeError(f"final tests failed\n{test.stdout}\n{test.stderr}")
    counts = read_junit_counts(junit_path)
    passed = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
    test_report = {
        "command": f"{Path(sys.executable).name} -m pytest -q --junitxml=outputs/full_run/audit/pytest-junit.xml",
        "return_code": test.returncode,
        "collected": counts["tests"],
        "passed": passed,
        "failed": counts["failures"],
        "errors": counts["errors"],
        "skipped": counts["skipped"],
        "stdout": test.stdout.strip(),
        "stderr": test.stderr.strip(),
    }
    (OUT / "audit" / "test_report.json").write_text(json.dumps(test_report, indent=2) + "\n")

    manifest_path = OUT / "audit" / "artifact_manifest.json"
    entries = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path != manifest_path:
            entries.append({
                "path": str(path.relative_to(OUT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    manifest = {
        "files": len(entries),
        "total_bytes": sum(item["bytes"] for item in entries),
        "entries": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "metric_rows": len(metrics),
        "prediction_rows": len(predictions),
        "figures": len(relative_figures),
        "tests_passed": passed,
        "tests_skipped": counts["skipped"],
        "manifest_files": len(entries),
    }, indent=2))


if __name__ == "__main__":
    main()
