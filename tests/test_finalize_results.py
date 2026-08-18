from pathlib import Path

from finalize_results import read_junit_counts


def test_junit_counts_are_read_from_report(tmp_path: Path) -> None:
    report = tmp_path / "pytest.xml"
    report.write_text(
        '<testsuites><testsuite tests="7" failures="1" errors="0" skipped="2" />'
        '<testsuite tests="3" failures="0" errors="1" skipped="0" /></testsuites>'
    )
    assert read_junit_counts(report) == {
        "tests": 10,
        "failures": 1,
        "errors": 1,
        "skipped": 2,
    }
