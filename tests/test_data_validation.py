from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config" / "full.yaml").read_text())


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.mark.parametrize("task", ["TC", "TN"])
def test_frozen_raw_file_schema_and_checksum(task: str) -> None:
    spec = CONFIG["dataset"]["files"][task]
    path = ROOT / "data" / "raw" / spec["local_name"]
    if not path.exists():
        pytest.skip("raw public file has not yet been acquired")
    assert file_sha256(path) == spec["expected_sha256"]
    frame = pd.read_csv(path)
    assert spec["formula_field"] in frame.columns
    assert spec["target_field"] in frame.columns
    assert len(frame) == spec["expected_raw_rows"]
    target = pd.to_numeric(frame[spec["target_field"]], errors="coerce")
    assert target.notna().all()
    assert int((target <= 0).sum()) == spec["expected_nonpositive_targets"]
