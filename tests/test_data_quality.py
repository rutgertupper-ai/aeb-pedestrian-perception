from pathlib import Path

import pytest

from aeb_pd.data_coverage import check_coverage, load_manifest
from aeb_pd.label_qa import audit

DATA = Path(__file__).resolve().parents[1] / "data" / "synthetic"


def test_training_data_coverage():
    findings = check_coverage(load_manifest(DATA / "dataset_manifest.csv"))
    failing = [(f.attribute, f.value, round(f.share, 3)) for f in findings if not f.ok]
    assert not failing, f"coverage below target: {failing}"


def test_label_quality():
    report = audit(DATA / "label_audit.csv")
    assert report.n == 400
    assert report.ok, report
