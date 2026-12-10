from pathlib import Path

import pytest

from aeb_pd.kpi import evaluate, load_results

RESULTS = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "kpi_results.json"


@pytest.mark.parametrize("kpi", [k.name for k in evaluate(load_results(RESULTS))])
def test_release_kpi(kpi):
    result = next(k for k in evaluate(load_results(RESULTS)) if k.name == kpi)
    assert result.ok, f"{result.name}={result.value:.4f} limit={result.limit}"
