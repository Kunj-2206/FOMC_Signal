from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from signal_engine import (
    add_strategy_returns,
    freeze_signal_record,
    load_fomc_source,
    load_spec,
    map_prior_fomc,
)

SPEC = load_spec(Path(__file__).resolve().parents[1] / "spec.json")


def test_negative_mapping_means_negative_fomc_goes_long():
    r = freeze_signal_record("2026-01-28", -0.8, "2026-02-13", SPEC)
    assert r["eligible"] is True
    assert r["position"] == 1
    assert r["position_label"] == "LONG"


def test_outside_15_35_is_no_trade():
    r = freeze_signal_record("2026-01-28", -0.8, "2026-02-05", SPEC)
    assert r["eligible"] is False
    assert r["position"] == 0


def test_mapping_uses_strictly_prior_fomc():
    fomc = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-01", "2025-02-01"]),
        "fomc_signal_return_pct": [-1.0, 2.0],
    })
    cpi = pd.DataFrame({
        "date": pd.to_datetime(["2025-01-20", "2025-02-20"]),
        "cpi_return_pct": [1.0, -1.0],
    })
    out = map_prior_fomc(fomc, cpi)
    assert list(out["days_since_fomc"]) == [19, 19]
    assert list(out["fomc_signal_return_pct"]) == [-1.0, 2.0]


def test_cost_is_round_trip_bps():
    frame = pd.DataFrame({
        "fomc_signal_return_pct": [-1.0],
        "cpi_return_pct": [1.0],
    })
    out = add_strategy_returns(frame, SPEC)
    assert out.iloc[0]["net_trade_return_pct"] == pytest.approx(0.90)


def test_loader_rejects_tight_window(tmp_path):
    p = tmp_path / "f.csv"
    pd.DataFrame({
        "date": ["2025-01-01"],
        "window": ["tight"],
        "avg_return_pct": [-1.0],
    }).to_csv(p, index=False)
    with pytest.raises(ValueError, match="requires window"):
        load_fomc_source(p, SPEC)
