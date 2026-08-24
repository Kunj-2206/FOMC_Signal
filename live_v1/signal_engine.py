from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


@dataclass(frozen=True)
class FrozenSpec:
    version: str
    predictor_return_column: str
    required_window: str
    target_return_column: str
    active_start_year: int
    min_days_since_fomc: int
    max_days_since_fomc: int
    direction_multiplier: int
    notional_usd: float
    round_trip_cost_bps: float


def load_spec(path: str | Path) -> FrozenSpec:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return FrozenSpec(
        version=raw["version"],
        predictor_return_column=raw["predictor"]["return_column"],
        required_window=raw["predictor"]["required_window"],
        target_return_column=raw["target"]["return_column"],
        active_start_year=int(raw["eligibility"]["active_start_year"]),
        min_days_since_fomc=int(raw["eligibility"]["min_days_since_fomc"]),
        max_days_since_fomc=int(raw["eligibility"]["max_days_since_fomc"]),
        direction_multiplier=int(raw["strategy"]["direction_multiplier"]),
        notional_usd=float(raw["strategy"]["notional_usd"]),
        round_trip_cost_bps=float(raw["strategy"]["round_trip_cost_bps"]),
    )


def load_fomc_source(path: str | Path, spec: FrozenSpec) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"date", "window", spec.predictor_return_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"FOMC file missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="raise")
    windows = set(df["window"].dropna().astype(str).str.lower().unique())
    if windows != {spec.required_window.lower()}:
        raise ValueError(
            f"Frozen v1 requires window={spec.required_window!r}; file contains {sorted(windows)}. "
            "Do not silently map tight and extended windows."
        )

    out = df[["date", spec.predictor_return_column]].copy()
    out = out.rename(columns={spec.predictor_return_column: "fomc_signal_return_pct"})
    out = out.dropna(subset=["fomc_signal_return_pct"]).sort_values("date")
    if out["date"].duplicated().any():
        raise ValueError("Duplicate FOMC dates in source file")
    return out


def load_cpi_targets(path: str | Path, spec: FrozenSpec) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"date", "event_type", spec.target_return_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Target file missing columns: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="raise")
    cpi = df[df["event_type"].astype(str).str.upper().eq("CPI")].copy()
    cpi = cpi[["date", spec.target_return_column]].rename(
        columns={spec.target_return_column: "cpi_return_pct"}
    )
    return cpi.dropna(subset=["cpi_return_pct"]).sort_values("date")


def map_prior_fomc(fomc: pd.DataFrame, cpi: pd.DataFrame) -> pd.DataFrame:
    left = cpi.sort_values("date").copy()
    right = fomc.sort_values("date").rename(columns={"date": "fomc_date"}).copy()
    mapped = pd.merge_asof(
        left,
        right,
        left_on="date",
        right_on="fomc_date",
        direction="backward",
        allow_exact_matches=False,
    )
    mapped = mapped.dropna(subset=["fomc_date", "fomc_signal_return_pct"]).copy()
    mapped["days_since_fomc"] = (mapped["date"] - mapped["fomc_date"]).dt.days.astype(int)
    mapped["year"] = mapped["date"].dt.year
    return mapped


def eligible_frame(mapped: pd.DataFrame, spec: FrozenSpec) -> pd.DataFrame:
    mask = (
        (mapped["year"] >= spec.active_start_year)
        & mapped["days_since_fomc"].between(
            spec.min_days_since_fomc, spec.max_days_since_fomc, inclusive="both"
        )
    )
    return mapped.loc[mask].copy()


def add_strategy_returns(frame: pd.DataFrame, spec: FrozenSpec) -> pd.DataFrame:
    out = frame.copy()
    out["position"] = spec.direction_multiplier * np.sign(out["fomc_signal_return_pct"])
    gross_pct = out["position"] * out["cpi_return_pct"]
    cost_pct = (spec.round_trip_cost_bps / 100.0) * (out["position"] != 0).astype(float)
    out["gross_trade_return_pct"] = gross_pct
    out["net_trade_return_pct"] = gross_pct - cost_pct
    out["net_pnl_usd"] = spec.notional_usd * out["net_trade_return_pct"] / 100.0
    out["hit"] = out["net_trade_return_pct"] > 0
    return out


def spearman_summary(frame: pd.DataFrame) -> dict:
    valid = frame.dropna(subset=["fomc_signal_return_pct", "cpi_return_pct"])
    if len(valid) < 3:
        return {"n": len(valid), "rho": None, "pvalue": None}
    rho, p = spearmanr(valid["fomc_signal_return_pct"], valid["cpi_return_pct"])
    return {"n": int(len(valid)), "rho": float(rho), "pvalue": float(p)}


def performance_summary(ledger: pd.DataFrame) -> dict:
    if ledger.empty:
        return {"n_trades": 0}
    r = ledger["net_trade_return_pct"] / 100.0
    mean = float(r.mean())
    std = float(r.std(ddof=1))
    event_sharpe = mean / std if std > 0 else np.nan
    annualized = event_sharpe * np.sqrt(12) if np.isfinite(event_sharpe) else np.nan
    equity = (1 + r).cumprod()
    drawdown = equity / equity.cummax() - 1
    return {
        "n_trades": int(len(ledger)),
        "hit_rate": float(ledger["hit"].mean()),
        "mean_net_trade_return_pct": float(ledger["net_trade_return_pct"].mean()),
        "annualized_sharpe_sqrt12": float(annualized),
        "cumulative_return": float(equity.iloc[-1] - 1),
        "max_drawdown": float(drawdown.min()),
        "total_net_pnl_usd": float(ledger["net_pnl_usd"].sum()),
    }


def freeze_signal_record(
    fomc_date: str | pd.Timestamp,
    fomc_return_pct: float,
    next_cpi_date: str | pd.Timestamp,
    spec: FrozenSpec,
) -> dict:
    fd = pd.Timestamp(fomc_date)
    cd = pd.Timestamp(next_cpi_date)
    days = int((cd - fd).days)
    eligible = spec.min_days_since_fomc <= days <= spec.max_days_since_fomc
    position = int(spec.direction_multiplier * np.sign(float(fomc_return_pct))) if eligible else 0
    return {
        "spec_version": spec.version,
        "fomc_date": fd.date().isoformat(),
        "fomc_window": spec.required_window,
        "fomc_signal_return_pct": float(fomc_return_pct),
        "next_cpi_date": cd.date().isoformat(),
        "days_since_fomc": days,
        "eligible": bool(eligible),
        "position": position,
        "position_label": "LONG" if position > 0 else "SHORT" if position < 0 else "NO_TRADE",
    }


def append_immutable_signal(record: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_csv(path)
        if "fomc_date" in existing.columns and str(record["fomc_date"]) in set(existing["fomc_date"].astype(str)):
            raise ValueError(f"Signal already frozen for FOMC {record['fomc_date']}; create a new spec version instead")
    pd.DataFrame([record]).to_csv(path, mode="a", header=not path.exists(), index=False)
