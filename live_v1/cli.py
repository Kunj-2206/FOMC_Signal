from __future__ import annotations

import argparse
import json
from pathlib import Path

from signal_engine import (
    add_strategy_returns,
    append_immutable_signal,
    eligible_frame,
    freeze_signal_record,
    load_cpi_targets,
    load_fomc_source,
    load_spec,
    map_prior_fomc,
    performance_summary,
    spearman_summary,
)


def main() -> None:
    p = argparse.ArgumentParser(description="FOMC→CPI frozen prospective research engine")
    p.add_argument("--spec", default=str(Path(__file__).with_name("spec.json")))
    sub = p.add_subparsers(dest="command", required=True)

    hist = sub.add_parser("historical", help="Validate frozen v1 on existing research data")
    hist.add_argument("--fomc", required=True)
    hist.add_argument("--targets", required=True)
    hist.add_argument("--ledger-out", default="live_v1_historical_ledger.csv")

    freeze = sub.add_parser("freeze", help="Append one prospective FOMC signal")
    freeze.add_argument("--fomc-date", required=True)
    freeze.add_argument("--fomc-return-pct", required=True, type=float)
    freeze.add_argument("--next-cpi-date", required=True)
    freeze.add_argument("--out", default="live_v1_frozen_signals.csv")

    args = p.parse_args()
    spec = load_spec(args.spec)

    if args.command == "historical":
        fomc = load_fomc_source(args.fomc, spec)
        cpi = load_cpi_targets(args.targets, spec)
        mapped = map_prior_fomc(fomc, cpi)
        active = mapped[mapped["year"] >= spec.active_start_year].copy()
        eligible = eligible_frame(mapped, spec)
        ledger = add_strategy_returns(eligible, spec)
        ledger.to_csv(args.ledger_out, index=False)
        print(json.dumps({
            "spec_version": spec.version,
            "active_2021_plus": spearman_summary(active),
            "eligible_15_35_days": spearman_summary(eligible),
            "paper_trade_after_costs": performance_summary(ledger),
            "ledger": args.ledger_out,
        }, indent=2))
        return

    record = freeze_signal_record(
        args.fomc_date,
        args.fomc_return_pct,
        args.next_cpi_date,
        spec,
    )
    append_immutable_signal(record, args.out)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
