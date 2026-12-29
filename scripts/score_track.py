"""Log tonight's forecast and score every published one that has finished.

    python scripts/score_track.py                       # what the nightly job runs
    python scripts/score_track.py --through 2026-12-28  # the first report, with prices cut at that date

Rules: docs/track-record-protocol.md. Writes artifacts/track/report.json.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nsefactor import track, volmodel
from nsefactor.config import DATA_DIR

DEMO = DATA_DIR.parent / "reports" / "vol_demo.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--through", help="last price date to use (default: the newest)")
    ap.add_argument("--out", type=Path, default=track.TRACK_DIR / "report.json")
    ap.add_argument("--log", action="store_true", help="first add the current forecast to the log")
    ap.add_argument("--har", action="store_true", help="also work out HAR for the days before it was saved")
    ap.add_argument("--rows", type=Path, help="write every scored row to this csv")
    args = ap.parse_args()

    if args.log:
        now = json.loads(DEMO.read_text())
        added = track.log_day(now["as_of"], now["sessions"], datetime.now(timezone.utc), now["forecasts"])
        print(f"{now['as_of']}: {'logged' if added else 'already in the log'}")

    panel = pd.read_parquet(DATA_DIR / "bhavcopy.parquet")
    through = pd.Timestamp(args.through) if args.through else pd.Timestamp(panel["date"].max())
    panel = panel[panel["date"] <= through]
    report, rows = track.score(panel, through)
    if args.har and len(rows):
        worked = volmodel.har_as_of(panel, sorted(rows["as_of"].unique()))
        rows = rows.drop(columns="har", errors="ignore").merge(worked, on=["as_of", "isin"], how="left")
        report["har_worked_out_later"] = har_report(rows, [w["as_of"] for w in report["windows"]])
    if args.rows:
        keep = ["as_of", "symbol", "isin", "trailing", "ewma", "har", "forecast", "realised", "returns"]
        rows[[c for c in keep if c in rows]].round(2).to_csv(args.rows, index=False)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "days"}, indent=1))


def har_report(rows: pd.DataFrame, windows: list[str]) -> dict:
    """The model against HAR on the same stocks, per day."""
    missing = int(rows["har"].isna().sum())
    lines = []
    for as_of, day in rows.dropna(subset=["har"]).groupby("as_of"):
        s = track.score_day(day, rivals=("ewma", "har"))
        lines.append({"as_of": str(as_of.date()), **{k: s[k] for k in ("model", "har", "ewma", "gain_har", "gain_ewma")}})
    chosen = [x for x in lines if x["as_of"] in windows]
    return {"rows_without_har": missing, "windows": chosen, "wins": sum(x["gain_har"] > 0 for x in chosen),
            "mean_gain": float(np.mean([x["gain_har"] for x in chosen])),
            "all_days_mean_gain": float(np.mean([x["gain_har"] for x in lines])), "days": lines}


if __name__ == "__main__":
    main()
