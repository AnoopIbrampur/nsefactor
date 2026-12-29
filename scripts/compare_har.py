"""Does the boosted model beat a four-number regression? Rules: docs/track-record-protocol.md.

    python scripts/compare_har.py [--through 2026-08-07]

Uses every date in the back-test period whose 21 sessions are complete, and only stocks that were in the
universe on that date. Writes artifacts/reports/har_comparison.json.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from nsefactor import adjust, volatility as vol, volmodel
from nsefactor.config import DATA_DIR

OUT = DATA_DIR.parent / "reports" / "har_comparison.json"
MODELS = {"boosted trees": "pred", "HAR regression": "har", "EWMA": "anchor", "trailing 21-day": "rv_21"}


def per_date_rmse(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per date: error of each model across the stocks."""
    squared = {name: (rows[col] - rows["forward_vol"]) ** 2 for name, col in MODELS.items()}
    return np.sqrt(pd.DataFrame(squared).groupby(rows["date"]).mean())


def block_interval(x: np.ndarray, block: int = volmodel.HORIZON, draws: int = 10_000, seed: int = 0):
    """95% interval for the mean of overlapping daily values, resampling blocks of consecutive days."""
    rng = np.random.default_rng(seed)
    n, k = len(x), int(np.ceil(len(x) / block))
    starts = rng.integers(0, n - block + 1, size=(draws, k))
    means = x[(starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]].mean(axis=1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def gain(errors: pd.DataFrame, model: str, rival: str) -> dict:
    x = (1 - errors[model] / errors[rival]).to_numpy()
    every = [x[i::volmodel.HORIZON] for i in range(volmodel.HORIZON)]
    low, high = block_interval(x)
    return {"mean": float(x.mean()), "low": low, "high": high, "share_of_days_better": float((x > 0).mean()),
            "by_start_day": [float(v.mean()) for v in every]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--through", default="2026-08-07", help="last price date to use")
    ap.add_argument("--save-rows", help="also write the scored rows to this parquet file")
    args = ap.parse_args()

    panel = pd.read_parquet(DATA_DIR / "bhavcopy.parquet")
    panel = panel[panel["date"] <= args.through]
    panel = adjust.adjusted_close(adjust.apply_isin_links(panel))
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    spans = volmodel.membership(panel)
    full = volmodel.dataset(panel, spans)
    del panel
    parts = volmodel.split(full)
    model, trees = volmodel.fit(parts)
    coef = vol.fit_har(pd.concat([parts.train, parts.val]))

    test = parts.test.copy()
    test["pred"], test["har"] = volmodel.predict(model, test), vol.predict_har(coef, test)
    test["member"], test["finished"] = volmodel.in_universe(test, spans), volmodel.finished(test, days)
    keep = ["date", "isin", "forward_vol", "anchor", "rv_21", "pred", "har", "member", "finished"]
    if args.save_rows:
        test[keep].to_parquet(args.save_rows)
    rows = test[test["member"] & test["finished"]]
    errors = per_date_rmse(rows)
    out = {"through": args.through, "first": str(errors.index[0].date()), "last": str(errors.index[-1].date()),
           "days": len(errors), "windows": len(errors) // volmodel.HORIZON, "rows": len(rows), "trees": trees,
           "har": dict(zip(["constant", *vol.HAR_COLUMNS], map(float, coef))),
           "rmse": {m: float(np.sqrt(((rows[c] - rows["forward_vol"]) ** 2).mean())) for m, c in MODELS.items()},
           "boosted_vs_har": gain(errors, "boosted trees", "HAR regression"),
           "boosted_vs_ewma": gain(errors, "boosted trees", "EWMA"),
           "har_vs_ewma": gain(errors, "HAR regression", "EWMA")}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
