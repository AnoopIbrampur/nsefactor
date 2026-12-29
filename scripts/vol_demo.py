"""Produce everything the volatility demo page needs, as one JSON blob.

Usage:  python scripts/vol_demo.py

Runs the same pipeline as scripts/vol_model.py but also emits current
forecasts with readable symbols and the position-sizing they imply, which is
what the forecast is actually for.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from scipy import stats

from nsefactor import adjust, portfolio, universe, volatility as vol, volmodel
from nsefactor.config import DATA_DIR, DEFAULT_CONFIG

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
log = logging.getLogger("vol_demo")

CFG = DEFAULT_CONFIG
HORIZON = volmodel.HORIZON


def main() -> None:
    panel = pd.read_parquet(DATA_DIR / "bhavcopy.parquet")
    panel = adjust.apply_isin_links(panel)
    panel = adjust.adjusted_close(panel)
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))

    print("resolving universe membership...")
    spans = volmodel.membership(panel, CFG)
    print("building volatility dataset...")
    full = volmodel.dataset(panel, spans)
    parts = volmodel.split(full)
    train, test, train_end, val_end = parts.train, parts.test, parts.train_end, parts.val_end
    print("fitting model...")
    model, best_iter = volmodel.fit(parts, CFG.seed)
    har = vol.fit_har(pd.concat([parts.train, parts.val]))

    # ---- Test evaluation on non-overlapping windows ---------------------
    tdates = np.array(sorted(test["date"].unique()))
    ev = test[test["date"].isin(set(tdates[::HORIZON]))]
    # Only windows that have fully happened. The newest one used to be scored against as few as ten days.
    ev = ev[volmodel.finished(ev, days)].copy()
    ev["pred"], ev["har"] = volmodel.predict(model, ev), vol.predict_har(har, ev)

    def rmse(p, a):
        return float(np.sqrt(((p - a) ** 2).mean()))

    actual = ev["forward_vol"]
    metrics_rows = [
        {"model": "persistence", "rmse": rmse(ev["rv_21"], actual),
         "corr": float(ev["rv_21"].corr(actual))},
        {"model": "EWMA (RiskMetrics)", "rmse": rmse(ev["anchor"], actual),
         "corr": float(ev["anchor"].corr(actual))},
        {"model": "HAR regression", "rmse": rmse(ev["har"], actual),
         "corr": float(ev["har"].corr(actual))},
        {"model": "gradient boosting", "rmse": rmse(ev["pred"], actual),
         "corr": float(ev["pred"].corr(actual))},
    ]
    pe, ew, ha, gb = (m["rmse"] for m in metrics_rows)

    per_date = ev.groupby("date").apply(
        lambda g: pd.Series({
            "gb": rmse(g["pred"], g["forward_vol"]),
            "ewma": rmse(g["anchor"], g["forward_vol"]),
            "realized": g["forward_vol"].median(),
            "prior": g["anchor"].median(),
            "n": len(g),
        }), include_groups=False)
    per_date["impr"] = (1 - per_date["gb"] / per_date["ewma"]) * 100
    per_date["vol_change"] = per_date["realized"] / per_date["prior"] - 1

    wins = int((per_date["gb"] < per_date["ewma"]).sum())
    sign_p = float(stats.binomtest(wins, len(per_date), 0.5, alternative="greater").pvalue)
    tt = stats.ttest_rel(per_date["gb"], per_date["ewma"])
    r = stats.pearsonr(per_date["vol_change"], per_date["impr"])
    up = per_date[per_date["vol_change"] > 0]
    dn = per_date[per_date["vol_change"] <= 0]

    # ---- Current forecasts, with symbols --------------------------------
    latest_date = full["date"].max()
    cur = full[full["date"] == latest_date].copy()
    cur["pred"], cur["har"] = volmodel.predict(model, cur), vol.predict_har(har, cur)

    sel = universe.select(panel, days[-1], cfg=CFG)
    sym = sel["symbol"]
    last_close = sel["last_close"]
    cur = cur[cur["isin"].isin(sel.index)].copy()
    cur["symbol"] = cur["isin"].map(sym)
    cur["price"] = cur["isin"].map(last_close)
    cur["change"] = cur["pred"] / cur["ewma"] - 1.0
    cur = cur.dropna(subset=["symbol"])

    # Position sizing: what the forecast is for.
    top = cur.nlargest(200, "rv_21").set_index("isin")
    chosen = pd.Index(cur.nsmallest(20, "pred")["isin"])
    risk = cur.set_index("isin")["pred"]
    w_iv = portfolio.inverse_vol_weights(chosen, risk, max_weight=0.10)

    forecasts = [
        {
            "symbol": row.symbol,
            "price": round(float(row.price), 2) if pd.notna(row.price) else None,
            "trailing": round(float(row.rv_21) * 100, 1),
            "ewma": round(float(row.ewma) * 100, 1),
            "har": round(float(row.har) * 100, 1),
            "forecast": round(float(row.pred) * 100, 1),
            "change": round(float(row.change) * 100, 1),
        }
        for row in cur.sort_values("pred").itertuples()
    ]

    # Sizing comparison on a sample book of 20 varied-risk names.
    sample = cur.sort_values("pred").iloc[::max(1, len(cur) // 20)].head(12)
    sizing = []
    eq = 100.0 / len(sample)
    inv = 1.0 / sample["pred"]
    inv = inv / inv.sum() * 100
    for row, w in zip(sample.itertuples(), inv):
        sizing.append({
            "symbol": row.symbol,
            "forecast": round(float(row.pred) * 100, 1),
            "equal": round(eq, 2),
            "risk_weighted": round(float(w), 2),
        })

    out = {
        "as_of": str(pd.Timestamp(latest_date).date()),
        "panel_rows": int(len(panel)),
        "sessions": int(panel["date"].nunique()),
        "stocks_modelled": int(cur["isin"].nunique()),
        "train_rows": int(len(train)),
        "best_iter": best_iter,
        "split": {
            "train_end": str(pd.Timestamp(train_end).date()),
            "val_end": str(pd.Timestamp(val_end).date()),
            "test_end": str(pd.Timestamp(ev["date"].max()).date()),
        },
        "metrics": [
            {**m, "rmse": round(m["rmse"], 5), "corr": round(m["corr"], 3)}
            for m in metrics_rows
        ],
        "improvement": {
            "vs_persistence": round((1 - gb / pe) * 100, 1),
            "vs_ewma": round((1 - gb / ew) * 100, 1),
            "vs_har": round((1 - gb / ha) * 100, 1),
        },
        "significance": {
            "wins": wins,
            "months": int(len(per_date)),
            "sign_p": round(sign_p, 5),
            "t_stat": round(float(tt.statistic), 2),
            "t_p": round(float(tt.pvalue), 6),
            "mean_impr": round(float(per_date["impr"].mean()), 2),
        },
        "regime": {
            "corr": round(float(r.statistic), 3),
            "corr_p": round(float(r.pvalue), 4),
            "fell_n": int(len(dn)),
            "fell_impr": round(float(dn["impr"].mean()), 2),
            "rose_n": int(len(up)),
            "rose_impr": round(float(up["impr"].mean()), 2),
        },
        "per_date": [
            {"date": str(pd.Timestamp(d).date()),
             "impr": round(float(row["impr"]), 2),
             "vol_change": round(float(row["vol_change"]) * 100, 1),
             "realized": round(float(row["realized"]) * 100, 1)}
            for d, row in per_date.iterrows()
        ],
        "forecasts": forecasts,
        "sizing": sizing,
    }

    path = DATA_DIR.parent / "reports" / "vol_demo.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {path}")
    print(f"as of {out['as_of']}, {out['stocks_modelled']} stocks")
    print(f"improvement vs EWMA {out['improvement']['vs_ewma']}%, "
          f"wins {wins}/{len(per_date)}")


if __name__ == "__main__":
    main()
