"""The volatility model as the nightly job runs it, shared with the back-test.

Everything here used to live inside ``scripts/vol_demo.py``. It is separate so that the published
forecast, the back-test and the live track record cannot drift apart. The forecasts themselves are
unchanged: the live record tests this pipeline, so changing the fit would restart it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from nsefactor import adjust, backtest, universe, volatility as vol
from nsefactor.config import DEFAULT_CONFIG, Config

HORIZON = 21
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
# Calendar days kept clear between two parts, so a 21-session target cannot reach into the next one.
GAP = pd.Timedelta(days=int(HORIZON * 1.6))


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_end: pd.Timestamp
    val_end: pd.Timestamp


def membership(panel: pd.DataFrame, cfg: Config = DEFAULT_CONFIG) -> pd.DataFrame:
    """The liquid universe picked at each month end: one row per (isin, start)."""
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    rebals = backtest.month_end_dates(days)
    rebals = rebals[rebals >= days[300]]
    spans = []
    for dt in rebals:
        chosen = universe.select(panel, dt, cfg=cfg)
        if not chosen.empty:
            spans.append(pd.DataFrame({"isin": chosen.index, "start": dt}))
    return pd.concat(spans, ignore_index=True)


def in_universe(rows: pd.DataFrame, spans: pd.DataFrame) -> np.ndarray:
    """Which rows were in the universe picked at the latest month end on or before their date."""
    starts = np.array(sorted(spans["start"].unique()), dtype="datetime64[ns]")
    dates = rows["date"].to_numpy(dtype="datetime64[ns]")
    at = np.searchsorted(starts, dates, side="right") - 1
    held = pd.MultiIndex.from_arrays([spans["isin"], spans["start"].to_numpy(dtype="datetime64[ns]")])
    asked = pd.MultiIndex.from_arrays([rows["isin"], starts[np.maximum(at, 0)]])
    return np.asarray(asked.isin(held)) & (at >= 0)


def dataset(panel: pd.DataFrame, spans: pd.DataFrame) -> pd.DataFrame:
    """Features for every stock that was ever in the universe, targets where they exist."""
    members = pd.Index(sorted(spans["isin"].unique()))
    return vol.build_dataset(panel, horizon=HORIZON, universe_isins=members, require_target=False
                             ).dropna(subset=vol.FEATURE_COLUMNS)


def split(full: pd.DataFrame) -> Split:
    """Chronological 70/15/15, with a gap before each boundary."""
    rows = full.dropna(subset=["target_log_ratio"])
    dates = np.array(sorted(rows["date"].unique()))
    train_end = dates[int(len(dates) * TRAIN_FRAC)]
    val_end = dates[int(len(dates) * (TRAIN_FRAC + VAL_FRAC))]
    d = rows["date"]
    return Split(train=rows[d <= train_end - GAP], val=rows[(d > train_end) & (d <= val_end - GAP)],
                 test=rows[d > val_end], train_end=pd.Timestamp(train_end), val_end=pd.Timestamp(val_end))


def fit(parts: Split, seed: int = DEFAULT_CONFIG.seed) -> tuple[HistGradientBoostingRegressor, int]:
    """Boosted trees on the log ratio. The number of trees is picked on the validation part."""

    def make(n):
        return HistGradientBoostingRegressor(
            max_iter=n, learning_rate=0.05, max_depth=6, min_samples_leaf=200,
            l2_regularization=1.0, early_stopping=False, random_state=seed)

    X_tr, y_tr = _xy(parts.train)
    X_va, y_va = _xy(parts.val)
    probe = make(600).fit(X_tr, y_tr)
    errors = [np.sqrt(((p - y_va) ** 2).mean()) for p in probe.staged_predict(X_va)]
    best = int(np.argmin(errors)) + 1
    return make(best).fit(np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va])), best


def _xy(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return rows[vol.FEATURE_COLUMNS].to_numpy(float), rows["target_log_ratio"].to_numpy(float)


def predict(model, rows: pd.DataFrame) -> np.ndarray:
    return rows["anchor"].to_numpy() * np.exp(model.predict(rows[vol.FEATURE_COLUMNS].to_numpy(float)))


def finished(rows: pd.DataFrame, days: pd.DatetimeIndex) -> np.ndarray:
    """Rows whose whole 21-session window has happened.

    ``forward_vol`` accepts a half-empty window, which is right for a stock that was halted but wrong at the
    end of the data, where it scores a forecast against ten days as if they were twenty-one.
    """
    return rows["date"].to_numpy() <= np.datetime64(days[-1 - HORIZON])


def har_as_of(panel: pd.DataFrame, dates: list[pd.Timestamp]) -> pd.DataFrame:
    """HAR for days when it was not saved yet, in percent, using only what was known on each date.

    Features look backwards, so one table serves every date. What changes from night to night is which targets
    existed, and so where the training period ended, and which stocks had ever been in the universe.
    """
    panel = adjust.adjusted_close(adjust.apply_isin_links(panel))
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    spans = membership(panel)
    full = dataset(panel, spans)
    out = []
    for date in dates:
        known = full[full["isin"].isin(spans.loc[spans["start"] <= date, "isin"])]
        # that night the newest usable target was the one with half its window filled
        newest = days[days.searchsorted(date) - HORIZON // 2]
        parts = split(known[known["date"] <= newest])
        coef = vol.fit_har(pd.concat([parts.train, parts.val]))
        today = known[known["date"] == date]
        out.append(pd.DataFrame({"as_of": date, "isin": today["isin"], "har": vol.predict_har(coef, today) * 100}))
    return pd.concat(out, ignore_index=True)
