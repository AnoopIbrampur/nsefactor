"""Score the published forecasts against what happened. Rules: docs/track-record-protocol.md.

Each night's forecast is kept as one small file, ``artifacts/track/issued/<date>.csv``, exactly as it was
published, and ``artifacts/track/days.csv`` says when. Nothing already written is ever changed.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from nsefactor import adjust, volatility as vol
from nsefactor.config import DATA_DIR
from nsefactor.volmodel import HORIZON

TRACK_DIR = DATA_DIR.parent / "track"
MIN_RETURNS = 15          # of the 21 a stock needs to be scored
NEXT_OPEN = time(3, 45)   # UTC; 09:15 in India
RIVALS = ("ewma", "trailing", "har")  # har is in the log from the end of December 2026
TEST_WINDOWS, TEST_WINS = 12, 10


class RecordError(ValueError):
    """The log and the forecasts do not agree."""


# --- the log ---------------------------------------------------------------------

def log_day(as_of: str, sessions: int, issued: datetime, forecasts: list[dict], commit: str = "",
            root: Path = TRACK_DIR) -> bool:
    """Add one day's forecasts. An existing day is left alone; returns whether anything was written."""
    path, index = root / "issued" / f"{as_of}.csv", root / "days.csv"
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(forecasts).drop(columns="change", errors="ignore").to_csv(path, index=False)
    line = pd.DataFrame([{"as_of": as_of, "sessions": sessions, "commit": commit,
                          "issued_utc": issued.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}])
    old = [pd.read_csv(index, dtype={"commit": str}, keep_default_na=False)] if index.exists() else []
    pd.concat([*old, line], ignore_index=True).sort_values("as_of").to_csv(index, index=False)
    return True


def is_logged(session: pd.Timestamp, root: Path = TRACK_DIR) -> bool:
    return (root / "issued" / f"{pd.Timestamp(session).date()}.csv").exists()


def read_days(root: Path = TRACK_DIR) -> pd.DataFrame:
    days = pd.read_csv(root / "days.csv", dtype={"commit": str}, keep_default_na=False, parse_dates=["as_of"])
    if days["as_of"].duplicated().any():
        raise RecordError("a day is listed twice")
    return days.sort_values("as_of").reset_index(drop=True)


def in_time(as_of: pd.Timestamp, issued_utc: str) -> bool:
    """Published before the next weekday's open. A holiday only makes this stricter."""
    day = pd.Timestamp(as_of).to_pydatetime() + timedelta(days=1)
    while day.weekday() > 4:
        day += timedelta(days=1)
    opens = datetime.combine(day.date(), NEXT_OPEN, tzinfo=timezone.utc)
    return datetime.fromisoformat(issued_utc.replace("Z", "+00:00")) < opens


# --- outcomes ----------------------------------------------------------------------

def outcomes(panel: pd.DataFrame, dates: list[pd.Timestamp], through: pd.Timestamp
             ) -> dict[pd.Timestamp, pd.DataFrame]:
    """For each date: every stock traded that day, with what its next 21 sessions did.

    ``panel`` holds raw daily bars. Only dates with 21 later sessions up to ``through`` are returned.
    """
    panel = panel[panel["date"] <= through]
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    # 70 sessions of lead-in is enough to rebuild the trailing figure the forecast was published with
    start = days[max(0, days.searchsorted(min(dates)) - 70)]
    recent = adjust.adjusted_close(adjust.apply_isin_links(panel[panel["date"] >= start]))
    rets = vol.returns_wide(recent)
    past = vol.realized_vol(rets, HORIZON)
    out = {}
    for date in dates:
        at = rets.index.searchsorted(date)
        if at >= len(rets) or rets.index[at] != date:
            raise RecordError(f"no prices for {date.date()}")
        ahead = rets.iloc[at + 1:at + 1 + HORIZON]
        if len(ahead) < HORIZON:
            continue
        bars = recent[recent["date"] == date].set_index("isin")[["symbol", "close"]]
        out[date] = bars.assign(realised=ahead.std() * np.sqrt(vol.YEAR), returns=ahead.notna().sum(),
                                trailing_check=past.loc[date], last=rets.index[at + HORIZON])
    return out


def join(issued: pd.DataFrame, outcome: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Published rows with their outcome, in percent. Counts what could not be scored."""
    rows = issued.merge(outcome.reset_index().rename(columns={"index": "isin"}), on="symbol", how="left")
    if len(rows) != len(issued):
        raise RecordError("a symbol matches two stocks on the same day")
    found = rows["close"].notna()
    same = found & ((rows["close"] - rows["price"]).abs() <= 0.011)
    enough = same & (rows["returns"] >= MIN_RETURNS) & rows["realised"].gt(0)
    counts = {"published": len(rows), "no_symbol": int((~found).sum()), "price_differs": int((found & ~same).sum()),
              "too_few_returns": int((same & ~enough).sum()), "scored": int(enough.sum())}
    rows = rows[enough].copy()
    rows["realised"] *= 100
    rows["trailing_check"] *= 100
    return rows, counts


# --- scores ------------------------------------------------------------------------

def rmse(guess: pd.Series, actual: pd.Series) -> float:
    return float(np.sqrt(((guess - actual) ** 2).mean()))


def score_day(rows: pd.DataFrame, rivals=RIVALS) -> dict:
    own = rmse(rows["forecast"], rows["realised"])
    out = {"model": own, "bias": float((rows["forecast"] - rows["realised"]).mean()),
           "realised_median": float(rows["realised"].median()), "ewma_median": float(rows["ewma"].median())}
    for rival in rivals:
        if rival in rows and rows[rival].notna().all():
            out[rival] = rmse(rows[rival], rows["realised"])
            out[f"gain_{rival}"] = 1 - own / out[rival]
    return out


def separate_windows(days: pd.DataFrame) -> list[pd.Timestamp]:
    """The first day, then each next day at least 21 sessions after the last one taken."""
    taken, last = [], None
    for as_of, session in zip(days["as_of"], days["sessions"]):
        if last is None or session >= last + HORIZON:
            taken.append(as_of)
            last = session
    return taken


def verdict(gains: list[float]) -> str:
    """The wording fixed in the protocol, from the gain over EWMA in each separate window."""
    n, wins, mean = len(gains), sum(g > 0 for g in gains), float(np.mean(gains)) if gains else 0.0
    if n >= TEST_WINDOWS:
        first = gains[:TEST_WINDOWS]
        passed = sum(g > 0 for g in first) >= TEST_WINS and float(np.mean(first)) > 0
        return "passed" if passed else "failed"
    if n < 4:
        return "too early"
    return "better so far" if wins >= 0.75 * n and mean > 0 else "not better so far"


def score(panel: pd.DataFrame, through: pd.Timestamp, root: Path = TRACK_DIR) -> tuple[dict, pd.DataFrame]:
    """The whole record as a report, plus every scored row."""
    days = read_days(root)
    days = days[days["as_of"] <= through]
    on_time = np.array([in_time(a, t) for a, t in zip(days["as_of"], days["issued_utc"])], dtype=bool)
    counted = days[on_time]
    ahead = outcomes(panel, list(counted["as_of"]), through)
    lines, scored = [], []
    for day in counted.itertuples():
        if day.as_of not in ahead:
            continue
        issued = pd.read_csv(root / "issued" / f"{day.as_of.date()}.csv")
        rows, counts = join(issued, ahead[day.as_of])
        lines.append({"as_of": str(day.as_of.date()), "until": str(rows["last"].iloc[0].date()), **counts,
                      **score_day(rows), "trailing_mismatch": float((rows["trailing"] - rows["trailing_check"]).abs().median())})
        scored.append(rows.assign(as_of=day.as_of))
    chosen = {str(d.date()) for d in separate_windows(counted[counted["as_of"].isin(list(ahead))])}
    windows = [x for x in lines if x["as_of"] in chosen]
    gains = [x["gain_ewma"] for x in windows]
    report = {"through": str(through.date()), "saved_days": len(days), "late_days": int((~on_time).sum()),
              "scored_days": len(lines), "waiting_days": len(counted) - len(lines), "verdict": verdict(gains),
              "wins": sum(g > 0 for g in gains), "mean_gain_ewma": float(np.mean(gains)) if gains else None,
              "mean_gain_trailing": float(np.mean([x["gain_trailing"] for x in windows])) if windows else None,
              "windows": windows, "days": lines}
    return report, pd.concat(scored, ignore_index=True) if scored else pd.DataFrame()
