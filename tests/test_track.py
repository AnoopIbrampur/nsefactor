"""The live track record: what counts, what the outcome is, and the wording fixed in advance."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from nsefactor import track, volatility as vol


def bars(n_days=140, stocks=("AAA", "BBB", "CCC"), seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2026-01-01", periods=n_days)
    out = []
    for k, symbol in enumerate(stocks):
        close = np.round(100 * np.exp(np.cumsum(rng.normal(0, 0.01 * (k + 1), n_days))), 2)
        out.append(pd.DataFrame({"date": days, "symbol": symbol, "isin": f"INE{symbol}", "open": close, "high": close * 1.01,
                                 "low": close * 0.99, "close": close, "prevclose": np.r_[close[0], close[:-1]],
                                 "volume": 1000, "turnover": 1e8, "trades": 10}))
    return pd.concat(out, ignore_index=True)


def published(panel, date, **change):
    rows = panel[panel["date"] == date]
    return [{"symbol": s, "price": p, "trailing": 20.0, "ewma": 20.0, "forecast": 18.0, "change": -10.0, **change}
            for s, p in zip(rows["symbol"], rows["close"])]


def test_the_outcome_is_the_next_21_returns_and_nothing_else():
    panel = bars()
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    got = track.outcomes(panel, [days[80]], days[-1])[days[80]]
    close = panel[panel["symbol"] == "BBB"].set_index("date")["close"]
    want = close.pct_change().loc[days[81]:days[101]].std() * np.sqrt(252)
    assert got.loc["INEBBB", "realised"] == pytest.approx(want)
    assert got.loc["INEBBB", "last"] == days[101] and got.loc["INEBBB", "returns"] == 21
    shocked = panel.copy()
    outside = (shocked["date"] <= days[80]) | (shocked["date"] > days[101])
    shocked.loc[outside, "turnover"] *= 9
    later = shocked["date"] > days[102]
    shocked.loc[later, ["close", "prevclose"]] *= 1.3
    again = track.outcomes(shocked, [days[80]], days[-1])[days[80]]
    assert again.loc["INEBBB", "realised"] == pytest.approx(want)


def test_the_outcome_matches_the_quantity_the_model_is_trained_on():
    panel = bars()
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    wide = vol.forward_vol(vol.returns_wide(panel.assign(adj_close=panel["close"])), 21)
    got = track.outcomes(panel, [days[90]], days[-1])[days[90]]["realised"]
    pd.testing.assert_series_equal(got.sort_index(), wide.loc[days[90]].sort_index(), check_names=False)


def test_an_unfinished_window_is_never_scored():
    panel = bars()
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    assert list(track.outcomes(panel, [days[-22], days[-21]], days[-1])) == [days[-22]]
    assert not track.outcomes(panel, [days[-22]], days[-2])  # the cut-off date counts, not the data on hand


def test_a_split_is_not_a_crash():
    panel = bars()
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    plain = track.outcomes(panel, [days[80]], days[-1])[days[80]].loc["INEAAA", "realised"]
    split = panel.copy()
    after = (split["symbol"] == "AAA") & (split["date"] >= days[90])
    split.loc[after, ["close", "prevclose"]] /= 5
    assert track.outcomes(split, [days[80]], days[-1])[days[80]].loc["INEAAA", "realised"] == pytest.approx(plain, rel=1e-6)


def test_rows_that_cannot_be_trusted_are_counted_not_scored():
    panel = bars()
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    halted = panel[~((panel["symbol"] == "CCC") & (panel["date"] > days[90]))]
    outcome = track.outcomes(halted, [days[80]], days[-1])[days[80]]
    rows = pd.DataFrame(published(panel, days[80]))
    rows.loc[rows["symbol"] == "BBB", "price"] += 1
    rows.loc[len(rows)] = {"symbol": "GONE", "price": 5.0, "trailing": 1, "ewma": 1, "forecast": 1, "change": 0}
    kept, counts = track.join(rows, outcome)
    assert counts == {"published": 4, "no_symbol": 1, "price_differs": 1, "too_few_returns": 1, "scored": 1}
    assert list(kept["symbol"]) == ["AAA"]


@pytest.mark.parametrize("as_of, issued, counts", [
    ("2026-08-03", "2026-08-03T12:20:37Z", True),
    ("2026-07-31", "2026-08-03T10:22:24Z", False),  # Friday's forecast, published after Monday's open
    ("2026-07-31", "2026-08-03T03:44:59Z", True),
    ("2026-08-04", "2026-08-05T03:45:00Z", False),
])
def test_a_forecast_counts_only_if_published_before_the_next_open(as_of, issued, counts):
    assert track.in_time(pd.Timestamp(as_of), issued) is counts


def test_separate_windows_never_share_a_session():
    days = pd.DataFrame({"as_of": pd.bdate_range("2026-01-01", periods=6), "sessions": [10, 11, 30, 31, 53, 60]})
    assert [d.day for d in track.separate_windows(days)] == [1, 6, 7]  # sessions 10, 31, 53


@pytest.mark.parametrize("gains, words", [
    ([0.1, 0.1, 0.1], "too early"),
    ([0.1, 0.1, 0.1, -0.1], "better so far"),
    ([0.1, 0.1, 0.1, -0.9], "not better so far"),
    ([0.1, 0.1, -0.1, -0.1], "not better so far"),
    ([0.1] * 10 + [-0.1] * 2, "passed"),
    ([0.1] * 9 + [-0.1] * 3, "failed"),
    ([0.1] * 9 + [-0.1] * 3 + [0.1] * 30, "failed"),  # the first twelve decide, once
])
def test_the_wording_was_fixed_in_advance(gains, words):
    assert track.verdict(gains) == words


def test_a_logged_day_is_never_rewritten(tmp_path):
    panel = bars()
    day = sorted(panel["date"].unique())[80]
    when = datetime(2026, 4, 24, 14, tzinfo=timezone.utc)
    name = str(pd.Timestamp(day).date())
    assert track.log_day(name, 81, when, published(panel, day), root=tmp_path)
    before = (tmp_path / "issued" / f"{name}.csv").read_text()
    assert "change" not in before
    assert track.is_logged(day, tmp_path) and not track.is_logged(pd.Timestamp("2026-08-04"), tmp_path)
    assert not track.log_day(name, 81, when, published(panel, day, forecast=99.0), root=tmp_path)
    assert (tmp_path / "issued" / f"{name}.csv").read_text() == before and len(track.read_days(tmp_path)) == 1


def test_the_simple_rival_is_scored_only_when_it_was_saved():
    rows = pd.DataFrame({"forecast": [18.0, 22.0], "ewma": [25.0, 25.0], "trailing": [30.0, 30.0], "realised": [20.0, 20.0]})
    assert "gain_har" not in track.score_day(rows)
    assert track.score_day(rows.assign(har=24.0))["gain_har"] == pytest.approx(0.5)


def test_the_report_ties_it_together(tmp_path):
    panel = bars()
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    for at in (80, 85, 101, 125):
        when = days[at].to_pydatetime().replace(hour=14, tzinfo=timezone.utc)
        track.log_day(str(days[at].date()), at + 1, when, published(panel, days[at]), root=tmp_path)
    report, rows = track.score(panel, days[-1], tmp_path)
    assert (report["saved_days"], report["scored_days"], report["waiting_days"]) == (4, 3, 1)
    assert [w["as_of"] for w in report["windows"]] == [str(days[80].date()), str(days[101].date())]
    first = rows[rows["as_of"] == days[80]]
    want = 1 - np.sqrt(((18 - first["realised"]) ** 2).mean()) / np.sqrt(((20 - first["realised"]) ** 2).mean())
    assert report["windows"][0]["gain_ewma"] == pytest.approx(want) and report["verdict"] == "too early"
