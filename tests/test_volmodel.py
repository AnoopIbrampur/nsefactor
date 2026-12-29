"""The nightly model's plumbing, and the simple rival it is measured against."""

import numpy as np
import pandas as pd
import pytest

from nsefactor import adjust, volatility as vol, volmodel
from tests.test_volatility import noisy_panel


@pytest.fixture(scope="module")
def panel():
    return noisy_panel(n_days=700, n_isins=8, seed=3)


def test_the_simple_rival_recovers_a_known_rule():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame(np.exp(rng.normal(-1.2, 0.4, (4000, 3))), columns=vol.HAR_COLUMNS)
    logs = np.log(rows)
    rows["forward_vol"] = np.exp(-0.3 + 0.1 * logs["rv_5"] + 0.3 * logs["rv_21"] + 0.4 * logs["rv_63"])
    coef = vol.fit_har(rows)
    assert coef == pytest.approx([-0.3, 0.1, 0.3, 0.4])
    assert vol.predict_har(coef, rows).to_numpy() == pytest.approx(rows["forward_vol"].to_numpy())


def test_working_out_the_rival_later_gives_what_that_night_would_have_given(panel):
    """The rival is computed after the fact for early days, so it must not see anything from after them."""
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    dates = [days[560], days[600], days[640]]
    later = volmodel.har_as_of(panel, dates)
    assert len(later) and set(later["as_of"]) == set(dates)
    for date in dates:
        known = panel[panel["date"] <= date]
        adjusted = adjust.adjusted_close(adjust.apply_isin_links(known))
        full = volmodel.dataset(adjusted, volmodel.membership(adjusted))
        parts = volmodel.split(full)
        coef = vol.fit_har(pd.concat([parts.train, parts.val]))
        today = full[full["date"] == date].set_index("isin")
        got = later[later["as_of"] == date].set_index("isin")["har"]
        assert sorted(got.index) == sorted(today.index)
        assert got.loc[today.index].to_numpy() == pytest.approx(vol.predict_har(coef, today).to_numpy() * 100)


def test_the_parts_never_share_a_target(panel):
    adjusted = adjust.adjusted_close(panel)
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    parts = volmodel.split(volmodel.dataset(adjusted, volmodel.membership(adjusted)))
    for early, late in ((parts.train, parts.val), (parts.val, parts.test)):
        ends = days[days.searchsorted(early["date"].max()) + volmodel.HORIZON]
        assert ends <= late["date"].min()


def test_a_half_finished_window_is_not_a_result(panel):
    adjusted = adjust.adjusted_close(panel)
    days = pd.DatetimeIndex(sorted(panel["date"].unique()))
    test = volmodel.split(volmodel.dataset(adjusted, volmodel.membership(adjusted))).test
    assert test["date"].max() > days[-22]  # the training code does keep them
    assert test[volmodel.finished(test, days)]["date"].max() == days[-22]
