# Live track record: the rules

Written on 2026-12-29, before any saved forecast was compared with what happened. This is a test of the
nightly pipeline, not of one frozen model: `scripts/vol_demo.py` refits the model on every run.

## What is being tested

Every weekday since August 2026 the nightly job has committed a forecast of each stock's volatility over the
next 21 sessions to `artifacts/reports/vol_demo.json`. The commits are public and dated, so they could not
have been written afterwards. Nobody had scored them.

## Which forecasts count

- The commit must be earlier than 03:45 UTC on the next weekday, when the next NSE session opens. Six of the 83
  saved days are later than that and are left out, including the first one, 2026-07-31.
- All 21 later sessions must be in the panel. The first report uses prices through **2026-12-28**, which leaves
  **65 days**, from 2026-08-03 to 2026-11-26.
- Forecasts are used exactly as saved. Nothing is recomputed, and the sessions the job missed are not filled in.

## How they are scored

- **Outcome:** the annualised standard deviation of the 21 daily adjusted returns after the forecast date, the
  same quantity the model is trained on. A stock needs at least 15 of the 21 returns.
- **Joining:** a saved row has a symbol and a price. It is matched to that date's price file by symbol, the price
  must agree, and ISIN changes are then followed. Unmatched and thinly traded stocks are counted and reported.
- **Error:** root mean squared error across stocks, one number per forecast date.
- **Rivals:** the EWMA and the trailing 21-day volatility saved in the same row.
- **Improvement** on a date is `1 - model error / rival error`.

## What can be said

The 65 days overlap almost completely. Only four forecasts have separate 21-session windows: **2026-08-03,
2026-09-01, 2026-10-08 and 2026-11-09**, the first counted day and then the next counted day at least 21
sessions later.

- **Better so far:** the model beats EWMA in at least 3 of the 4 windows and the mean improvement is above zero.
- **Not better so far:** anything else. Between 4 and 12 windows, the same wording needs three quarters of them.
- Four wins out of four would have a probability of 1 in 16 by luck, so no significance is claimed. The 65-day
  average is shown as a description only.
- **The real test comes at 12 windows**, about August 2027. The model passes if it wins at least 10 of 12
  (probability by luck: 0.019) and the mean improvement is above zero. This rule will not change.

## A fairer rival

The README says the model's whole edge is volatility drifting back to normal. A regression with three numbers
can do that, and it was never compared. So a **HAR model** is added: a straight-line fit of the log of future
volatility on the logs of the 5, 21 and 63-day volatility, fitted on the same rows as the boosted model.

- **On history:** every date in the back-test period up to 2026-07, prices through 2026-08-07, before the live
  record starts. Boosting adds something if its mean improvement over HAR has a 95% interval above zero. The
  interval resamples blocks of 21 sessions, because neighbouring dates overlap.
- **Live:** from the release of this change HAR is saved each night next to the model. For earlier days it was not
  saved, so it is worked out afterwards from data available on each date and labelled that way.

## Known in advance

- The page's back-test is recomputed every night, and by December it covered these same months. Its headline (20
  of 21 windows better than EWMA) had been seen when this was written. Its rows for August 2026 onward had not.
- One market, one calm-to-ordinary period, four months. This cannot show how the model behaves in a crash.
