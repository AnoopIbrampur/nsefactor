# Keeping the forecast current

The model predicts volatility 21 trading days ahead from daily bars. Feeding it
live intraday ticks would not make it more accurate, only noisier, so the
correct refresh rate is **once per day, after NSE publishes the bhavcopy**
(around 18:00 IST). Matching update frequency to forecast horizon is the actual
design decision here; anything faster is decoration.

## Daily run

```bash
python scripts/daily_update.py
```

It fetches only sessions newer than the stored panel, appends them, refits the
model, writes the forecasts, adds them to the log in `artifacts/track`, scores
the ones whose 21 sessions are over, and rebuilds the page. It takes a few
minutes. With no new session — a weekend, a holiday — it exits early having done
nothing.

```bash
python scripts/daily_update.py --check-only   # freshness only, no fetching
```

## Why it fails loudly

A page showing last month's forecast looks exactly like a page showing today's.
Silence is therefore the dangerous outcome, so `daily_update.py` exits non-zero
when the newest session is more than five calendar days old rather than
publishing what happens to be on disk. Five days absorbs a weekend plus a
public holiday without false alarms.

This is the same principle as the 403-versus-404 handling in `bhavcopy.py`:
missing data must never be able to masquerade as normal.

## Scheduling

Two options, and which one you need depends on a question that has to be
answered empirically.

### GitHub Actions (preferred)

`.github/workflows/daily.yml` runs weekdays at 13:30 UTC (19:00 IST). Nothing
needs to be switched on at home.

**The open question is whether NSE serves GitHub's runners at all.** NSE
throttles aggressively and treats datacenter IP ranges more harshly than
residential ones — this project has already been IP-banned once from a laptop
for fetching too fast. The workflow therefore probes `nsearchives.nseindia.com`
as its first step and fails with an explicit message if blocked, so the
diagnosis is unambiguous rather than surfacing three steps later as a confusing
download error.

Verify by pushing the repo and running the workflow manually
(**Actions → Daily volatility refresh → Run workflow**). If the probe fails,
use the local option below.

The market-data cache is load-bearing rather than an optimisation: without it
each run would re-download ~2,900 sessions and be banned within a day.

### Local schedule (fallback)

On macOS, a `launchd` agent at `~/Library/LaunchAgents/com.nsefactor.daily.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>com.nsefactor.daily</string>
  <key>ProgramArguments</key>
  <array>
    <string>/Users/anoopibrampur/nsefactor/.venv/bin/python</string>
    <string>scripts/daily_update.py</string>
  </array>
  <key>WorkingDirectory</key><string>/Users/anoopibrampur/nsefactor</string>
  <key>StartCalendarInterval</key>
  <dict><key>Hour</key><integer>19</integer><key>Minute</key><integer>0</integer></dict>
  <key>StandardOutPath</key><string>/tmp/nsefactor-daily.log</string>
  <key>StandardErrorPath</key><string>/tmp/nsefactor-daily.err</string>
</dict>
</plist>
```

```bash
launchctl load ~/Library/LaunchAgents/com.nsefactor.daily.plist
```

The trade-off is real: this only runs when the machine is awake and online, so
the page can silently fall behind. The freshness guard limits the damage — the
run fails rather than republishing stale numbers — but nobody is watching the
log. Prefer Actions if the probe passes.

## What is not automated, and why

**Fundamentals.** NSE stopped populating the financial-results endpoint after
its March 2025 migration to API-based filing, so there is nothing new to fetch.
Automating it would poll an endpoint that no longer answers.

## The model is refitted every night

An earlier version of this page said the opposite: that a saved model was reused
and refitted monthly. It never was. Nothing saved a model, and every run fitted a
new one, on the first 85% of the dates in the panel. So the published back-test
figures move a little from night to night, and the live record tests this nightly
pipeline rather than one frozen model. Changing the fit now would restart the
live record, so it stays as it is.

**The monthly job cost the record at least 11 days**, going by the job logs, which
only reach back to October. It ran the same script as the nightly
job, and its schedule meant every Saturday plus the first seven days of each month.
When it ran after the market closed it added that day's prices to the shared cache
but published nothing. The nightly job then found no new session and stopped. The
job is gone, and the nightly one now publishes whenever the newest session is not
in the log.

## Publishing

The daily job commits the rebuilt page, the forecast and the record. `site.yml`
then publishes `artifacts/site` to GitHub Pages, and again every 15 minutes in
market hours to refresh the live panel. The page needs no build step and no CDN.
