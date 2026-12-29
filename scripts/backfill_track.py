"""Copy every forecast already published in git history into the log. Safe to run again.

    python scripts/backfill_track.py

The day and its values come from the committed file, and the time from that commit, so anyone can check them.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime

from nsefactor import track

FILE = "artifacts/reports/vol_demo.json"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def main() -> None:
    added = 0
    for line in git("log", "--reverse", "--format=%H %cI", "--", FILE).splitlines():
        commit, when = line.split()
        saved = json.loads(git("show", f"{commit}:{FILE}"))
        added += track.log_day(saved["as_of"], saved["sessions"], datetime.fromisoformat(when),
                               saved["forecasts"], commit[:10])
    print(f"added {added} days; the log holds {len(track.read_days())}")


if __name__ == "__main__":
    main()
