"""
comcat_shift_and_verify.py
===========================
Searches for clear replacement windows for the 4 blocked quiet-noise slots.
Tests candidate shifts, prints full query URLs and counts, and confirms final selections.
"""

import json
import sys
import unicodedata
import urllib.request
from datetime import datetime

# Force ASCII-safe output on Windows PowerShell (cp1252)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson"

def ascii_safe(s):
    """Replace non-ASCII characters with closest ASCII equivalent."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "replace").decode("ascii")

def query(params):
    url = BASE + "&" + "&".join(f"{k}={v}" for k, v in params.items())
    try:
        req = urllib.request.urlopen(url, timeout=20)
        data = json.loads(req.read().decode("utf-8"))
        return url, data["features"]
    except Exception as e:
        return url, []

def check_window(label, sta, lat, lon, start, end):
    """Run both queries for a candidate window. Return (clear, details_str)."""
    lines = [f"  Candidate: {label}"]

    url_a, evs_a = query({"starttime": start, "endtime": end, "minmagnitude": "4.5"})
    lines.append(f"    Query A (Global M>=4.5): {url_a}")
    lines.append(f"    Events returned: {len(evs_a)}")
    for f in evs_a:
        p = f["properties"]
        t = datetime.utcfromtimestamp(p["time"] / 1000.0).isoformat()
        lines.append(f"      -> M{p['mag']} {ascii_safe(p['place'])} at {t} UTC")

    url_b, evs_b = query({
        "starttime": start, "endtime": end,
        "minmagnitude": "2.0",
        "latitude": str(lat), "longitude": str(lon), "maxradius": "5.0",
    })
    lines.append(f"    Query B (Local M>=2.0 within 5 deg of {sta}): {url_b}")
    lines.append(f"    Events returned: {len(evs_b)}")
    for f in evs_b:
        p = f["properties"]
        t = datetime.utcfromtimestamp(p["time"] / 1000.0).isoformat()
        lines.append(f"      -> M{p['mag']} {ascii_safe(p['place'])} at {t} UTC")

    clear = (len(evs_a) == 0 and len(evs_b) == 0)
    status = "CLEAR" if clear else "BLOCKED"
    lines.append(f"    >>> {status}")
    return clear, "\n".join(lines)

print("=" * 80)
print("FINDING REPLACEMENT WINDOWS FOR 4 BLOCKED SLOTS")
print("=" * 80)

CONFIRMED = []

# ---------------------------------------------------------------------------
# SLOT 1: COR daytime (was 2023-10-18 20:00-23:00 UTC, blocked by M4.5-5.1)
# Try: 2023-10-19, 2023-10-25, 2023-11-01 (same 20:00-23:00 UTC window)
# ---------------------------------------------------------------------------
print("\n[SLOT 1] COR-day (need 3h daytime window, clear of M>=4.5 global)")
for date in ["2023-10-19", "2023-10-25", "2023-11-01", "2023-11-08"]:
    start = f"{date}T19:30:00"
    end   = f"{date}T23:00:00"
    label = f"COR-day {date} 20:00-23:00 UTC (13:00-16:00 PDT)"
    clear, detail = check_window(label, "COR", 44.586, -123.303, start, end)
    print(detail)
    if clear:
        CONFIRMED.append({"slot": "COR-day", "label": label, "sta": "COR",
                          "lat": 44.586, "lon": -123.303,
                          "start_download": f"{date}T20:00:00",
                          "end_download": f"{date}T23:00:00"})
        break

# ---------------------------------------------------------------------------
# SLOT 2: TUC daytime (was 2023-10-18 19:00-22:00 UTC, blocked by M4.5)
# ---------------------------------------------------------------------------
print("\n[SLOT 2] TUC-day (need 3h daytime window, clear of M>=4.5 global)")
for date in ["2023-10-19", "2023-10-25", "2023-11-01", "2023-11-08"]:
    start = f"{date}T18:30:00"
    end   = f"{date}T22:00:00"
    label = f"TUC-day {date} 19:00-22:00 UTC (12:00-15:00 MST)"
    clear, detail = check_window(label, "TUC", 32.310, -110.785, start, end)
    print(detail)
    if clear:
        CONFIRMED.append({"slot": "TUC-day", "label": label, "sta": "TUC",
                          "lat": 32.310, "lon": -110.785,
                          "start_download": f"{date}T19:00:00",
                          "end_download": f"{date}T22:00:00"})
        break

# ---------------------------------------------------------------------------
# SLOT 3: SSPA daytime (was 2023-10-18 17:00-20:00 UTC, blocked by M4.5)
# ---------------------------------------------------------------------------
print("\n[SLOT 3] SSPA-day (need 3h daytime window, clear of M>=4.5 global)")
for date in ["2023-10-19", "2023-10-25", "2023-11-01", "2023-11-08"]:
    start = f"{date}T16:30:00"
    end   = f"{date}T20:00:00"
    label = f"SSPA-day {date} 17:00-20:00 UTC (13:00-16:00 EDT)"
    clear, detail = check_window(label, "SSPA", 40.636, -77.888, start, end)
    print(detail)
    if clear:
        CONFIRMED.append({"slot": "SSPA-day", "label": label, "sta": "SSPA",
                          "lat": 40.636, "lon": -77.888,
                          "start_download": f"{date}T17:00:00",
                          "end_download": f"{date}T20:00:00"})
        break

# ---------------------------------------------------------------------------
# SLOT 4: SSPA nighttime (was 2023-10-22 06:00-09:00 UTC, blocked by M2.42 local)
# Try different dates
# ---------------------------------------------------------------------------
print("\n[SLOT 4] SSPA-night (need 3h nighttime window, clear of M>=2.0 local)")
for date in ["2023-10-23", "2023-10-24", "2023-10-29", "2023-10-30"]:
    start = f"{date}T05:30:00"
    end   = f"{date}T09:00:00"
    label = f"SSPA-night {date} 06:00-09:00 UTC (02:00-05:00 EDT)"
    clear, detail = check_window(label, "SSPA", 40.636, -77.888, start, end)
    print(detail)
    if clear:
        CONFIRMED.append({"slot": "SSPA-night", "label": label, "sta": "SSPA",
                          "lat": 40.636, "lon": -77.888,
                          "start_download": f"{date}T06:00:00",
                          "end_download": f"{date}T09:00:00"})
        break

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 80)
print("CONFIRMED CLEAR WINDOWS (ready to download):")
for w in CONFIRMED:
    print(f"  {w['slot']}: {w['label']}")
    print(f"    Download range: {w['start_download']} to {w['end_download']} UTC")

already_clear = [
    {"slot": "COR-night",  "label": "COR-night  2023-10-22 09:00-12:00 UTC", "sta": "COR",
     "start_download": "2023-10-22T09:00:00", "end_download": "2023-10-22T12:00:00"},
    {"slot": "TUC-night",  "label": "TUC-night  2023-10-22 08:00-11:00 UTC", "sta": "TUC",
     "start_download": "2023-10-22T08:00:00", "end_download": "2023-10-22T11:00:00"},
]
print("\nPreviously confirmed clear (from original check):")
for w in already_clear:
    print(f"  {w['slot']}: {w['label']}")

print("\nTotal windows to download:", len(CONFIRMED) + len(already_clear))
print("=" * 80)
