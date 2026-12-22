"""
comcat_precheck.py
==================
Pre-download ComCat audit for the 6 approved quiet-noise windows.
Shows exact query URLs and event counts per window.
"""

import json
import urllib.request
from datetime import datetime, timedelta

BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson"

def query(params):
    url = BASE + "&" + "&".join(f"{k}={v}" for k, v in params.items())
    try:
        req = urllib.request.urlopen(url, timeout=20)
        data = json.loads(req.read().decode("utf-8"))
        return url, data["features"]
    except Exception as e:
        return url, f"ERROR: {e}"

WINDOWS = [
    {
        "label": "COR-day   2023-10-18 20:00-23:00 UTC (13:00-16:00 PDT)",
        "sta": "COR", "lat": 44.586, "lon": -123.303,
        "start": "2023-10-18T19:30:00",   # 30-min pre-buffer
        "end":   "2023-10-18T23:00:00",
    },
    {
        "label": "COR-night 2023-10-22 09:00-12:00 UTC (02:00-05:00 PDT)",
        "sta": "COR", "lat": 44.586, "lon": -123.303,
        "start": "2023-10-22T08:30:00",
        "end":   "2023-10-22T12:00:00",
    },
    {
        "label": "TUC-day   2023-10-18 19:00-22:00 UTC (12:00-15:00 MST)",
        "sta": "TUC", "lat": 32.310, "lon": -110.785,
        "start": "2023-10-18T18:30:00",
        "end":   "2023-10-18T22:00:00",
    },
    {
        "label": "TUC-night 2023-10-22 08:00-11:00 UTC (01:00-04:00 MST)",
        "sta": "TUC", "lat": 32.310, "lon": -110.785,
        "start": "2023-10-22T07:30:00",
        "end":   "2023-10-22T11:00:00",
    },
    {
        "label": "SSPA-day  2023-10-18 17:00-20:00 UTC (13:00-16:00 EDT)",
        "sta": "SSPA", "lat": 40.636, "lon": -77.888,
        "start": "2023-10-18T16:30:00",
        "end":   "2023-10-18T20:00:00",
    },
    {
        "label": "SSPA-night 2023-10-22 06:00-09:00 UTC (02:00-05:00 EDT)",
        "sta": "SSPA", "lat": 40.636, "lon": -77.888,
        "start": "2023-10-22T05:30:00",
        "end":   "2023-10-22T09:00:00",
    },
]

any_blocked = False

print("=" * 80)
print("COMCAT PRE-DOWNLOAD AUDIT FOR APPROVED QUIET-NOISE WINDOWS")
print("=" * 80)

for win in WINDOWS:
    print(f"\n--- {win['label']} ---")

    # Query A: Global M >= 4.5 (with 30-min pre-buffer already in start)
    url_a, evs_a = query({
        "starttime": win["start"],
        "endtime":   win["end"],
        "minmagnitude": "4.5",
    })
    print(f"Query A (Global M>=4.5):")
    print(f"  URL: {url_a}")
    if isinstance(evs_a, str):
        print(f"  {evs_a}")
    else:
        print(f"  Events returned: {len(evs_a)}")
        for f in evs_a:
            p = f["properties"]
            t = datetime.utcfromtimestamp(p["time"]/1000.0).isoformat()
            print(f"  -> M{p['mag']} {p['place']} at {t} UTC")
        if len(evs_a) > 0:
            print("  *** WINDOW BLOCKED by global event ***")
            any_blocked = True

    # Query B: Local M >= 2.0 within 5 degrees of station
    url_b, evs_b = query({
        "starttime": win["start"],
        "endtime":   win["end"],
        "minmagnitude": "2.0",
        "latitude": str(win["lat"]),
        "longitude": str(win["lon"]),
        "maxradius": "5.0",
    })
    print(f"Query B (Local M>=2.0 within 5 deg of {win['sta']}):")
    print(f"  URL: {url_b}")
    if isinstance(evs_b, str):
        print(f"  {evs_b}")
    else:
        print(f"  Events returned: {len(evs_b)}")
        for f in evs_b:
            p = f["properties"]
            t = datetime.utcfromtimestamp(p["time"]/1000.0).isoformat()
            print(f"  -> M{p['mag']} {p['place']} at {t} UTC")
        if len(evs_b) > 0:
            print("  *** WINDOW BLOCKED by local event ***")
            any_blocked = True

print()
print("=" * 80)
if any_blocked:
    print("RESULT: ONE OR MORE WINDOWS ARE BLOCKED. See above for details.")
    print("These windows need to be shifted before downloading.")
else:
    print("RESULT: All 6 windows are clear. No qualifying events returned.")
    print("Proceeding with download is approved by catalog check.")
print("=" * 80)
