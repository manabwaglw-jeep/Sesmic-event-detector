import json, urllib.request, unicodedata
from datetime import datetime

BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson"

def ascii_safe(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "replace").decode("ascii")

def check_sspa_day(date):
    start = f"{date}T16:30:00"
    end   = f"{date}T20:00:00"
    url_a = f"{BASE}&starttime={start}&endtime={end}&minmagnitude=4.5"
    url_b = (f"{BASE}&starttime={start}&endtime={end}"
             f"&minmagnitude=2.0&latitude=40.636&longitude=-77.888&maxradius=5.0")
    ea = json.loads(urllib.request.urlopen(url_a, timeout=15).read())["features"]
    eb = json.loads(urllib.request.urlopen(url_b, timeout=15).read())["features"]
    clear = not ea and not eb
    status = "CLEAR" if clear else "BLOCKED"
    print(f"{date} 17:00-20:00 UTC  [A: {len(ea)} events  B: {len(eb)} events]  --> {status}")
    for f in ea:
        p = f["properties"]
        print(f"  A: M{p['mag']} {ascii_safe(p['place'])}")
    for f in eb:
        p = f["properties"]
        print(f"  B: M{p['mag']} {ascii_safe(p['place'])}")
    return clear

CANDIDATES = [
    "2023-11-15", "2023-11-22", "2023-12-06",
    "2023-12-13", "2023-12-20", "2024-01-10", "2024-01-17",
]

found = None
for d in CANDIDATES:
    if check_sspa_day(d):
        found = d
        print(f"  *** USE THIS DATE FOR SSPA-day: {d}T17:00:00 to {d}T20:00:00 UTC")
        break

if not found:
    print("No clear SSPA-day window found in candidates.")
