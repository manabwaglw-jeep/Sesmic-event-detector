"""
comcat_audit.py
===============
Audit USGS ComCat seismicity during the quiet noise period:
2023-05-15 01:30:00 to 04:00:00 UTC (including 30 min before).
"""

import json
import urllib.request
from datetime import datetime

BASE_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson"
START_TIME = "2023-05-15T01:30:00"
END_TIME = "2023-05-15T04:00:00"

STATIONS = {
    "TUC": {"name": "Tucson, Arizona", "lat": 32.310, "lon": -110.785},
    "COR": {"name": "Corvallis, Oregon", "lat": 44.586, "lon": -123.303},
    "SSPA": {"name": "Standing Stone, Pennsylvania", "lat": 40.636, "lon": -77.888},
}

def query_comcat(params):
    url = BASE_URL + "&" + "&".join(f"{k}={v}" for k, v in params.items())
    req = urllib.request.urlopen(url)
    data = json.loads(req.read().decode("utf-8"))
    return url, data

# 1. Global M >= 5.0
p_global = {
    "starttime": START_TIME,
    "endtime": END_TIME,
    "minmagnitude": "5.0",
}
url_g, data_g = query_comcat(p_global)
print("=" * 74)
print("QUERY 1: Global M >= 5.0 (including 30 min before window)")
print(f"URL: {url_g}")
print(f"Events returned: {len(data_g['features'])}")
for f in data_g["features"]:
    props = f["properties"]
    t_utc = datetime.utcfromtimestamp(props["time"] / 1000.0).isoformat()
    print(f"  M{props['mag']} - {props['place']} at {t_utc} UTC")
print()

# 2. Local M >= 2.5 within 5 degrees (~555 km) for each station
for sta, info in STATIONS.items():
    p_loc = {
        "starttime": START_TIME,
        "endtime": END_TIME,
        "minmagnitude": "2.5",
        "latitude": str(info["lat"]),
        "longitude": str(info["lon"]),
        "maxradius": "5.0",
    }
    url_l, data_l = query_comcat(p_loc)
    print(f"QUERY 2 ({sta}): M >= 2.5 within 5 deg of {sta} ({info['name']})")
    print(f"URL: {url_l}")
    print(f"Events returned: {len(data_l['features'])}")
    for f in data_l["features"]:
        props = f["properties"]
        t_utc = datetime.utcfromtimestamp(props["time"] / 1000.0).isoformat()
        print(f"  M{props['mag']} - {props['place']} at {t_utc} UTC")
    print()

# 3. Target window around flagged TUC blip:
# Step 872 and 874: 2023-05-15 03:12:40 to 03:13:00 UTC
# Check if ANY event of ANY magnitude occurred in Arizona/California/Mexico near TUC:
p_tuc_fine = {
    "starttime": "2023-05-15T02:45:00",
    "endtime": "2023-05-15T03:30:00",
    "latitude": "32.310",
    "longitude": "-110.785",
    "maxradius": "10.0",
}
url_fine, data_fine = query_comcat(p_tuc_fine)
print("QUERY 3 (Targeted TUC audit around 03:12:50 UTC, any magnitude within 10 deg):")
print(f"URL: {url_fine}")
print(f"Events returned: {len(data_fine['features'])}")
for f in data_fine["features"]:
    props = f["properties"]
    t_utc = datetime.utcfromtimestamp(props["time"] / 1000.0).isoformat()
    print(f"  M{props['mag']} - {props['place']} at {t_utc} UTC")
print("=" * 74)
