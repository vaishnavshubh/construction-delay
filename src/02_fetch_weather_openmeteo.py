"""
02_fetch_weather_openmeteo.py   (OPTIONAL - swap synthetic weather for real data)
-------------------------------------------------------------------------------
Downloads real daily Mumbai weather from the free Open-Meteo historical API
(no API key needed) and writes it in the same format as weather_daily.csv.

Run:  python src/02_fetch_weather_openmeteo.py --start 2015-01-01 --end 2025-12-31
Then re-run 03_build_features.py. (Activities stay synthetic; only weather becomes real.)

For FORECASTS in production (next 14 days), use https://api.open-meteo.com/v1/forecast
with the same daily variables.
"""
import argparse
from pathlib import Path

import pandas as pd
import requests

MUMBAI = {"latitude": 19.0760, "longitude": 72.8777}
ROOT = Path(__file__).resolve().parents[1]

ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2015-01-01")
ap.add_argument("--end", default="2025-12-31")
args = ap.parse_args()

resp = requests.get(
    "https://archive-api.open-meteo.com/v1/archive",
    params={**MUMBAI, "start_date": args.start, "end_date": args.end,
            "daily": "precipitation_sum,temperature_2m_max", "timezone": "Asia/Kolkata"},
    timeout=60)
resp.raise_for_status()
d = resp.json()["daily"]

w = pd.DataFrame({"date": d["time"], "rainfall_mm": d["precipitation_sum"], "max_temp_c": d["temperature_2m_max"]})
w["rainfall_mm"] = w["rainfall_mm"].fillna(0)
w["rain_day"] = (w.rainfall_mm >= 2.5).astype(int)          # IMD rainy-day definition
w["heavy_rain_day"] = (w.rainfall_mm >= 64.5).astype(int)   # IMD heavy-rain threshold
out = ROOT / "data" / "raw" / "weather_daily.csv"
w.to_csv(out, index=False)
print(f"wrote {len(w):,} days to {out}")
