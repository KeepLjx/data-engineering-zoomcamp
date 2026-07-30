#!/usr/bin/env python
# coding: utf-8
"""
Generate 500k rows of synthetic NYC taxi trip data matching ingest_data.py schema.
"""
import numpy as np
import pandas as pd
from pathlib import Path

ROWS = 500_000
OUTPUT = Path(__file__).parent / "test_data_500k.csv"
SEED = 42

rng = np.random.default_rng(SEED)

n = ROWS

# --- Generate all columns ---
base_date = pd.Timestamp("2021-01-01")

pickup_dt = base_date + pd.to_timedelta(rng.integers(0, 31 * 24 * 60, n), unit="m")
dropoff_offset = rng.integers(1, 180, n)  # 1 to 180 minutes
dropoff_dt = pickup_dt + pd.to_timedelta(dropoff_offset, unit="m")

df = pd.DataFrame({
    "VendorID":             rng.integers(1, 3, n, endpoint=True),
    "tpep_pickup_datetime": pickup_dt,
    "tpep_dropoff_datetime": dropoff_dt,
    "passenger_count":       rng.integers(0, 7, n, endpoint=True),
    "trip_distance":         rng.uniform(0.1, 60.0, n).round(2),
    "RatecodeID":            rng.integers(1, 7, n, endpoint=True),
    "store_and_fwd_flag":    rng.choice(["Y", "N"], n, p=[0.01, 0.99]),
    "PULocationID":           rng.integers(1, 266, n, endpoint=True),
    "DOLocationID":           rng.integers(1, 266, n, endpoint=True),
    "payment_type":           rng.integers(1, 7, n, endpoint=True),
    "fare_amount":            rng.uniform(2.5, 200, n).round(2),
    "extra":                  rng.choice([0.0, 0.5, 1.0], n),
    "mta_tax":                np.where(rng.random(n) < 0.95, 0.5, 0.0),
    "tip_amount":             rng.uniform(0.0, 30.0, n).round(2),
    "tolls_amount":           rng.uniform(0.0, 15.0, n).round(2),
    "improvement_surcharge":  np.where(rng.random(n) < 0.9, 0.3, 0.0),
    "total_amount":           0.0,   # placeholder, computed below
    "congestion_surcharge":   rng.choice([0.0, 2.5, 2.75], n),
})

# total_amount = sum of all charges
df["total_amount"] = (
    df["fare_amount"]
    + df["extra"]
    + df["mta_tax"]
    + df["tip_amount"]
    + df["tolls_amount"]
    + df["improvement_surcharge"]
    + df["congestion_surcharge"]
).round(2)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT, index=False)
print(f"Generated {len(df):,} rows -> {OUTPUT}  ({OUTPUT.stat().st_size / 1024**2:.1f} MB)")
