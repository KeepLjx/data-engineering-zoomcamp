#!/usr/bin/env python
"""Generate 500k rows of synthetic NYC taxi trip data for benchmarking."""
import numpy as np
import pandas as pd
from pathlib import Path

OUTPUT = Path(__file__).parent / "taxi_data_500k.csv"
N_ROWS = 500_000
SEED = 42

rng = np.random.default_rng(SEED)

# --- Generate columns ---
df = pd.DataFrame({
    "VendorID":             rng.integers(1, 3, N_ROWS),  # 1 or 2 only
    "passenger_count":      rng.integers(1, 7, N_ROWS, endpoint=True),
    "trip_distance":        np.round(rng.uniform(0.01, 30.0, N_ROWS), 2),
    "fare_amount":          np.round(rng.uniform(2.5, 80.0, N_ROWS), 2),
    "extra":                rng.choice([0.0, 0.5, 1.0], N_ROWS),
    "tip_amount":           np.round(rng.uniform(0.0, 15.0, N_ROWS), 2),
    "total_amount":         np.zeros(N_ROWS),  # compute below
    "PULocationID":         rng.integers(1, 266, N_ROWS, endpoint=True),
    "DOLocationID":         rng.integers(1, 266, N_ROWS, endpoint=True),
    "payment_type":         rng.integers(1, 3, N_ROWS, endpoint=True),
})

# Compute total_amount = fare_amount + extra + tip_amount + mta_tax(0.5) + tolls(0) + improvement(0.3)
df["total_amount"] = np.round(
    df["fare_amount"] + df["extra"] + df["tip_amount"] + 0.5 + 0.3, 2
)

# Generate pickup datetimes throughout 2021
base = pd.Timestamp("2021-01-01")
pickup_seconds = rng.integers(0, 365 * 24 * 3600, N_ROWS)
df["tpep_pickup_datetime"] = base + pd.to_timedelta(pickup_seconds, unit="s")

# Dropoff = pickup + trip duration (2 min to 120 min)
trip_seconds = rng.integers(120, 7200, N_ROWS)
df["tpep_dropoff_datetime"] = (
    df["tpep_pickup_datetime"] + pd.to_timedelta(trip_seconds, unit="s")
)

# Format datetimes as strings (consistent with raw CSV read)
df["tpep_pickup_datetime"] = df["tpep_pickup_datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
df["tpep_dropoff_datetime"] = df["tpep_dropoff_datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")

# Save
df.to_csv(OUTPUT, index=False)
print(f"Generated {N_ROWS:,} rows -> {OUTPUT}")
print(f"File size: {OUTPUT.stat().st_size / 1024 / 1024:.1f} MB")
