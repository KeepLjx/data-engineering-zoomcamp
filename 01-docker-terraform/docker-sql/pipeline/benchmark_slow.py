#!/usr/bin/env python
# coding: utf-8
"""
SLOW benchmark -- deliberately inefficient pandas patterns (baseline).
Mimics row-by-row / apply-heavy processing typical of novices.
"""
import time
import pandas as pd
from pathlib import Path

INPUT_CSV = Path(__file__).parent / "test_data_500k.csv"
OUTPUT_CSV = Path(__file__).parent / "output_slow.csv"

t0 = time.perf_counter()

# ---- 1. Read CSV -- no dtype tuning, let pandas infer ----
df = pd.read_csv(INPUT_CSV)

# ---- 2. Parse datetime columns with apply (slow) ----
df["tpep_pickup_datetime"] = df["tpep_pickup_datetime"].apply(pd.Timestamp)
df["tpep_dropoff_datetime"] = df["tpep_dropoff_datetime"].apply(pd.Timestamp)

# ---- 3. trip_duration_min -- row-wise subtraction via apply ----
def calc_duration(row):
    return (row["tpep_dropoff_datetime"] - row["tpep_pickup_datetime"]).total_seconds() / 60.0

df["trip_duration_min"] = df.apply(calc_duration, axis=1)

# ---- 4. is_long_trip -- apply with lambda ----
df["is_long_trip"] = df["trip_distance"].apply(lambda x: 1 if x > 5 else 0)

# ---- 5. tip_pct -- apply with lambda ----
df["tip_pct"] = df.apply(lambda r: round(r["tip_amount"] / (r["fare_amount"] + 0.01), 4), axis=1)

# ---- 6. payment_label -- apply + dict lookup ----
pay_map = {1: "Credit", 2: "Cash", 3: "NoCharge", 4: "Dispute", 5: "Unknown"}
def map_payment(pid):
    return pay_map.get(pid, "Voided")
df["payment_label"] = df["payment_type"].apply(map_payment)

# ---- 7. store_fwd_clean -- apply ----
def clean_sf(flag):
    return "Yes" if flag == "Y" else "No"
df["store_fwd_clean"] = df["store_and_fwd_flag"].apply(clean_sf)

# ---- 8. avg_speed_kmh -- row-wise apply ----
def calc_speed(row):
    hours = row["trip_duration_min"] / 60.0 + 0.001
    return round(row["trip_distance"] / hours, 2)
df["avg_speed_kmh"] = df.apply(calc_speed, axis=1)

# ---- 9. is_peak -- apply with lambda ----
df["is_peak"] = df["tpep_pickup_datetime"].apply(
    lambda dt: 1 if dt.hour in (7, 8, 9, 10, 16, 17, 18, 19) else 0
)

# ---- 10. tolls_pct -- apply with lambda ----
df["tolls_pct"] = df.apply(lambda r: round(r["tolls_amount"] / (r["total_amount"] + 0.01), 4), axis=1)

# ---- 11. Keep only output columns, sort for determinism ----
out_cols = [
    "trip_duration_min", "is_long_trip", "tip_pct", "payment_label",
    "store_fwd_clean", "avg_speed_kmh", "is_peak", "tolls_pct"
]
result = df[out_cols].sort_values(list(out_cols)).reset_index(drop=True)

result.to_csv(OUTPUT_CSV, index=False)

elapsed = time.perf_counter() - t0
print(f"[SLOW]  elapsed: {elapsed:.2f}s  |  rows: {len(result):,}  |  output: {OUTPUT_CSV}")
