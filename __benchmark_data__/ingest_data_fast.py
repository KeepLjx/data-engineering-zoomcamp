#!/usr/bin/env python
"""Fast version: vectorized CSV processing using native pandas/numpy operations."""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent
INPUT_CSV = DATA_DIR / "taxi_data_500k.csv"
OUTPUT_CSV = DATA_DIR / "output_fast_vectorized.csv"


def process_fast(input_csv: str, output_csv: str) -> None:
    """Read CSV, process with vectorized operations, write output."""
    df = pd.read_csv(
        input_csv,
        parse_dates=["tpep_pickup_datetime", "tpep_dropoff_datetime"],
    )

    # === Vectorized operations (all columns computed in one pass) ===

    # 1. trip_duration_minutes
    df["trip_duration_minutes"] = (
        (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"])
        .dt.total_seconds()
        .div(60)
        .round(2)
    )

    # 2. fare_per_mile
    df["fare_per_mile"] = (df["fare_amount"] / df["trip_distance"]).round(2)

    # 3. is_long_trip (vectorized boolean -> int)
    df["is_long_trip"] = (df["trip_distance"] > 10.0).astype(int)

    # 4. tip_pct
    df["tip_pct"] = (df["tip_amount"] / df["total_amount"]).round(4)

    # 5. time_of_day: use np.select with hour of day
    hour = df["tpep_pickup_datetime"].dt.hour
    tod_conditions = [
        hour.between(5, 11),
        hour.between(12, 16),
        hour.between(17, 20),
    ]
    tod_choices = ["morning", "afternoon", "evening"]
    df["time_of_day"] = np.select(tod_conditions, tod_choices, default="night")

    # 6. congestion_surcharge: use np.select (vectorized conditions)
    pu = df["PULocationID"]
    conditions = [pu <= 50, pu <= 100, pu <= 150, pu <= 200, pu > 200]
    choices = [2.50, 3.00, 3.50, 2.75, 2.25]
    df["congestion_surcharge"] = np.select(conditions, choices)

    # --- Select output columns (same order as slow version) ---
    result = df[[
        "VendorID", "passenger_count", "trip_distance",
        "fare_amount", "tip_amount", "total_amount",
        "PULocationID", "DOLocationID", "payment_type",
        "trip_duration_minutes", "fare_per_mile", "is_long_trip",
        "tip_pct", "time_of_day", "congestion_surcharge",
    ]]

    result.to_csv(output_csv, index=False)
    print(f"Fast (vectorized) processing complete -> {output_csv}")


if __name__ == "__main__":
    process_fast(str(INPUT_CSV), str(OUTPUT_CSV))
