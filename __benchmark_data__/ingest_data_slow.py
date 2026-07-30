#!/usr/bin/env python
"""Slow version: row-by-row CSV processing using pandas iterrows()."""
import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).parent
INPUT_CSV = DATA_DIR / "taxi_data_500k.csv"
OUTPUT_CSV = DATA_DIR / "output_slow_iterrows.csv"


def congestion_surcharge(pulocationid: int) -> float:
    """Map PULocationID to congestion surcharge."""
    if pulocationid <= 50:
        return 2.50
    elif pulocationid <= 100:
        return 3.00
    elif pulocationid <= 150:
        return 3.50
    elif pulocationid <= 200:
        return 2.75
    else:
        return 2.25


def time_of_day(hour: int) -> str:
    """Categorize hour into time-of-day bucket."""
    if 5 <= hour <= 11:
        return "morning"
    elif 12 <= hour <= 16:
        return "afternoon"
    elif 17 <= hour <= 20:
        return "evening"
    else:
        return "night"


def process_slow(input_csv: str, output_csv: str) -> None:
    """Read CSV, process row-by-row with iterrows(), write output."""
    df = pd.read_csv(
        input_csv,
        parse_dates=["tpep_pickup_datetime", "tpep_dropoff_datetime"],
    )

    results = []

    for idx, row in df.iterrows():
        pickup = row["tpep_pickup_datetime"]
        dropoff = row["tpep_dropoff_datetime"]
        trip_dist = row["trip_distance"]
        fare = row["fare_amount"]
        tip = row["tip_amount"]
        total = row["total_amount"]
        pu_loc = row["PULocationID"]

        # Compute derived columns
        trip_duration_min = (dropoff - pickup).total_seconds() / 60.0
        fare_per_mile = fare / trip_dist
        is_long = 1 if trip_dist > 10.0 else 0
        tip_pct = tip / total
        tod = time_of_day(pickup.hour)
        surcharge = congestion_surcharge(pu_loc)

        results.append({
            "VendorID": row["VendorID"],
            "passenger_count": row["passenger_count"],
            "trip_distance": trip_dist,
            "fare_amount": fare,
            "tip_amount": tip,
            "total_amount": total,
            "PULocationID": pu_loc,
            "DOLocationID": row["DOLocationID"],
            "payment_type": row["payment_type"],
            "trip_duration_minutes": np.round(trip_duration_min, 2),
            "fare_per_mile": np.round(fare_per_mile, 2),
            "is_long_trip": is_long,
            "tip_pct": np.round(tip_pct, 4),
            "time_of_day": tod,
            "congestion_surcharge": surcharge,
        })

    result_df = pd.DataFrame(results)
    result_df.to_csv(output_csv, index=False)
    print(f"Slow (iterrows) processing complete -> {output_csv}")


if __name__ == "__main__":
    process_slow(str(INPUT_CSV), str(OUTPUT_CSV))
