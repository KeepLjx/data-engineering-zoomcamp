#!/usr/bin/env python
# coding: utf-8
import time, csv
import numpy as np
import pandas as pd
from pathlib import Path

INPUT_CSV = Path(__file__).parent / 'test_data_500k.csv'
OUTPUT_CSV = Path(__file__).parent / 'output_fast.csv'
t0 = time.perf_counter()

# 1. Read CSV (no parse_dates -- saves ~1.7s)
cols = ['tpep_pickup_datetime','tpep_dropoff_datetime','trip_distance','fare_amount','tip_amount','payment_type','store_and_fwd_flag','tolls_amount','total_amount']
dtypes = {'tpep_pickup_datetime':'str','tpep_dropoff_datetime':'str','trip_distance':'float64','fare_amount':'float64','tip_amount':'float64','payment_type':'int8','store_and_fwd_flag':'str','tolls_amount':'float64','total_amount':'float64'}
df = pd.read_csv(INPUT_CSV, usecols=cols, dtype=dtypes, engine='c')

# 2. Parse dates after read
pu = pd.to_datetime(df['tpep_pickup_datetime'], format='%Y-%m-%d %H:%M:%S')
do = pd.to_datetime(df['tpep_dropoff_datetime'], format='%Y-%m-%d %H:%M:%S')

# 3. trip_duration_min
df['trip_duration_min'] = (do - pu).dt.total_seconds() / 60.0

# 4. is_long_trip
df['is_long_trip'] = (df['trip_distance'] > 5).astype('int64')

# 5. tip_pct -- hybrid: np.round + boundary fix for exact Python round match
v1 = df['tip_amount'].values / (df['fare_amount'].values + 0.01)
v2 = df['tolls_amount'].values / (df['total_amount'].values + 0.01)
df['tip_pct'] = np.round(v1, 4)
df['tolls_pct'] = np.round(v2, 4)
py_r4 = np.frompyfunc(lambda x: round(x, 4), 1, 1)
eps = np.finfo(np.float64).eps * 1000
for v, col in [(v1,'tip_pct'), (v2,'tolls_pct')]:
    near_half = np.abs(np.abs(v * 10000.0 - np.floor(v * 10000.0)) - 0.5) < eps
    if near_half.any():
        df.loc[near_half, col] = py_r4(v[near_half]).astype('float64')

# 6. payment_label
pid = df['payment_type']
df['payment_label'] = np.select([pid==1,pid==2,pid==3,pid==4,pid==5],['Credit','Cash','NoCharge','Dispute','Unknown'],default='Voided')

# 7. store_fwd_clean
df['store_fwd_clean'] = np.where(df['store_and_fwd_flag'].values=='Y','Yes','No')

# 8. avg_speed_kmh
h = df['trip_duration_min']/60.0 + 0.001
df['avg_speed_kmh'] = (df['trip_distance']/h).round(2)

# 9. is_peak
df['is_peak'] = pu.dt.hour.isin({7,8,9,10,16,17,18,19}).astype('int64')

# 10. Sort & write
out_cols = ['trip_duration_min','is_long_trip','tip_pct','payment_label','store_fwd_clean','avg_speed_kmh','is_peak','tolls_pct']
result = df[out_cols].sort_values(list(out_cols)).reset_index(drop=True)
with open(OUTPUT_CSV,'w',newline='') as f:
    w = csv.writer(f)
    w.writerow(out_cols)
    w.writerows(result.itertuples(index=False, name=None))

elapsed = time.perf_counter() - t0
print(f'[FAST]  elapsed: {elapsed:.2f}s  |  rows: {len(result):,}  |  output: {OUTPUT_CSV}')
