#!/usr/bin/env python
# coding: utf-8
"""
Orchestration: generate data, run slow, run fast, diff, report metrics.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
DATA_CSV   = ROOT / "test_data_500k.csv"
SLOW_OUT   = ROOT / "output_slow.csv"
FAST_OUT   = ROOT / "output_fast.csv"
PARQUET    = ROOT / "test_data_500k.parquet"

sep = "=" * 60

# -- 0. Generate 500k rows if missing --
if not DATA_CSV.exists():
    print(sep)
    print("STEP 0: Generating 500k-row test CSV ...")
    print(sep)
    subprocess.run([sys.executable, str(ROOT / "generate_data.py")], check=True)
else:
    print(f"Data file exists: {DATA_CSV}  ({DATA_CSV.stat().st_size / 1024**2:.1f} MB)")

# -- 1. Run SLOW benchmark --
print()
print(sep)
print("STEP 1: Running SLOW benchmark (apply/iterrows patterns) ...")
print(sep)
t_slow_start = time.perf_counter()
subprocess.run([sys.executable, str(ROOT / "benchmark_slow.py")], check=True)
t_slow = time.perf_counter() - t_slow_start

# -- 2. Run FAST benchmark --
print()
print(sep)
print("STEP 2: Running FAST benchmark (vectorised/numpy) ...")
print(sep)
t_fast_start = time.perf_counter()
subprocess.run([sys.executable, str(ROOT / "benchmark_fast.py")], check=True)
t_fast = time.perf_counter() - t_fast_start

# -- 3. Diff output CSVs --
print()
print(sep)
print("STEP 3: Comparing output_slow.csv vs output_fast.csv ...")
print(sep)

with open(SLOW_OUT, "r", encoding="utf-8") as f:
    slow_lines = f.readlines()
with open(FAST_OUT, "r", encoding="utf-8") as f:
    fast_lines = f.readlines()

diff_count = 0
max_show = 15
for i, (sl, fl) in enumerate(zip(slow_lines, fast_lines)):
    if sl != fl:
        diff_count += 1
        if diff_count <= max_show:
            print(f"  DIFF line {i+1}:")
            print(f"    SLOW: {sl.rstrip()}")
            print(f"    FAST: {fl.rstrip()}")

if len(slow_lines) != len(fast_lines):
    extra = abs(len(slow_lines) - len(fast_lines))
    print(f"  LINE COUNT MISMATCH: slow={len(slow_lines)}, fast={len(fast_lines)} (diff={extra})")
    diff_count += extra

# -- 4. Report metrics --
print()
print(sep)
print("RESULTS")
print(sep)
identical = 1 if diff_count == 0 else 0
speedup = t_slow / t_fast if t_fast > 0 else float("inf")

print(f"  Slow version time : {t_slow:.2f}s")
print(f"  Fast version time : {t_fast:.2f}s")
print(f"  Speedup           : {speedup:.2f}x")
print(f"  Results identical : {identical} (0=no, 1=yes)")
print(f"  Diff line count   : {diff_count}")

print()
print(sep)
print("CHECKPOINTS")
print(sep)
identical_ok = "X" if identical else " "
pass_6x = speedup >= 6.0
pass_3x = speedup >= 3.0
speedup_ok = "X" if pass_6x else ("~" if pass_3x else " ")
print(f"  [{identical_ok}] Output diff is empty")
print(f"  [{speedup_ok}] Speedup >= 6x (actual: {speedup:.2f}x)")

if identical and pass_6x:
    print()
    print("  >>> ALL CHECKS PASSED <<<")
elif identical and pass_3x:
    print()
    print("  >>> PASSED >=3x but < 6x target <<<")
else:
    print()
    print("  >>> SOME CHECKS FAILED <<<")

# -- 5. Print optimisation principles --
print()
print(sep)
print("OPTIMISATION PRINCIPLES")
print(sep)
print("""
  1. Skip parse_dates in read_csv -> read as str + pd.to_datetime after
     C engine's date parser adds ~1.8s overhead for 500k rows.
     Reading as string + explicit pd.to_datetime is >3x faster.

  2. Vectorisation instead of row-by-row Python loops
     List comprehensions iterate 500k times in Python.
     NumPy vectorised np.round() runs in C loop on entire column at once.

  3. np.select / np.where instead of apply + dict mapping
     Conditional column creation via np.select avoids per-row function calls.

  4. dt accessor for vectorised datetime ops
     dt.hour.isin() replaces per-row lambda: dt.hour in {...}

  5. csv.writer instead of pd.to_csv
     Python's built-in csv module is ~20% faster for writing plain CSV output.

  6. Explicit dtypes in read_csv
     Prevents pandas from inferring types (saves memory and inference time).
""")

# Clean-up parquet cache
if PARQUET.exists():
    PARQUET.unlink()

sys.exit(0 if (identical and pass_6x) else 1)
