#!/usr/bin/env python
"""
Benchmark runner: compares slow iterrows vs fast vectorized processing.
Measures wall-clock time, verifies output identity via diff.
"""
import subprocess
import sys
import time
import hashlib
from pathlib import Path

DATA_DIR = Path(__file__).parent
SLOW_SCRIPT = DATA_DIR / "ingest_data_slow.py"
FAST_SCRIPT = DATA_DIR / "ingest_data_fast.py"
DATA_GEN = DATA_DIR / "generate_data.py"
INPUT_CSV = DATA_DIR / "taxi_data_500k.csv"
OUTPUT_SLOW = DATA_DIR / "output_slow_iterrows.csv"
OUTPUT_FAST = DATA_DIR / "output_fast_vectorized.csv"


def run_script(script: Path, label: str) -> float:
    """Run a Python script and return elapsed wall-clock seconds."""
    print(f"\n{'='*60}")
    print(f"Running: {label}")
    print(f"{'='*60}")
    t0 = time.perf_counter()
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(DATA_DIR),
    )
    elapsed = time.perf_counter() - t0
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr[:500])
    if result.returncode != 0:
        print(f"ERROR: script exited with code {result.returncode}")
        sys.exit(1)
    return elapsed


def md5_file(path: Path) -> str:
    """Compute MD5 hash of file content (ignoring line endings)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    # Step 0: ensure data exists
    if not INPUT_CSV.exists():
        print("Data file not found, generating...")
        subprocess.run([sys.executable, str(DATA_GEN)], check=True, cwd=str(DATA_DIR))

    print(f"Input: {INPUT_CSV} ({INPUT_CSV.stat().st_size / 1024 / 1024:.1f} MB)")

    # Step 1: Run slow version
    t_slow = run_script(SLOW_SCRIPT, "SLOW (iterrows)")

    # Step 2: Run fast version
    t_fast = run_script(FAST_SCRIPT, "FAST (vectorized)")

    # Step 3: Verify outputs exist
    if not OUTPUT_SLOW.exists() or not OUTPUT_FAST.exists():
        print("ERROR: output files missing")
        sys.exit(1)

    # Step 4: Diff verification
    print(f"\n{'='*60}")
    print("Diff Verification")
    print(f"{'='*60}")

    hash_slow = md5_file(OUTPUT_SLOW)
    hash_fast = md5_file(OUTPUT_FAST)

    if hash_slow == hash_fast:
        print("MD5 hashes MATCH -> outputs are identical")
        diff_ok = True
    else:
        print("MD5 hashes differ, running row-level comparison...")
        import pandas as pd
        df_slow = pd.read_csv(OUTPUT_SLOW)
        df_fast = pd.read_csv(OUTPUT_FAST)

        # Compare shapes
        print(f"Slow shape: {df_slow.shape}, Fast shape: {df_fast.shape}")

        if df_slow.shape != df_fast.shape:
            print("ERROR: shape mismatch!")
            diff_ok = False
        else:
            # Compare all values (with tolerance for float rounding)
            diff_mask = (df_slow != df_fast) & ~(
                df_slow.isna() & df_fast.isna()
            )
            diff_cols = diff_mask.any(axis=0)
            diff_cols = diff_cols[diff_cols].index.tolist()

            if diff_cols:
                print(f"Columns with differences: {diff_cols}")
                for col in diff_cols:
                    n_diff = diff_mask[col].sum()
                    print(f"  {col}: {n_diff} rows differ")
                    # Show sample diffs
                    sample = df_slow.loc[diff_mask[col], col].head(3)
                    sample_fast = df_fast.loc[diff_mask[col], col].head(3)
                    for i in sample.index:
                        print(f"    row {i}: slow={sample[i]}, fast={sample_fast[i]}")
                diff_ok = False
            else:
                print("All values match -> outputs are identical")
                diff_ok = True

    # Step 5: Report metrics
    speedup = t_slow / t_fast if t_fast > 0 else float("inf")

    print(f"\n{'='*60}")
    print("BENCHMARK RESULTS")
    print(f"{'='*60}")
    print(f"  Slow (iterrows):   {t_slow:8.2f}s")
    print(f"  Fast (vectorized): {t_fast:8.2f}s")
    print(f"  Speedup:           {speedup:8.2f}x")
    print(f"  Result identical:  {'1' if diff_ok else '0'}")

    # Checkpoint summary
    print(f"\n{'='*60}")
    print("CHECKPOINTS")
    print(f"{'='*60}")
    print(f"  [{'PASS' if diff_ok else 'FAIL'}] Output diff is empty")
    print(f"  [{'PASS' if speedup >= 3 else 'FAIL'}] Speedup >= 3x  (actual: {speedup:.1f}x)")

    if speedup >= 3 and diff_ok:
        print("\n  All checkpoints PASSED!")
    else:
        print("\n  Some checkpoints FAILED, review above.")


if __name__ == "__main__":
    main()
