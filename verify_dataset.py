"""
verify_dataset.py
Sanity-check the NYC TLC yellow taxi file before writing the proposal.
Usage:  python verify_dataset.py yellow_tripdata_2026-08.parquet
Requires: pip install pandas pyarrow
"""
import sys
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "yellow_tripdata_2026-08.parquet"
df = pd.read_parquet(path)

print("=" * 60)
print("1. SIZE")
print("=" * 60)
rows, cols = df.shape
num_cols = df.select_dtypes(include="number").columns
num_values = rows * len(num_cols)
print(f"Rows: {rows:,}   Columns: {cols}   Numeric columns: {len(num_cols)}")
print(f"Numeric values (rows x numeric cols): {num_values:,}")
print("PASS: > 10M floats" if num_values > 10_000_000 else "FAIL: under 10M floats")

print("\n" + "=" * 60)
print("2. SCHEMA (column, dtype, % missing)")
print("=" * 60)
missing = df.isna().mean() * 100
for c in df.columns:
    print(f"{c:<28}{str(df[c].dtype):<18}{missing[c]:6.2f}% missing")

print("\n" + "=" * 60)
print("3. DATE RANGE (should be August 2026)")
print("=" * 60)
pu = df["tpep_pickup_datetime"]
print(f"Earliest pickup: {pu.min()}   Latest pickup: {pu.max()}")
outside = ((pu < "2026-08-01") | (pu >= "2026-09-01")).sum()
print(f"Rows with pickup outside August: {outside:,}")

print("\n" + "=" * 60)
print("4. TARGET: trip duration in minutes")
print("=" * 60)
dur = (df["tpep_dropoff_datetime"] - pu).dt.total_seconds() / 60
df["duration_min"] = dur
print(dur.describe(percentiles=[.01, .25, .5, .75, .99]).round(2))

print("\n" + "=" * 60)
print("5. NOISE / BAD ROWS")
print("=" * 60)
checks = {
    "duration <= 0 min": dur <= 0,
    "duration > 180 min": dur > 180,
    "trip_distance <= 0": df["trip_distance"] <= 0,
    "trip_distance > 100 mi": df["trip_distance"] > 100,
    "fare_amount < 0": df["fare_amount"] < 0,
    "total_amount < 0": df["total_amount"] < 0,
    "passenger_count == 0 (missing kept)": df["passenger_count"] == 0,
    "unknown zone (264/265) pickup or dropoff":
        df["PULocationID"].isin([264, 265]) | df["DOLocationID"].isin([264, 265]),
}
any_bad = pd.Series(False, index=df.index)
for name, mask in checks.items():
    print(f"{name:<45}{mask.sum():>10,}  ({mask.mean()*100:5.2f}%)")
    any_bad |= mask
print(f"{'Rows failing ANY check':<45}{any_bad.sum():>10,}  ({any_bad.mean()*100:5.2f}%)")
print(f"Rows left after cleaning: {(~any_bad).sum():,}")

print("\n" + "=" * 60)
print("6. NUMERIC RANGES (for the proposal's attribute table)")
print("=" * 60)
with pd.option_context("display.width", 200, "display.max_columns", 50):
    print(df[num_cols].describe().T[["min", "50%", "max"]].round(2))

print("\n" + "=" * 60)
print("6b. WHO ARE THE ROWS WITH MISSING passenger_count?")
print("=" * 60)
miss = df["passenger_count"].isna()
print("payment_type counts, missing vs. present passenger_count:")
print(pd.crosstab(df["payment_type"], miss.rename("passenger_missing")))
print("\nrequest_source filled when passenger_count missing:",
      f"{df.loc[miss, 'request_source'].notna().mean()*100:.1f}%")
print("request_source values:")
print(df["request_source"].value_counts(dropna=False).head(10))
print("\nMedian duration (min), missing vs. present passenger_count:")
print(df.groupby(miss)["duration_min"].median().round(2))

print("\n" + "=" * 60)
print("7. ZONES")
print("=" * 60)
print(f"Unique pickup zones: {df['PULocationID'].nunique()}   "
      f"Unique dropoff zones: {df['DOLocationID'].nunique()}")
