"""
Phase 2: Dataset Understanding
--------------------------------
Purpose: Load the raw dataset and inspect its structure before any
cleaning or modeling is attempted. This script answers:
    - What shape is the data?
    - What columns (features) exist, and what do they mean?
    - What is the target variable?
    - What data types does Pandas see?
    - Are there missing values?
    - Are there duplicate rows?
    - What do the summary statistics look like?

This is READ-ONLY inspection. Nothing here modifies data/raw/student-mat.csv.
"""

import pandas as pd

# ---------------------------------------------------------------------------
# STEP 1: Load the dataset
# ---------------------------------------------------------------------------
# pd.read_csv() reads a CSV file into a DataFrame (a table-like structure
# with labeled rows and columns).
#
# sep=";"  -> This file uses semicolons as delimiters, not commas.
#             UCI published it this way. If we omit this, Pandas will treat
#             each entire line as a single column, which silently breaks
#             everything downstream.
DATA_PATH = "data/raw/student-mat.csv"
df = pd.read_csv(DATA_PATH, sep=";")

print("=" * 70)
print("STEP 1: Dataset Loaded Successfully")
print("=" * 70)
print(f"File loaded from: {DATA_PATH}")


# ---------------------------------------------------------------------------
# STEP 2: Dataset shape
# ---------------------------------------------------------------------------
# df.shape returns a tuple: (number_of_rows, number_of_columns)
# This tells us immediately how much data we have, and how many
# features we're dealing with.
print("\n" + "=" * 70)
print("STEP 2: Dataset Shape")
print("=" * 70)
print(f"Rows (students):   {df.shape[0]}")
print(f"Columns (features): {df.shape[1]}")


# ---------------------------------------------------------------------------
# STEP 3: Feature names (columns)
# ---------------------------------------------------------------------------
# df.columns returns an Index object listing every column name.
# We convert it to a list for cleaner printing.
print("\n" + "=" * 70)
print("STEP 3: Feature (Column) Names")
print("=" * 70)
print(list(df.columns))


# ---------------------------------------------------------------------------
# STEP 4: Preview the actual data
# ---------------------------------------------------------------------------
# df.head(n) returns the first n rows. This is a sanity check —
# do the values actually look like what we expect (e.g. 'GP'/'MS' for
# school, numbers for age), or did something load incorrectly?
print("\n" + "=" * 70)
print("STEP 4: First 5 Rows (Sanity Check)")
print("=" * 70)
print(df.head())


# ---------------------------------------------------------------------------
# STEP 5: Data types
# ---------------------------------------------------------------------------
# df.dtypes shows what type Pandas inferred for each column:
#   - int64   -> whole numbers (e.g. age, absences)
#   - object  -> text/categorical data (e.g. school, sex, Mjob)
# This matters because ML algorithms need NUMBERS, not text.
# Any column showing as 'object' will need encoding later (Phase 3).
print("\n" + "=" * 70)
print("STEP 5: Data Types")
print("=" * 70)
print(df.dtypes)


# ---------------------------------------------------------------------------
# STEP 6: Missing values
# ---------------------------------------------------------------------------
# df.isnull() returns a same-shaped DataFrame of True/False values
# (True = missing). .sum() then adds up True values per column
# (True behaves as 1, False as 0 in numeric operations).
print("\n" + "=" * 70)
print("STEP 6: Missing Values Per Column")
print("=" * 70)
missing_counts = df.isnull().sum()
print(missing_counts)
print(f"\nTotal missing values in entire dataset: {missing_counts.sum()}")


# ---------------------------------------------------------------------------
# STEP 7: Duplicate rows
# ---------------------------------------------------------------------------
# df.duplicated() flags rows that are EXACT duplicates of an earlier row
# (every single column value matches). .sum() counts how many such rows exist.
print("\n" + "=" * 70)
print("STEP 7: Duplicate Rows")
print("=" * 70)
duplicate_count = df.duplicated().sum()
print(f"Number of fully duplicated rows: {duplicate_count}")


# ---------------------------------------------------------------------------
# STEP 8: Summary statistics (numeric columns)
# ---------------------------------------------------------------------------
# df.describe() computes count, mean, std, min, 25%/50%/75% percentiles,
# and max — but ONLY for numeric columns by default. This tells us the
# spread and central tendency of things like age, study time, and grades.
print("\n" + "=" * 70)
print("STEP 8: Summary Statistics (Numeric Columns)")
print("=" * 70)
print(df.describe())


# ---------------------------------------------------------------------------
# STEP 9: Summary statistics (categorical columns)
# ---------------------------------------------------------------------------
# describe(include="object") gives stats relevant to TEXT columns instead:
#   - count: non-null entries
#   - unique: number of distinct categories
#   - top: most frequent value
#   - freq: how many times the top value appears
print("\n" + "=" * 70)
print("STEP 9: Summary Statistics (Categorical Columns)")
print("=" * 70)
print(df.describe(include="object"))


# ---------------------------------------------------------------------------
# STEP 10: Target variable inspection
# ---------------------------------------------------------------------------
# Our target is G3 (final grade). We look at it in isolation because
# everything we do later exists to predict this one column accurately.
print("\n" + "=" * 70)
print("STEP 10: Target Variable (G3) Overview")
print("=" * 70)
print(df["G3"].describe())
print(f"\nG3 value range: {df['G3'].min()} to {df['G3'].max()}")
