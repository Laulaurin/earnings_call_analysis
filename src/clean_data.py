
import pandas as pd
import re
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "ALL_COMPANIES_earnings_presentations.csv"
OUTPUT_FILE = PROJECT_ROOT / "data" / "earnings_data_cleaned.csv"

START_YEAR = 2020
START_QUARTER = 1

END_YEAR = 2023
END_QUARTER = 4

OUTPUT_FILE.parent.mkdir(exist_ok=True)

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def parse_quarter(value):

    if pd.isna(value):
        return None

    match = re.search(r"Q\s*([1-4])", str(value).upper())

    return int(match.group(1)) if match else None


def quarter_id(year, quarter):
    return int(year) * 4 + int(quarter) - 1


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

original_rows = len(df)
original_tickers = df["ticker"].nunique()

print("=" * 70)
print("EARNINGS DATA CLEANING")
print("=" * 70)

print(f"\nOriginal rows: {original_rows:,}")
print(f"Original companies: {original_tickers:,}")

# Normalize empty values
df = df.replace(r"^\s*$", pd.NA, regex=True)

# ==========================================
# 5. REMOVE UNNECESSARY COLUMNS
# ==========================================

# Remove completely empty columns
df = df.dropna(axis=1, how="all")

# Remove helper columns
df = df.drop(
    columns=[
        "year_numeric",
        "quarter_numeric",
        "quarter_id"
    ],
    errors="ignore"
)

# ==========================================
# 6. REMOVE ROWS WITH MISSING VALUES
# ==========================================

rows_before_dropna = len(df)

df = df.dropna(axis=0, how="any")

removed_rows = rows_before_dropna - len(df)


# ==========================================
# 1. PREPARE YEAR AND QUARTER
# ==========================================

df["year_numeric"] = pd.to_numeric(
    df["year"], errors="coerce"
)

df["quarter_numeric"] = df["quarter"].apply(parse_quarter)

df = df.dropna(
    subset=["ticker", "year_numeric", "quarter_numeric"]
).copy()

df["year_numeric"] = df["year_numeric"].astype(int)
df["quarter_numeric"] = df["quarter_numeric"].astype(int)

df["quarter_id"] = (
    df["year_numeric"] * 4
    + df["quarter_numeric"] - 1
)

# ==========================================
# 2. DEFINE REQUIRED TIMEFRAME
# ==========================================

start_id = quarter_id(START_YEAR, START_QUARTER)
end_id = quarter_id(END_YEAR, END_QUARTER)

required_quarters = set(range(start_id, end_id + 1))

print("\nRequired timeframe:")
print(f"{START_YEAR} Q{START_QUARTER} - {END_YEAR} Q{END_QUARTER}")
print(f"Required consecutive quarters: {len(required_quarters)}")

# ==========================================
# 3. IDENTIFY QUALIFYING COMPANIES
# ==========================================

qualifying_tickers = []

for ticker, group in df.groupby("ticker"):

    # Only consider reports inside the required timeframe
    company_quarters = set(
        group.loc[
            group["quarter_id"].between(start_id, end_id),
            "quarter_id"
        ].unique()
    )

    # Company must have every required quarter
    if required_quarters.issubset(company_quarters):
        qualifying_tickers.append(ticker)


print("\n" + "=" * 70)
print("COMPANY SELECTION")
print("=" * 70)

print(f"Original companies: {original_tickers:,}")
print(f"Qualifying companies: {len(qualifying_tickers):,}")
print(
    f"Excluded companies: "
    f"{original_tickers - len(qualifying_tickers):,}"
)

# ==========================================
# 4. FILTER COMPANIES AND TIMEFRAME
# ==========================================

df = df[
    (df["ticker"].isin(qualifying_tickers))
    & (df["quarter_id"].between(start_id, end_id))
].copy()

rows_after_period_filter = len(df)

print(f"\nRows after timeframe filtering: {len(df):,}")


# ==========================================
# 7. FINAL VALIDATION
# ==========================================

final_tickers = df["ticker"].nunique()

print("\n" + "=" * 70)
print("FINAL CLEANING REPORT")
print("=" * 70)

print(f"Original rows:              {original_rows:,}")
print(f"Rows after timeframe:       {rows_after_period_filter:,}")
print(f"Rows removed due to NaN:    {removed_rows:,}")
print(f"Final rows:                 {len(df):,}")

print(f"\nOriginal companies:         {original_tickers:,}")
print(f"Qualifying companies:       {len(qualifying_tickers):,}")
print(f"Companies in final dataset: {final_tickers:,}")

print("\nRemaining missing values:")
print(df.isna().sum().to_string())

# ==========================================
# 8. SAVE CLEANED DATASET
# ==========================================

df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 70)
print("CLEANING COMPLETED")
print("=" * 70)

print(f"\nOutput saved to:\n{OUTPUT_FILE}")
