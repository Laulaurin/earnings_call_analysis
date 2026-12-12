
import pandas as pd
import re
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_FILE = PROJECT_ROOT / "data" / "earnings_data_cleaned.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "csv_analysis"

OUTPUT_DIR.mkdir(exist_ok=True)

# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(CSV_FILE)

# Treat empty strings and whitespace as missing
df = df.replace(r"^\s*$", pd.NA, regex=True)

df.columns = df.columns.str.strip()

df["date"] = pd.to_datetime(df["date"], errors="coerce")

total_rows = len(df)

print("\n" + "=" * 70)
print("CSV DATASET ANALYSIS")
print("=" * 70)

print(f"\nTotal rows: {total_rows:,}")
print(f"Total columns: {len(df.columns)}")

# ==========================================
# 1. COLUMN ANALYSIS
# ==========================================

column_stats = pd.DataFrame({
    "column": df.columns,
    "total_rows": total_rows,
    "entries": [df[col].count() for col in df.columns],
    "missing": [df[col].isna().sum() for col in df.columns],
    "completeness_%": [
        round(df[col].count() / total_rows * 100, 2)
        if total_rows > 0 else 0
        for col in df.columns
    ]
})

print("\n" + "=" * 70)
print("1. COLUMN COMPLETENESS")
print("=" * 70)

print(column_stats.to_string(index=False))

column_stats.to_csv(
    OUTPUT_DIR / "column_analysis.csv",
    index=False
)

# ==========================================
# 2. PREPARE QUARTER INFORMATION
# ==========================================

def parse_quarter(value):
    """Extract quarter number from values such as Q1, Q2, etc."""

    if pd.isna(value):
        return None

    match = re.search(r"Q\s*([1-4])", str(value).upper())

    if match:
        return int(match.group(1))

    return None


df["year_numeric"] = pd.to_numeric(
    df["year"], errors="coerce"
)

df["quarter_numeric"] = df["quarter"].apply(parse_quarter)

# Only records with valid ticker, year and quarter
quarter_df = df.dropna(
    subset=["ticker", "year_numeric", "quarter_numeric"]
).copy()

quarter_df["year_numeric"] = quarter_df["year_numeric"].astype(int)
quarter_df["quarter_numeric"] = quarter_df["quarter_numeric"].astype(int)

# Unique sequential quarter identifier
# Example: 2018 Q1 = 8072, 2018 Q2 = 8073
quarter_df["quarter_id"] = (
    quarter_df["year_numeric"] * 4
    + quarter_df["quarter_numeric"] - 1
)

# ==========================================
# 3. FIND LONGEST CONSECUTIVE QUARTER PERIOD
# ==========================================

def find_longest_period(group):

    # Each quarter counts once, even if duplicate records exist
    quarters = (
        group.groupby("quarter_id")
        .agg(
            year=("year_numeric", "first"),
            quarter=("quarter_numeric", "first"),
            date=("date", "min")
        )
        .reset_index()
        .sort_values("quarter_id")
    )

    if quarters.empty:
        return {
            "reported_quarters": 0,
            "missing_quarters": 0,
            "longest_consecutive_quarters": 0,
            "longest_period_start": None,
            "longest_period_end": None,
            "longest_period_start_date": None,
            "longest_period_end_date": None
        }

    # Identify consecutive sequences
    quarters["sequence"] = (
        quarters["quarter_id"].diff().fillna(1) != 1
    ).cumsum()

    # Find the longest sequence
    sequences = quarters.groupby("sequence")

    longest = max(
        sequences,
        key=lambda x: len(x[1])
    )[1]

    first = longest.iloc[0]
    last = longest.iloc[-1]

    # Expected quarters between first and last report
    total_expected = (
        quarters["quarter_id"].max()
        - quarters["quarter_id"].min()
        + 1
    )

    reported = len(quarters)

    return {
        "reported_quarters": reported,
        "missing_quarters": total_expected - reported,

        "longest_consecutive_quarters": len(longest),

        "longest_period_start": (
            f"{first['year']} Q{first['quarter']}"
        ),

        "longest_period_end": (
            f"{last['year']} Q{last['quarter']}"
        ),

        "longest_period_start_date": first["date"],

        "longest_period_end_date": last["date"]
    }


# ==========================================
# 4. TICKER ANALYSIS
# ==========================================

ticker_results = []

for ticker, group in df.groupby("ticker"):

    valid_dates = group["date"].dropna()

    quarter_group = quarter_df[
        quarter_df["ticker"] == ticker
    ]

    quarter_analysis = find_longest_period(quarter_group)

    ticker_results.append({
        "ticker": ticker,

        "entries": len(group),

        "first_date": (
            valid_dates.min() if not valid_dates.empty else None
        ),

        "last_date": (
            valid_dates.max() if not valid_dates.empty else None
        ),

        **quarter_analysis
    })


ticker_stats = pd.DataFrame(ticker_results)

ticker_stats["coverage_%"] = (
    ticker_stats["entries"] / total_rows * 100
).round(2) if total_rows else 0

ticker_stats = ticker_stats.sort_values(
    "entries", ascending=False
)

print("\n" + "=" * 70)
print("2. TICKER ANALYSIS")
print("=" * 70)

print(ticker_stats.to_string(index=False))

ticker_stats.to_csv(
    OUTPUT_DIR / "ticker_analysis.csv",
    index=False
)

# ==========================================
# 5. YEARLY DISTRIBUTION PER TICKER
# ==========================================

yearly_stats = (
    df.groupby(["ticker", "year"])
    .size()
    .reset_index(name="entries")
    .sort_values(["ticker", "year"])
)

print("\n" + "=" * 70)
print("3. YEARLY DISTRIBUTION PER TICKER")
print("=" * 70)

print(yearly_stats.to_string(index=False))

yearly_stats.to_csv(
    OUTPUT_DIR / "yearly_ticker_analysis.csv",
    index=False
)

# ==========================================
# 6. LONGEST PERIOD RANKING
# ==========================================

longest_periods = ticker_stats.sort_values(
    "longest_consecutive_quarters",
    ascending=False
)

print("\n" + "=" * 70)
print("4. LONGEST CONTINUOUS QUARTERLY PERIODS")
print("=" * 70)

for _, row in longest_periods.iterrows():

    print(
        f"{row['ticker']:10} | "
        f"{row['longest_consecutive_quarters']:4} quarters | "
        f"{row['longest_period_start']} - "
        f"{row['longest_period_end']}"
    )

# ==========================================
# 7. SAVE LONGEST PERIOD RANKING
# ==========================================

longest_periods[[
    "ticker",
    "longest_consecutive_quarters",
    "longest_period_start",
    "longest_period_end",
    "longest_period_start_date",
    "longest_period_end_date",
    "reported_quarters",
    "missing_quarters"
]].to_csv(
    OUTPUT_DIR / "longest_quarterly_periods.csv",
    index=False
)

# ==========================================
# 8. FINAL REPORT
# ==========================================

print("\n" + "=" * 70)
print("ANALYSIS COMPLETED")
print("=" * 70)

print(f"\nTotal companies: {df['ticker'].nunique()}")
print(f"Total entries: {total_rows:,}")

print(f"\nReports saved in: {OUTPUT_DIR.resolve()}")

print("\nGenerated files:")
print("- column_analysis.csv")
print("- ticker_analysis.csv")
print("- yearly_ticker_analysis.csv")
print("- longest_quarterly_periods.csv")
