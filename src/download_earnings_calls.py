
import argparse
from pathlib import Path

import pandas as pd
import yfinance as yf
from datasets import load_dataset
from tqdm import tqdm


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_NAME = "BUILDERlym/STRUX-Transcripts"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data"

# Maximum number of days between the call date
# and the reported earnings date
EARNINGS_MATCH_DAYS = 10

# Maximum age of a financial reporting period
FINANCIAL_MATCH_DAYS = 150


# ==========================================
# 1. LOAD STRUX DATASET
# ==========================================

def load_earnings_dataset():

    print("Loading STRUX Earnings Call Dataset...")

    dataset = load_dataset(
        DATASET_NAME,
        split="full"
    )

    print(f"Successfully loaded {len(dataset)} earnings calls.")

    return dataset


# ==========================================
# 2. EXTRACT PREPARED REMARKS
# ==========================================

def extract_presentation(prepared_remarks):

    sections = []

    for speaker in prepared_remarks:

        name = speaker.get("name", "Unknown")
        speech = speaker.get("speech", [])

        if isinstance(speech, str):
            speech = [speech]

        text = " ".join(
            str(sentence).strip()
            for sentence in speech
            if sentence
        )

        if text.strip():

            sections.append(
                f"{name}:\n{text}"
            )

    return "\n\n".join(sections)


# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def get_statement_value(statement, keywords):

    if statement is None or statement.empty:
        return None

    for keyword in keywords:

        matching_rows = [
            row for row in statement.index
            if keyword.lower() == str(row).lower()
        ]

        if matching_rows:

            value = statement.loc[matching_rows[0]].iloc[0]

            if pd.notna(value):
                return float(value)

    return None


def get_latest_quarter_statement(statement, call_date):

    if statement is None or statement.empty:
        return None, None

    columns = pd.to_datetime(
        statement.columns,
        errors="coerce"
    )

    valid_dates = [
        date for date in columns
        if pd.notna(date) and date <= call_date
    ]

    if not valid_dates:
        return None, None

    period_end = max(valid_dates)

    days_difference = (
        call_date - period_end
    ).days

    if days_difference > FINANCIAL_MATCH_DAYS:
        return None, None

    matching_column = statement.columns[
        list(columns).index(period_end)
    ]

    return statement[[matching_column]], period_end


# ==========================================
# 4. DOWNLOAD STOCK AND EARNINGS DATA
# ==========================================

def download_company_data(ticker):

    print(f"Downloading financial data for {ticker}...")

    try:

        company = yf.Ticker(ticker)

        # Historical stock prices
        prices = company.history(
            period="max",
            auto_adjust=False
        )

        if prices.empty:
            prices = pd.DataFrame()

        # Historical earnings dates and EPS
        try:

            earnings_dates = company.get_earnings_dates(
                limit=100
            )

        except Exception as error:

            print(f"Could not retrieve earnings dates: {error}")
            earnings_dates = None

        # Quarterly income statement
        try:

            income_statement = company.quarterly_income_stmt

        except Exception as error:

            print(f"Could not retrieve quarterly financials: {error}")
            income_statement = None

        return {
            "prices": prices,
            "earnings_dates": earnings_dates,
            "income_statement": income_statement
        }

    except Exception as error:

        print(f"Error downloading data for {ticker}: {error}")

        return {
            "prices": pd.DataFrame(),
            "earnings_dates": None,
            "income_statement": None
        }


# ==========================================
# 5. EXTRACT STOCK PRICES
# ==========================================

def extract_stock_prices(prices, call_date):

    result = {
        "stock_price_previous_close": None,
        "stock_price_open": None,
        "stock_price_close": None,
        "stock_price_currency": None
    }

    if prices.empty:
        return result

    # Normalize dates to avoid timezone mismatches
    prices = prices.copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)

    prices = prices.sort_index()

    previous_prices = prices[
        prices.index.date < call_date.date()
    ]

    call_prices = prices[
        prices.index.date == call_date.date()
    ]

    if not previous_prices.empty:

        result["stock_price_previous_close"] = float(
            previous_prices.iloc[-1]["Close"]
        )

    if not call_prices.empty:

        result["stock_price_open"] = float(
            call_prices.iloc[0]["Open"]
        )

        result["stock_price_close"] = float(
            call_prices.iloc[-1]["Close"]
        )

    return result


# ==========================================
# 6. EXTRACT EPS DATA
# ==========================================

def extract_eps_data(earnings_dates, call_date):

    result = {
        "eps_actual": None,
        "eps_estimate": None,
        "eps_surprise": None
    }

    if earnings_dates is None or earnings_dates.empty:
        return result

    earnings_dates = earnings_dates.copy()

    earnings_dates.index = pd.to_datetime(
        earnings_dates.index
    )

    # Remove timezone information
    earnings_dates.index = (
        earnings_dates.index.tz_localize(None)
        if earnings_dates.index.tz is not None
        else earnings_dates.index
    )

    date_differences = abs(
        (earnings_dates.index - call_date).days
    )

    nearest_index = date_differences.argmin()

    if date_differences[nearest_index] > EARNINGS_MATCH_DAYS:
        return result

    earnings = earnings_dates.iloc[nearest_index]

    column_mapping = {
        "eps_actual": "Reported EPS",
        "eps_estimate": "EPS Estimate",
        "eps_surprise": "Surprise(%)"
    }

    for output_column, source_column in column_mapping.items():

        if source_column in earnings.index:

            value = earnings[source_column]

            if pd.notna(value):
                result[output_column] = float(value)

    return result


# ==========================================
# 7. EXTRACT QUARTERLY FINANCIAL DATA
# ==========================================

def extract_financial_data(income_statement, call_date):

    result = {
        "financial_period_end": None,
        "revenue_actual": None,
        "net_income": None
    }

    statement, period_end = get_latest_quarter_statement(
        income_statement,
        call_date
    )

    if statement is None:
        return result

    result["financial_period_end"] = (
        period_end.strftime("%Y-%m-%d")
    )

    result["revenue_actual"] = get_statement_value(
        statement,
        ["Total Revenue", "Operating Revenue"]
    )

    result["net_income"] = get_statement_value(
        statement,
        ["Net Income", "Net Income Common Stockholders"]
    )

    return result


# ==========================================
# 8. PROCESS DATASET
# ==========================================

def process_dataset(dataset, ticker=None):

    results = []

    # Cache financial data to avoid repeated downloads
    company_cache = {}

    print("Processing earnings calls...")

    for call in tqdm(dataset):

        company = call["ticker"]

        # Optionally filter by company ticker
        if ticker and company.upper() != ticker.upper():
            continue

        call_date = pd.to_datetime(
            call["date"],
            errors="coerce"
        )

        if pd.isna(call_date):
            continue

        presentation = extract_presentation(
            call["prepared_remarks"]
        )

        if not presentation.strip():
            continue

        # Download company data only once per ticker
        if company not in company_cache:

            company_cache[company] = download_company_data(
                company
            )

        company_data = company_cache[company]

        # Extract stock prices
        stock_data = extract_stock_prices(
            company_data["prices"],
            call_date
        )

        # Extract reported and estimated EPS
        eps_data = extract_eps_data(
            company_data["earnings_dates"],
            call_date
        )

        # Extract actual quarterly financials
        financial_data = extract_financial_data(
            company_data["income_statement"],
            call_date
        )

        results.append({

            "ticker": company,

            "date": call_date.strftime("%Y-%m-%d"),

            "year": call_date.year,

            # Calendar quarter, not fiscal quarter
            "quarter": f"Q{call_date.quarter}",

            "presentation": presentation,

            **stock_data,

            **eps_data,

            **financial_data

        })

    df = pd.DataFrame(results)

    if not df.empty:

        df = df.sort_values(
            ["ticker", "date"]
        ).reset_index(drop=True)

    return df


# ==========================================
# 9. SAVE DATASET
# ==========================================

def save_dataset(df, ticker=None):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    name = ticker.upper() if ticker else "ALL_COMPANIES"

    csv_path = OUTPUT_DIR / (
        f"{name}_earnings_presentations.csv"
    )

    parquet_path = OUTPUT_DIR / (
        f"{name}_earnings_presentations.parquet"
    )

    df.to_csv(
        csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    df.to_parquet(
        parquet_path,
        index=False
    )

    print("\nDataset successfully saved!")

    print(f"CSV file: {csv_path}")
    print(f"Parquet file: {parquet_path}")

    print(f"\nTotal earnings calls: {len(df)}")

    if not df.empty:

        print(
            f"Number of companies: {df['ticker'].nunique()}"
        )

        print(
            f"Time period: {df['year'].min()} - "
            f"{df['year'].max()}"
        )

        print(
            f"Available EPS values: {df['eps_actual'].notna().sum()}"
        )

        print(
            f"Available stock prices: "
            f"{df['stock_price_close'].notna().sum()}"
        )

        print(
            f"Available revenue values: "
            f"{df['revenue_actual'].notna().sum()}"
        )


# ==========================================
# 10. MAIN PROGRAM
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="STRUX Earnings Call Downloader"
    )

    parser.add_argument(
        "--ticker",
        type=str,
        default=None,
        help="Optional company ticker, e.g. AAPL"
    )

    args = parser.parse_args()

    dataset = load_earnings_dataset()

    df = process_dataset(
        dataset,
        ticker=args.ticker
    )

    if df.empty:

        print("No matching earnings presentations found.")
        return

    save_dataset(
        df,
        ticker=args.ticker
    )


if __name__ == "__main__":
    main()
