
import pandas as pd
import numpy as np


class FinancialAnalysis:

    def __init__(self, df):

        self.df = df.copy()

        self.df["date"] = pd.to_datetime(self.df["date"])

        self.df = self.df.sort_values(
            ["ticker", "date"]
        ).reset_index(drop=True)

    # -----------------------------------------------
    # 1. Stock returns
    # -----------------------------------------------

    def calculate_stock_returns(self):

        df = self.df

        # Return from previous close to current close
        df["daily_return"] = (
            (df["stock_price_close"] /
             df["stock_price_previous_close"]) - 1
        ) * 100

        # Overnight price gap
        df["overnight_return"] = (
            (df["stock_price_open"] /
             df["stock_price_previous_close"]) - 1
        ) * 100

        # Intraday return
        df["intraday_return"] = (
            (df["stock_price_close"] /
             df["stock_price_open"]) - 1
        ) * 100

        self.df = df

        return df

    # -----------------------------------------------
    # 2. EPS surprise analysis
    # -----------------------------------------------

    def calculate_eps_surprise(self):

        df = self.df

        # Absolute EPS surprise
        df["eps_surprise_calculated"] = (
            df["eps_actual"] - df["eps_estimate"]
        )

        # Relative EPS surprise in percentage
        df["eps_surprise_percentage"] = np.where(
            df["eps_estimate"] != 0,
            (
                df["eps_actual"] -
                df["eps_estimate"]
            ) / abs(df["eps_estimate"]) * 100,
            np.nan
        )

        # Earnings classification
        df["earnings_result"] = np.select(
            [
                df["eps_actual"] > df["eps_estimate"],
                df["eps_actual"] < df["eps_estimate"]
            ],
            [
                "Beat",
                "Miss"
            ],
            default="Meet"
        )

        self.df = df

        return df

    # -----------------------------------------------
    # 3. Earnings announcement stock reaction
    # -----------------------------------------------

    def calculate_market_reaction(self):

        df = self.df

        # Stock reaction from previous close to close
        df["earnings_market_reaction"] = df["daily_return"]

        # Reaction during overnight trading
        df["opening_market_reaction"] = df["overnight_return"]

        # Reaction during trading session
        df["intraday_market_reaction"] = df["intraday_return"]

        self.df = df

        return df

    # -----------------------------------------------
    # 4. Financial performance classification
    # -----------------------------------------------

    def classify_market_reaction(self):

        df = self.df

        df["market_reaction"] = np.select(
            [
                df["daily_return"] > 0,
                df["daily_return"] < 0
            ],
            [
                "Positive",
                "Negative"
            ],
            default="Neutral"
        )

        return df

    # -----------------------------------------------
    # 5. Correlation analysis
    # -----------------------------------------------

    def calculate_correlations(self):

        columns = [
            "eps_actual",
            "eps_estimate",
            "eps_surprise",
            "eps_surprise_percentage",
            "daily_return",
            "overnight_return",
            "intraday_return"
        ]

        return self.df[columns].corr()

    # -----------------------------------------------
    # 6. Quarterly financial performance
    # -----------------------------------------------

    def quarterly_performance(self):

        return (
            self.df.groupby(
                ["ticker", "year", "quarter"]
            )
            .agg(
                average_daily_return=("daily_return", "mean"),
                average_overnight_return=("overnight_return", "mean"),
                average_intraday_return=("intraday_return", "mean"),
                average_eps_surprise=("eps_surprise_percentage", "mean"),
                earnings_beats=("earnings_result",
                                lambda x: (x == "Beat").sum()),
                earnings_misses=("earnings_result",
                                 lambda x: (x == "Miss").sum()),
                observations=("ticker", "count")
            )
            .reset_index()
        )

    # -----------------------------------------------
    # 7. Full analysis
    # -----------------------------------------------

    def run_analysis(self):

        # Calculate financial indicators
        self.calculate_stock_returns()
        self.calculate_eps_surprise()
        self.calculate_market_reaction()
        self.classify_market_reaction()
    
        return {
            # Original CSV values + calculated indicators
            "financial_data": self.df,
    
            # Additional analysis
            "correlations": self.calculate_correlations(),
            "quarterly_performance": self.quarterly_performance()
        }
