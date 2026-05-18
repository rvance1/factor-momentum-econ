import polars as pl
import numpy as np


def construct_basic_portfolios(signals: pl.DataFrame) -> pl.DataFrame:
    return (
        signals.group_by(["date", "signal"]).agg(
            pl.col("ret").sum(),
        )
        .pivot(on="signal", index="date")
        .sort("date")
        .rename({"1":"winners", "-1":"losers"})
        .fill_null(0)
        .with_columns(
            (pl.col("winners")-pl.col("losers")).alias("ls")
        )
    )


def get_portfolio_sharpe(portfolio: pl.DataFrame) -> float:
    returns_monthly = (
        portfolio.with_columns(
            pl.col("date").dt.truncate("1mo").alias("month")
        )
        .group_by("month").agg(
            pl.col("ls").mean()
        )
        .get_column("ls")
    )
    return returns_monthly.mean()*12/(returns_monthly.std()*np.sqrt(12))


def get_ic(signals: pl.DataFrame, window_size: int, lookforward=0) -> pl.Series:
    # Step 1: Calculate strictly forward-looking returns
    df = (
        signals.with_columns(
            pl.col("ret")
            .rolling_sum(window_size)
            .shift(-(window_size+lookforward))
            .over("factor")
            .alias("next_ret")
        )
        .drop_nulls(subset=["signal", "next_ret"])
    )
    
    # Step 2: Calculate CROSS-SECTIONAL Rank IC per day
    daily_ic = (
        df.group_by("date")
        .agg(
            pl.corr("signal", "next_ret", method="spearman").alias("ic")
        )
        .drop_nulls(subset=["ic"]) # Drop if a day has NaN correlation (e.g., no variance)
    )
    
    # Step 3: Return the time-series mean of the daily ICs
    return daily_ic.sort("date")