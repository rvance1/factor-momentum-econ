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