import polars as pl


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