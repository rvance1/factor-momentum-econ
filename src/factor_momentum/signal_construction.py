import polars as pl


def get_crossectional_signals(factor_returns: pl.DataFrame, lookback_window: int) -> pl.DataFrame:
    return (

        # Rolling Sum
        factor_returns.with_columns(
            pl.col("lag_ret").rolling_sum(lookback_window).alias("ret_sum")
        )

        # Rank
        .with_columns(
            pl.col("ret_sum").rank("dense").over("date").alias("rank"),
            pl.col("lag_ret").count().over("date").alias("count")
        )

        # Singal (Cross-Sectional)
        .with_columns(
            pl.when(pl.col('rank') < pl.col('count')*0.5+0.5).then(-1)
                .when(pl.col('rank') > pl.col('count')*0.5+0.5).then(1)
                .otherwise(0)
                .alias("signal")
        )

        # Filter
        .drop_nulls()
        .select(["date", "factor", "ret", "signal"])

    )


def get_timeseries_signals(factor_returns: pl.DataFrame, lookback_window: int, shift: int = 0) -> pl.DataFrame:
    return (

        # Rolling Sum
        factor_returns.with_columns(
            pl.col("lag_ret").rolling_sum(lookback_window).shift(shift).over("factor").alias("ret_sum")
        )

        # Singal (Time-Series)
        .with_columns(
            pl.when(pl.col("ret_sum") > 0).then(1).otherwise(-1).alias("signal")
        )


        # Filter
        .drop_nulls()
        .select(["date", "factor", "ret", "signal"])

    )