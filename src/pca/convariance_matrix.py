import polars as pl 
import datetime as dt


def construct_covariance_matrix(factor_returns: pl.DataFrame, lookback_window: int, date: dt.date):
    chunk = factor_returns.filter(
        pl.col("date").is_between(date-dt.timedelta(days=lookback_window), date)
    )
    
    z_scored_returns = z_score_returns(chunk)

    X = (
        z_scored_returns.drop("lag_ret")
            .pivot(on="factor", index="date")
            .filter(
                pl.col("date").is_between(dt.date(2008,1,1)-dt.timedelta(days=400), dt.date(2008,1,1))
            )
            .drop("date")
            .to_numpy()
    )

    n = X.shape[0]

    return (X.T @ X) / (n - 1)


def z_score_returns(factor_returns: pl.DataFrame) -> pl.DataFrame:
    return (
        factor_returns.drop("lag_ret")
            .with_columns(
                pl.col("ret").mean().over("factor").alias("ret_mean"),
                pl.col("ret").std().over("factor").alias("ret_std")
            )
            .with_columns(
                ((pl.col("ret") - pl.col("ret_mean")) / pl.col("ret_std")).alias("z_score")
            )
            .drop(["ret_mean", "ret_std"])
            
    )