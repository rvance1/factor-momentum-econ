import polars as pl 
import datetime as dt

def construct_covariance_matrix(factor_returns: pl.DataFrame, lookback_window: int):
    z_scored_returns = z_score_returns(factor_returns)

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

    return (X.T @ X) / n

def z_score_returns(factor_returns: pl.DataFrame) -> pl.DataFrame:
    pass