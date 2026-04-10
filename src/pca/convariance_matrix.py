import polars as pl 
import datetime as dt


def construct_covariance_matrix(factor_returns: pl.DataFrame, lookback_window: int, date: dt.date):
    factors = factor_returns.get_column("factor").unique().sort().to_list()
    
    chunk = factor_returns.filter(
        pl.col("date").is_between(date-dt.timedelta(days=lookback_window), date)
    )

    if chunk.shape[0]/len(factors) < lookback_window/2:
        return pl.DataFrame()
    
    z_scored_returns = mad_z_score_returns(chunk)

    X = (
        z_scored_returns
        .pivot(on="factor", index="date")
        .select(["date"] + factors)
        .drop("date")
        .to_numpy()
    )

    n = X.shape[0]

    cov_mat = (X.T @ X) / (n - 1)

    return pl.DataFrame(
        {
            "factor_1": factors,
            **{col: cov_mat[:, idx] for idx, col in enumerate(factors)},
        }
    )


def z_score_returns(factor_returns: pl.DataFrame) -> pl.DataFrame:
    mean_expr = pl.col("ret").mean().over("factor")
    std_expr = pl.col("ret").std().over("factor")
    
    return (
        factor_returns.drop("lag_ret")
        .with_columns(
            ((pl.col("ret") - mean_expr) / std_expr).alias("z_score")
        )
        .drop("ret")
            
    )

def mad_z_score_returns(factor_returns: pl.DataFrame) -> pl.DataFrame:
    median_expr = pl.col("ret").median().over("factor")
    mad_expr = (pl.col("ret") - median_expr).abs().median().over("factor")

    return (
        factor_returns.drop("lag_ret")
        .with_columns(
            z_score = (pl.col("ret") - median_expr) / (mad_expr * 1.4826)
        )
        .drop("ret")
    )