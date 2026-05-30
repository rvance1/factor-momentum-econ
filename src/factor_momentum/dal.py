import polars as pl
import datetime as dt
import numpy as np

import sf_quant.data as sfd


def get_factor_names() -> list[str]:    
    """Get factor names."""
    names = sfd.get_factor_names(type="style")
    return [name for name in sorted(names) if name not in [
        'USSLOWL_MOMENTUM', 
        'USSLOWL_LTREVRSL',
        #'USSLOWL_RESVOL', 
        #'USSLOWL_BETA',
    ]]


def get_factor_returns() -> pl.DataFrame:
    """Get factor returns data."""

    start = dt.date(2001,1,1) 
    end = dt.date(2025,1,1)
    factor_names = get_factor_names()
    factor_returns_raw = (sfd.load_factors(
        start, end, factor_names
        )
        .unpivot(index="date", variable_name="factor", value_name="ret")
    )

    return (
    
    # From percent space to log space
    factor_returns_raw.with_columns(
        pl.col("ret").mul(0.01).log1p()
    )

    # Vol scale
    .with_columns(
        pl.col("ret").truediv(pl.col("ret").std().over("factor")*100*np.sqrt(252)).over("factor").alias("ret")
    )

    # Lag
    .with_columns(
        pl.col("ret").shift(2).over("factor").alias("lag_ret")
    )
)


def construct_factor_covariance_matrix(date_: dt.date) -> pl.DataFrame:
    # Load
    factors = get_factor_names()
    
    fc_df = sfd.load_covariances_by_date(date_).drop("date")

    # Sort headers and columns
    fc_df = fc_df.select(["factor_1"] + factors)

    fc_df = fc_df.filter(pl.col('factor_1').is_in(factors))

    fc_df = fc_df.sort("factor_1")

    # Convert from upper triangular to symetric
    utm = fc_df.drop("factor_1").to_numpy()
    cov_mat = np.where(np.isnan(utm), utm.T, utm)

    # Package
    cov_mat = pl.DataFrame(
        {
            "factor_1": factors,
            **{col: cov_mat[:, idx] for idx, col in enumerate(factors)},
        }
    )

    # Fill NaN (from Barra)
    cov_mat = cov_mat.fill_nan(0)

    return cov_mat


def get_earnings_season_markers(start: dt.date, end: dt.date) -> pl.DataFrame:
    
    quater_filter: pl.Expr = (
        pl.col("date").dt.ordinal_day().is_between(15, 36)   |  # Jan 15–Feb 5
        pl.col("date").dt.ordinal_day().is_between(105, 125) |  # Apr 15–May 5
        pl.col("date").dt.ordinal_day().is_between(196, 217) |  # Jul 15–Aug 5
        pl.col("date").dt.ordinal_day().is_between(288, 309)    # Oct 15–Nov 5
    )
    
    return (pl.date_range(
        start, end, interval="1d", eager=True
    )
    .to_frame(name="date")
    .with_columns(
        pl.when(quater_filter).then(1).otherwise(0).alias("is_earnings_season")
    )
    )