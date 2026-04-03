import polars as pl
import datetime as dt
import numpy as np

import sf_quant.data as sfd


def get_factor_returns() -> pl.DataFrame:
    """Get factor returns data."""

    start = dt.date(2001,1,1) 
    end = dt.date(2026,1,1)
    factor_names = sfd.get_factor_names(type="style")
    factor_returns_raw = (sfd.load_factors(
        start, end, factor_names
        )
        .drop(['USSLOWL_MOMENTUM', 'USSLOWL_BETA'])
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
        pl.col("ret").shift(1).over("factor").alias("lag_ret")
    )
)