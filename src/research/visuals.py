import polars as pl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import pydantic
from .portfolio import get_portfolio_sharpe


class PlotConfig(pydantic.BaseModel):
    title: str = "Factor Momentum Log Returns"
    figsize: tuple[int, int] = (10, 6)
    winner_color: str = "g"
    loser_color: str = "r"
    long_short_color: str = "black"
    alpha: float = 0.7


def plot_portfolios(portfolios: pl.DataFrame, config: PlotConfig = PlotConfig()) -> None:

    ports = portfolios.fill_null(0)
    
    plt.figure(figsize=config.figsize)
    plt.title(config.title)

    dates = ports["date"]
    plt.plot(dates, ports["winners"].cum_sum(), c=config.winner_color, alpha=config.alpha, label="winners")
    plt.plot(dates, ports["losers"].cum_sum(), c=config.loser_color, alpha=config.alpha, label="losers")
    plt.plot(dates, (ports["winners"] - ports["losers"]).cum_sum(), c=config.long_short_color, alpha=config.alpha, label="Long-Short Portfolio")

    plt.legend()

    ax = plt.gca()
    ax.xaxis.set_major_locator(mdates.YearLocator(1))      # one tick every year
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.grid()
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    print(f"Sharpe Ratio of Long-Short Portfolio: {get_portfolio_sharpe(ports):.2f}")


def plot_alpha_decay(signals: pl.DataFrame, max_days: int = 7):
    """
    Calculates and plots the IC term structure (alpha decay) using a clean line graph.
    """
    ic_values = []
    forward_days = list(range(1, max_days + 1))
    

    for k in forward_days:
        target_col = f"ret_t+{k}"
        df = (
            signals.with_columns(
                pl.col("ret").shift(-k).over("factor").alias(target_col)
            )
            .drop_nulls(subset=["signal", target_col])
        )
        
        daily_ic = (
            df.group_by("date")
            .agg(pl.corr("signal", target_col, method="spearman").alias("ic"))
            .drop_nulls(subset=["ic"])
        )
        
        mean_ic = daily_ic.get_column("ic").mean()
        ic_values.append(mean_ic)


    plt.figure(figsize=(12, 6))

    plt.plot(forward_days, ic_values, color="#4C72B0", 
             linestyle='-', linewidth=2.5, markersize=8, label='Mean Rank IC')

    plt.grid(True, linestyle='--', alpha=0.5, color='#CCCCCC')
    plt.axhline(0, color="#333333", linewidth=1.5, linestyle="--")
    
    # Formatting
    plt.title("Alpha Decay (IC Term Structure)", fontsize=16, pad=20)
    plt.xlabel("Forward Horizon (Days from Signal Generation)", fontsize=13)
    plt.ylabel("Mean IC", fontsize=13)
    
    # Clean up the y-axis ticks to avoid overlapping
    y_min, y_max = min(ic_values), max(ic_values)
    padding = (y_max - y_min) * 0.1
    plt.ylim(y_min - padding, y_max + padding)
    
    plt.tight_layout()
    plt.show()


def plot_loadings(loadings, pc_index, highlight="earnyild"):
    plt.figure(figsize=(12, 6))
    plt.title(f"PC{pc_index+1}'s loadings over time")
    plt.grid()
    plt.plot(loadings["date"], loadings.drop("date"), alpha=0.3)
    plt.plot(loadings["date"], loadings.select(highlight), color="black", label=f"{highlight} weight")
    plt.axhline(0, color="#333333", linewidth=1.5, linestyle="--")
    plt.legend()
    plt.show()