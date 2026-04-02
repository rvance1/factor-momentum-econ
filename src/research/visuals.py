import polars as pl
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import pydantic

class GraphConfig(pydantic.BaseModel):
    title: str = "Factor Momentum Log Returns"
    figsize: tuple[int, int] = (10, 4)
    winner_color: str = "g"
    loser_color: str = "r"
    long_short_color: str = "black"
    alpha: float = 0.7


def graph_signal_portfolios(signals: pl.DataFrame, config: GraphConfig = GraphConfig()) -> None:

    ports = (
        signals.group_by(["date", "signal"]).agg(
            pl.col("ret").sum(),
            pl.col("turnover").sum()
        )
        .pivot(on="signal", index="date")
        .sort("date")
        .rename({"ret_1":"winners", "ret_-1":"losers", "turnover_1":"t_winners", "turnover_-1":"t_losers"})
    )
    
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