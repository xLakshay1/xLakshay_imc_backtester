"""Exercise the dashboard's fill functions on a small synthetic order book."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "prosperity-dashboard-app"))
from round_backtester_core import (
    ProductState,
    fill_buy_order,
    fill_sell_order,
    marked_pnl,
)

# Only the trade constructor is needed for this replay.
MODEL = SimpleNamespace(Trade=lambda *fields: fields)
PRODUCT = "ASH_COATED_OSMIUM"
MID = [
    100,
    99,
    98,
    96,
    95,
    97,
    98,
    100,
    102,
    104,
    105,
    103,
    101,
    99,
    95,
    94,
    93,
    90,
    92,
    94,
    97,
    98,
    100,
    102,
    104,
    105,
    107,
    106,
    103,
    101,
    100,
    99,
    101,
    104,
    102,
    100,
]


def replay(prices, lag=0, depth=4):
    """Submit at the visible touch. Delayed orders retain their original limit."""
    if lag not in (0, 1) or depth <= 0:
        raise ValueError("Use lag 0 or 1 and positive depth")
    state = ProductState()
    peak = 0
    pending = None
    rows = []
    for tick, mid in enumerate(prices):
        book = {"ask": [[mid + 1, depth]], "bid": [[mid - 1, depth]]}
        # Anchor fair value at 100, quoting only if the spread leaves an edge.
        order = None
        if mid <= 98:
            order = (fill_buy_order, mid + 1)
        elif mid >= 102:
            order = (fill_sell_order, mid - 1)
        active = pending if lag else order
        pending = order
        if active:
            fill, price = active
            fill(PRODUCT, price, 6, book, state, tick, MODEL)
        pnl = marked_pnl(state, mid)
        peak = max(peak, pnl)
        rows.append(
            (tick, mid, state.position, state.cash, pnl, pnl - peak, state.gross_qty)
        )
    return pd.DataFrame(
        rows, columns=["tick", "mid", "inventory", "cash", "PnL", "drawdown", "volume"]
    )


def report():
    import matplotlib.pyplot as plt

    plt.rcParams["svg.fonttype"] = "none"
    fig, axes = plt.subplots(3, 1, figsize=(9, 5.3), sharex=True, layout="constrained")
    for lag, depth, color in [(0, 4, "#05786a"), (1, 4, "#b65521"), (0, 2, "#6056ad")]:
        df = replay(MID, lag, depth)
        label = f"{lag} tick delay, {depth} units"
        print(
            label,
            "final PnL",
            df.PnL.iloc[-1],
            "worst drawdown",
            df.drawdown.min(),
            "end inventory",
            df.inventory.iloc[-1],
            "volume",
            df.volume.iloc[-1],
        )
        for ax, key in zip(axes, ["PnL", "inventory", "drawdown"]):
            ax.step(df.tick, df[key], where="post", color=color, label=label)
            ax.set_ylabel(key)
            ax.spines[["right", "top"]].set_visible(False)
    axes[0].legend(ncol=3, frameon=False, fontsize=9, loc="lower right")
    axes[0].set_title("Same orders, different fills  /  synthetic replay", loc="left")
    axes[-1].set_xlabel("Book snapshot")
    fig.savefig(Path(__file__).with_name("fills.svg"))


if __name__ == "__main__":
    report()
