# IMC Prosperity · Execution and backtesting

How much of a backtest survives a one-tick delay?

I ran the same limit orders through the dashboard’s matching code three times. Delaying execution by one snapshot cut final marked P&L from **340 to 188** on this synthetic path. It also cut the worst drawdown. Fewer fills changed both the return and the risk.

![PnL, inventory and drawdown under three execution assumptions](replay/fills.svg)

| Execution | Final marked P&L | Worst drawdown | End inventory | Units traded |
|---|---:|---:|---:|---:|
| Immediate, 4 units available | 340 | −136 | 4 | 100 |
| One tick later, 4 units available | 188 | −40 | 0 | 40 |
| Immediate, 2 units available | 170 | −68 | 2 | 50 |

## Reproduce the comparison

Run from the repository root with Python 3.11 or 3.12. The example needs no competition data, credentials or Rust build.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas matplotlib
python replay/example.py
python -m unittest discover -s replay -v
```

[Replay and plot](replay/example.py) · [Execution tests](replay/test_replay.py) · [Matching code](prosperity-dashboard-app/round_backtester_core.py)

The example submits six units at the best ask when the midpoint is at most 98 and six at the best bid when it is at least 102. The synthetic spread is two ticks. A delayed order keeps its original limit. Each order gets one opportunity to cross displayed liquidity, and any residual expires. An order due after the final snapshot never fills.

The matcher consumes available volume at each eligible price and caps the position at ±80 for this product. P&L is cash plus inventory marked at the midpoint. Drawdown is P&L minus its running high, including the initial zero. The replay omits fees, passive queueing, market impact and final liquidation. The price path deliberately reverts towards 100. This illustrates fill sensitivity and says little about expected live profitability.

The tests cover exhausted liquidity, price limits, both inventory caps, missed fills and round-trip accounting. Replaying every prefix checks that later observations cannot change earlier results **in this example**.

## Run a Prosperity strategy

From the root in the same environment, run:

```sh
cd prosperity-dashboard-app
python -m pip install -r requirements.txt
streamlit run imc_round1_dashboard.py
```

See the [dashboard instructions](prosperity-dashboard-app/README.md) for the round CSV layout and data directory overrides. Use trusted strategy files only. The dashboard executes Python submissions locally.

## What lives where

The [replay](replay/) is the standalone experiment for this repository. The older bundle keeps its directory layout so imports and data paths continue to work. It includes third-party code and team write-ups. Credit and licence terms remain with the respective authors.

| Directory | Purpose and attribution |
|---|---|
| [Dashboard](prosperity-dashboard-app/) | Streamlit runner, strategy example and deterministic matching functions used above |
| [Prosperity 3 backtester](imc-prosperity-3-backtester/) | Bundled [jmerle backtester](https://github.com/jmerle/imc-prosperity-3-backtester) |
| [Frankfurt Hedgehogs](imc-prosperity-3-frankfurt/) | The team's own Prosperity 3 write-up and results |
| [Prosperity 4](imc-prosperity-4/) and [second snapshot](imc-prosperity-4-fresh/) | Bundled Rust-backed Monte Carlo tools with separate setup guides |
| [Manual trading](manual_trading_bruteforce/) | Search scripts for manual rounds |
| [Round files](root_prosperity_files/) | Additional files from the original bundle |

[Original bundle inventory](BUNDLE_MANIFEST.txt)
