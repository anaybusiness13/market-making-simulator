# Market Making Simulator

A controlled Monte Carlo experiment comparing fixed bid/ask quotes with inventory-aware quoting under stochastic mid-price changes and probabilistic market-order arrivals.

## Run locally

Python 3.11+ recommended.

```bash
python -m pip install numpy pandas matplotlib
python simulator.py --self-test
python simulator.py --paths 100 --steps 500 --seed 42
```

## Model

- Mid-price increment: Gaussian random walk with zero drift and configurable volatility.
- Order arrivals: Poisson probability of at least one order per side, with intensity decreasing exponentially in quote distance.
- Fixed-spread strategy: symmetric quotes around the current mid.
- Inventory-aware strategy: shift quotes down when long and up when short; clamp quotes to remain on their side of the mid.
- Track units, cash, fees, fills, and marked-to-market P&L (cash + inventory × mid). Enforce a hard inventory limit.
- Use identical random shocks and arrival uniforms for each strategy within a path, allowing a paired Monte Carlo comparison.

## Example reproducible results

100 paths × 500 steps, seed 42, default Config.

| Strategy | Mean P&L | P&L std. dev. | Mean max drawdown | Mean absolute inventory |
|---|---:|---:|---:|---:|
| Fixed spread | 25.526 | 12.915 | 10.082 | 6.033 |
| Inventory-aware | 24.365 | 4.556 | 2.058 | 1.752 |

The inventory-aware rule reduced mean exposure and drawdown in this experiment but had slightly lower mean P&L. The paired P&L difference (inventory-aware minus fixed) was -1.161, with an approximate 95% CI of [-3.451, 1.129].

## Outputs

- `results/path_metrics.csv`: per-path profit, drawdown, inventory and fills.
- `results/summary.csv`: aggregated metrics by strategy.
- `results/comparison.png`: example paths and Monte Carlo distributions.

## Limitations

This is a synthetic educational experiment, not an exchange replay or evidence of live profitability. It omits queue priority, order cancellations, price impact, adverse selection, latency, and market microstructure constraints. Terminal P&L is marked to mid rather than liquidated.
