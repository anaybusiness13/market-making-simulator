"""Reproducible market making Monte Carlo simulation.
Run: python simulator.py --paths 500 --steps 1000 --seed 42
"""
import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Config:
    initial_mid: float = 100.0
    sigma: float = 0.08  # price units per square-root step
    half_spread: float = 0.12
    skew: float = 0.015  # quote shift per unit of inventory
    arrival_rate: float = 0.5
    depth_decay: float = 6.0
    fee: float = 0.005
    inventory_limit: int = 15


def simulate(shocks, uniforms, cfg, inventory_aware):
    """Independent buy/sell arrival uniforms; prices shared across strategies."""
    n = len(shocks)
    if uniforms.shape != (n, 2):
        raise ValueError("Need two arrival uniforms per step")
    mid, inventory, cash = cfg.initial_mid, 0, 0.0
    rows = [(0, mid, inventory, cash, 0.0, 0)]
    fills = 0
    for i, (shock, u) in enumerate(zip(shocks, uniforms), 1):
        shift = cfg.skew * inventory if inventory_aware else 0.0
        # Keep both quotes on their respective sides of the current mid.
        bid_depth = max(0.01, cfg.half_spread + shift)
        ask_depth = max(0.01, cfg.half_spread - shift)
        bid, ask = mid-bid_depth, mid+ask_depth
        # Poisson arrival probability of at least one market order per step.
        probability = -np.expm1(-cfg.arrival_rate * np.exp(
            -cfg.depth_decay * np.array([bid_depth, ask_depth])))
        buy = inventory < cfg.inventory_limit and u[0] < probability[0]
        sell = inventory > -cfg.inventory_limit and u[1] < probability[1]
        if buy:
            inventory += 1
            cash -= bid + cfg.fee
        if sell:
            inventory -= 1
            cash += ask - cfg.fee
        fills += int(buy) + int(sell)
        mid += cfg.sigma * shock
        rows.append((i, mid, inventory, cash, cash+inventory*mid, fills))
    return pd.DataFrame(rows, columns=["step", "mid", "inventory", "cash", "pnl", "fills"])


def summarize(path):
    pnl = path.pnl.to_numpy()
    inventory = path.inventory.to_numpy()
    return dict(terminal_pnl=pnl[-1],
                drawdown=np.max(np.maximum.accumulate(pnl)-pnl),
                mean_abs_inventory=np.mean(np.abs(inventory)),
                max_abs_inventory=np.max(np.abs(inventory)),
                fills=int(path.fills.iloc[-1]))


def experiment(paths, steps, seed, cfg, output):
    if paths < 2 or steps < 1:
        raise ValueError("Need at least two paths and one step")
    rng = np.random.default_rng(seed)
    records, examples = [], {}
    labels = ["fixed_spread", "inventory_aware"]
    for path_id in range(paths):
        shocks = rng.standard_normal(steps)
        uniforms = rng.random((steps, 2))
        for label in labels:
            path = simulate(shocks, uniforms, cfg, label == "inventory_aware")
            records.append(dict(path=path_id, strategy=label, **summarize(path)))
            if path_id == 0:
                examples[label] = path
    metrics = pd.DataFrame(records)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "path_metrics.csv", index=False)
    summary = metrics.groupby("strategy").agg(
        mean_pnl=("terminal_pnl", "mean"), pnl_std=("terminal_pnl", "std"),
        mean_drawdown=("drawdown", "mean"), mean_exposure=("mean_abs_inventory", "mean"),
        mean_fills=("fills", "mean"))
    summary.to_csv(output / "summary.csv")
    print(summary.to_string())
    paired = metrics.pivot(index="path", columns="strategy", values="terminal_pnl")
    delta = paired.inventory_aware-paired.fixed_spread
    se = delta.std(ddof=1)/np.sqrt(paths)
    print(f"Paired mean P&L difference: {delta.mean():.3f} "
          f"(approx. 95% CI {delta.mean()-1.96*se:.3f}, {delta.mean()+1.96*se:.3f})")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for label, path in examples.items():
        axes[0, 0].plot(path.step, path.pnl, label=label)
        axes[0, 1].plot(path.step, path.inventory, label=label)
        group = metrics[metrics.strategy == label]
        axes[1, 0].hist(group.terminal_pnl, bins=30, alpha=0.5, label=label)
        axes[1, 1].hist(group.mean_abs_inventory, bins=25, alpha=0.5, label=label)
    for ax, title, x, y in zip(axes.flat,
        ["Example P&L", "Example inventory", "Terminal P&L", "Inventory exposure"],
        ["Step", "Step", "P&L", "Mean absolute inventory"],
        ["Mark-to-market P&L", "Units", "Paths", "Paths"]):
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    return metrics


def self_test():
    cfg = Config()
    shocks = np.zeros(100)
    uniforms = np.zeros((100, 2))
    path = simulate(shocks, uniforms, cfg, True)
    assert np.all(path.inventory == 0)
    assert np.isclose(path.pnl.iloc[-1], 200*(cfg.half_spread-cfg.fee))
    for buy_only in [True, False]:
        u = np.tile([0.0, 1.0] if buy_only else [1.0, 0.0], (100, 1))
        p = simulate(shocks, u, cfg, True)
        assert p.inventory.abs().max() == cfg.inventory_limit
        assert np.allclose(p.pnl, p.cash+p.inventory*p.mid)
    print("Cash accounting, fill P&L and inventory limit checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=500)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        experiment(args.paths, args.steps, args.seed, Config(), args.output)
