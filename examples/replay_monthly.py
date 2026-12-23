"""Reproduce two consecutive negative forecasts for the same target, then compare policies."""

import numpy as np
import pandas as pd

from time_series_lab import (
    AR1Spec, BacktestConfig, CompositionPolicy, EmpiricalLevelSpec, HierarchyNode,
    HierarchyVersion, InputCandidatePolicy, MonthlyWorkflow, PublicationPolicy, ReplayPolicy, open_engine,
)


def synthetic():
    # Fixed draw from a stationary AR(1) with negative persistence.
    noise = np.random.default_rng(42).normal(0, .6, (313, 51))[-1]
    values = [.55]
    for error in noise:
        values.append(.55 - .72 * (values[-1] - .55) + error)
    values.extend([.55, .58, .61, .52, .7, .6])
    return pd.Series(values, index=pd.date_range("2021-01-31", periods=len(values), freq="ME", tz="UTC"))


TREE = HierarchyVersion((
    HierarchyNode("root", None, "total", "total"),
    HierarchyNode("left", "root", "leaf", "product", "product", "1"),
    HierarchyNode("right", "root", "leaf", "base", "offset", "1"),
))
FORMULAS = {("product", "1"): lambda v: 2 * v["x"], ("offset", "1"): lambda v: 1 + .2 * v["x"]}
BLOCK = PublicationPolicy(inputs={"x": {"finite": True, "mean_min": 0}}, allow_qualified_alternatives=False)
ALTERNATIVE = PublicationPolicy(inputs=BLOCK.inputs, min_coverage=.8, max_relative_crps=1.25)


def initialize(engine, policy=BLOCK):
    series = synthetic()
    app = MonthlyWorkflow(engine, formulas=FORMULAS)
    app.start_workflow(
        "demo", TREE, {"x": series.iloc[:50]}, seed=11, n_paths=500,
        input_policies={"x": InputCandidatePolicy((AR1Spec(), EmpiricalLevelSpec()))},
        backtest=BacktestConfig(30, horizon=24, seed=11),
        composition_policy=CompositionPolicy(dependency="independent", n_backtest_paths=100, coverage_range=None),
        publication_policy=policy,
    )
    return app


def main():
    with open_engine(":memory:") as engine:
        app = initialize(engine)
        for date, value in synthetic().iloc[50:].items():
            closing = app.close_month("demo", date, {"x": value}, {})
            decision = closing["publication"]
            print(date.date(), decision["status"], [
                (item["target"].date().isoformat(), item["horizon"], round(item["mean"], 3))
                for item in decision["violations"]
            ])
        report = app.run_monthly_backtest(
            "demo", start="2025-02-28", end="2025-10-31", output="total", cumulative_window=(1, 3),
            policies={"block": ReplayPolicy(BLOCK), "alternative": ReplayPolicy(ALTERNATIVE)},
        )
        print(report.summary.to_string(index=False))
        print(report.by_horizon.query("kind == 'cumulative' or horizon == 1").to_string(index=False))


if __name__ == "__main__":
    main()
