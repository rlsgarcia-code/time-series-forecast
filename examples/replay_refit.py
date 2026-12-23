"""Compare monthly and quarterly parameter estimation on two synthetic leaves."""

import numpy as np
import pandas as pd

from time_series_lab import (
    AR1Spec, BacktestConfig, CompositionPolicy, DampedTrendSpec, EmpiricalLevelSpec,
    HierarchyNode, HierarchyVersion, InputCandidatePolicy, LocalLevelSpec, MonthlyData,
    MonthlyWorkflow, RefitPolicy, ReplayPolicy, open_engine,
)


def main(html_path=None):
    months = pd.date_range("2022-01-31", periods=60, freq="ME", tz="UTC")
    rng = np.random.default_rng(41)
    t = np.arange(len(months))
    frame = pd.DataFrame({
        "volume_a": 100 + .4 * t + 5 * np.sin(t / 4) + rng.normal(0, 1.5, len(t)),
        "volume_b": 65 + .15 * t + 3 * np.sin(t / 4) + rng.normal(0, 1, len(t)),
        "ajuste": 15 + rng.normal(0, .8, len(t)),
    }, index=months)
    data = MonthlyData(frame, initial_cutoff=months[47])
    tree = HierarchyVersion((
        HierarchyNode("root", None, "total", "total"),
        HierarchyNode("g-a", "root", "group", "Grupo A"),
        HierarchyNode("a", "g-a", "leaf", "folha_a", "a", "1"),
        HierarchyNode("b", "root", "leaf", "folha_b", "b", "1"),
    ))
    formulas = {
        ("a", "1"): lambda v: 1.2 * v["volume_a"] + v["ajuste"],
        ("b", "1"): lambda v: v["volume_b"] * (1 + v["ajuste"] / 100),
    }
    candidates = {
        name: InputCandidatePolicy((AR1Spec(), LocalLevelSpec(), EmpiricalLevelSpec(), DampedTrendSpec()))
        for name in frame.columns
    }
    with open_engine(":memory:") as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        app.sync_workflow(
            "duas-folhas", tree, data, input_policies=candidates, n_paths=1000,
            backtest=BacktestConfig(36, horizon=24),
            composition_policy=CompositionPolicy(
                preselect_top_k=1, max_combinations=1, coverage_range=None, n_backtest_paths=300,
            ),
        )
        report = app.run_monthly_backtest("duas-folhas", include_graph=html_path is not None, policies={
            "mensal": ReplayPolicy(refit_policy=RefitPolicy(every_months=1)),
            "trimestral": ReplayPolicy(refit_policy=RefitPolicy(every_months=3)),
        })
    if html_path is not None:
        report.to_html(html_path)

    h1 = report.by_horizon.query("kind == 'point' and horizon == 1")
    print(h1[["policy", "output", "n", "mae", "bias", "crps", "coverage"]].round(3).to_string(index=False))
    decisions = [
        {"policy": event.policy, "action": item["action"], "reason": item["reason"] or "—"}
        for event in report.events.itertuples() if event.kind == "close_month"
        for item in event.refit.values()
    ]
    print(pd.DataFrame(decisions).value_counts().rename("entradas × cortes").to_string())


if __name__ == "__main__":
    main()
