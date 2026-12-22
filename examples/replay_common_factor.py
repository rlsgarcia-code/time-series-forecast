"""Replay do fator comum com um diário sintético ou um workflow do consumidor."""

import numpy as np
import pandas as pd

from time_series_lab import (
    BacktestConfig, CommonFactorPolicy, CompositionPolicy, EmpiricalLevelSpec, HierarchyNode,
    HierarchyVersion, InputCandidatePolicy, MedianSpec, MonthlyWorkflow, PublicationPolicy,
    ReplayPolicy, open_engine,
)


def compare_factors(workflow, workflow_id, inputs, publication_policy, *, budgets=None, **options):
    """Use nomes de entradas forecast do workflow e o mesmo contrato em cada política."""
    names = tuple(inputs)
    policies = {
        "local": ReplayPolicy(disable_common_factor=True, publication_policy=publication_policy),
    }
    for label, extractor, temporal in (
        ("pca_seasonal", "pca", "seasonal"),
        ("pca_ar1", "pca", "seasonal_ar1"),
        ("median_ar1", "median", "seasonal_ar1"),
        ("fa_ar1", "factor_analysis", "seasonal_ar1"),
        ("pca_engine", "pca", "engine"),
    ):
        policies[label] = ReplayPolicy(
            common_factor=CommonFactorPolicy(inputs=names, extractor=extractor, factor_forecast=temporal),
            publication_policy=publication_policy,
        )
    return workflow.replay(
        workflow_id, policies=policies, reference="local", budgets=budgets, **options,
    )


def synthetic_replay():
    rng = np.random.default_rng(27)
    dates = pd.date_range("2019-01-31", periods=68, freq="ME", tz="UTC")
    shock = np.sin(2 * np.pi * dates.month.to_numpy() / 12) + rng.normal(0, .4, len(dates))
    histories = {
        name: pd.Series(100 + np.cumsum(loading * shock + rng.normal(0, .2, len(dates))), index=dates)
        for name, loading in zip(("a", "b", "c", "d"), (1., 2., .5, 0.), strict=True)
    }
    tree = HierarchyVersion((
        HierarchyNode("root", None, "total", "total"),
        HierarchyNode("l", "root", "leaf", "left", "product", "1"),
        HierarchyNode("r", "root", "leaf", "right", "sum", "1"),
    ))
    formulas = {
        ("product", "1"): lambda v: v["a"] * v["b"],
        ("sum", "1"): lambda v: v["c"] + v["d"],
    }
    contract = PublicationPolicy(inputs={"a": {"mean_min": 0}})
    budgets = pd.DataFrame([
        {"output": name, "target": target, "as_of": dates[59], "value": value}
        for name, value in (("left", 90.), ("right", 10.)) for target in dates[60:]
    ])
    with open_engine(":memory:") as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        app.start_workflow(
            "demo", tree, {key: s.iloc[:60] for key, s in histories.items()},
            backtest=BacktestConfig(36, horizon=24, step=3), publication_policy=contract,
            composition_policy=CompositionPolicy(n_backtest_paths=150, coverage_range=None),
            input_policies={key: InputCandidatePolicy((EmpiricalLevelSpec(), MedianSpec(8)))
                            for key in histories},
            n_paths=500, seed=7,
        )
        for month in dates[60:]:
            app.close_month("demo", month, {key: s[month] for key, s in histories.items()}, {})
        return compare_factors(app, "demo", ("a", "b", "c"), contract, budgets=budgets,
                               output="total", cumulative_window=(1, 6))


if __name__ == "__main__":
    report = synthetic_replay()
    print(report.summary.to_string(index=False))
    print(report.input_comparison.query("input == 'a' and horizon == 1").to_string(index=False))
    observed = report.factor_performance.query("horizon == 1").dropna(subset=["actual"])
    print(observed.groupby("policy").agg(
        n=("error", "size"), mae=("error", lambda e: e.abs().mean()),
        gain_vs_zero=("mae_gain_vs_zero", "mean"), crps=("crps", "mean"),
    ))
    print(report.economic_comparison.query("horizon == 1").groupby("policy")[
        ["gross_error", "net_error", "budget_share_improved"]
    ].mean())
