"""Compare recuperação, escala e ajuste do PCA sem alterar o diário de origem."""

from dataclasses import replace

import numpy as np
import pandas as pd

from time_series_lab import (
    BacktestConfig, CommonFactorPolicy, CompositionPolicy, EmpiricalLevelSpec,
    FactorSearchPolicy, HierarchyNode, HierarchyVersion, InputCandidatePolicy,
    LocalLevelSpec, MonthlyWorkflow, PublicationPolicy, ReplayPolicy, open_engine,
)


def compare_adjustment(workflow, workflow_id, inputs, positive, contract, *, weights=None, **options):
    base = CommonFactorPolicy(tuple(inputs), factor_forecast="engine")
    log = replace(base, log_inputs=tuple(positive))
    search = FactorSearchPolicy(input_weights=weights or {})
    policies = {
        "local": ReplayPolicy(disable_common_factor=True, publication_policy=contract),
        "pca_original": ReplayPolicy(common_factor=base, publication_policy=replace(
            contract, allow_factor_level_fallback=False)),
    }
    for label, factor in (
        ("pca_recovery", base),
        ("pca_log", log),
        ("pca_log_sensitivities", replace(log, search=replace(search, coordinates=(0.,)))),
        ("pca_log_adjusted", replace(log, search=search)),
    ):
        policies[label] = ReplayPolicy(common_factor=factor, publication_policy=contract)
    return workflow.replay(workflow_id, policies=policies, reference="local", **options)


def synthetic():
    dates = pd.date_range("2019-01-31", periods=61, freq="ME", tz="UTC")
    x = np.arange(len(dates))
    rng = np.random.default_rng(6)
    histories = {
        name: pd.Series(offset - x*.2 + .2*np.sin(2*np.pi*x/12) + rng.normal(0, .02, len(x)), index=dates)
        for name, offset in (("a", 12.4), ("b", 20), ("c", 30))
    }
    histories["d"] = pd.Series(500 + rng.normal(0, 50, len(x)), index=dates)
    tree = HierarchyVersion((
        HierarchyNode("root", None, "total", "total"),
        HierarchyNode("l", "root", "leaf", "left", "left", "1"),
        HierarchyNode("r", "root", "leaf", "right", "right", "1"),
    ))
    formulas = {("left", "1"): lambda v: v["a"] + v["d"], ("right", "1"): lambda v: v["b"] + v["c"]}
    contract = PublicationPolicy(inputs={"a": {"mean_min": 0}}, max_candidate_attempts=3)
    with open_engine(":memory:") as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        app.start_workflow(
            "demo", tree, {n: s.iloc[:-1] for n, s in histories.items()},
            backtest=BacktestConfig(36, horizon=24, step=3),
            composition_policy=CompositionPolicy(n_backtest_paths=100, coverage_range=None),
            input_policies={n: InputCandidatePolicy((EmpiricalLevelSpec() if n == "d" else LocalLevelSpec(),))
                            for n in histories},
            n_paths=500, seed=7, publication_policy=contract,
        )
        app.close_month("demo", dates[-1], {n: s.iloc[-1] for n, s in histories.items()}, {})
        return compare_adjustment(app, "demo", ("a", "b", "c"), ("a",), contract, output="total")


if __name__ == "__main__":
    report = synthetic()
    print(report.publications[["policy", "cutoff", "status", "failure"]].to_string(index=False))
    print(report.input_levels.query("input == 'a' and horizon == 4")[
        ["policy", "cutoff", "mean", "factor_active", "factor_scale", "factor_level_fallback", "loading"]
    ].to_string(index=False))
