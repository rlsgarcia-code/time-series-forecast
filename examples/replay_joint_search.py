"""Replay causal da seleção conjunta, com uma árvore mensal anônima."""

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from time_series_lab import (
    BacktestConfig, CommonFactorPolicy, CompositionPolicy, EmpiricalLevelSpec,
    FactorSearchPolicy, HierarchyNode, HierarchyVersion, InputCandidatePolicy,
    JointSearchPolicy, MedianSpec, MonthlySelectionObjective, MonthlyWorkflow,
    PublicationPolicy, ReplayPolicy, open_engine,
)


def compare(workflow, workflow_id, inputs, positive, output, contract, *,
            evaluations=12, review_every=0, window=(1, 3), **options):
    """Use the same rolling origins, local candidates and publication policy in each arm."""
    inputs = tuple(inputs)
    factor = CommonFactorPolicy(
        inputs, log_inputs=tuple(positive), factor_forecast="engine",
        factor_candidates=("seasonal_ar1", "ar1", "empirical_level"),
        search=FactorSearchPolicy(coordinates=(-.25, 0., .25), sensitivity_grid=(0., .5, 1.)),
    )
    target = MonthlySelectionObjective(output, cumulative_window=window)
    shared = CompositionPolicy(coverage_range=None, n_backtest_paths=100, max_combinations=4)
    joint = JointSearchPolicy(target, max_evaluations=evaluations, local_combinations=2)
    policies = {}
    for label, composition in (
        ("local", shared),
        ("pca", replace(shared, common_factor=replace(factor, search=None))),
        ("joint", replace(shared, common_factor=factor, joint_search=joint)),
    ):
        policies[label] = ReplayPolicy(
            composition_policy=composition, publication_policy=contract, objective=target,
            review_every=review_every, approve_if_qualified=True,
        )
    return workflow.replay(workflow_id, policies=policies, output=output, reference="local",
                           cumulative_window=window, **options)


def synthetic(size=4, months=3, evaluations=12, review_every=0):
    if size < 3 or months < 1:
        raise ValueError("use ao menos três séries e um fechamento")
    rng = np.random.default_rng(31)
    dates = pd.date_range("2019-01-31", periods=60 + months, freq="ME", tz="UTC")
    seasonal = .012 * np.sin(2 * np.pi * dates.month.to_numpy()/12)
    shocks = np.zeros(len(dates))
    for t in range(1, len(dates)):
        shocks[t] = -.35 * shocks[t-1] + .008 * rng.standard_t(6)
    histories, formulas = {}, {}
    nodes = [HierarchyNode("root", None, "total", "total")]
    for i in range(size):
        name = f"x{i:03}"
        delta = .002 + (1 + i / size) * (seasonal + shocks) + .008 * rng.standard_t(5, len(dates))
        histories[name] = pd.Series((10 + i) * np.exp(np.cumsum(delta)), index=dates)
        nodes.append(HierarchyNode(name, "root", "leaf", f"leaf/{name}", name, "1"))
        formulas[name, "1"] = lambda v, name=name: v[name] * v["external"] + v["fixed"]
    inputs = tuple(histories)
    histories["external"] = pd.Series(2 + rng.normal(0, .03, len(dates)), index=dates)
    histories["fixed"] = pd.Series(1., index=dates)
    contract = PublicationPolicy(inputs={n: {"mean_min": 0} for n in inputs})
    with open_engine(":memory:") as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        app.start_workflow(
            "demo", HierarchyVersion(tuple(nodes)), {n: s.iloc[:60] for n, s in histories.items()},
            input_policies={n: InputCandidatePolicy((EmpiricalLevelSpec(), MedianSpec(8)))
                            for n in histories if n != "fixed"},
            backtest=BacktestConfig(48, horizon=24, step=1),
            composition_policy=CompositionPolicy(coverage_range=None, n_backtest_paths=100, max_combinations=4),
            publication_policy=contract, n_paths=200, seed=7,
        )
        for t in dates[60:]:
            app.close_month("demo", t, {n: s[t] for n, s in histories.items()}, {})
        return compare(app, "demo", inputs, inputs, "total", contract, evaluations=evaluations,
                       review_every=review_every)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=4)
    parser.add_argument("--months", type=int, default=3)
    parser.add_argument("--evaluations", type=int, default=12)
    parser.add_argument("--review-every", type=int, default=0)
    args = parser.parse_args()
    report = synthetic(args.series, args.months, args.evaluations, args.review_every)
    print(report.summary[["policy", "months", "gaps", "n_h1", "mae_h1", "n_cumulative",
                          "mae_cumulative"]].to_string(index=False))
    selection = report.publications.query("policy == 'joint'").iloc[0].joint_search
    print("Avaliações", selection["evaluations"])
    print("Seleção inicial", selection["selected"])
    print("Decisão", selection["decision"])
