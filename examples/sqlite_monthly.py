"""Synthetic monthly close with persistent SQLite and a versioned tree."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from time_series_lab import (
    BacktestConfig, CandidatePolicy, CompositionPolicy, HierarchyNode,
    HierarchyVersion, KnownVintage, MonthlyWorkflow, open_engine,
)


def item_cost(inputs):
    return inputs["a"] * inputs["b"] * inputs["c"] + inputs["d"]


def adjustment(inputs):
    return 0.2 * inputs["d"]


FORMULAS = {("item-cost", "1"): item_cost, ("adjustment", "1"): adjustment}
TREE = HierarchyVersion((
    HierarchyNode("total", None, "total", "total"),
    HierarchyNode("group", "total", "group", "group"),
    HierarchyNode("y", "group", "leaf", "y", "item-cost", "1"),
    HierarchyNode("adjustment", "group", "leaf", "adjustment", "adjustment", "1"),
))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path, help="SQLite file for the synthetic demo")
    args = parser.parse_args()
    dates = pd.date_range("2020-01-31", periods=83, freq="ME", tz="UTC")
    rng = np.random.default_rng(42)
    noise = rng.normal(scale=.8, size=(59, 3))
    for month in range(1, len(noise)):
        noise[month] += .55 * noise[month - 1]
    data = pd.DataFrame(noise + [10, 4, 2], index=dates[:59], columns=["a", "c", "d"])
    calendar = pd.Series(1 + .003 * np.arange(len(dates)), index=dates)
    workflow_id = "budget-demo"

    with open_engine(args.db) as engine:
        workflow = MonthlyWorkflow(engine, formulas=FORMULAS)
        try:
            initial = workflow.get_latest_forecast(workflow_id)
        except KeyError:
            initial = workflow.start_workflow(
                workflow_id, TREE, {name: data[name].iloc[:57] for name in data},
                known_actuals={"b": calendar.iloc[:57]},
                vintages=[KnownVintage("b", t, dates[0], calendar.loc[t]) for t in dates[:81]],
                backtest=BacktestConfig(30, horizon=24, seed=42),
                candidate_policy=CandidatePolicy(
                    max_candidates=4, differencing="never", garch="never",
                    markov_switching="never", simulation_paths=120,
                ),
                composition_policy=CompositionPolicy(max_combinations=4, n_backtest_paths=160,
                                                     coverage_range=None),
            )
        print(f"Previsão disponível: {initial.forecast_id}")

    for index in (57, 58):
        month = dates[index]
        # Reopen the database at each closing, as a restarted application would.
        with open_engine(args.db) as engine:
            workflow = MonthlyWorkflow(engine, formulas=FORMULAS)
            result = workflow.close_month(
                workflow_id, month, data.loc[month].to_dict(), {"b": calendar.loc[month]},
                vintages=[KnownVintage("b", dates[index + 24], month, calendar.iloc[index + 24])],
            )
            forecast = workflow.get_latest_forecast(workflow_id)
            score = next(row for row in result["scores"] if row["node_id"] == "y")
            np.testing.assert_array_equal(forecast.paths["total"],
                                          forecast.paths["y"] + forecast.paths["adjustment"])
            print(f"{month:%Y-%m} PIT={score['pit']:.3f} z={score['z']:+.2f} "
                  f"alvos={len(forecast.targets)} replay={result['idempotent_replay']}")


if __name__ == "__main__":
    main()
