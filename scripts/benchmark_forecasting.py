"""Reproduce numerical, selection, calibration and attribution findings with synthetic data."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import importlib
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from time_series_lab import (
    AR1Spec, ARIMASpec, BacktestConfig, CandidatePolicy, CompositionPolicy, EmpiricalLevelSpec,
    HierarchyNode, HierarchyVersion, LocalLevelSpec, MonthlyWorkflow, Observation, ValidationError, open_engine,
)


def ar1_fixture():
    dates = pd.date_range("2022-01-31", periods=56, freq="ME", tz="UTC")
    values = [1 + .00045 * (-1)**t for t in range(39)] + [0.]
    values.extend(np.random.default_rng(45).normal(1., .01, size=16))
    return pd.Series(values, index=dates)


CANDIDATES = CandidatePolicy(max_candidates=4, garch="never", markov_switching="never", simulation_paths=100)
POLICY = CompositionPolicy(preselect_top_k=2, max_combinations=2, n_backtest_paths=128, coverage_range=None)


def reproduce():
    with open_engine(":memory:") as engine:
        engine.variable("x", ar1_fixture().iloc[:40])
        stage = "fit"
        try:
            run = engine.fit("x", AR1Spec())
            print(f"phi={run.state['phi']:.8f}")
            stage = "forecast"
            engine.forecast("x", 16, model_ref=run.model_run_id)
        except ValidationError as exc:
            print(f"{stage}: {type(exc).__name__}: {exc}")


def compare_order():
    module = importlib.import_module("time_series_lab.composition")
    dates = pd.date_range("2022-01-31", periods=48, freq="ME", tz="UTC")
    rng = np.random.default_rng(413)
    with open_engine(":memory:") as engine:
        a, b = [engine.variable(name, pd.Series(rng.normal(size=len(dates)).cumsum(), index=dates))
                for name in ("a", "b")]
        outputs = {"total": a + b, "a": a, "b": b}
        candidates = (ARIMASpec(order=(0, 0, 0), simulation_paths=100), LocalLevelSpec())
        propose = CandidatePolicy.propose

        def fixed_candidates(self, *args, **kwargs):
            return replace(propose(self, *args, **kwargs), candidates=candidates)

        def combinations(names, *args):
            return [tuple(candidates[branch if name == "a" else 0] for name in names) for branch in range(2)]

        def scores():
            run = engine.backtest_expression(
                outputs, backtest=BacktestConfig(30, horizon=6, step=3, seed=11), candidate_policy=CANDIDATES,
                policy=replace(POLICY, n_backtest_paths=100),
            )
            return {row["combination_id"]: row["aggregate_normalized_crps"] for row in run.scores}

        with patch.object(CandidatePolicy, "propose", fixed_candidates):
            with patch.object(module, "_best_combinations", combinations):
                forward = scores()
            with patch.object(module, "_best_combinations", lambda *args: list(reversed(combinations(*args)))):
                reverse = scores()
        print(json.dumps({"A/B": forward, "B/A": reverse}, indent=2))


def ar1_tree():
    values = ar1_fixture()
    for step in (1, 2):
        with open_engine(":memory:") as engine:
            a = engine.variable("a", values)
            b = engine.variable("b", pd.Series(np.random.default_rng(77).normal(2, .2, len(values)),
                                               index=values.index))
            outputs = {"a": a, "b": b, "total": a + b}
            options = {"backtest": BacktestConfig(30, horizon=24, step=step), "policy": POLICY}
            specs = {"a": AR1Spec(), "b": EmpiricalLevelSpec()}
            if "fixed_specs" in inspect.signature(engine.backtest_expression).parameters:
                run = engine.backtest_expression(outputs, **options, fixed_specs=specs)
            else:
                propose = CandidatePolicy.propose

                def force_spec(self, profile, **kwargs):
                    return replace(propose(self, profile, **kwargs), candidates=(specs[profile.series_id],))

                with patch.object(CandidatePolicy, "propose", force_spec):
                    try:
                        run = engine.backtest_expression(outputs, **options)
                    except ValidationError as exc:
                        print(json.dumps({"step": step, "error": str(exc)}))
                        continue
            forecast = engine.compose(outputs, model_ref=run, horizon=24, n_paths=128)
            rejected = [row for row in run.rejections if row["cutoff"] == values.index[39]]
            print(json.dumps({"step": step, "H1": run.scores[0]["by_output"]["total"]["by_horizon"][1]["n"],
                              "prefix_40": rejected, "targets": len(forecast.targets)}, default=str))


def calibration(directory):
    directory.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2010-01-31", periods=104, freq="ME", tz="UTC")
    holdout = 72
    table = []
    diversity = []
    for rho in (0., .85):
        rng = np.random.default_rng(409)
        a, noise = rng.normal(size=(2, len(dates)))
        b = rho * a + np.sqrt(1 - rho**2) * noise
        data = {"a": pd.Series(a, index=dates), "b": pd.Series(b, index=dates)}
        for initial in (60, 40):
            config = BacktestConfig(initial, horizon=24, seed=14)
            with open_engine(":memory:") as engine:
                leaves = {name: engine.variable(name, series.iloc[:holdout]) for name, series in data.items()}
                outputs = {**leaves, "total": leaves["a"] + leaves["b"]}
                selection = engine.backtest_expression(
                    outputs, backtest=config, candidate_policy=CANDIDATES, policy=POLICY,
                )
                wider = engine.backtest_expression(
                    outputs, backtest=config, candidate_policy=CANDIDATES, policy=replace(POLICY, max_combinations=8),
                )
                diversity.extend({"rho": rho, "initial": initial, "budget": budget, **run.search_diagnostics}
                                 for budget, run in ((2, selection), (8, wider)))
                for name, series in data.items():
                    engine.append_history(name, [
                        Observation(stamp, value, f"{name}/{stamp.isoformat()}")
                        for stamp, value in series.iloc[holdout:].items()
                    ])
                for limit in (8, None):
                    for dependence in ("independent", "residual_copula"):
                        run = engine.backtest_expression(
                            outputs, backtest=config, fixed_specs=selection.selected_specs, evaluation_start=dates[holdout],
                            policy=replace(POLICY, dependency=dependence, store_backtest_rows=True,
                                           max_dependency_errors=limit),
                        )
                        columns = {"rho": rho, "initial": initial, "dependency": dependence,
                                   "window": "8" if limit else "all"}
                        for output in outputs:
                            rows = engine.get_backtest_rows(run.composition_run_id, output=output)
                            rows = rows.assign(**columns, covered=rows.actual.between(rows.lower, rows.upper),
                                               width=rows.upper - rows.lower)
                            table.append(rows)
    cells = pd.concat(table, ignore_index=True)
    cells.to_csv(directory / "calibration_cells.csv", index=False)
    # Both dependence modes use the same target cells. For the low-evidence
    # experiment identify the subset before the copula becomes estimable.
    pair_keys = ["rho", "initial", "window", "output", "cutoff", "target"]
    regimes = cells.loc[cells.dependency.eq("residual_copula"), pair_keys + ["paired_errors"]]
    regimes = regimes.rename(columns={"paired_errors": "copula_pairs"})
    cells = cells.merge(regimes, on=pair_keys, validate="many_to_one")
    cells["evidence"] = np.where(cells.copula_pairs < 12, "<12", ">=12")
    summary = cells.groupby(["rho", "initial", "window", "evidence", "dependency", "output", "horizon"]).agg(
        n=("actual", "size"), coverage=("covered", "mean"), width=("width", "mean"),
        bias=("error", "mean"), crps=("crps", "mean"),
    )
    summary.to_csv(directory / "calibration_by_horizon.csv")
    pooled = cells.groupby(["rho", "initial", "window", "evidence", "dependency", "output"]).agg(
        n=("actual", "size"), coverage=("covered", "mean"), width=("width", "mean"),
        bias=("error", "mean"), crps=("crps", "mean"),
    )
    print(pooled.xs("total", level="output").to_string())
    (directory / "search_diversity.json").write_text(json.dumps(diversity, indent=2) + "\n")


@contextmanager
def timed(result, key):
    start = perf_counter()
    yield
    result[key] = perf_counter() - start


def attribution(sizes, paths, permutations):
    for size in sizes:
        with TemporaryDirectory() as directory, open_engine(Path(directory) / "forecast.sqlite3") as engine:
            dates = pd.date_range("2020-01-31", periods=57, freq="ME", tz="UTC")
            histories = {f"x{i}": pd.Series(np.random.default_rng(i).normal(1, .1, len(dates) - 1), index=dates[:-1])
                         for i in range(size)}
            nodes = [HierarchyNode("total", None, "total", "total")]
            formulas = {}
            for i in range(size):
                name = f"leaf{i}"
                nodes.append(HierarchyNode(name, "total", "leaf", name, name, "1"))
                formulas[name, "1"] = lambda x, i=i: x[f"x{i}"] * x[f"x{(i + 1) % size}"]
            tree = HierarchyVersion(tuple(nodes))
            workflow = MonthlyWorkflow(engine, formulas=formulas)
            # The initial configuration has no observed backtest targets.
            initial = workflow.start_workflow(
                "bench", tree, histories, backtest=BacktestConfig(56, horizon=24),
                composition_policy=replace(POLICY, max_combinations=1), n_paths=paths,
            )
            state = workflow._state("bench")
            cutoff = dates[-1]
            result = {"inputs": size, "paths": paths, "permutations": permutations}
            with engine.repository.transaction():
                for name, sid in state["series"].items():
                    engine.append_history(sid, [Observation(cutoff, 1.03, name)])
                outputs = workflow._outputs(state, tree, cutoff, {}, {})
                fit_seconds = 0.0
                persist_fit_seconds = 0.0
                make_run = engine._make_run
                save_fit = engine._save_fit

                def fit(*args):
                    nonlocal fit_seconds
                    start = perf_counter()
                    result = make_run(*args)
                    fit_seconds += perf_counter() - start
                    return result

                def save(*args):
                    nonlocal persist_fit_seconds
                    start = perf_counter()
                    result = save_fit(*args)
                    persist_fit_seconds += perf_counter() - start
                    return result

                with patch.object(engine, "_make_run", side_effect=fit), patch.object(engine, "_save_fit", side_effect=save):
                    with timed(result, "refit_wall_s"):
                        run = workflow._refit(state, outputs)
                result["model_fit_s"], result["model_persistence_s"] = fit_seconds, persist_fit_seconds
                with patch.object(engine.repository, "save_composed_forecast") as defer:
                    with timed(result, "simulation_and_composition_s"):
                        forecast = engine.compose(outputs, model_ref=run, horizon=24, n_paths=paths, seed=7)
                    assert defer.call_count == 1
                with timed(result, "forecast_persistence_s"):
                    engine.repository.save_composed_forecast(forecast)
            with timed(result, "reference_load_s"):
                initial = engine.get_composed_forecast(initial.forecast_id)
                archived = workflow._archived_outputs(state, initial)
            baseline = initial.metadata["attribution_baseline"]
            with timed(result, "attribution_total_s"):
                direct = engine.explain_projection(initial, archived["total"], output="total", period=1,
                                                   baseline=baseline, n_permutations=permutations)
            with timed(result, "attribution_leaves_s"):
                reports = [
                    engine.explain_projection(initial, archived[node.output_name], output=node.output_name, period=1,
                                              baseline=baseline)
                    for node in nodes if node.kind == "leaf"
                ]
            combined = {name: sum(report.contributions.get(name, 0.) for report in reports) for name in histories}
            result["additivity_gap"] = abs(sum(combined.values()) - direct.delta)
            result["same_reference"] = all(report.forecast_id == initial.forecast_id and
                                           all(direct.baseline_values[k] == v for k, v in report.baseline_values.items())
                                           for report in reports)
            result["max_difference_vs_direct"] = max(abs(combined[k] - direct.contributions[k]) for k in combined)
            print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("ar1", "order", "tree", "calibration", "attribution"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[12, 36, 72])
    parser.add_argument("--paths", type=int, default=300)
    parser.add_argument("--permutations", type=int, default=8)
    args = parser.parse_args()
    if args.task == "calibration":
        calibration(args.output)
    elif args.task == "attribution":
        if min(args.sizes) < 2:
            parser.error("--sizes exige ao menos duas entradas")
        attribution(args.sizes, args.paths, args.permutations)
    else:
        {"ar1": reproduce, "order": compare_order, "tree": ar1_tree}[args.task]()


if __name__ == "__main__":
    main()
