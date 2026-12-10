"""Load a business hierarchy and its histories, then run the monthly workflow."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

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
CUTOFF = pd.Timestamp("2024-09-30", tz="UTC")
FIRST_MONTH = CUTOFF + pd.offsets.MonthEnd()
WORKFLOW_ID = "budget-demo"


def make_demo_source() -> sqlite3.Connection:
    """Create an example business database, separate from the engine database."""
    source = sqlite3.connect(":memory:")
    source.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE nodes (
            node_id TEXT PRIMARY KEY, parent_id TEXT REFERENCES nodes(node_id),
            kind TEXT NOT NULL, output_name TEXT NOT NULL,
            formula_id TEXT, formula_version TEXT
        );
        CREATE TABLE inputs (input_name TEXT PRIMARY KEY, mode TEXT NOT NULL);
        CREATE TABLE leaf_inputs (
            node_id TEXT REFERENCES nodes(node_id),
            input_name TEXT REFERENCES inputs(input_name),
            PRIMARY KEY (node_id, input_name)
        );
        CREATE TABLE actuals (
            input_name TEXT REFERENCES inputs(input_name), month TEXT, value REAL NOT NULL,
            PRIMARY KEY (input_name, month)
        );
        CREATE TABLE calendar (
            input_name TEXT REFERENCES inputs(input_name), target TEXT, as_of TEXT,
            value REAL NOT NULL, PRIMARY KEY (input_name, target, as_of)
        );
        INSERT INTO nodes VALUES
            ('total', NULL, 'total', 'total', NULL, NULL),
            ('group', 'total', 'group', 'group', NULL, NULL),
            ('y', 'group', 'leaf', 'y', 'item-cost', '1'),
            ('adjustment', 'group', 'leaf', 'adjustment', 'adjustment', '1');
        INSERT INTO inputs VALUES ('a', 'forecast'), ('b', 'known'),
                                  ('c', 'forecast'), ('d', 'forecast');
        INSERT INTO leaf_inputs VALUES ('y', 'a'), ('y', 'b'), ('y', 'c'), ('y', 'd'),
                                       ('adjustment', 'd');
    """)
    dates = pd.date_range("2020-01-31", periods=83, freq="ME", tz="UTC")
    rng = np.random.default_rng(42)
    noise = rng.normal(scale=.8, size=(59, 3))
    for index in range(1, len(noise)):
        noise[index] += .55 * noise[index - 1]
    data = pd.DataFrame(noise + [10, 4, 2], index=dates[:59], columns=["a", "c", "d"])
    calendar = pd.Series(1 + .003 * np.arange(len(dates)), index=dates)
    data["b"] = calendar
    source.executemany(
        "INSERT INTO actuals VALUES (?, ?, ?)",
        ((name, month.isoformat(), float(value))
         for name, series in data.items() for month, value in series.items()),
    )
    source.executemany(
        "INSERT INTO calendar VALUES (?, ?, ?, ?)",
        (("b", target.isoformat(), dates[0 if i < 81 else i - 24].isoformat(), float(value))
         for i, (target, value) in enumerate(calendar.items())),
    )
    source.commit()
    return source


def load_tree(source, root_id="total"):
    rows = source.execute("""
        WITH RECURSIVE subtree(node_id) AS (
            SELECT node_id FROM nodes WHERE node_id = ?
            UNION
            SELECT n.node_id FROM nodes n JOIN subtree s ON n.parent_id = s.node_id
        )
        SELECT n.node_id, n.parent_id, n.kind, n.output_name, n.formula_id, n.formula_version
        FROM nodes n JOIN subtree s ON n.node_id = s.node_id
        ORDER BY n.rowid
    """, (root_id,))
    return HierarchyVersion(tuple(HierarchyNode(*row) for row in rows))


def load_leaf_inputs(source, tree):
    by_leaf = {
        node.node_id: dict(source.execute("""
            SELECT i.input_name, i.mode
            FROM leaf_inputs li JOIN inputs i ON i.input_name = li.input_name
            WHERE li.node_id = ? ORDER BY i.input_name
        """, (node.node_id,)))
        for node in tree.nodes if node.kind == "leaf"
    }
    # The same input can feed multiple leaves. Load its history only once.
    modes = {name: mode for bindings in by_leaf.values() for name, mode in bindings.items()}
    return by_leaf, modes


def read_vintages(source, name, *, through, after=None):
    rows = source.execute("""
        SELECT target, as_of, value FROM calendar
        WHERE input_name = ? AND as_of <= ? AND (? IS NULL OR as_of > ?)
        ORDER BY as_of, target
    """, (name, through.isoformat(), after, after))
    return tuple(KnownVintage(name, target, as_of, value) for target, as_of, value in rows)


def read_initial_data(source, modes, cutoff=CUTOFF):
    histories, known_actuals, vintages = {}, {}, []
    for name, mode in modes.items():
        rows = source.execute("""
            SELECT month, value FROM actuals
            WHERE input_name = ? AND month <= ? ORDER BY month
        """, (name, cutoff.isoformat()))
        dates, values = zip(*rows)
        history = pd.Series(values, index=pd.to_datetime(dates, utc=True), name=name)
        if mode == "forecast":
            histories[name] = history
        else:
            known_actuals[name] = history
            vintages.extend(read_vintages(source, name, through=cutoff))
    return histories, known_actuals, vintages


def read_month(source, modes, month):
    actuals, known_actuals, vintages = {}, {}, []
    previous = (month - pd.offsets.MonthEnd()).isoformat()
    for name, mode in modes.items():
        row = source.execute(
            "SELECT value FROM actuals WHERE input_name = ? AND month = ?",
            (name, month.isoformat()),
        ).fetchone()
        if row is None:
            raise ValueError(f"Missing actual for {name!r} in {month:%Y-%m}")
        if mode == "forecast":
            actuals[name] = row[0]
        else:
            known_actuals[name] = row[0]
            vintages.extend(read_vintages(source, name, through=month, after=previous))
    return actuals, known_actuals, vintages


def run_demo(source, database):
    tree = load_tree(source)
    by_leaf, modes = load_leaf_inputs(source, tree)
    print(f"Entradas por folha: {by_leaf}")
    with open_engine(database) as engine:
        workflow = MonthlyWorkflow(engine, formulas=FORMULAS)
        try:
            initial = workflow.get_latest_forecast(WORKFLOW_ID)
        except KeyError:
            histories, known_actuals, vintages = read_initial_data(source, modes)
            initial = workflow.start_workflow(
                WORKFLOW_ID, tree, histories, known_actuals=known_actuals, vintages=vintages,
                backtest=BacktestConfig(30, horizon=24, seed=42),
                candidate_policy=CandidatePolicy(
                    max_candidates=4, differencing="never", garch="never",
                    markov_switching="never", simulation_paths=120,
                ),
                composition_policy=CompositionPolicy(max_combinations=4, n_backtest_paths=160,
                                                     coverage_range=None),
            )
        print(f"Previsão disponível: {initial.forecast_id}")

    for month in (FIRST_MONTH, FIRST_MONTH + pd.offsets.MonthEnd()):
        actuals, known_month, new_vintages = read_month(source, modes, month)
        # Reopen the database at each closing, as a restarted application would.
        with open_engine(database) as engine:
            workflow = MonthlyWorkflow(engine, formulas=FORMULAS)
            result = workflow.close_month(
                WORKFLOW_ID, month, actuals, known_month, vintages=new_vintages,
            )
            forecast = workflow.get_latest_forecast(WORKFLOW_ID)
            score = next(row for row in result["scores"] if row["node_id"] == "y")
            np.testing.assert_array_equal(forecast.paths["total"],
                                          forecast.paths["y"] + forecast.paths["adjustment"])
            print(f"{month:%Y-%m} PIT={score['pit']:.3f} z={score['z']:+.2f} "
                  f"alvos={len(forecast.targets)} replay={result['idempotent_replay']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path, help="SQLite file for the synthetic demo")
    args = parser.parse_args()
    with closing(make_demo_source()) as source:
        run_demo(source, args.db)


if __name__ == "__main__":
    main()
