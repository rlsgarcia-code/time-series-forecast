import csv
from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook as read_xlsx

from examples.excel_monthly import WorkbookError, load_workbook, main
from examples.generate_excel_monthly import generate_examples
from examples.sqlite_monthly import CUTOFF, FIRST_MONTH, FORMULAS, WORKFLOW_ID
from time_series_lab import MonthlyWorkflow, open_engine


@pytest.fixture
def workbooks(tmp_path):
    return generate_examples(tmp_path)


def test_cli_validates_initializes_reloads_and_queries_after_reopening(workbooks, tmp_path, capsys):
    initial, reload = workbooks
    db = tmp_path / "demo.sqlite3"
    def run(*args):
        status = main(list(map(str, args)))
        output = capsys.readouterr()
        assert status == 0, output.err
        return output.out

    assert "Arquivo válido" in run("validate", initial)
    assert "Arquivo válido" in run("validate", reload)
    assert not list(tmp_path.glob("*.sqlite3"))
    run("init", initial, "--db", db)
    with open_engine(db) as engine:
        workflow = MonthlyWorkflow(engine, formulas=FORMULAS)
        previous = workflow.get_latest_forecast(WORKFLOW_ID)
        assert previous.targets[0] == FIRST_MONTH
    assert "changes=5 replay=False" in run("reload", reload, "--db", db)
    assert "changes=5 replay=True" in run("reload", reload, "--db", db)

    batch = load_workbook(reload, formulas=FORMULAS)
    with open_engine(db) as engine:
        workflow = MonthlyWorkflow(engine, formulas=FORMULAS)
        receipt = workflow.get_reload(WORKFLOW_ID, batch.config.batch_id)
        closing = workflow.get_closing(WORKFLOW_ID, FIRST_MONTH)
        current = workflow.get_latest_forecast(WORKFLOW_ID)
        assert receipt["retroactive"] and receipt["closed_month"] == FIRST_MONTH
        assert previous.forecast_id == closing["previous_forecast_id"]
        assert all(row["ewma"]["sequence"] == 1 for row in closing["scores"])
        assert current.targets.equals(pd.date_range(FIRST_MONTH + pd.offsets.MonthEnd(), periods=24, freq="ME"))
        np.testing.assert_array_equal(current.paths["group"], current.paths["y"] + current.paths["adjustment"])
        np.testing.assert_array_equal(current.paths["total"], current.paths["group"])
        before = workflow.get_actuals_as_of(WORKFLOW_ID, CUTOFF)["b"]
        assert batch.known_actuals["b"].loc[CUTOFF] == pytest.approx(before.loc[CUTOFF] + .02)

    rows = list(csv.DictReader(run("show", WORKFLOW_ID, "--db", db).splitlines()))
    forecast_rows = [row for row in rows if row["tipo"] == "forecast"]
    assert len(forecast_rows) == len(current.distributions) * 24
    assert all(row["forecast_id"] == current.forecast_id for row in forecast_rows)
    assert all(float(row["q025"]) <= float(row["q975"]) for row in forecast_rows)
    closed_rows = [row for row in rows if row["tipo"] == "fechamento"]
    assert {row["forecast_id"] for row in closed_rows} == {previous.forecast_id}
    assert all(row["mes"] == FIRST_MONTH.date().isoformat() and row["pit"] for row in closed_rows)


@pytest.mark.parametrize(("sheet", "cell", "value", "message"), [
    ("config", "D2", "2024-09-29", r"config!linha 2 \[cutoff\].*fim de mês"),
    ("config", "D2", datetime(2024, 9, 30, 13), r"config!linha 2 \[cutoff\].*meia-noite"),
    ("nodes", "F4", "unregistered", r"nodes!linha 4.*fórmula Python ausente"),
    ("nodes", "F4", 1, r"nodes!linha 4 \[formula_version\].*texto"),
    ("leaf_inputs", "A2", "total", r"leaf_inputs!linha 2 \[node_id\].*folha inexistente"),
    ("leaf_inputs", "B2", "c", r"nodes!linha 5.*vínculos em leaf_inputs"),
    ("actuals", "B3", "2020-01-31", r"actuals!linha 3.*duplicada"),
    ("actuals", "B3", "2020-02-28", r"actuals!linha 3 \[month\].*fim de mês"),
    ("actuals", "C3", "1,23", r"actuals!linha 3 \[value\].*número finito"),
    ("actuals", "C3", "=1+2", r"actuals!linha 3 \[value\].*fórmula"),
    ("calendar", "A2", "a", r"calendar!linha 2 \[input_name\].*known"),
    ("calendar", "C2", "2020-01-31T00:00:00", r"calendar!linha 2 \[as_of\].*fuso explícito"),
])
def test_validation_reports_bad_cell(workbooks, sheet, cell, value, message):
    initial, _ = workbooks
    book = read_xlsx(initial)
    book[sheet][cell] = value
    book.save(initial)
    with pytest.raises(WorkbookError, match=message):
        load_workbook(initial, formulas=FORMULAS)


def test_validate_reports_gap_and_fails_from_cli(workbooks, capsys):
    initial, _ = workbooks
    book = read_xlsx(initial)
    book["actuals"].delete_rows(3)
    book.save(initial)
    assert main(["validate", str(initial)]) == 2
    assert "actuals!linha 3 [month] 'a' tem lacuna em 2020-02-29" in capsys.readouterr().err


def test_validate_requires_release_at_backtest_origin(workbooks):
    initial, _ = workbooks
    book = read_xlsx(initial)
    sheet = book["calendar"]
    for name, target, as_of, value in sheet.iter_rows(min_row=2):
        if target.value.date().isoformat() == "2022-07-31":
            as_of.value = "2022-07-01T00:00:00Z"
            break
    book.save(initial)
    with pytest.raises(WorkbookError, match="calendar.*2022-07-31.*2022-06-30"):
        load_workbook(initial, formulas=FORMULAS)


def test_reload_accepts_delta_calendar_and_mixed_date_form_with_local_timezone(workbooks):
    _, reload = workbooks
    book = read_xlsx(reload)
    book["config"]["C2"] = "America/Bahia"
    book["actuals"]["B2"] = "2020-01-31"
    book["calendar"].delete_rows(2, book["calendar"].max_row - 1)
    book.save(reload)
    batch = load_workbook(reload, formulas=FORMULAS)
    assert {str(series.index.tz) for series in batch.histories.values()} == {"America/Bahia"}
    assert batch.config.cutoff.hour == 0 and batch.config.available_at.tzname() == "UTC"
    assert batch.vintages == ()
