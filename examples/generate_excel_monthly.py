"""Gere os dois arquivos de entrada sintéticos usados no guia de Excel."""

import argparse
from contextlib import closing
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from examples.excel_monthly import SCHEMA
from examples.sqlite_monthly import CUTOFF, FIRST_MONTH, WORKFLOW_ID, make_demo_source


def _write_workbook(path, source, cutoff, *, batch_id=None, available_at=None):
    rows_by_sheet = {
        "config": [(1, WORKFLOW_ID, str(cutoff.tz), cutoff.date(), batch_id,
                    available_at.isoformat() if available_at is not None else None)],
        "nodes": source.execute("SELECT * FROM nodes ORDER BY rowid"),
        "inputs": source.execute("SELECT * FROM inputs ORDER BY input_name"),
        "leaf_inputs": source.execute("SELECT * FROM leaf_inputs ORDER BY node_id, input_name"),
        "actuals": [(name, pd.Timestamp(month).date(), value) for name, month, value in source.execute(
            "SELECT input_name, month, value FROM actuals WHERE month<=? ORDER BY input_name, month",
            (cutoff.isoformat(),),
        )],
        "calendar": [(name, pd.Timestamp(target).date(), as_of, value) for name, target, as_of, value
                     in source.execute("SELECT * FROM calendar WHERE as_of<=? ORDER BY input_name, target, as_of",
                                       ((available_at if available_at is not None else cutoff).isoformat(),))],
    }
    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, columns in SCHEMA.items():
        sheet = workbook.create_sheet(name)
        sheet.append(columns)
        for row in rows_by_sheet[name]:
            sheet.append(row)
        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions
        for index, cells in enumerate(sheet.columns, 1):
            sheet.column_dimensions[get_column_letter(index)].width = max(
                15, max(len(str(cell.value)) for cell in cells if cell.value is not None) + 3,
            )
            cells[0].font = Font(bold=True, color="FFFFFF")
            cells[0].fill = PatternFill("solid", fgColor="27445C")
    with path.open("xb") as output:
        workbook.save(output)


def generate_examples(directory: Path) -> tuple[Path, Path]:
    """Write a 57-month baseline and a full monthly reload with a retroactive change."""
    directory.mkdir(parents=True, exist_ok=True)
    initial, reload = directory / "initial.xlsx", directory / "reload.xlsx"
    for path in (initial, reload):
        if path.exists():
            raise FileExistsError(path)
    with closing(make_demo_source()) as source:
        _write_workbook(initial, source, CUTOFF)
        source.execute(
            "UPDATE actuals SET value=value+0.02 WHERE input_name='b' AND month=?", (CUTOFF.isoformat(),),
        )
        _write_workbook(reload, source, FIRST_MONTH, batch_id=f"demo-{FIRST_MONTH:%Y-%m}-r1",
                        available_at=FIRST_MONTH + pd.Timedelta(days=2))
    return initial, reload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    paths = generate_examples(parser.parse_args().directory)
    print(*paths, sep="\n")


if __name__ == "__main__":
    main()
