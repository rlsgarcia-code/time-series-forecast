"""Adaptador de referência para operar o workflow mensal a partir de XLSX."""

import argparse
import csv
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from importlib import import_module
from math import isfinite
from pathlib import Path
import re
from sqlite3 import Error as SQLiteError
import sys
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd
from openpyxl import load_workbook as read_xlsx
from openpyxl.utils.exceptions import InvalidFileException

from time_series_lab import (
    BacktestConfig, ForecastVariable, HierarchyNode, HierarchyVersion, KnownVintage,
    MonthlyWorkflow, RepositoryConflictError, ValidationError, open_engine,
)
from time_series_lab.composition import collect_leaves


SCHEMA = {
    "config": ("schema_version", "workflow_id", "timezone", "cutoff", "batch_id", "available_at"),
    "nodes": ("node_id", "parent_id", "kind", "output_name", "formula_id", "formula_version"),
    "inputs": ("input_name", "mode"),
    "leaf_inputs": ("node_id", "input_name"),
    "actuals": ("input_name", "month", "value"),
    "calendar": ("input_name", "target", "as_of", "value"),
}
MONTH_END = pd.offsets.MonthEnd()
BACKTEST = BacktestConfig(30, horizon=24, step=1, seed=42)
FormulaRegistry = Mapping[tuple[str, str], Callable[[Mapping[str, ForecastVariable]], ForecastVariable]]


class WorkbookError(ValueError):
    """Erro identificado no arquivo de entrada."""


@dataclass(frozen=True)
class WorkbookConfig:
    workflow_id: str
    timezone: ZoneInfo
    cutoff: pd.Timestamp
    batch_id: str | None
    available_at: pd.Timestamp | None


@dataclass(frozen=True)
class WorkbookInput:
    config: WorkbookConfig
    hierarchy: HierarchyVersion
    histories: dict[str, pd.Series]
    known_actuals: dict[str, pd.Series]
    vintages: tuple[KnownVintage, ...]


@dataclass(frozen=True)
class _Row:
    sheet: str
    number: int
    values: dict

    def error(self, field, message):
        return WorkbookError(f"{self.sheet}!linha {self.number} [{field}] {message}")

    def text(self, field, *, optional=False):
        value = self.values[field]
        if optional and value is None:
            return None
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise self.error(field, "informe texto sem espaços nas extremidades")
        return value

    def month(self, field, timezone):
        value = self.values[field]
        if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            try:
                value = date.fromisoformat(value)
            except ValueError as exc:
                raise self.error(field, "data inválida") from exc
        if isinstance(value, date):
            stamp = pd.Timestamp(value)
            if stamp.is_month_end and stamp == stamp.normalize() and stamp.tz is None:
                # Midnight can be missing in some zones due to historical clock changes.
                localized = stamp.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
                if pd.notna(localized):
                    return localized
        raise self.error(field, "informe uma data de fim de mês à meia-noite no fuso do workflow")

    def instant(self, field, *, optional=False):
        value = self.values[field]
        if optional and value is None:
            return None
        if isinstance(value, str) and re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:\d{2})",
            value,
        ):
            try:
                return pd.Timestamp(value).tz_convert("UTC")
            except ValueError as exc:
                raise self.error(field, "instante ISO 8601 inválido") from exc
        raise self.error(field, "informe texto ISO 8601 com fuso explícito")

    def number_value(self, field):
        value = self.values[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise self.error(field, "informe um número finito")
        return float(value)


def _read_rows(book, sheet):
    if sheet not in book.sheetnames:
        raise WorkbookError(f"{sheet}!linha 1 [aba] aba obrigatória ausente")
    rows = book[sheet].iter_rows()
    first = next(rows, ())
    headers = [cell.value for cell in first]
    columns = SCHEMA[sheet]
    present = [header for header in headers if header is not None]
    if len(present) != len(columns) or set(present) != set(columns):
        raise WorkbookError(f"{sheet}!linha 1 [cabeçalho] esperado {', '.join(columns)}")
    positions = {column: headers.index(column) for column in columns}
    for number, cells in enumerate(rows, start=2):
        if all(cell.value is None for cell in cells):
            continue
        by_column = {column: cells[index] for column, index in positions.items()}
        row = _Row(sheet, number, {column: cell.value for column, cell in by_column.items()})
        for column, cell in by_column.items():
            if cell.data_type in ("f", "e"):
                raise row.error(column, "informe um valor exportado, sem fórmula ou erro do Excel")
        if any(cell.value is not None and headers[index] is None for index, cell in enumerate(cells)):
            raise row.error("cabeçalho", "existe um valor em coluna sem nome")
        yield row


def _read_config(rows):
    if len(rows) != 1:
        raise WorkbookError("config!linha 2 [workflow_id] informe apenas uma linha de configuração")
    row = rows[0]
    if row.values["schema_version"] != 1 or isinstance(row.values["schema_version"], bool):
        raise row.error("schema_version", "use a versão numérica 1")
    try:
        timezone = ZoneInfo(row.text("timezone"))
    except (ValueError, ZoneInfoNotFoundError) as exc:
        raise row.error("timezone", "use um fuso IANA, como America/Bahia") from exc
    cutoff = row.month("cutoff", timezone)
    batch_id = row.text("batch_id", optional=True)
    available_at = row.instant("available_at", optional=True)
    if batch_id and batch_id.startswith("__"):
        raise row.error("batch_id", "o prefixo __ é reservado")
    if (batch_id is None) != (available_at is None):
        raise row.error("batch_id, available_at", "preencha os dois campos para uma recarga")
    if available_at is not None and available_at < cutoff:
        raise row.error("available_at", "a disponibilidade deve coincidir com o corte ou ser posterior")
    return WorkbookConfig(row.text("workflow_id"), timezone, cutoff, batch_id, available_at)


def _unique(records, key, row, field):
    if key in records:
        raise row.error(field, f"chave duplicada {key!r}")


def _read_hierarchy(rows):
    nodes, output_names = {}, set()
    for row in rows:
        node_id = row.text("node_id")
        output = row.text("output_name")
        _unique(nodes, node_id, row, "node_id")
        _unique(output_names, output, row, "output_name")
        output_names.add(output)
        node = HierarchyNode(node_id, row.text("parent_id", optional=True), row.text("kind"), output,
                             row.text("formula_id", optional=True), row.text("formula_version", optional=True))
        nodes[node_id] = node, row

    roots = [node for node, _ in nodes.values() if node.parent_id is None]
    if len(roots) != 1:
        raise WorkbookError("nodes!linha 2 [parent_id] informe exatamente uma raiz")
    parents = {node.parent_id for node, _ in nodes.values()}
    for node, row in nodes.values():
        if node.kind not in ("leaf", "group", "total"):
            raise row.error("kind", "use leaf, group ou total")
        if node.parent_id is not None and node.parent_id not in nodes:
            raise row.error("parent_id", f"pai inexistente {node.parent_id!r}")
        if node.kind == "leaf":
            if node.node_id in parents:
                raise row.error("kind", "folhas não podem ter filhos")
            if node.formula_id is None or node.formula_version is None:
                raise row.error("formula_id, formula_version", "a folha requer uma fórmula versionada")
        else:
            if node.formula_id is not None or node.formula_version is not None:
                raise row.error("formula_id, formula_version", "agregados somam os filhos")
            if (node.node_id not in parents or (node.kind == "group" and node.parent_id is None)
                    or (node.kind == "total" and node.parent_id is not None)):
                raise row.error("kind", "agregados requerem filhos; o total deve ser a raiz")
    visited = {roots[0].node_id}
    for node, row in nodes.values():
        chain = set()
        current = node.node_id
        while current not in visited:
            if current in chain:
                raise row.error("parent_id", f"ciclo de hierarquia envolvendo {current!r}")
            chain.add(current)
            current = nodes[current][0].parent_id
        visited.update(chain)
    return HierarchyVersion(tuple(node for node, _ in nodes.values())), nodes


def _read_inputs(rows):
    inputs = {}
    for row in rows:
        name, mode = row.text("input_name"), row.text("mode")
        _unique(inputs, name, row, "input_name")
        if mode not in ("forecast", "known"):
            raise row.error("mode", "use forecast ou known")
        inputs[name] = mode, row
    if not any(mode == "forecast" for mode, _ in inputs.values()):
        raise WorkbookError("inputs!linha 2 [mode] inclua ao menos uma entrada forecast")
    return inputs


def _validate_bindings(rows, nodes, inputs, formulas):
    pairs = set()
    names_by_leaf = {node_id: set() for node_id, (node, _) in nodes.items() if node.kind == "leaf"}
    for row in rows:
        node_id, name = row.text("node_id"), row.text("input_name")
        _unique(pairs, (node_id, name), row, "node_id, input_name")
        if node_id not in names_by_leaf:
            raise row.error("node_id", f"folha inexistente {node_id!r}")
        if name not in inputs:
            raise row.error("input_name", f"entrada desconhecida {name!r}")
        pairs.add((node_id, name))
        names_by_leaf[node_id].add(name)

    variables = {name: ForecastVariable.leaf(name, mode=mode, source=name if mode == "forecast" else 0.0)
                 for name, (mode, _) in inputs.items()}
    for node_id, names in names_by_leaf.items():
        node, row = nodes[node_id]
        key = node.formula_id, node.formula_version
        formula = formulas.get(key)
        if not callable(formula):
            raise row.error("formula_id, formula_version", f"fórmula Python ausente {key!r}")
        try:
            expression = formula(dict(variables))
            if not isinstance(expression, ForecastVariable):
                raise ValidationError("a fórmula deve devolver uma ForecastVariable")
            leaves = collect_leaves({node.output_name: expression})
        except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
            raise row.error("formula_id, formula_version", f"falha ao construir a fórmula {key!r}: {exc}") from exc
        used = {name for name, leaf in leaves.items() if leaf.mode != "constant"}
        if used != names or any(leaves[name] is not variables.get(name) for name in used):
            raise row.error("formula_id", f"vínculos em leaf_inputs são {sorted(names)}; fórmula usa {sorted(used)}")

    linked = {name for _, name in pairs}
    for name, (_, row) in inputs.items():
        if name not in linked:
            raise row.error("input_name", f"entrada {name!r} sem vínculo em leaf_inputs")
    return names_by_leaf


def _read_actuals(rows, config, inputs):
    actuals = {name: {} for name in inputs}
    for row in rows:
        name = row.text("input_name")
        if name not in actuals:
            raise row.error("input_name", f"entrada desconhecida {name!r}")
        month = row.month("month", config.timezone)
        _unique(actuals[name], month, row, "input_name, month")
        if month > config.cutoff:
            raise row.error("month", "realizado posterior ao corte declarado em config")
        actuals[name][month] = row.number_value("value"), row

    histories, known = {}, {}
    for name, (mode, input_row) in inputs.items():
        records = actuals[name]
        if not records:
            raise input_row.error("input_name", f"entrada {name!r} sem dados em actuals")
        first = min(records)
        expected = pd.date_range(first, config.cutoff, freq=MONTH_END)
        missing = expected.difference(pd.DatetimeIndex(records))
        if len(missing):
            missing_month = missing[0]
            location = records[min((t for t in records if t > missing_month), default=max(records))][1]
            raise location.error("month", f"{name!r} tem lacuna em {missing_month:%Y-%m-%d} até o corte")
        series = pd.Series([records[t][0] for t in expected], index=expected, name=name, dtype=float)
        (histories if mode == "forecast" else known)[name] = series
    return histories, known


def _read_calendar(rows, config, known):
    vintages = {}
    latest_allowed = config.available_at if config.batch_id is not None else config.cutoff
    for row in rows:
        name = row.text("input_name")
        if name not in known:
            raise row.error("input_name", f"{name!r} deve ser uma entrada known")
        target = row.month("target", config.timezone)
        as_of = row.instant("as_of")
        if as_of > latest_allowed:
            raise row.error("as_of", "divulgação posterior à disponibilidade do arquivo")
        key = name, target, as_of
        _unique(vintages, key, row, "input_name, target, as_of")
        vintages[key] = KnownVintage(name, target, as_of, row.number_value("value"))
    return tuple(vintages.values())


def _validate_initial_coverage(batch, names_by_leaf):
    config, backtest = batch.config, BACKTEST
    start = min(series.index[0] for series in batch.histories.values())
    calendar = pd.date_range(start, config.cutoff, freq=MONTH_END)
    earliest_release = {}
    for row in batch.vintages:
        key = row.input_name, row.target
        earliest_release[key] = min(row.as_of, earliest_release.get(key, row.as_of))
    future = pd.date_range(config.cutoff + MONTH_END, periods=backtest.horizon, freq=MONTH_END)

    def check(names, cutoff, targets):
        for name in sorted(names):
            for target in targets:
                as_of = earliest_release.get((name, target))
                if as_of is None or as_of > cutoff:
                    raise WorkbookError("calendar!linha 1 [input_name, target, as_of] "
                                        f"falta divulgação de {name!r} para {target:%Y-%m-%d} "
                                        f"disponível no corte {cutoff:%Y-%m-%d}")

    check(batch.known_actuals, config.cutoff, future)
    for origin in range(backtest.initial_train_size, len(calendar), backtest.step):
        cutoff, first_target = calendar[origin - 1], calendar[origin]
        active = {name for name, series in batch.histories.items() if series.index[0] <= cutoff}
        active_known = {name for name, series in batch.known_actuals.items() if series.index[0] <= first_target}
        required = set().union(*(names & active_known for names in names_by_leaf.values()
                                 if names <= active | active_known))
        check(required, cutoff, calendar[origin:origin + backtest.horizon])


def load_workbook(path: str | Path, *, formulas: FormulaRegistry) -> WorkbookInput:
    """Normalize and validate an XLSX independently of the engine database."""
    path = Path(path)
    if path.suffix.lower() != ".xlsx":
        raise WorkbookError(f"{path}: use um arquivo .xlsx")
    try:
        book = read_xlsx(path, read_only=True, data_only=False, keep_links=False)
    except (OSError, BadZipFile, InvalidFileException, ParseError, KeyError) as exc:
        raise WorkbookError(f"{path}: não foi possível abrir o XLSX ({exc})") from exc
    try:
        config = _read_config(list(_read_rows(book, "config")))
        hierarchy, nodes = _read_hierarchy(_read_rows(book, "nodes"))
        inputs = _read_inputs(_read_rows(book, "inputs"))
        names_by_leaf = _validate_bindings(_read_rows(book, "leaf_inputs"), nodes, inputs, formulas)
        histories, known = _read_actuals(_read_rows(book, "actuals"), config, inputs)
        vintages = _read_calendar(_read_rows(book, "calendar"), config, known)
    except ParseError as exc:
        raise WorkbookError(f"{path}: XML de planilha inválido ({exc})") from exc
    finally:
        book.close()
    batch = WorkbookInput(config, hierarchy, histories, known, vintages)
    if config.batch_id is None:
        _validate_initial_coverage(batch, names_by_leaf)
    return batch


def _apply(args, formulas):
    batch = load_workbook(args.xlsx, formulas=formulas)
    config = batch.config
    if args.command == "validate":
        print(f"Arquivo válido: {config.workflow_id} | corte {config.cutoff:%Y-%m-%d} | "
              f"{len(batch.histories)} previstas, {len(batch.known_actuals)} conhecidas")
        return
    if (args.command == "reload") != (config.batch_id is not None):
        raise WorkbookError("config!linha 2 [batch_id, available_at] "
                            "use os dois campos em reload e deixe ambos vazios em init")
    with open_engine(args.db) as engine:
        workflow = MonthlyWorkflow(engine, formulas=formulas)
        if args.command == "init":
            forecast = workflow.start_workflow(
                config.workflow_id, batch.hierarchy, batch.histories, known_actuals=batch.known_actuals,
                vintages=batch.vintages, backtest=BACKTEST,
            )
            print(f"forecast_id={forecast.forecast_id} alvos={len(forecast.targets)}")
            return
        with engine.repository.transaction():
            active = workflow.get_hierarchy(config.workflow_id)
            if set(active.nodes) != set(batch.hierarchy.nodes):
                raise WorkbookError("nodes!linha 2 [node_id] árvore ou versão de fórmula difere do workflow ativo")
            receipt = workflow.reload_history(
                config.workflow_id, batch_id=config.batch_id, available_at=config.available_at,
                histories=batch.histories, known_actuals=batch.known_actuals, vintages=batch.vintages,
            )
        print(f"batch_id={receipt['batch_id']} forecast_id={receipt['forecast_id']} "
              f"changes={len(receipt['changes'])} replay={receipt['idempotent_replay']}")


def _show(args):
    if not args.db.is_file():
        raise WorkbookError(f"{args.db}: banco SQLite inexistente")
    with open_engine(args.db) as engine:
        workflow = MonthlyWorkflow(engine, formulas={})
        publication = workflow.get_publication(args.workflow_id)
        if publication["status"] == "not_published":
            print(f"cutoff={publication['cutoff']} status=not_published "
                  f"last_valid_forecast_id={publication['last_valid_forecast_id']}")
            return
        forecast = workflow.get_latest_forecast(args.workflow_id)
        cutoff = pd.Timestamp(forecast.metadata["cutoff"]).tz_convert(forecast.targets.tz)
        closing = workflow.get_closing(args.workflow_id, cutoff)
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(("tipo", "forecast_id", "saida", "mes", "media", "q025", "q975", "realizado", "pit", "z", "sinais"))
        for name, distribution in forecast.distributions.items():
            lower, upper = distribution.quantile([.025, .975])
            for target, mean, lo, hi in zip(forecast.targets, distribution.mean, lower, upper, strict=True):
                writer.writerow(("forecast", forecast.forecast_id, name, target.date(), mean, lo, hi, "", "", "", ""))
        if closing:
            for score in closing["scores"]:
                writer.writerow(("fechamento", closing["previous_forecast_id"], score["output_name"],
                                 cutoff.date(), "", "", "", score["actual"], score["pit"], score["z"],
                                 "|".join(score["signals"])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formulas", default="examples.sqlite_monthly", metavar="MODULO",
                        help="módulo Python confiável que exporta FORMULAS")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("validate", "init", "reload"):
        subparser = commands.add_parser(command)
        subparser.add_argument("xlsx", type=Path)
        if command != "validate":
            subparser.add_argument("--db", type=Path, required=True)
    show = commands.add_parser("show")
    show.add_argument("workflow_id")
    show.add_argument("--db", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "show":
            _show(args)
        else:
            module = import_module(args.formulas)
            formulas = getattr(module, "FORMULAS", None)
            if not isinstance(formulas, Mapping):
                raise WorkbookError(f"o módulo {args.formulas!r} deve exportar o mapa FORMULAS")
            _apply(args, formulas)
    except KeyError:
        print("Erro: workflow ou registro inexistente no banco informado", file=sys.stderr)
        return 2
    except (WorkbookError, ImportError, OSError, SQLiteError, ValidationError, RepositoryConflictError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
