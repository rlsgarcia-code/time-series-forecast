"""SQLite persistence for the forecasting engine and monthly workflows."""

from contextlib import contextmanager
from dataclasses import fields, replace
from pathlib import Path
import sqlite3

import pandas as pd

from ._sqlite_codec import pack, unpack
from .composition import ComposedForecast
from .contracts import CycleResult, RepositoryConflictError, ValidationError, utc_now
from .engine import ForecastEngine


_SCHEMA_VERSION = 7
_SCHEMA = """
CREATE TABLE series (id TEXT PRIMARY KEY, revision INTEGER NOT NULL,
    FOREIGN KEY(id, revision) REFERENCES series_revisions(series_id, revision)
    DEFERRABLE INITIALLY DEFERRED);
CREATE TABLE series_revisions (
    series_id TEXT REFERENCES series(id), revision INTEGER, payload BLOB NOT NULL,
    PRIMARY KEY(series_id, revision));
CREATE TABLE model_runs (
    id TEXT PRIMARY KEY, series_id TEXT NOT NULL, revision INTEGER NOT NULL, payload BLOB NOT NULL,
    UNIQUE(series_id, id),
    FOREIGN KEY(series_id, revision) REFERENCES series_revisions(series_id, revision));
CREATE TABLE model_aliases (
    series_id TEXT, alias TEXT, run_id TEXT NOT NULL, PRIMARY KEY(series_id, alias),
    FOREIGN KEY(series_id, run_id) REFERENCES model_runs(series_id, id));
CREATE TABLE forecasts (
    id TEXT PRIMARY KEY, series_id TEXT NOT NULL, run_id TEXT NOT NULL, payload BLOB NOT NULL,
    FOREIGN KEY(series_id, run_id) REFERENCES model_runs(series_id, id));
CREATE TABLE forecast_targets (
    forecast_id TEXT REFERENCES forecasts(id), target TEXT, ordinal INTEGER NOT NULL,
    evaluated INTEGER NOT NULL DEFAULT 0 CHECK(evaluated IN (0, 1)),
    PRIMARY KEY(forecast_id, target));
CREATE INDEX pending_targets ON forecast_targets(target, evaluated, forecast_id);
CREATE INDEX forecasts_by_model ON forecasts(series_id, run_id);
CREATE TABLE monitoring_sessions (
    id TEXT PRIMARY KEY, series_id TEXT NOT NULL REFERENCES series(id),
    revision INTEGER NOT NULL, payload BLOB NOT NULL);
CREATE INDEX sessions_by_series ON monitoring_sessions(series_id);
CREATE TABLE monitoring_events (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES monitoring_sessions(id),
    payload BLOB NOT NULL);
CREATE TABLE cycle_results (
    observation_id TEXT PRIMARY KEY, next_forecast_id TEXT NOT NULL REFERENCES forecasts(id),
    payload BLOB NOT NULL);
CREATE TABLE events (
    id TEXT PRIMARY KEY, series_id TEXT NOT NULL REFERENCES series(id), payload BLOB NOT NULL);
CREATE INDEX events_by_series ON events(series_id);
CREATE TABLE composition_runs (
    id TEXT PRIMARY KEY, payload BLOB NOT NULL);
CREATE TABLE composition_models (
    composition_id TEXT REFERENCES composition_runs(id), variable TEXT,
    run_id TEXT NOT NULL REFERENCES model_runs(id), PRIMARY KEY(composition_id, variable));
CREATE TABLE composition_aliases (
    alias TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES composition_runs(id));
CREATE TABLE composed_forecasts (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES composition_runs(id),
    payload BLOB NOT NULL);
CREATE TABLE composed_outputs (
    forecast_id TEXT REFERENCES composed_forecasts(id), name TEXT, ordinal INTEGER NOT NULL,
    distribution BLOB NOT NULL, PRIMARY KEY(forecast_id, name));
CREATE TABLE hierarchy_versions (
    id TEXT PRIMARY KEY, workflow_id TEXT NOT NULL, payload BLOB NOT NULL);
CREATE INDEX hierarchy_by_workflow ON hierarchy_versions(workflow_id);
CREATE TABLE hierarchy_nodes (
    version_id TEXT REFERENCES hierarchy_versions(id), node_id TEXT, parent_id TEXT,
    kind TEXT NOT NULL CHECK(kind IN ('leaf', 'group', 'total')),
    output_name TEXT NOT NULL, ordinal INTEGER NOT NULL,
    PRIMARY KEY(version_id, node_id), UNIQUE(version_id, output_name),
    FOREIGN KEY(version_id, parent_id) REFERENCES hierarchy_nodes(version_id, node_id)
    DEFERRABLE INITIALLY DEFERRED);
CREATE TABLE workflows (
    id TEXT PRIMARY KEY, hierarchy_id TEXT NOT NULL REFERENCES hierarchy_versions(id),
    champion_id TEXT NOT NULL REFERENCES composition_runs(id),
    forecast_id TEXT REFERENCES composed_forecasts(id), payload BLOB NOT NULL);
CREATE TABLE workflow_series (
    workflow_id TEXT REFERENCES workflows(id), input_name TEXT,
    series_id TEXT NOT NULL UNIQUE REFERENCES series(id), PRIMARY KEY(workflow_id, input_name));
CREATE TABLE known_actuals (
    workflow_id TEXT REFERENCES workflows(id), input_name TEXT, target TEXT,
    payload BLOB NOT NULL, PRIMARY KEY(workflow_id, input_name, target));
CREATE TABLE known_vintages (
    workflow_id TEXT REFERENCES workflows(id), input_name TEXT, target TEXT, as_of TEXT,
    payload BLOB NOT NULL, PRIMARY KEY(workflow_id, input_name, target, as_of));
CREATE TABLE monthly_closings (
    workflow_id TEXT REFERENCES workflows(id), month TEXT,
    hierarchy_id TEXT NOT NULL REFERENCES hierarchy_versions(id),
    previous_forecast_id TEXT REFERENCES composed_forecasts(id),
    forecast_id TEXT REFERENCES composed_forecasts(id), request_hash TEXT NOT NULL,
    payload BLOB NOT NULL, PRIMARY KEY(workflow_id, month));
CREATE TABLE monthly_scores (
    workflow_id TEXT, month TEXT, node_id TEXT, payload BLOB NOT NULL,
    PRIMARY KEY(workflow_id, month, node_id),
    FOREIGN KEY(workflow_id, month) REFERENCES monthly_closings(workflow_id, month));
CREATE INDEX score_history ON monthly_scores(workflow_id, node_id, month);
CREATE TABLE detector_checkpoints (
    workflow_id TEXT REFERENCES workflows(id), node_id TEXT,
    payload BLOB NOT NULL, PRIMARY KEY(workflow_id, node_id));
CREATE TABLE model_reviews (
    id TEXT PRIMARY KEY, workflow_id TEXT NOT NULL REFERENCES workflows(id),
    challenger_id TEXT NOT NULL REFERENCES composition_runs(id), payload BLOB NOT NULL);
CREATE TABLE selection_approvals (
    review_id TEXT PRIMARY KEY REFERENCES model_reviews(id), payload BLOB NOT NULL);
"""

_RELOAD_SCHEMA = """
CREATE TABLE source_batches (
    sequence INTEGER PRIMARY KEY, workflow_id TEXT NOT NULL REFERENCES workflows(id),
    batch_id TEXT NOT NULL, available_at TEXT NOT NULL, cutoff TEXT NOT NULL,
    request_hash TEXT NOT NULL, forecast_id TEXT REFERENCES composed_forecasts(id),
    payload BLOB NOT NULL, UNIQUE(workflow_id, batch_id));
CREATE INDEX batches_by_availability ON source_batches(workflow_id, available_at, sequence);
CREATE TABLE actual_versions (
    workflow_id TEXT NOT NULL, input_name TEXT NOT NULL, target TEXT NOT NULL,
    batch_id TEXT NOT NULL, value REAL NOT NULL,
    PRIMARY KEY(workflow_id, input_name, target, batch_id),
    FOREIGN KEY(workflow_id, batch_id) REFERENCES source_batches(workflow_id, batch_id));
CREATE TABLE batch_series_revisions (
    workflow_id TEXT NOT NULL, batch_id TEXT NOT NULL, series_id TEXT NOT NULL,
    previous_revision INTEGER, new_revision INTEGER NOT NULL,
    PRIMARY KEY(workflow_id, batch_id, series_id),
    FOREIGN KEY(workflow_id, batch_id) REFERENCES source_batches(workflow_id, batch_id),
    FOREIGN KEY(series_id, previous_revision) REFERENCES series_revisions(series_id, revision),
    FOREIGN KEY(series_id, new_revision) REFERENCES series_revisions(series_id, revision));
"""

_PUBLICATION_SCHEMA = """
CREATE TABLE workflow_publications (
    sequence INTEGER PRIMARY KEY, workflow_id TEXT NOT NULL REFERENCES workflows(id)
    DEFERRABLE INITIALLY DEFERRED,
    cutoff TEXT NOT NULL, forecast_id TEXT NOT NULL UNIQUE REFERENCES composed_forecasts(id));
CREATE INDEX publications_by_cutoff ON workflow_publications(workflow_id, cutoff, sequence);
"""


_MODEL_CONFIG_SCHEMA = """
CREATE TABLE model_config_versions (
    sequence INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    workflow_id TEXT NOT NULL REFERENCES workflows(id) DEFERRABLE INITIALLY DEFERRED,
    parent_id TEXT REFERENCES model_config_versions(id),
    payload BLOB NOT NULL);
CREATE INDEX model_config_history ON model_config_versions(workflow_id, sequence);
"""

_MONTHLY_ANALYSIS_SCHEMA = """
CREATE TABLE IF NOT EXISTS monthly_analysis_cuts (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL REFERENCES workflows(id),
    cutoff TEXT NOT NULL,
    payload BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS monthly_analyses (
    sequence INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    workflow_id TEXT NOT NULL REFERENCES workflows(id),
    scope_id TEXT NOT NULL,
    parent_id TEXT REFERENCES monthly_analyses(id),
    payload BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS monthly_analysis_scope ON monthly_analyses(workflow_id, scope_id, sequence);
CREATE TABLE IF NOT EXISTS monthly_analysis_members (
    analysis_id TEXT NOT NULL REFERENCES monthly_analyses(id),
    ordinal INTEGER NOT NULL,
    cut_id TEXT NOT NULL REFERENCES monthly_analysis_cuts(id),
    PRIMARY KEY (analysis_id, ordinal));
"""

_SELECTION_PATHS_SCHEMA = """
CREATE TABLE IF NOT EXISTS selection_backtest_paths (
    run_id TEXT PRIMARY KEY REFERENCES composition_runs(id),
    payload BLOB NOT NULL);
"""


def _timestamp_key(value):
    return pd.Timestamp(value).tz_convert("UTC").isoformat(timespec="nanoseconds")


class SQLiteRepository:
    """A single connection. Use a separate instance in each reader or worker."""

    def __init__(self, path):
        self.path = str(path)
        self._connection = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        self._savepoint = 0
        try:
            self._connection.execute("PRAGMA foreign_keys=ON")
            mode = self._connection.execute("PRAGMA journal_mode").fetchone()[0]
            if self.path != ":memory:" and mode != "wal":
                self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            version = self._schema_version()
            if version < _SCHEMA_VERSION:
                # Rebuild the three parent tables atomically. SQLite only accepts
                # a foreign_keys change outside BEGIN. Check references before commit.
                self._connection.execute("PRAGMA foreign_keys=OFF")
                with self.transaction():
                    version = self._schema_version()
                    if version == 0:
                        self._create_tables(_SCHEMA)
                    if version < 2:
                        self._create_tables(_RELOAD_SCHEMA)
                        if version == 1:
                            self._seed_legacy_batches()
                    if version < 3:
                        self._create_tables(_PUBLICATION_SCHEMA)
                        if version:
                            self._index_archived_publications()
                    if 0 < version < 4:
                        self._allow_publication_gaps()
                    if version < 5:
                        self._create_tables(_MODEL_CONFIG_SCHEMA)
                        from .model_config import store_version
                        for state in self._records("SELECT payload FROM workflows"):
                            run = self.get_composition_run(state["champion_id"])
                            state.pop("model_config_id", None)
                            record = store_version(self, state, run.selected_specs, action="migration")
                            state["model_config_id"] = record["version_id"]
                            self._sql("UPDATE workflows SET payload=? WHERE id=?", pack(state), state["workflow_id"])
                    if version < 6:
                        self._create_tables(_MONTHLY_ANALYSIS_SCHEMA)
                    if version < 7:
                        self._create_tables(_SELECTION_PATHS_SCHEMA)
                    if self._connection.execute("PRAGMA foreign_key_check").fetchone():
                        raise ValidationError("referências SQLite inconsistentes durante a migração")
                    self._connection.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
                self._connection.execute("PRAGMA foreign_keys=ON")
        except BaseException:
            self.close()
            raise

    def _allow_publication_gaps(self):
        for table, schema in (("workflows", _SCHEMA), ("monthly_closings", _SCHEMA),
                              ("source_batches", _RELOAD_SCHEMA)):
            ddl = next(stmt.strip() for stmt in schema.split(";")
                       if stmt.strip().startswith(f"CREATE TABLE {table} ("))
            self._connection.execute(ddl.replace(f"TABLE {table} ", f"TABLE next_{table} ", 1))
            self._connection.execute(f"INSERT INTO next_{table} SELECT * FROM {table}")
            self._connection.execute(f"DROP TABLE {table}")
            self._connection.execute(f"ALTER TABLE next_{table} RENAME TO {table}")
        self._connection.execute("CREATE INDEX batches_by_availability "
                                 "ON source_batches(workflow_id, available_at, sequence)")

    def _schema_version(self):
        version = self._connection.execute("PRAGMA user_version").fetchone()[0]
        if not 0 <= version <= _SCHEMA_VERSION:
            raise ValidationError(f"versão de banco SQLite incompatível: {version}")
        return version

    def _create_tables(self, ddl):
        for statement in ddl.split(";"):
            if statement.strip():
                self._connection.execute(statement)

    def _seed_legacy_batches(self):
        migrated_at = pd.Timestamp(utc_now())
        for state in self._records("SELECT payload FROM workflows"):
            workflow_id = state["workflow_id"]
            values, revisions = [], []
            for name, series_id in state["series"].items():
                series = self.get_series(series_id)
                values.extend((name, t, float(v)) for t, v in zip(series.timestamps, series.values))
                revisions.append((series_id, None, series.revision))
            values.extend(self._records(
                "SELECT payload FROM known_actuals WHERE workflow_id=?", workflow_id,
            ))
            self._save_source_batch({
                "workflow_id": workflow_id, "batch_id": "__migration__",
                "available_at": max(migrated_at, state["cutoff"]), "cutoff": state["cutoff"],
                "kind": "migration", "request_hash": "legacy-snapshot",
                "forecast_id": state["forecast_id"],
            }, values, revisions)

    def _index_archived_publications(self):
        workflow_ids = {row[0] for row in self._sql("SELECT id FROM workflows")}
        if not workflow_ids:
            return
        for forecast_id, payload in self._sql("SELECT id, payload FROM composed_forecasts ORDER BY rowid"):
            metadata = unpack(payload)["metadata"]
            if metadata.get("workflow_id") in workflow_ids and "cutoff" in metadata:
                self._save_publication(metadata["workflow_id"], metadata["cutoff"], forecast_id)

    def _save_publication(self, workflow_id, cutoff, forecast_id):
        self._sql(
            "INSERT INTO workflow_publications (workflow_id, cutoff, forecast_id) VALUES (?, ?, ?) "
            "ON CONFLICT(forecast_id) DO NOTHING",
            workflow_id, _timestamp_key(cutoff), forecast_id,
        )

    def _save_source_batch(self, batch, values, revisions):
        workflow_id, batch_id = batch["workflow_id"], batch["batch_id"]
        self._sql(
            "INSERT INTO source_batches "
            "(workflow_id, batch_id, available_at, cutoff, request_hash, forecast_id, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            workflow_id, batch_id, _timestamp_key(batch["available_at"]),
            _timestamp_key(batch["cutoff"]), batch["request_hash"], batch["forecast_id"], pack(batch),
        )
        self._connection.executemany(
            "INSERT INTO actual_versions VALUES (?, ?, ?, ?, ?)",
            ((workflow_id, name, _timestamp_key(target), batch_id, value) for name, target, value in values),
        )
        self._connection.executemany(
            "INSERT INTO batch_series_revisions VALUES (?, ?, ?, ?, ?)",
            ((workflow_id, batch_id, series_id, old, new) for series_id, old, new in revisions),
        )

    def close(self):
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextmanager
    def transaction(self):
        conn = self._connection
        nested = conn.in_transaction
        self._savepoint += 1
        name = f"engine_{self._savepoint}"
        conn.execute(f"SAVEPOINT {name}" if nested else "BEGIN IMMEDIATE")
        try:
            yield self
            if nested:
                conn.execute(f"RELEASE {name}")
            else:
                conn.commit()
        except BaseException:
            if nested:
                conn.execute(f"ROLLBACK TO {name}")
                conn.execute(f"RELEASE {name}")
            else:
                conn.rollback()
            raise

    def backup(self, destination):
        """Create a consistent copy, including committed writes still in WAL."""
        dest = Path(destination)
        if self._connection.in_transaction:
            raise ValidationError("faça backup depois de confirmar a transação")
        with dest.open("xb"):
            pass
        try:
            target = sqlite3.connect(dest)
            try:
                self._connection.backup(target)
            finally:
                target.close()
        except BaseException:
            dest.unlink(missing_ok=True)
            raise

    def _sql(self, statement, *args):
        return self._connection.execute(statement, args)

    def _record(self, statement, *args):
        row = self._sql(statement, *args).fetchone()
        return None if row is None else unpack(row[0])

    def _required(self, statement, *args):
        result = self._record(statement, *args)
        if result is None:
            raise KeyError(args)
        return result

    def _records(self, statement, *args):
        return tuple(unpack(row[0]) for row in self._sql(statement, *args))

    def add_series(self, series):
        with self.transaction():
            if self._sql("INSERT OR IGNORE INTO series VALUES (?, ?)",
                         series.series_id, series.revision).rowcount != 1:
                raise RepositoryConflictError("série já existe")
            self._sql("INSERT INTO series_revisions VALUES (?, ?, ?)",
                      series.series_id, series.revision, pack(series))

    def get_series(self, series_id):
        return self._required(
            "SELECT r.payload FROM series s JOIN series_revisions r "
            "ON (r.series_id, r.revision)=(s.id,s.revision) WHERE s.id=?", series_id)

    def get_series_revision(self, series_id, revision):
        return self._required(
            "SELECT payload FROM series_revisions WHERE series_id=? AND revision=?",
            series_id, revision)

    def list_series(self):
        return self._records(
            "SELECT r.payload FROM series s JOIN series_revisions r "
            "ON (r.series_id, r.revision)=(s.id,s.revision) ORDER BY s.rowid")

    def update_series(self, series, *, expected_revision):
        with self.transaction():
            if series.revision <= expected_revision or self._sql(
                "UPDATE series SET revision=? WHERE id=? AND revision=?",
                series.revision, series.series_id, expected_revision,
            ).rowcount != 1:
                raise RepositoryConflictError("revisão da série em conflito")
            self._sql("INSERT INTO series_revisions VALUES (?, ?, ?)",
                      series.series_id, series.revision, pack(series))

    def save_model_run(self, run):
        self._sql("INSERT INTO model_runs VALUES (?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
                  run.model_run_id, run.series_id, run.series_revision, pack(run))

    def get_model_run(self, model_run_id):
        return self._required("SELECT payload FROM model_runs WHERE id=?", model_run_id)

    def set_alias(self, series_id, alias, model_run_id):
        self._sql("INSERT INTO model_aliases VALUES (?, ?, ?) "
                  "ON CONFLICT(series_id,alias) DO UPDATE SET run_id=excluded.run_id",
                  series_id, alias, model_run_id)

    def get_alias(self, series_id, alias):
        row = self._sql("SELECT run_id FROM model_aliases WHERE series_id=? AND alias=?",
                        series_id, alias).fetchone()
        return row[0] if row else None

    def list_aliases(self, series_id):
        return dict(self._sql("SELECT alias, run_id FROM model_aliases WHERE series_id=?", series_id))

    def save_forecast(self, forecast):
        with self.transaction():
            inserted = self._sql("INSERT INTO forecasts VALUES (?, ?, ?, ?) "
                                 "ON CONFLICT(id) DO NOTHING",
                                 forecast.forecast_id, forecast.series_id,
                                 forecast.model_run_id, pack(forecast)).rowcount
            if inserted:
                evaluated = {pd.Timestamp(value) for value in forecast.evaluated_targets}
                self._connection.executemany(
                    "INSERT INTO forecast_targets VALUES (?, ?, ?, ?)",
                    [(forecast.forecast_id, _timestamp_key(t), i, int(t in evaluated))
                     for i, t in enumerate(forecast.targets)],
                )

    def get_forecast(self, forecast_id):
        forecast = self._required("SELECT payload FROM forecasts WHERE id=?", forecast_id)
        evaluated = tuple(forecast.targets[i].isoformat() for (i,) in self._sql(
            "SELECT ordinal FROM forecast_targets WHERE forecast_id=? AND evaluated=1 "
            "ORDER BY ordinal", forecast_id))
        return replace(forecast, evaluated_targets=evaluated)

    def find_pending_forecast(self, series_id, model_run_id, target):
        row = self._sql(
            "SELECT f.id FROM forecasts f JOIN forecast_targets t ON t.forecast_id=f.id "
            "WHERE f.series_id=? AND f.run_id=? AND t.target=? AND t.evaluated=0 "
            "ORDER BY f.rowid DESC LIMIT 1", series_id, model_run_id, _timestamp_key(target),
        ).fetchone()
        return self.get_forecast(row[0]) if row else None

    def mark_forecast_evaluated(self, forecast_id, target):
        if self._sql("UPDATE forecast_targets SET evaluated=1 WHERE forecast_id=? AND target=?",
                     forecast_id, _timestamp_key(target)).rowcount != 1:
            raise KeyError((forecast_id, target))

    def save_monitoring_session(self, session, *, expected_revision=None):
        args = (session.revision, pack(session), session.session_id)
        if expected_revision is None:
            self._sql("INSERT INTO monitoring_sessions VALUES (?, ?, ?, ?) "
                      "ON CONFLICT(id) DO NOTHING",
                      session.session_id, session.series_id, *args[:2])
        elif session.revision <= expected_revision or self._sql(
            "UPDATE monitoring_sessions SET revision=?,payload=? WHERE id=? AND revision=?",
            *args, expected_revision,
        ).rowcount != 1:
            raise RepositoryConflictError("revisão da sessão em conflito")

    def get_monitoring_session(self, session_id):
        return self._required("SELECT payload FROM monitoring_sessions WHERE id=?", session_id)

    def list_monitoring_sessions(self, series_id):
        return self._records(
            "SELECT payload FROM monitoring_sessions WHERE series_id=? ORDER BY rowid", series_id)

    def save_monitoring_event(self, event):
        self._sql("INSERT INTO monitoring_events VALUES (?, ?, ?) ON CONFLICT(id) DO NOTHING",
                  event.event_id, event.session_id, pack(event))

    def find_cycle_result(self, observation_id):
        row = self._sql("SELECT next_forecast_id,payload FROM cycle_results WHERE observation_id=?",
                        observation_id).fetchone()
        if row is None:
            return None
        observation, event, events = unpack(row[1])
        # The result records the forecast as issued, before evaluation of any target.
        forecast = self._required("SELECT payload FROM forecasts WHERE id=?", row[0])
        return CycleResult(observation, event, forecast, events)

    def save_cycle_result(self, result):
        self._sql("INSERT INTO cycle_results VALUES (?, ?, ?) "
                  "ON CONFLICT(observation_id) DO NOTHING",
                  result.observation.observation_id, result.next_forecast.forecast_id,
                  pack((result.observation, result.monitoring_event, result.events)))

    def save_event(self, event):
        self._sql("INSERT INTO events VALUES (?, ?, ?) ON CONFLICT(id) DO NOTHING",
                  event.event_id, event.series_id, pack(event))

    def list_events(self, series_id):
        return self._records("SELECT payload FROM events WHERE series_id=? ORDER BY rowid", series_id)

    def save_composition_run(self, run):
        with self.transaction():
            if self._sql("INSERT INTO composition_runs VALUES (?, ?) ON CONFLICT(id) DO NOTHING",
                         run.composition_run_id, pack(run)).rowcount:
                self._connection.executemany(
                    "INSERT INTO composition_models VALUES (?, ?, ?)",
                    [(run.composition_run_id, name, ref)
                     for name, ref in run.selected_model_runs.items()],
                )

    def get_composition_run(self, composition_run_id):
        return self._required("SELECT payload FROM composition_runs WHERE id=?", composition_run_id)

    def save_selection_backtest_paths(self, run_id, replay):
        self._sql("INSERT INTO selection_backtest_paths VALUES (?, ?) ON CONFLICT(run_id) DO NOTHING",
                  run_id, pack(replay))

    def get_selection_backtest_paths(self, run_id):
        return self._record("SELECT payload FROM selection_backtest_paths WHERE run_id=?", run_id)

    def set_composition_alias(self, alias, composition_run_id):
        self._sql("INSERT INTO composition_aliases VALUES (?, ?) "
                  "ON CONFLICT(alias) DO UPDATE SET run_id=excluded.run_id",
                  alias, composition_run_id)

    def get_composition_alias(self, alias):
        row = self._sql("SELECT run_id FROM composition_aliases WHERE alias=?", alias).fetchone()
        return row[0] if row else None

    def save_composed_forecast(self, forecast):
        header = {f.name: getattr(forecast, f.name) for f in fields(forecast)
                  if f.name != "distributions"}
        with self.transaction():
            if self._sql("INSERT INTO composed_forecasts VALUES (?, ?, ?) "
                         "ON CONFLICT(id) DO NOTHING",
                         forecast.forecast_id, forecast.composition_run_id, pack(header)).rowcount:
                self._connection.executemany(
                    "INSERT INTO composed_outputs VALUES (?, ?, ?, ?)",
                    [(forecast.forecast_id, name, i, pack(distribution))
                     for i, (name, distribution) in enumerate(forecast.distributions.items())],
                )

    def get_composed_forecast(self, forecast_id):
        header = self._required("SELECT payload FROM composed_forecasts WHERE id=?", forecast_id)
        distributions = {name: unpack(payload) for name, payload in self._sql(
            "SELECT name,distribution FROM composed_outputs WHERE forecast_id=? ORDER BY ordinal",
            forecast_id,
        )}
        return ComposedForecast(**header, distributions=distributions)

    def get_monthly_analysis_cut(self, cut_id):
        return self._required("SELECT payload FROM monthly_analysis_cuts WHERE id=?", cut_id)

    def has_monthly_analysis_cut(self, cut_id):
        return self._sql("SELECT 1 FROM monthly_analysis_cuts WHERE id=?", cut_id).fetchone() is not None

    def save_monthly_analysis_cut(self, workflow_id, cut_id, cutoff, artifact):
        self._sql("INSERT INTO monthly_analysis_cuts VALUES (?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
                  cut_id, workflow_id, _timestamp_key(cutoff), pack(artifact))

    def save_monthly_analysis(self, workflow_id, analysis_id, scope_id, cut_ids, score_data):
        with self.transaction():
            if self._sql("SELECT 1 FROM monthly_analyses WHERE id=?", analysis_id).fetchone():
                return
            row = self._sql(
                "SELECT id FROM monthly_analyses WHERE workflow_id=? AND scope_id=? ORDER BY sequence DESC LIMIT 1",
                workflow_id, scope_id,
            ).fetchone()
            self._sql(
                "INSERT INTO monthly_analyses (id, workflow_id, scope_id, parent_id, payload) VALUES (?, ?, ?, ?, ?)",
                analysis_id, workflow_id, scope_id, row[0] if row else None, pack(score_data),
            )
            self._connection.executemany(
                "INSERT INTO monthly_analysis_members VALUES (?, ?, ?)",
                ((analysis_id, ordinal, cut_id) for ordinal, cut_id in enumerate(cut_ids)),
            )

    def get_monthly_analysis(self, workflow_id, analysis_id):
        row = self._sql(
            "SELECT parent_id, payload FROM monthly_analyses WHERE workflow_id=? AND id=?", workflow_id, analysis_id,
        ).fetchone()
        if row is None:
            raise ValidationError("análise de seleção mensal não encontrada")
        cuts = self._sql("SELECT cut_id FROM monthly_analysis_members WHERE analysis_id=? ORDER BY ordinal",
                         analysis_id).fetchall()
        return row[0], unpack(row[1]), tuple(cut_id for (cut_id,) in cuts)

    def latest_monthly_analysis_id(self, workflow_id):
        row = self._sql(
            "SELECT id FROM monthly_analyses WHERE workflow_id=? ORDER BY sequence DESC LIMIT 1", workflow_id,
        ).fetchone()
        return row[0] if row else None


@contextmanager
def open_engine(db_path="time_series_lab.sqlite3", *, repository=None, **engine_options):
    """Open the default SQLite engine or borrow a repository owned by the caller."""
    if repository is not None:
        yield ForecastEngine(repository=repository, **engine_options)
    else:
        with SQLiteRepository(db_path) as owned:
            yield ForecastEngine(repository=owned, **engine_options)
