"""Diagnostics computed from final published paths, without drawing a new sample."""
from functools import cached_property

import numpy as np
import pandas as pd

from .contracts import ValidationError


def distribution_frame(targets, paths):
    lower, q25, median, q75, upper = np.quantile(paths, [.025, .25, .5, .75, .975], axis=0)
    fixed = np.all(paths == paths[0], axis=0)
    return pd.DataFrame(dict(target=targets, horizon=np.arange(1, len(targets)+1),
                             mean=np.where(fixed, paths[0], paths.mean(axis=0)),
                             std=np.where(fixed, 0., paths.std(axis=0, ddof=1)),
                             lower=lower, median=median, upper=upper, width=upper-lower,
                             negative_probability=(paths < 0).mean(axis=0), q25=q25, q75=q75))


class SimulationReport:
    def __init__(self, report):
        self.report, self.fc = report, report.forecast

    def _paths(self, scope):
        if scope not in ("input", "output"):
            raise ValidationError("scope deve ser input ou output")
        return self.fc.input_paths if scope == "input" else self.fc.paths

    def distributions(self, *, scope="output"):
        return pd.concat([distribution_frame(self.fc.targets, paths).assign(name=name)
                          for name, paths in self._paths(scope).items()], ignore_index=True)

    def quantiles(self, name, probabilities=(.025, .5, .975), *, scope="output"):
        q = np.asarray(probabilities, dtype=float)
        if q.ndim != 1 or not len(q) or not np.all((q >= 0) & (q <= 1)):
            raise ValidationError("informe probabilidades entre 0 e 1")
        return pd.DataFrame(np.quantile(self._paths(scope)[name], q, axis=0).T, index=self.fc.targets, columns=q)

    @cached_property
    def _history(self):
        return {n: self.report.variable(n).history() for n in self.fc.input_revisions}

    def changes(self, source="simulated", *, horizon=1):
        """One row per historical month or simulated path at a fixed horizon."""
        if source not in ("historical", "simulated"):
            raise ValidationError("source deve ser historical ou simulated")
        if type(horizon) is not int or not 1 <= horizon <= len(self.fc.targets):
            raise ValidationError("horizonte fora da emissão")
        logs = self.report.factor_state.get("policy", {}).get("log_inputs", ())
        columns = {}
        for n, history in self._history.items():
            if source == "historical":
                columns[n] = (np.log(history) if n in logs else history).diff().iloc[1:]
            else:
                paths = self.fc.input_paths[n]
                current = paths[:, horizon-1]
                previous = paths[:, horizon-2] if horizon > 1 else history.iloc[-1]
                if n in logs:
                    # A direct level fallback can leave the log domain. Keep missingness visible.
                    with np.errstate(invalid="ignore", divide="ignore"):
                        values = np.log(current) - np.log(previous)
                    columns[n] = np.where(np.isfinite(values), values, np.nan)
                else:
                    columns[n] = current - previous
        return pd.DataFrame(columns)

    def correlation_matrix(self, source="simulated", *, horizon=1, method="spearman"):
        if method not in ("spearman", "pearson"):
            raise ValidationError("method deve ser spearman ou pearson")
        return self.changes(source, horizon=horizon).corr(method=method, min_periods=3)

    def compare_correlations(self, *, horizon=1, method="spearman"):
        if method not in ("spearman", "pearson"):
            raise ValidationError("method deve ser spearman ou pearson")
        frame = {}
        for source in ("historical", "simulated"):
            changes = self.changes(source, horizon=horizon)
            corr = changes.corr(method=method, min_periods=3)
            present = changes.notna().astype(int)
            i, j = np.triu_indices(len(corr), k=1)
            frame.update(left=corr.columns[i], right=corr.columns[j], horizon=horizon)
            frame[source] = corr.to_numpy()[i, j]
            frame["n_" + source] = (present.T @ present).to_numpy()[i, j]
        table = pd.DataFrame(frame)
        table["difference"] = table.simulated - table.historical
        return table

    def coherence_checks(self):
        paths = self.fc.paths
        rows = []
        for node in self.report.tree.nodes:
            children = [paths[n.output_name] for n in self.report.tree.nodes if n.parent_id == node.node_id]
            if children:
                total = paths[node.output_name]
                difference = np.abs(total - sum(children))
                rows.append(dict(output=node.output_name, children=len(children), cells=total.size,
                                 max_absolute_error=difference.max(), exact=bool(np.all(difference == 0))))
        return pd.DataFrame(rows)
