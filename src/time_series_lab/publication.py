"""Versioned publication rules for the final Monte Carlo sample."""

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from .contracts import ValidationError


class PublicationError(ValidationError):
    """Direct composition failed a declared publication check."""

    def __init__(self, violations):
        self.violations = violations
        super().__init__(f"contrato de publicação violado em {len(violations)} ponto(s)")


@dataclass(frozen=True)
class PublicationPolicy:
    inputs: Mapping[str, Mapping[str, float | bool]] = field(default_factory=dict)
    outputs: Mapping[str, Mapping[str, float | bool]] = field(default_factory=dict)
    max_candidate_attempts: int = 3
    allow_qualified_alternatives: bool = True
    min_origins: int = 4
    min_coverage: float = .80
    max_relative_crps: float = 1.25
    balanced: bool = True
    max_local_candidates: int = 0
    allow_factor_level_fallback: bool = True

    def __post_init__(self):
        for scope in ("inputs", "outputs"):
            rules = {name: dict(rule) for name, rule in getattr(self, scope).items()}
            for name, rule in rules.items():
                if (not isinstance(name, str) or not name.strip() or not rule or set(rule) - {"finite", "mean_min", "mean_max"}
                        or rule.get("finite", True) is not True):
                    raise ValidationError("regra de publicação inválida")
                for key in ("mean_min", "mean_max"):
                    if key in rule and (isinstance(rule[key], bool) or not isinstance(rule[key], (int, float, np.number))
                                        or not np.isfinite(rule[key])):
                        raise ValidationError("limites da média devem ser finitos")
                if rule.get("mean_min", -np.inf) > rule.get("mean_max", np.inf):
                    raise ValidationError("limites da média invertidos")
            object.__setattr__(self, scope, rules)
        if (type(self.max_candidate_attempts) is not int or self.max_candidate_attempts < 1
                or type(self.max_local_candidates) is not int or self.max_local_candidates < 0
                or type(self.min_origins) is not int or self.min_origins < 1
                or not 0 <= self.min_coverage <= 1 or not np.isfinite(self.max_relative_crps)
                or self.max_relative_crps < 1 or type(self.balanced) is not bool
                or type(self.allow_qualified_alternatives) is not bool
                or type(self.allow_factor_level_fallback) is not bool):
            raise ValidationError("orçamento ou qualificação de publicação inválidos")

    def validate_names(self, inputs, outputs):
        missing = (set(self.inputs) - set(inputs)) | (set(self.outputs) - set(outputs))
        if missing:
            raise ValidationError(f"variáveis de publicação desconhecidas: {sorted(missing)}")

    def check(self, forecast, marginal_means=None):
        self.validate_names(forecast.input_paths, forecast.distributions)
        violations = []
        for scope, rules in (("input", self.inputs), ("output", self.outputs)):
            for name, limits in rules.items():
                if scope == "input":
                    paths = forecast.input_paths[name]
                    means = np.where(np.all(paths == paths[0], axis=0), paths[0], paths.mean(axis=0))
                else:
                    means = forecast.distributions[name].mean
                for index, mean in enumerate(means):
                    if not np.isfinite(mean):
                        key = "finite"
                    elif mean < limits.get("mean_min", -np.inf):
                        key = "mean_min"
                    elif mean > limits.get("mean_max", np.inf):
                        key = "mean_max"
                    else:
                        continue
                    item = {scope: name, "horizon": index + 1, "target": forecast.targets[index],
                            "mean": float(mean), "rule": key, "limit": limits.get(key, True)}
                    parts = forecast.metadata.get("factor_contributions", {}).get(name)
                    if scope == "input" and parts:
                        item.update(last=parts["last"], factor=float(parts["factor"][index]),
                                    own=float(parts["own"][index]))
                    if scope == "input" and marginal_means and name in marginal_means:
                        marginal = float(marginal_means[name][index])
                        item["marginal_mean"] = marginal
                        item["sampling_discrepancy"] = bool(
                            np.isfinite(marginal) and limits.get("mean_min", -np.inf)
                            <= marginal <= limits.get("mean_max", np.inf)
                        )
                    violations.append(item)
        return tuple(violations)

    def alternatives(self, champion, root):
        if not self.allow_qualified_alternatives:
            return
        baseline = champion.metrics.get("normalized_crps")
        if baseline is None or not np.isfinite(baseline):
            return
        candidates = champion.search_diagnostics.get("alternatives", ())
        for candidate in sorted(candidates, key=lambda row: (row["crps"], row["combination_id"])):
            if candidate["specs"] == champion.selected_specs:
                continue
            if (candidate["origins"].get(root, 0) >= self.min_origins
                    and candidate["coverage_by_output"].get(root, 0) >= self.min_coverage
                    and np.isfinite(candidate["crps"]) and candidate["crps"] <= baseline * self.max_relative_crps):
                yield candidate
