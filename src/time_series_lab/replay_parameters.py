"""Model equations and exact parameter scenarios for the offline replay inspector."""

from dataclasses import replace

import numpy as np

from .adapters import ARIMAAdapter, LocalLevelAdapter, LocalLinearTrendAdapter, TwoRegimeGaussianAdapter
from .configured_models import prepare_history
from .contracts import IneligibleModelError
from .selection_config import ConfiguredSpec


# Equations refer to the scale on which the adapter is fitted.
METHODS = {
    "ar1": ("AR(1)", "O último valor influencia o próximo. O choque de cada mês é gaussiano.",
            ("yₜ = c + φ yₜ₋₁ + εₜ", "εₜ ∼ N(0, σ²)")),
    "arima": ("ARIMA", "Após diferenciar d vezes, o modelo combina memória nos valores e nos choques. O filtro reconstrói a previsão em nível.",
              ("uₜ = yₜ − tendência(t)", "φ(B)(1 − B)ᵈuₜ = θ(B)εₜ", "εₜ ∼ N(0, σ²)")),
    "empirical_level": ("Nível empírico", "Cada mês sorteia um valor da amostra histórica com reposição. A distribuição é estimada pela amostra.",
                        ("Yₜ₊ₕ ∼ F̂", "F̂(x) = (1/n) Σ 1{yᵢ ≤ x}", "E[Yₜ₊ₕ] = (1/n) Σ yᵢ")),
    "constant": ("Constante", "Repete o nível observado no corte. A distribuição fica concentrada em um ponto.",
                 ("Yₜ₊ₕ = ℓ",)),
    "median": ("Mediana", "A última janela define a mediana. A incerteza vem da reamostragem dos resíduos centrados.",
               ("ℓ = mediana(y da janela)", "Yₜ₊ₕ = ℓ + ε*,   ε* ∼ resíduos centrados")),
    "damped_trend": ("Tendência amortecida", "A inclinação inicial perde força ao longo do horizonte. Com STL, a tendência inicial é estimada na componente suavizada e a sazonalidade histórica não é repetida automaticamente.",
                      ("E[Yₜ₊ₕ] = ℓ + b Σⱼ₌₁ʰ φʲ", "Yₜ₊ₕ = E[Yₜ₊ₕ] + ε*,   ε* ∼ resíduos centrados")),
    "local_level": ("Nível local", "O filtro de Kalman estima o nível latente. Q determina quanto ele muda e R determina quanto o dado pode oscilar ao redor dele.",
                    ("ℓₜ = ℓₜ₋₁ + ηₜ,   ηₜ ∼ N(0,Q)", "yₜ = ℓₜ + εₜ,   εₜ ∼ N(0,R)")),
    "local_linear_trend": ("Tendência linear local", "O nível e a inclinação evoluem como estados latentes estimados pelo filtro de Kalman.",
                           ("ℓₜ = ℓₜ₋₁ + bₜ₋₁ + ηₜ", "bₜ = bₜ₋₁ + ζₜ", "yₜ = ℓₜ + εₜ",
                            "Var(ηₜ) = Qℓ,   Var(ζₜ) = Qᵦ,   Var(εₜ) = R")),
    "garch11": ("GARCH(1,1)", "A média é constante. A variância muda em função do choque e da variância anteriores.",
                ("yₜ = μ + εₜ", "εₜ = √vₜ zₜ,   zₜ ∼ N(0,1)", "vₜ = ω + αε²ₜ₋₁ + βvₜ₋₁")),
    "markov_switching": ("Dois regimes", "Cada regime tem média e dispersão próprias. As probabilidades de transição controlam a persistência.",
                         ("P(Sₜ = j | Sₜ₋₁ = i) = pᵢⱼ", "yₜ | Sₜ = j ∼ N(μⱼ, σⱼ²)")),
    "ensemble": ("Combinação de modelos", "Cada trajetória sorteia um componente pelos pesos estimados ou declarados.",
                 ("F̂(y) = Σⱼ wⱼ F̂ⱼ(y),   Σⱼ wⱼ = 1",)),
}


def _format_state(run, training, factor_name):
    spec = run.spec.model if isinstance(run.spec, ConfiguredSpec) else run.spec
    prepared = prepare_history(training, run.spec)[0] if isinstance(run.spec, ConfiguredSpec) else training
    title, explanation, equations = METHODS.get(
        spec.family, (spec.family, "Formulação indisponível para este adaptador.", ()),
    )
    state = run.state
    positive = ("sigma", "state_variance", "observation_variance", "level_variance", "slope_variance", "omega")
    keys = {
        "ar1": ("intercept", "phi", "sigma"),
        "constant": ("level",),
        "empirical_level": ("location", "spread"),
        "median": ("level",),
        "damped_trend": ("level", "slope", "damping"),
        "local_level": ("state_variance", "observation_variance"),
        "local_linear_trend": ("level_variance", "slope_variance", "observation_variance"),
        "garch11": ("mean", "omega", "alpha", "beta"),
        "markov_switching": ("mean_0", "mean_1", "sigma_0", "sigma_1", "p00", "p11"),
    }.get(spec.family, ())
    values = {key: float(state[key]) for key in keys if key in state}
    if spec.family == "ar1" and not spec.include_intercept:
        values.pop("intercept")
    if spec.family == "empirical_level":
        values.update(location=float(np.mean(state["values"])), spread=float(np.std(state["values"])))
    if spec.family == "local_linear_trend":
        values.update({key: float(getattr(spec, key)) for key in keys})
    if spec.family == "markov_switching":
        values.update(zip(keys, [*state["means"], *state["scales"], state["transition"][0][0],
                                 state["transition"][1][1]], strict=True))
    if spec.family == "arima":
        result = ARIMAAdapter._result(state)
        values.update(zip(result.param_names, map(float, result.params), strict=True))
    labels = {"intercept": "c · intercepto", "phi": "φ · persistência", "sigma": "σ · desvio do choque",
              "level": "ℓ · nível", "slope": "b · inclinação", "damping": "φ · amortecimento",
              "location": "μ · média da distribuição empírica", "spread": "s · desvio da distribuição empírica",
              "state_variance": "Q · variância do nível", "observation_variance": "R · variância da observação",
              "level_variance": "Qℓ · variância do nível", "slope_variance": "Qᵦ · variância da inclinação",
              "mean": "μ · média", "omega": "ω · variância de base", "alpha": "α · efeito do choque",
              "beta": "β · persistência da variância", "mean_0": "μ₀ · média do regime 0",
              "mean_1": "μ₁ · média do regime 1", "sigma_0": "σ₀ · desvio do regime 0",
              "sigma_1": "σ₁ · desvio do regime 1", "sigma2": "σ² · variância do choque",
              "p00": "p₀₀ · permanência no regime 0",
              "p11": "p₁₁ · permanência no regime 1"}
    states = {key: state[key] for key in ("last_value", "filtered_mean", "filtered_variance", "location",
                                          "covariance", "last_return", "last_variance", "last_probabilities",
                                          "order", "trend", "weights") if key in state}
    if spec.family == "median":
        states["lookback"] = spec.lookback
    if spec.family == "damped_trend" and spec.seasonal_period:
        states["seasonal_period"] = spec.seasonal_period
    if spec.family in {"local_level", "local_linear_trend"}:
        states["initial_variance"] = spec.initial_variance
    if isinstance(run.spec, ConfiguredSpec):
        states["janela"] = run.spec.window or "histórico completo"
        if run.spec.outlier_mad is not None:
            states["winsorização (MAD)"] = run.spec.outlier_mad
    if spec.family == "ensemble":
        components = []
        for component, component_state in zip(spec.models, state["states"], strict=True):
            detail, _, _ = _format_state(replace(run, spec=component, state=component_state), prepared, factor_name)
            components.append(detail)
    if spec.family == "arima":
        if "seasonal_order" in state:
            states["ordem sazonal (P,D,Q,s)"] = state["seasonal_order"]
            equations = (*equations, "Componente sazonal: Φ(Bˢ)(1 − Bˢ)ᴰ no lado AR e Θ(Bˢ) no lado MA.")
        for key, part, label in (("lags AR", state["order"][0], "AR"), ("lags MA", state["order"][2], "MA")):
            if isinstance(part, tuple):
                states[key] = part
                equations = (*equations, f"Termos {label} apenas nos lags {', '.join(map(str, part))}.")
        for key in values:
            if key.startswith("ar.L"):
                labels[key] = "φ" + key[4:] + " · coeficiente autorregressivo"
            elif key.startswith("ma.L"):
                labels[key] = "θ" + key[4:] + " · coeficiente da média móvel"
            elif key == "const":
                labels[key] = "Constante da tendência"
            elif key in {"x1", "drift"}:
                labels[key] = "Coeficiente da tendência temporal"
    detail = dict(title=title, explanation=explanation, equations=equations, states=states,
                  scale=("diferença própria após retirar o fator comum" if factor_name else "nível da série"),
                  log=getattr(run.spec, "scale", "identity") == "log",
                  parameters=[dict(key=key, label=labels.get(key, key), value=value) for key, value in values.items()])
    if spec.family == "ensemble":
        detail["components"] = components
        detail["parameters"] = [
            dict(key=f"weight_{index}", label=f"w{index + 1} · {component['title']}", value=float(weight))
            for index, (component, weight) in enumerate(zip(components, state["weights"], strict=True))
        ]
        values = {item["key"]: item["value"] for item in detail["parameters"]}
    variability = max(float(np.std(prepared.values)), 1e-6)
    grids = {}
    for key, value in values.items():
        radius = max(abs(value) * .45, variability * .3)
        lower, upper = value - radius, value + radius
        if key == "phi":
            lower, upper = max(lower, -.995), min(upper, .995)
        elif key in {"damping", "alpha", "beta", "p00", "p11"}:
            lower, upper = max(0., value - .18), min(.999, value + .18)
        elif key in positive or key in {"spread", "sigma_0", "sigma_1", "sigma2"}:
            lower, upper = max(value * .25, 1e-12), max(value * 4., 1e-8)
        elif spec.family == "arima" and key.startswith(("ar.", "ma.")):
            lower, upper = value - .2, value + .2
        elif key.startswith("weight_"):
            lower, upper = max(0., value - .2), min(1., value + .2)
        grids[key] = sorted({float(v) for v in np.linspace(lower, upper, 3)} | {value})
    return detail, prepared, grids


def _with_parameter(run, prepared, key, value):
    model = run.spec.model if isinstance(run.spec, ConfiguredSpec) else run.spec
    family, state = model.family, dict(run.state)
    if family == "empirical_level":
        observed = np.asarray(state["values"])
        mean, spread = observed.mean(), observed.std()
        if key == "spread" and spread == 0:
            raise IneligibleModelError("a amostra empírica tem dispersão nula")
        state["values"] = observed + value - mean if key == "location" else mean + (observed - mean) * value / spread
    elif family == "arima":
        result = ARIMAAdapter._result(state)
        parameters = list(state["parameters"])
        parameters[result.param_names.index(key)] = value
        state["parameters"] = tuple(parameters)
        updated = ARIMAAdapter._result(state)
        if np.any(np.abs(updated.arroots) <= 1.) or np.any(np.abs(updated.maroots) <= 1.):
            raise IneligibleModelError("combinação ARIMA fora da região de estabilidade ou invertibilidade")
    elif family == "local_level":
        state[key] = value
        state, _ = LocalLevelAdapter._filter(prepared, model, state["state_variance"], state["observation_variance"])
    elif family == "local_linear_trend":
        model = replace(model, **{key: value})
        state, _ = LocalLinearTrendAdapter().fit(prepared, model)
    elif family == "markov_switching":
        if key in {"p00", "p11"}:
            a = value if key == "p00" else state["transition"][0][0]
            b = value if key == "p11" else state["transition"][1][1]
            state["transition"] = [[a, 1 - a], [1 - b, b]]
        else:
            prefix, index = key.split("_")
            points = "means" if prefix == "mean" else "scales"
            state[points] = list(state[points])
            state[points][int(index)] = value
        state = TwoRegimeGaussianAdapter().update_state(prepared, replace(run, spec=model, state=state))
    elif family == "ensemble":
        weights = np.asarray(state["weights"], dtype=float).copy()
        index = int(key.removeprefix("weight_"))
        old = weights[index]
        if old >= 1.:
            weights[:] = (1. - value) / (len(weights) - 1)
        else:
            weights *= (1. - value) / (1. - old)
        weights[index] = value
        state["weights"] = weights
    else:
        state[key] = value
        if family == "garch11" and state["alpha"] + state["beta"] >= 1:
            raise IneligibleModelError("GARCH exige α + β < 1")
    spec = replace(run.spec, model=model) if isinstance(run.spec, ConfiguredSpec) else model
    return replace(run, spec=spec, state=state)
