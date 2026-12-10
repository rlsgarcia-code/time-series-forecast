"""Constrói o Notebook 17: novos realizados, desvios e atualização operacional."""

from pathlib import Path

from notebook_builder import code, md, setup_cell, write_notebook


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "notebooks" / "17_novos_dados_desvios.ipynb"


CELLS = [
    md(r"""
    # Notebook 17 — Novos dados, desvios e atualização

    Situação: no fechamento anterior foi emitido um forecast e agora chegaram **todas as
    realizações diárias do mês seguinte**. O que podemos fazer sem reescrever a história?

    Este notebook responde quatro perguntas:

    1. quais realizações foram improváveis sob a distribuição emitida;
    2. quais são apenas eventos pontuais e quais formam um padrão sequencial;
    3. que taxonomia de desvio é sustentada pelas evidências;
    4. quando investigar, reajustar o mesmo modelo ou reabrir a seleção de candidatos.

    **Ao final você será capaz de:** avaliar o forecast mensal congelado, reproduzir causalmente a
    chegada diária, controlar a triagem de múltiplos pontos, interpretar PIT/CUSUM/EWMA e produzir
    uma recomendação auditável de atualização.

    Pré-requisitos: [Notebook 11](11_change_point.ipynb), [Notebook 12](12_cusum_ewma.ipynb) e
    [Notebook 14](14_ciclo_completo_usuario.ipynb).
    """),
    md(r"""
    ## 1. Duas avaliações diferentes

    | Pergunta | Informação permitida | Resultado |
    |---|---|---|
    | Como foi o forecast emitido no fechamento? | um único artefato congelado antes do mês | avaliação **fixed-origin** por horizonte |
    | O que seria detectado durante o mês? | somente observações anteriores a cada dia | replay **prequential** com forecast de um passo |

    O replay deve respeitar a ordem temporal mesmo que o arquivo mensal tenha chegado em lote.
    Ajustar primeiro com o mês completo e depois “detectar” os próprios dados seria leakage.
    """),
    setup_cell(
        "from examples.memory_repository import MemoryRepository\n"
        "from statsmodels.stats.diagnostic import acorr_ljungbox\n"
        "from time_series_lab import (\n"
        "    AR1Spec, ARIMASpec, BacktestConfig, CandidatePolicy, ForecastEngine,\n"
        "    LocalLevelSpec, MonitoringPolicy, Observation, PromotionPolicy,\n"
        "    SelectionPolicy,\n"
        ")"
    ),
    md(r"""
    ## 2. Taxonomia: o detector fornece evidência, não causa

    As classes não são mutuamente exclusivas. Um ponto extremo pode ocorrer durante uma mudança de
    nível; um CUSUM pode disparar porque a variância aumentou; um problema de dados pode imitar
    qualquer desvio estatístico.

    | Classe | Unidade | Evidência principal | Interpretação inicial |
    |---|---|---|---|
    | qualidade de dados | observação | ausência, duplicidade, atraso, unidade inválida | corrigir antes de modelar |
    | evento pontual extremo | observação | PIT de cauda, $|z|$ alto | evento isolado ou outlier |
    | mudança de localização | sequência | CUSUM/EWMA de $z$ com sinal persistente | viés, drift ou novo nível |
    | mudança de escala | sequência | crescimento persistente de $z^2$ | volatilidade ou intervalo mal calibrado |
    | dinâmica ausente | lote | autocorrelação dos $z$ | memória/seasonalidade não modelada |
    | falha de calibração | lote | PIT não uniforme, cobertura inadequada | distribuição preditiva incompatível |
    | quebra estrutural | retrospectiva | segmentação após observar o lote | candidato a mudança de regime |
    | dependência multivariada | conjunto de séries | PITs conjuntos fora do padrão | cópula/correlação mudou |

    A taxonomia completa e as limitações estão em
    [`docs/taxonomia_desvios_forecast.md`](../docs/taxonomia_desvios_forecast.md).
    """),
    md(r"""
    ## 3. Carregue o histórico e o mês recém-realizado

    **Edite somente esta célula.** A função deve retornar duas `pd.Series` regulares, numéricas e
    com timezone. O exemplo sintético injeta deliberadamente três padrões no novo mês: um evento
    pontual, uma mudança temporária de nível e aumento de variância no final.
    """),
    code(r"""
    # ==================== EDITE SOMENTE ESTA CÉLULA ====================
    def load_history_and_new_month() -> tuple[pd.Series, pd.Series]:
        rng = np.random.default_rng(1701)
        history_index = pd.date_range(
            end="2025-01-31", periods=72, freq="D", tz="UTC"
        )
        month_index = pd.date_range(
            "2025-02-01", "2025-02-28", freq="D", tz="UTC"
        )
        full_index = history_index.append(month_index)

        intercept, phi, baseline_sigma = 0.18, 0.62, 0.42
        latent = np.empty(len(full_index))
        latent[0] = intercept / (1 - phi)
        for t in range(1, len(full_index)):
            month_day = t - len(history_index)
            level_shift = 0.95 if 10 <= month_day <= 18 else 0.0
            sigma = 0.95 if month_day >= 20 else baseline_sigma
            latent[t] = (
                intercept + phi * latent[t - 1] + level_shift
                + rng.normal(0.0, sigma)
            )

        observed = latent.copy()
        observed[len(history_index) + 6] += 5.5  # evento isolado extremo em 07/02
        history = pd.Series(
            observed[:len(history_index)], index=history_index, name="target_series"
        )
        new_month = pd.Series(
            observed[len(history_index):], index=month_index, name="target_series"
        )
        return history, new_month

    HISTORY, NEW_MONTH = load_history_and_new_month()
    """),
    code(r"""
    def validate_periods(history: pd.Series, new_data: pd.Series) -> str:
        for label, series in {"HISTORY": history, "NEW_MONTH": new_data}.items():
            if not isinstance(series, pd.Series) or not isinstance(series.index, pd.DatetimeIndex):
                raise TypeError(f"{label} deve ser pd.Series com DatetimeIndex")
            if series.index.tz is None or not series.index.is_unique:
                raise ValueError(f"{label} exige timezone e timestamps únicos")
            if series.isna().any() or not np.isfinite(series.to_numpy(dtype=float)).all():
                raise ValueError(f"{label}: ausência não é evidência; trate-a antes da avaliação")
            if not series.index.is_monotonic_increasing:
                raise ValueError(f"{label} deve estar ordenada")
        history_frequency = pd.infer_freq(history.index)
        new_frequency = pd.infer_freq(new_data.index)
        if history_frequency is None or history_frequency != new_frequency:
            raise ValueError("histórico e novos dados precisam da mesma frequência regular")
        offset = pd.tseries.frequencies.to_offset(history_frequency)
        if new_data.index[0] != history.index[-1] + offset:
            raise ValueError("NEW_MONTH deve começar imediatamente após o cutoff histórico")
        return str(history_frequency)

    SERIES_ID = "target_series"
    FREQUENCY = validate_periods(HISTORY, NEW_MONTH)
    pd.Series({
        "histórico": len(HISTORY),
        "novos realizados": len(NEW_MONTH),
        "cutoff original": HISTORY.index[-1],
        "primeiro novo target": NEW_MONTH.index[0],
        "frequência": FREQUENCY,
    }, name="contrato temporal").to_frame()
    """),
    code(r"""
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(HISTORY.index, HISTORY, color=COLORS["gray"], lw=1, label="histórico")
    ax.plot(NEW_MONTH.index, NEW_MONTH, color="black", marker="o", ms=3,
            label="mês recém-realizado")
    ax.axvline(HISTORY.index[-1], color=COLORS["orange"], ls="--", label="cutoff")
    ax.set(title="O mês novo ainda não foi usado no ajuste", xlabel="tempo", ylabel="valor")
    ax.legend(); plt.show()
    """),
    md(r"""
    ## 4. Ajuste e congele o modelo no cutoff antigo

    O exemplo compara três hipóteses simples por rolling-origin e promove o menor CRPS. O forecast
    mensal abaixo é emitido **antes** de qualquer valor de fevereiro ser registrado.
    """),
    code(r"""
    fixed_repository = MemoryRepository()
    fixed_engine = ForecastEngine(repository=fixed_repository)
    fixed_engine.variable(SERIES_ID, HISTORY, mode="forecast")

    candidates = (
        ARIMASpec(order=(0, 0, 0), simulation_paths=200),
        AR1Spec(include_intercept=True),
        LocalLevelSpec(initial_variance=10.0),
    )
    training = fixed_engine.run_training_cycle(
        SERIES_ID,
        candidates,
        BacktestConfig(initial_train_size=40, horizon=1, step=4, seed=1701),
        selection=SelectionPolicy(primary_metric="crps", coverage_range=None),
        promotion=PromotionPolicy(automatic=True, alias="champion"),
    )
    pd.DataFrame([
        {"candidato": repr(spec), **score.metrics}
        for spec, score in zip(training.report.candidates, training.report.scores)
    ]).sort_values("crps").round(4)
    """),
    code(r"""
    monthly_forecast = fixed_engine.forecast(
        SERIES_ID,
        horizon=len(NEW_MONTH),
        model_ref="champion",
        seed=1702,
        metadata={"purpose": "month_close_evaluation"},
    )
    assert monthly_forecast.cutoff == HISTORY.index[-1]
    assert monthly_forecast.targets.equals(NEW_MONTH.index)
    pd.Series({
        "forecast_id": monthly_forecast.forecast_id,
        "modelo congelado": repr(training.decision.selected_spec),
        "cutoff": monthly_forecast.cutoff,
        "targets": len(monthly_forecast.targets),
    })
    """),
    md(r"""
    ## 5. Score de cada realização contra a CDF que existia

    O **Probability Integral Transform (PIT)** converte cada realizado na posição que ele ocupou
    dentro da distribuição preditiva emitida anteriormente.

    Para cada horizonte $h$:

    $$u_h=\widehat F_{t,h}(y_{t+h}),\qquad z_h=\Phi^{-1}(u_h),$$

    $$p_h^{\text{cauda}}=2\min(u_h,1-u_h).$$

    $z$ informa direção e intensidade; a probabilidade bilateral de cauda permite ordenar a
    triagem. O score é marginal por horizonte: os 28 valores não devem ser tratados como testes
    independentes.
    """),
    code(r"""
    def score_fixed_origin(forecast, actual: pd.Series, *, pit_clip: float = 1e-6) -> pd.DataFrame:
        values = actual.reindex(forecast.targets).to_numpy(dtype=float)
        pit = np.clip(forecast.distribution.cdf(values), pit_clip, 1 - pit_clip)
        surprise = stats.norm.ppf(pit)
        bounds = forecast.distribution.quantile([0.025, 0.975])
        standard_deviation = np.sqrt(forecast.distribution.variance)
        tail_probability = 2 * np.minimum(pit, 1 - pit)
        absolute = np.abs(surprise)
        severity = np.select(
            [absolute >= 3.0, absolute >= 1.96, absolute >= 1.645],
            ["extremo", "incomum", "atenção"],
            default="esperado",
        )
        direction = np.where(surprise >= 0, "acima", "abaixo")
        return pd.DataFrame({
            "actual": values,
            "forecast_mean": forecast.distribution.mean,
            "forecast_std": standard_deviation,
            "lower_95": bounds[0],
            "upper_95": bounds[1],
            "pit": pit,
            "z": surprise,
            "tail_probability": tail_probability,
            "outside_95": (values < bounds[0]) | (values > bounds[1]),
            "severity": severity,
            "direction": direction,
        }, index=forecast.targets)

    fixed_scores = score_fixed_origin(monthly_forecast, NEW_MONTH)
    fixed_scores.head().round(4)
    """),
    code(r"""
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    axes[0].plot(fixed_scores.index, fixed_scores.forecast_mean,
                 color=COLORS["blue"], label="média prevista")
    axes[0].fill_between(
        fixed_scores.index, fixed_scores.lower_95, fixed_scores.upper_95,
        color=COLORS["blue"], alpha=.15, label="intervalo 95%",
    )
    axes[0].plot(fixed_scores.index, fixed_scores.actual, color="black", marker="o",
                 ms=4, label="realizado")
    breaches = fixed_scores[fixed_scores.outside_95]
    axes[0].scatter(breaches.index, breaches.actual, color=COLORS["red"],
                    s=55, zorder=5, label="fora de 95%")
    axes[0].set_title("Forecast mensal congelado versus realizados"); axes[0].legend(ncol=4)

    axes[1].plot(fixed_scores.index, fixed_scores.z, marker="o", color=COLORS["purple"])
    for level in [-3, -1.96, 0, 1.96, 3]:
        axes[1].axhline(level, color="black" if level == 0 else COLORS["red"],
                       lw=.8, ls="-" if level == 0 else "--", alpha=.7)
    axes[1].set(title="Surpresa PIT na origem fixa", ylabel="z", xlabel="target")
    plt.tight_layout(); plt.show()
    """),
    md(r"""
    ## 6. Vinte e oito pontos criam um problema de multiplicidade

    Mesmo sob um forecast calibrado, esperamos $28\times0{,}05=1{,}4$ realizações fora de um
    intervalo marginal de 95%. Sob independência, a chance de ao menos uma violação seria
    $1-0{,}95^{28}\approx76\%$.

    Portanto, “fora do intervalo” significa **merece triagem**, não “o modelo quebrou”. Para
    priorizar o lote usamos Benjamini–Hochberg sobre as probabilidades bilaterais de cauda. Como a
    série é dependente, tratamos FDR como ranking operacional, não garantia exata.
    """),
    code(r"""
    def benjamini_hochberg_flags(p_values, *, q: float = 0.10) -> np.ndarray:
        p_values = np.asarray(p_values, dtype=float)
        order = np.argsort(p_values)
        ordered = p_values[order]
        passed = ordered <= q * np.arange(1, len(ordered) + 1) / len(ordered)
        if not np.any(passed):
            return np.zeros(len(p_values), dtype=bool)
        cutoff = ordered[np.flatnonzero(passed)[-1]]
        return p_values <= cutoff

    fixed_scores["fdr_attention"] = benjamini_hochberg_flags(
        fixed_scores.tail_probability, q=0.10
    )
    fixed_scores["triage_reason"] = np.where(
        fixed_scores.fdr_attention,
        "cauda após triagem FDR",
        np.where(fixed_scores.outside_95, "fora de 95%; revisar em contexto", "—"),
    )
    fixed_scores.sort_values("tail_probability").head(10).round(4)
    """),
    code(r"""
    fixed_ks = stats.kstest(fixed_scores.pit, "uniform")
    fixed_summary = pd.Series({
        "cobertura observada 95%": 1 - fixed_scores.outside_95.mean(),
        "violações 95%": int(fixed_scores.outside_95.sum()),
        "prioridades FDR 10%": int(fixed_scores.fdr_attention.sum()),
        "média de z": fixed_scores.z.mean(),
        "média de z²": np.mean(fixed_scores.z**2),
        "PIT médio": fixed_scores.pit.mean(),
        "KS uniformidade p": fixed_ks.pvalue,
        "RMSE": np.sqrt(np.mean((fixed_scores.actual - fixed_scores.forecast_mean)**2)),
    }, name="diagnóstico fixed-origin")
    fixed_summary.round(4).to_frame()
    """),
    md(r"""
    ## 7. Replay prequential do arquivo mensal

    Agora voltamos ao cutoff original e percorremos fevereiro em ordem. Antes de cada realizado já
    existe um forecast de um passo. Depois de pontuar, o motor anexa o valor, reajusta o mesmo spec
    e emite o próximo forecast.

    Isso responde o que seria detectável durante o mês. Não reproduz decisões humanas externas que
    poderiam ter alterado o processo; é uma reconstrução causal do fluxo automatizado.
    """),
    code(r"""
    sequential_repository = MemoryRepository()
    sequential_engine = ForecastEngine(repository=sequential_repository)
    sequential_engine.variable(SERIES_ID, HISTORY, mode="forecast")
    sequential_run = sequential_engine.fit(SERIES_ID, training.decision.selected_spec)
    sequential_engine.promote(SERIES_ID, sequential_run.model_run_id, alias="champion")

    monitoring_policy = MonitoringPolicy(
        point_threshold=3.0,
        cusum_reference=0.35,
        cusum_threshold=5.0,
        ewma_smoothing=0.20,
        ewma_limit_multiplier=3.0,
        cooldown=3,
        reset_on_alert=False,
        refit_each_observation=True,
        forecast_horizon=1,
    )
    session = sequential_engine.start_monitoring(
        SERIES_ID, monitoring_policy, model_alias="champion"
    )
    """),
    code(r"""
    monitoring_rows = []
    for number, (timestamp, value) in enumerate(NEW_MONTH.items(), start=1):
        cycle = sequential_engine.process_observation(
            session.session_id,
            Observation(
                timestamp=timestamp,
                value=float(value),
                observation_id=f"notebook-17-{number:03d}",
            ),
        )
        event = cycle.monitoring_event
        monitoring_rows.append({
            "timestamp": timestamp,
            "actual": event.actual,
            "z_prequential": event.surprise,
            "cusum_positive": event.cusum_positive,
            "cusum_negative": event.cusum_negative,
            "ewma_location": event.ewma,
            "ewma_location_limit": event.ewma_limit,
            "reasons": event.reasons,
            "notification_emitted": event.emitted,
            "forecast_id": event.forecast_id,
        })
    monitoring = pd.DataFrame(monitoring_rows).set_index("timestamp")
    monitoring.head().round(4)
    """),
    md(r"""
    ## 8. Uma estatística separada para mudança de escala

    CUSUM e EWMA do motor operam sobre $z$ e procuram deslocamento de localização. Para escala,
    monitoramos

    $$q_t=z_t^2-1,$$

    cuja esperança é zero sob $z_t\sim N(0,1)$. Uma EWMA persistentemente positiva sugere
    variância realizada maior que a prevista. O limite abaixo usa
    $\operatorname{Var}(z^2-1)=2$ e é aproximado: autocorrelação e caudas pesadas alteram seu ARL.
    """),
    code(r"""
    def ewma_scale_monitor(
        surprises, *, smoothing: float = 0.20, limit_multiplier: float = 2.7
    ) -> pd.DataFrame:
        z = np.asarray(surprises, dtype=float)
        statistic = np.empty(len(z))
        upper = np.empty(len(z))
        previous = 0.0
        for position, value in enumerate(z, start=1):
            previous = smoothing * (value**2 - 1.0) + (1 - smoothing) * previous
            statistic[position - 1] = previous
            variance = (
                2.0 * smoothing / (2.0 - smoothing)
                * (1.0 - (1.0 - smoothing) ** (2 * position))
            )
            upper[position - 1] = limit_multiplier * np.sqrt(variance)
        return pd.DataFrame({
            "ewma_scale": statistic,
            "ewma_scale_limit": upper,
            "scale_alert": statistic >= upper,
        })

    scale_monitor = ewma_scale_monitor(monitoring.z_prequential)
    scale_monitor.index = monitoring.index
    monitoring = monitoring.join(scale_monitor)

    def taxonomy_labels(row) -> tuple[str, ...]:
        labels = []
        reasons = set(row.reasons)
        if "point_anomaly" in reasons:
            labels.append("evento_pontual_extremo")
        if "cusum_positive" in reasons or "cusum_negative" in reasons:
            labels.append("mudança_localização_persistente")
        if "ewma_drift" in reasons:
            labels.append("drift_localização")
        if row.scale_alert:
            labels.append("mudança_escala")
        return tuple(labels) if labels else ("sem_sinal_sequencial",)

    monitoring["taxonomy"] = monitoring.apply(taxonomy_labels, axis=1)
    monitoring.loc[monitoring.taxonomy.map(lambda value: value != ("sem_sinal_sequencial",))]
    """),
    code(r"""
    combined = fixed_scores.join(monitoring, how="left", rsuffix="_monitor")
    fig, axes = plt.subplots(4, 1, figsize=(13, 12), sharex=True)
    axes[0].plot(combined.index, combined.actual, color="black", marker="o", ms=3)
    axes[0].set_title("Realizados")
    axes[1].plot(combined.index, combined.z, label="z fixed-origin", color=COLORS["gray"])
    axes[1].plot(combined.index, combined.z_prequential, label="z prequential",
                 color=COLORS["blue"], marker="o", ms=3)
    axes[1].axhline(0, color="black", lw=.8); axes[1].legend()
    axes[1].set_title("O modelo atualizado responde de forma diferente do plano congelado")
    axes[2].plot(combined.index, combined.cusum_positive, label="CUSUM+")
    axes[2].plot(combined.index, combined.cusum_negative, label="CUSUM−")
    axes[2].plot(combined.index, combined.ewma_location, label="EWMA localização")
    axes[2].legend(ncol=3); axes[2].set_title("Mudança de localização")
    axes[3].plot(combined.index, combined.ewma_scale, color=COLORS["purple"], label="EWMA escala")
    axes[3].plot(combined.index, combined.ewma_scale_limit, color=COLORS["red"],
                 ls="--", label="limite aproximado")
    axes[3].fill_between(
        combined.index, 0, combined.ewma_scale,
        where=combined.scale_alert, color=COLORS["red"], alpha=.15,
    )
    axes[3].legend(); axes[3].set_title("Mudança de escala")
    plt.tight_layout(); plt.show()
    """),
    md(r"""
    ## 9. Diagnóstico do lote completo

    Depois de observar o mês podemos procurar padrões que uma observação isolada não identifica:

    - PIT uniforme: calibração global da distribuição;
    - média de $z$: viés de localização;
    - média de $z^2$: escala;
    - Ljung–Box dos $z$: dinâmica residual;
    - cobertura: frequência de intervalos contendo o realizado.

    Com apenas 28 pontos, p-values têm baixa potência e não substituem inspeção gráfica nem
    conhecimento de domínio.
    """),
    code(r"""
    sequential_z = monitoring.z_prequential.to_numpy(dtype=float)
    sequential_pit = stats.norm.cdf(sequential_z)
    ks_result = stats.kstest(sequential_pit, "uniform")
    ljung_lag = min(5, len(sequential_z) // 4)
    ljung = acorr_ljungbox(sequential_z, lags=[ljung_lag], return_df=True).iloc[0]
    batch_diagnostics = pd.Series({
        "n": len(sequential_z),
        "z médio": np.mean(sequential_z),
        "z² médio": np.mean(sequential_z**2),
        "PIT médio": np.mean(sequential_pit),
        "KS uniforme p": ks_result.pvalue,
        f"Ljung-Box lag {ljung_lag} p": ljung.lb_pvalue,
        "alertas de escala": int(monitoring.scale_alert.sum()),
        "pontos extremos": int(monitoring.reasons.map(lambda x: "point_anomaly" in x).sum()),
        "notificações emitidas": int(monitoring.notification_emitted.sum()),
    }, name="diagnóstico prequential do mês")
    batch_diagnostics.round(4).to_frame()
    """),
    md(r"""
    ## 10. Change-point é uma investigação retrospectiva

    Após o mês completo, segmentação pode localizar candidatos a quebra. Ela usa dados posteriores
    ao ponto encontrado e, portanto, não prova que um alerta estava disponível naquele dia. Também
    não identifica a causa: mudança de média, sazonalidade omitida e erro de dados podem produzir a
    mesma divisão.
    """),
    code(r"""
    final_series = sequential_engine.get_series(SERIES_ID)
    investigation_start = HISTORY.index[-22]
    investigation_values = np.r_[HISTORY.loc[investigation_start:].values, NEW_MONTH.values]
    change_penalty = float(
        1.5 * np.var(investigation_values, ddof=1) * np.log(len(investigation_values))
    )
    change_report = sequential_engine.detect_changes(
        SERIES_ID,
        penalty=change_penalty,
        min_size=8,
        start=investigation_start,
    )
    print("Candidatos retrospectivos:", [str(value) for value in change_report.breakpoints])

    full_observed = pd.Series(final_series.values, index=final_series.timestamps)
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(full_observed.index, full_observed, color="black", lw=1)
    ax.axvline(HISTORY.index[-1], color=COLORS["orange"], ls="--", label="cutoff antigo")
    for breakpoint in change_report.breakpoints:
        ax.axvline(breakpoint, color=COLORS["red"], ls="--", alpha=.8)
    ax.set_xlim(investigation_start, NEW_MONTH.index[-1])
    ax.set_title("Segmentação retrospectiva da janela de investigação"); ax.legend(); plt.show()
    """),
    md(r"""
    ## 11. Da detecção à ação

    | Evidência dominante | Primeira ação | Não concluir automaticamente |
    |---|---|---|
    | um ponto extremo | validar fonte, evento e unidade; revisar impacto | “há mudança estrutural” |
    | CUSUM/EWMA de localização | investigar mudança de processo; comparar janela recente | “o modelo inteiro é inválido” |
    | EWMA de escala / $z^2$ alto | recalibrar intervalos; testar GARCH/regimes | “a média mudou” |
    | Ljung–Box significativo | revisar AR/MA, sazonalidade e covariáveis | “os pontos extremos são fraude” |
    | PIT/cobertura ruins | rever distribuição e validação fora da amostra | “um modelo mais complexo vencerá” |
    | mudança de dependência | reestimar PIT conjunto/cópula | “as marginais estão erradas” |

    O motor pode reajustar o spec atual após cada observação, mas **reabrir a seleção** é uma decisão
    separada. A seguir criamos um challenger usando todo o histórico atualizado sem promovê-lo.
    """),
    code(r"""
    updated_profile = sequential_engine.characterize(SERIES_ID, max_lag=12)
    updated_candidate_policy = CandidatePolicy(
        max_candidates=6,
        differencing="auto",
        garch="auto",
        markov_switching="never",
        simulation_paths=150,
    )
    updated_plan = sequential_engine.propose_candidates(
        SERIES_ID,
        policy=updated_candidate_policy,
        profile=updated_profile,
        series_kind="level",
    )
    challenger = sequential_engine.run_training_cycle(
        SERIES_ID,
        updated_plan.candidates,
        BacktestConfig(initial_train_size=60, horizon=1, step=7, seed=1710),
        selection=SelectionPolicy(primary_metric="crps", coverage_range=None),
        promotion=PromotionPolicy(automatic=False),
    )
    current_champion = sequential_engine.get_champion(SERIES_ID, alias="champion")
    pd.Series({
        "champion operacional": repr(current_champion.spec),
        "challenger após o mês": repr(challenger.decision.selected_spec),
        "CRPS challenger": challenger.decision.scores["crps"],
        "promoção automática": challenger.promotion is not None,
        "candidatos reavaliados": len(updated_plan.candidates),
    }, name="decisão de atualização").to_frame()
    """),
    md(r"""
    ## 12. Checklist operacional para um arquivo mensal

    1. preserve o forecast e o modelo que existiam no cutoff;
    2. valide ordem, frequência, revisões, unidades e ausências;
    3. faça avaliação fixed-origin por horizonte;
    4. use multiplicidade para priorizar pontos, não para apagar contexto;
    5. reproduza prequentialmente a ordem de chegada;
    6. separe localização, escala, dinâmica e calibração;
    7. use change-point apenas como investigação retrospectiva;
    8. anexe as observações com IDs idempotentes;
    9. gere challenger em nova janela de backtest;
    10. promova somente após guardrails e decisão explícita.
    """),
    md(r"""
    ## 13. Extensão para folhas $Y=g(X)$, grupos e total

    No grafo dos Notebooks 15–16, o arquivo novo contém realizados das entradas primitivas. A
    aplicação reconstrói cada folha com a mesma função privada e produz:

    $$y_{j,t}=g_j(x_{j1,t},\ldots,x_{jp,t}),\qquad
      g_{k,t}=\sum_{j\in k}y_{j,t},\qquad T_t=\sum_kg_{k,t}.$$

    Cada realizado derivado é comparado à `EmpiricalDistribution` correspondente no
    `ComposedForecast`. O helper abaixo pontua todas as saídas de um forecast composto sem presumir
    uma fórmula específica.
    """),
    code(r"""
    def score_composed_month(composed_forecast, realized_outputs: dict[str, pd.Series]) -> pd.DataFrame:
        rows = []
        expected = set(composed_forecast.distributions)
        if set(realized_outputs) != expected:
            raise ValueError("realized_outputs deve ter exatamente as saídas do forecast composto")
        for output_name, distribution in composed_forecast.distributions.items():
            actual = realized_outputs[output_name].reindex(composed_forecast.targets)
            if actual.isna().any():
                raise ValueError(f"{output_name}: realizado ausente em algum target")
            values = actual.to_numpy(dtype=float)
            pit = np.clip(distribution.cdf(values), 1e-6, 1 - 1e-6)
            z = stats.norm.ppf(pit)
            for step, target in enumerate(composed_forecast.targets):
                rows.append({
                    "output": output_name,
                    "target": target,
                    "actual": values[step],
                    "forecast_mean": distribution.mean[step],
                    "pit": pit[step],
                    "z": z[step],
                    "tail_probability": 2 * min(pit[step], 1 - pit[step]),
                })
        return pd.DataFrame(rows).set_index(["output", "target"]).sort_index()

    pd.DataFrame([
        {
            "padrão": "uma entrada X extrema",
            "leitura": "anomalia marginal de entrada",
            "investigar": "fonte, modelo marginal e evento",
        },
        {
            "padrão": "X normais, mas Y=g(X) extremo",
            "leitura": "amplificação não linear ou configuração conjunta rara",
            "investigar": "produto, razão, limiar e covariâncias",
        },
        {
            "padrão": "várias folhas no mesmo sentido",
            "leitura": "fator compartilhado ou dependência alterada",
            "investigar": "PITs sincronizados e nós compartilhados",
        },
        {
            "padrão": "somente grupo/total extremo",
            "leitura": "acúmulo de desvios moderados",
            "investigar": "contribuição caminho a caminho das folhas",
        },
    ])
    """),
    md(r"""
    Uma saída derivada extrema não prova qual entrada a causou. Para atribuição, preserve no mesmo
    target os scores das entradas primitivas e as contribuições de cada nó. Mudança de dependência
    exige uma janela de PITs sincronizados; um único total extremo é insuficiente.

    A API atual monitora sequencialmente séries materializadas. Para o grafo composto, a avaliação
    mensal pode usar `score_composed_month`; monitoramento online composto e atribuição automática
    permanecem extensões futuras.
    """),
    md(r"""
    ## 14. Exercícios

    1. Remova o evento de 07/02 e compare violações 95% com prioridades FDR.
    2. Reduza a mudança de nível pela metade e compare atraso de CUSUM e EWMA.
    3. Aumente apenas a variância após 21/02 e verifique se CUSUM também reage indevidamente.
    4. Troque `refit_each_observation=False` e compare os dois vetores de $z$.
    5. Introduza sazonalidade semanal no mês e examine Ljung–Box.
    6. Defina uma regra documentada para promover ou rejeitar o challenger.

    <details><summary><strong>Gabarito orientativo</strong></summary>

    1. Menos caudas não implica necessariamente PIT uniforme no lote.
    2. EWMA costuma acumular mudanças pequenas; CUSUM depende de `reference` e `threshold`.
    3. Detectores de localização podem responder a caudas assimétricas; a taxonomia exige cruzar
       sinais, não confiar num único alarme.
    4. Sem refit, cada forecast de um passo continua usando o modelo do cutoff; com refit, ele se
       adapta ao passado observado.
    5. Autocorrelação dos $z$ indica dinâmica previsível deixada pelo modelo.
    6. Compare CRPS, cobertura, estabilidade, custo e evidência de drift; não use apenas um score.

    </details>
    """),
    code(r"""
    # Testes rápidos do tutorial.
    assert monthly_forecast.targets.equals(NEW_MONTH.index)
    assert fixed_scores.pit.between(0, 1).all()
    assert np.isfinite(fixed_scores.z).all()
    assert monitoring.forecast_id.notna().all()
    assert len(final_series.values) == len(HISTORY) + len(NEW_MONTH)
    assert fixed_scores.loc[pd.Timestamp("2025-02-07", tz="UTC"), "severity"] == "extremo"
    assert monitoring.taxonomy.map(lambda value: value != ("sem_sinal_sequencial",)).any()
    assert challenger.promotion is None
    assert callable(score_composed_month)
    print("Testes rápidos do Notebook 17 passaram.")
    """),
    md(r"""
    ## Conclusão

    Um lote novo não serve apenas para “reajustar o modelo”. Primeiro ele avalia uma decisão passada;
    depois pode ser reproduzido como fluxo causal; por fim sustenta investigação e seleção de um
    challenger. Pontos extremos, drift, escala, dinâmica e calibração são evidências diferentes e
    exigem ações diferentes. A taxonomia organiza a triagem sem transformar um detector em uma
    explicação causal automática.
    """),
]


if __name__ == "__main__":
    write_notebook(PATH, CELLS, 17)
