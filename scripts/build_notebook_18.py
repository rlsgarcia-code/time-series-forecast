"""Rebuild the execution inspection tutorial."""
from pathlib import Path

from notebook_builder import code, md, setup_cell, write_notebook

PATH = Path(__file__).resolve().parents[1] / "notebooks/18_investigacao_execucao.ipynb"
cells = [
    md("""
    # 18 · Investigação de uma execução mensal

    Para quem já conhece o grafo do Notebook 15 e quer auditar uma publicação na aplicação.
    Vamos gerar um painel pequeno, explicar a decisão do motor, verificar as simulações
    e voltar à emissão inicial depois de observar um mês. A última seção reproduz uma lacuna.

    1. Dados, árvore e recibo
    2. Fator, modelos e otimização
    3. Distribuições, dependência e coerência
    4. Resultado realizado, exportação e falhas

    Execute na ordem com o ambiente do repositório. O exemplo usa SQLite em memória.
    """),
    setup_cell(),
    md("""
    ## 1 · Onde começa a decisão

    São 51 meses e três séries positivas sujeitas ao mesmo choque. Reservamos o último mês.
    A entrada k é uma curva conhecida com vintage no início do histórico. A árvore tem duas
    folhas, uma com produto e outra com soma. Os nomes são locais a este exemplo.
    """),
    code("""
    from time_series_lab import (
        BacktestConfig, CommonFactorPolicy, CompositionPolicy, EmpiricalLevelSpec,
        HierarchyNode, HierarchyVersion, InputCandidatePolicy, JointSearchPolicy, KnownVintage,
        MedianSpec, MonthlySelectionObjective, MonthlyWorkflow, PublicationPolicy, open_engine,
    )

    rng = np.random.default_rng(42)
    dates = pd.date_range("2019-01-31", periods=75, freq="ME", tz="UTC")
    names = ("a", "b", "c")
    common = rng.normal(0, .02, 51)
    series = {n: pd.Series(100 * np.exp(np.cumsum(common + rng.normal(0, .007, 51))),
                           index=dates[:51]) for n in names}
    k = pd.Series(1 + np.arange(len(dates)) * .001, index=dates)
    cutoff, next_month = dates[49:51]
    pd.DataFrame(series).loc[:cutoff].plot(title="Níveis disponíveis na primeira emissão")
    plt.show()
    """),
    md("""
    As funções ficam na aplicação. O Lab recebe identificadores e versões.
    A busca testa até oito configurações usando 12 origens mensais internas.
    O contrato restringe a **média** de a. A transformação logarítmica exige níveis positivos.
    """),
    code("""
    formulas = {("product", "1"): lambda v: v["a"] * v["k"],
                ("sum", "1"): lambda v: v["b"] + v["c"]}
    tree = HierarchyVersion((
        HierarchyNode("root", None, "total", "total"),
        HierarchyNode("l", "root", "leaf", "left", "product", "1"),
        HierarchyNode("r", "root", "leaf", "right", "sum", "1"),
    ))
    factor_policy = CommonFactorPolicy(names, log_inputs=names, factor_forecast="engine",
                                       factor_candidates=("empirical_level", "seasonal_ar1"))
    objective = MonthlySelectionObjective("total", cumulative_window=(1, 3))
    policy = CompositionPolicy(
        common_factor=factor_policy, n_backtest_paths=100, coverage_range=None,
        store_backtest_rows=True,
        joint_search=JointSearchPolicy(objective, max_evaluations=8, local_combinations=2),
    )
    from contextlib import ExitStack
    resources = ExitStack()
    engine = resources.enter_context(open_engine(":memory:"))
    app = MonthlyWorkflow(engine, formulas=formulas, trace_level="full")
    issued = app.start_workflow(
        "demo", tree, {n: s.loc[:cutoff] for n, s in series.items()},
        known_actuals={"k": k.loc[:cutoff]},
        vintages=tuple(KnownVintage("k", t, dates[0], value) for t, value in k.iloc[:-1].items()),
        input_policies={n: InputCandidatePolicy((EmpiricalLevelSpec(), MedianSpec(8))) for n in names},
        publication_policy=PublicationPolicy(inputs={"a": {"mean_min": 0}}),
        backtest=BacktestConfig(38, horizon=24, seed=42), composition_policy=policy, n_paths=500, seed=42,
    )
    """),
    md("""
    ## 2 · Houve emissão para esse corte?

    O ExecutionReport vincula a seleção aprovada à decisão efetiva. Guarde o identificador de execução
    para distinguir duas decisões na mesma data. Algumas etapas são aninhadas, portanto somar
    suas durações contaria tempo em duplicidade.
    """),
    code("""
    report = app.inspect_execution("demo", base_date=cutoff)
    display(pd.Series(report.summary()), report.attempts()[["source", "status"]], report.warnings())
    display(report.timeline()[["event", "elapsed_ms", "duration_ms"]])
    assert report.forecast_id == issued.forecast_id
    """),
    md("""
    ## 3 · O que foi extraído e o que sobrou?

    Para esta política, $d_{it}=\\log X_{it}-\\log X_{i,t-1}$. O PCA usa as variações padronizadas.
    A direção pode ser ajustada pela busca. O peso de extração informa como construir $F_t$.
    A sensibilidade $\\lambda_i$ mede a resposta da série. A parte própria é
    $u_{it}=d_{it}-\\lambda_i F_t$. Ela ainda será modelada.

    A fração de variância do painel padronizado descreve a extração. Não mede o ganho de previsão.
    """),
    code("""
    factor = report.factor()
    a = report.variable("a")
    print("Variância explicada", factor.explained_variance())
    display(factor.loadings(), factor.residual_correlations())
    beta = factor.loadings().set_index("input").loc["a", "loading"]
    own = factor.own_history()["a"]
    common_part = beta * factor.history()
    np.testing.assert_allclose(common_part + own, np.log(a.history()).diff().dropna())
    pd.DataFrame({"comum": common_part, "própria": own}).plot(title="Variação logarítmica de a")
    plt.show()
    """),
    md("""
    ## 4 · Qual modelo venceu?

    A caracterização descreve o nível no corte. Os candidatos de a ajustam a parte própria.
    O CRPS individual avalia a distribuição reconstruída em nível. Quanto menor, melhor
    nos mesmos pares. Os resíduos abaixo são erros de ajuste do modelo de u.
    """),
    code("""
    display(pd.Series(a.characterization().summary), a.candidates(), a.rejections())
    display(a.selection(), report.variable("k").selection())
    residuals = a.residuals()
    print("Número de resíduos", len(residuals.residuals))
    display(pd.Series(residuals.tests))
    """),
    md("""
    ## 5 · O objetivo da árvore mudou a escolha?

    A busca conjunta combina MAE em H1, MAE da soma de três meses e CRPS normalizado,
    acrescidos de penalidades. A referência é o controle. Compare o identificador dos pares
    e leia as rejeições antes de ordenar por custo. Uma configuração com perda menor pode
    violar uma restrição. As iterações enumeram propostas discretas.
    """),
    code("""
    opt = report.optimization()
    trials = opt.iterations()
    display(trials[["iteration", "reference", "model", "mae_h1", "mae_cumulative",
                    "crps", "penalty", "loss", "eligible", "selected", "rejections"]])
    print(opt.winner())
    opt.objective_history().plot(x="iteration", y=["loss", "best_eligible"], marker="o",
                                 title="Custo por proposta e melhor custo admissível")
    plt.show()
    """),
    md("""
    O backtest interno usa horizontes parciais. Conte quantos alvos cada horizonte tem.
    A publicação chega até H24 mesmo quando o treinamento não tem pares nesse horizonte.
    """),
    code("""
    rows = report.backtest("total")
    display(rows.groupby("horizon").agg(n=("error","size"), crps=("crps","mean"),
                                        mae=("error", lambda x: x.abs().mean())))
    print("H24", report.metrics("total")["metrics"]["by_horizon"][24])
    """),
    md("""
    ## 6 · Da trajetória ao nível

    Para cada caminho o motor soma os incrementos futuros em log e volta ao nível com a exponencial.
    A média é calculada após essa transformação. A decomposição divide a mudança de nível entre os
    termos comum e próprio ao longo do segmento no espaço logarítmico. Os efeitos são acumulados.
    """),
    code("""
    display(factor.forecast().head(3))
    parts = a.decomposition()
    np.testing.assert_allclose(parts["last"] + parts.factor + parts.own, parts["mean"])
    display(parts.head())
    parts.plot(x="target", y=["factor", "own"], title="Contribuições acumuladas em unidades de a")
    plt.axhline(0, color="black", lw=.8)
    plt.show()
    """),
    md("""
    ## 7 · Dependência e coerência

    Comparamos Spearman das variações ao longo dos meses históricos com a correlação entre
    caminhos em um horizonte fixo. Uma mede a associação ao longo do tempo e a outra
    é condicional ao corte. Sazonalidade previsível pode explicar diferenças entre elas.
    Confira a soma de cada caminho antes de interpretar os quantis do total.
    """),
    code("""
    sim = report.simulation()
    display(sim.compare_correlations(horizon=1), sim.coherence_checks())
    assert sim.coherence_checks().exact.all()
    total = sim.distributions().query("name == 'total'")
    plt.fill_between(total.target, total.lower, total.upper, alpha=.2, label="95% central")
    plt.plot(total.target, total["mean"], label="Média")
    plt.title("Distribuição do total por mês")
    plt.legend()
    plt.show()
    """),
    md("""
    ## 8 · Recebemos um novo mês

    O fechamento emite outra previsão. Voltamos explicitamente à emissão anterior para
    medir o erro assinado e comparar o efeito Shapley da projeção com o do erro.
    Uma observação em H1 ainda não permite concluir que o método é superior.
    """),
    code("""
    closing = app.close_month(
        "demo", next_month, {n: s.loc[next_month] for n, s in series.items()}, {"k": k.loc[next_month]},
        vintages=(KnownVintage("k", dates[-1], next_month, k.iloc[-1]),),
    )
    original = app.inspect_execution("demo", execution_id=report.execution_id)
    assert original.forecast_id != closing["forecast_id"]
    display(original.realized()[["output", "mean", "actual", "error", "covered", "crps", "z"]])
    analysis = original.analyze("total", 1)
    display(pd.DataFrame({n: row.contributions for n, row in analysis.items() if n in ("projection", "error")}))
    assert abs(analysis["error"].reconciliation_error) < 1e-8
    """),
    md("""
    ## 9 · Exportação

    Um diretório temporário evita expor os dados por acidente. Para guardar os arquivos
    escolha um destino controlado. O HTML é navegável sem servidor. Os realizados posteriores
    só entram na exportação quando solicitados.
    """),
    code("""
    import json
    from tempfile import TemporaryDirectory
    from pathlib import Path
    with TemporaryDirectory() as tmp:
        html = original.to_html(Path(tmp) / "execucao.html", detail="full", include_realized=True)
        data = json.loads(original.to_json(Path(tmp) / "execucao.json", include_realized=True))
        print("Tabelas", list(data))
        assert data["summary"][0]["forecast_id"] == issued.forecast_id
    resources.close()
    """),
    md("""
    ## 10 · Exercícios

    Em uma segunda base, uma série com reversão gera uma média negativa em H2.
    Identifique a data-alvo e explique por que continua sendo possível consultar uma emissão antiga.
    Depois habilite a política de alternativas e verifique se a recuperação promoveu um modelo.

    **Gabarito e testes rápidos** — a lacuna tem identificador de execução e nenhum identificador
    de emissão. A alternativa válida é temporária. Compare as especificações aprovadas e efetivas.
    """),
    code("""
    import sys
    root = Path.cwd()
    if root.name == "notebooks":
        root = root.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from examples.replay_monthly import BLOCK, ALTERNATIVE, initialize, synthetic

    x = synthetic()
    for contract in (BLOCK, ALTERNATIVE):
        with open_engine(":memory:") as db:
            demo = initialize(db, contract)
            before = demo.get_publication("demo")
            demo.close_month("demo", x.index[50], {"x": x.iloc[50]}, {})
            case = demo.inspect_execution("demo")
            print(case.summary()["status"], case.variable("x").selection())
            display(case.warnings().query("kind == 'violation'")[["input", "target", "horizon", "mean"]].head())
            assert case.receipt["selection_run_id"] == before["selection_run_id"]
            assert (case.forecast_id is None) == (contract == BLOCK)
    """),
    md("""
    **Extensão** — repita a comparação para H6 e H12. Separe as conclusões sobre
    disponibilidade, erro e calibração. Consulte o [guia para aplicações](../docs/investigacao_execucao.md)
    para tratar revisões e abrir uma emissão já persistida.
    """),
]
write_notebook(PATH, cells, 18)
