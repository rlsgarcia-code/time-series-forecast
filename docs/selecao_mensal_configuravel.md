# Revisão mensal de modelos por entrada

Use esta revisão quando uma composição, como o total de uma árvore, apresentar
subestimação recorrente e algumas entradas precisarem de candidatos diferentes.
O fechamento continua monitorando a previsão publicada e emitindo 24 novos meses
com a combinação aprovada. A aplicação pode rodar a revisão após cada fechamento.
Uma aprovação explícita troca a combinação a partir da próxima emissão.

## 1. Declare as séries e a árvore

O exemplo tem a folha `y = a * b * c + d` e uma segunda folha `w` que reutiliza
`d`. O total soma as duas folhas caminho a caminho. As entradas `a`, `c` e
`d` são previstas. A série `b` é conhecida no futuro por versões datadas
(*vintages*). A realização de `b` e o planejamento usado na previsão podem
diferir.

```python
import numpy as np
import pandas as pd

from time_series_lab import (
    ARIMASpec, BacktestConfig, CompositionPolicy, DampedTrendSpec,
    EmpiricalLevelSpec, HierarchyNode, HierarchyVersion,
    InputCandidatePolicy, KnownVintage, MedianSpec, MonthlySelectionObjective,
    MonthlyWorkflow, open_engine,
)

dates = pd.date_range("2020-01-31", periods=82, freq="ME", tz="UTC")
t = np.arange(len(dates))
rng = np.random.default_rng(42)
series = {
    "a": pd.Series(40 + 0.25 * t + rng.normal(0, 0.6, len(t)), index=dates),
    "c": pd.Series(1.5 + rng.normal(0, 0.04, len(t)), index=dates),
    "d": pd.Series(np.where(t % 8 == 0, -1.0, 0.0), index=dates),
}
b = pd.Series(1.0 + 0.004 * t, index=dates)
n = 56
month = dates[n]
actuals = {key: float(s.at[month]) for key, s in series.items()}
known_actuals = {"b": float(b.at[month])}

# Neste experimento, o calendário inicial foi publicado antes das origens.
initial_vintages = tuple(
    KnownVintage("b", target, dates[0], float(b.at[target]))
    for target in dates[:n + 24]
)
new_target = dates[n + 24]
new_vintages = (
    KnownVintage("b", new_target, month, float(b.at[new_target])),
)

formulas = {
    ("product", "1"): lambda x: x["a"] * x["b"] * x["c"] + x["d"],
    ("offset", "1"): lambda x: x["d"],
}
tree = HierarchyVersion((
    HierarchyNode("root", None, "total", "total"),
    HierarchyNode("product", "root", "leaf", "y", "product", "1"),
    HierarchyNode("offset", "root", "leaf", "w", "offset", "1"),
))
```

Em produção, carregue os históricos das entradas que alimentam as folhas e
preserve os instantes efetivos de divulgação de `b`. O backtest consulta a
última versão com `as_of <= cutoff` para cada alvo observado. A emissão
operacional exige o planejamento dos próximos 24 alvos. Os históricos das
entradas podem começar em meses diferentes e devem ter o mesmo corte e fuso.

## 2. Configure os candidatos e o objetivo

```python
policies = {
    "a": InputCandidatePolicy(
        models=(
            MedianSpec(lookback=12, simulation_paths=300),
            DampedTrendSpec(damping=0.9, simulation_paths=300),
            DampedTrendSpec(damping=0.9, seasonal_period=12, simulation_paths=300),
            *(ARIMASpec(order=(p, d, 0), simulation_paths=300)
              for p in (1, 2) for d in (0, 1)),
        ),
        windows=(None, 36),
        outlier_mad=4.0,
        support="positive",
        scale="log",
    ),
    "c": InputCandidatePolicy(
        models=(MedianSpec(lookback=12), DampedTrendSpec()),
        support="positive",
        scale="log",
    ),
    "d": InputCandidatePolicy(models=(EmpiricalLevelSpec(),), support="real"),
}
backtest = BacktestConfig(initial_train_size=30, horizon=24, step=1, seed=42)
composition = CompositionPolicy(
    preselect_top_k=3,
    max_combinations=8,
    n_backtest_paths=400,
    store_backtest_rows=True,
)
objective = MonthlySelectionObjective(
    output="total", cumulative_window=(1, 6),
    min_origins=6, half_life_months=6,
)
```

- `InputCandidatePolicy` substitui a geração automática para a entrada
  declarada. `CandidatePolicy` continua propondo modelos para as demais.
  Cada especificação é cruzada com as janelas declaradas. `None` usa o
  prefixo inteiro e uma janela inteira de 36 exige 36 observações naquele corte.
  `MedianSpec(lookback=12)` ajusta o nível sobre os últimos 12 valores da janela.
- `outlier_mad` winsoriza os valores de treino em torno da mediana, a uma
  distância de `outlier_mad × 1,4826 × MAD`. Quando MAD é zero, o tratamento
  fica inativo. O processo roda dentro de cada prefixo, na escala de ajuste.
  Os realizados e o histórico armazenado ficam intactos.
- `support="positive", scale="log"` exige valores de treino positivos e
  retorna trajetórias na unidade original por exponenciação. `support="real"`
  aceita sinais mistos e zeros. `support="nonnegative"` admite zero e
  verifica as trajetórias na escala original. Uma distribuição gaussiana
  irrestrita na escala original é inelegível para suporte limitado. O motor
  rejeita trajetórias fora do suporte, sem recortá-las.
- A tendência robusta usa inclinação de Theil–Sen. Para horizonte $h$, a
  localização de tendência soma $b \sum_{j=1}^{h}\phi^j$ ao nível final
  estimado, com $\phi$ igual a `damping`. A variante STL usa STL robusto,
  exige pelo menos dois ciclos completos e aplica a inclinação à tendência
  extraída. As trajetórias da variante STL reaproveitam os resíduos da
  decomposição, deixando o componente sazonal de fora. Os modelos de mediana
  e de tendência reamostram resíduos centralizados por horizonte, com
  independência temporal condicional ao ajuste, na escala modelada. A
  simulação da composição pode acoplar trajetórias entre entradas pela
  dependência estimada de PITs. A média da saída vem das trajetórias após
  aplicar a fórmula, inclusive quando há exponenciação ou multiplicação.
- A elegibilidade marginal usa o horizonte solicitado. O placar usa apenas
  alvos observados cuja saída pode ser construída. Quando um ajuste é
  inviável em uma origem, o manifesto registra o motivo e, se válido, usa um
  baseline constante ou empírico que respeita o suporte declarado. Se todos
  os candidatos declarados forem inelegíveis no corte da emissão, a busca
  tenta esse mesmo baseline. Se faltar até um baseline válido, a API informa
  a entrada e o motivo para que a aplicação corrija a declaração ou os dados.

## 3. Publique, feche o mês e rode a revisão

```python
with open_engine("revisao_mensal.sqlite") as engine:
    app = MonthlyWorkflow(engine, formulas=formulas)
    initial = app.start_workflow(
        "demo", tree, {name: s.iloc[:n] for name, s in series.items()},
        known_actuals={"b": b.iloc[:n]}, vintages=initial_vintages,
        backtest=backtest, composition_policy=composition, input_policies=policies,
        n_paths=2_000,
    )

    closing = app.close_month(
        "demo", month, actuals, known_actuals, vintages=new_vintages,
    )
    review = app.review_models("demo", objective=objective)

    for name in ("incumbent", "reference", "challenger"):
        score = review[name]
        if score is not None:
            print(name, score["central_objective"])
            print("CRPS normalizado", score["aggregate_normalized_crps"])
            print("Cobertura do total", score["by_output"].get("total", {}).get("coverage"))

    run = engine.get_composition_run(review["challenger_id"])
    print(review["decision"], review["search_diagnostics"]["inputs_varied"])
    print(review["search_diagnostics"]["impact_probes"][:3])
    print(run.rejections[:3])

    if review["reference"] is not None:
        cells = engine.get_backtest_rows(
            run.composition_run_id,
            output="total",
            combination_id=review["reference"]["combination_id"],
        )
        print(cells.loc[cells["horizon"] == 1, ["cutoff", "target", "actual", "mean", "error"]].tail())

    # Consulte as métricas arquivadas da seleção que embasou a folha publicada.
    leaf = app.get_backtest_metrics("demo", output="y", forecast_id=closing["forecast_id"])
    print(leaf["selection_run_id"], leaf["reason"])
    assert app.get_latest_forecast("demo").forecast_id == closing["forecast_id"]
```

Em um workflow existente, passe `input_policies=policies` a `review_models()`.
Esse argumento substitui as declarações para aquela revisão. As especificações
aprovadas preservam suas janelas e restrições no SQLite para reajustes futuros.
Se as declarações forem registradas em `start_workflow()`, a revisão as
reaproveita por padrão. Para ler uma revisão persistida, use
`app.get_review(workflow_id, review_id)`.

Uma aplicação que gerencia o próprio grafo pode usar
`engine.backtest_expression(outputs, backtest=backtest, policy=composition,
input_policies=policies, objective=objective, incumbent=specs_vigentes)`.
Passe um mapa das especificações vigentes indexado pelas entradas `forecast`
para comparar com a referência marginal. A API retorna um `CompositionRun` com
scores, rejeições e diagnóstico. A emissão explícita usa `engine.compose()`.
O objetivo mensal desabilita a promoção direta por alias durante o backtest.
No workflow SQLite, use a aprovação do passo 5.

## 4. Leia a decisão

1. `reference` junta o melhor candidato marginal por entrada, segundo o
   CRPS. `incumbent` é a combinação usada na emissão do corte. Ambas contam
   no limite de combinações quando diferem.
2. Para priorizar trocas, o motor sonda até duas origens recentes. Uma pode
   pontuar H1 e outra precisa ter a janela acumulada completa. Em cada uma,
   troca uma entrada por vez sobre amostras marginais com sementes comuns.
   A prioridade usa o maior valor entre o deslocamento absoluto da média
   em H1 e o deslocamento do acumulado dividido pelo número de meses da
   janela. Dentro do orçamento, a busca testa a troca de maior impacto de
   cada entrada antes de gastar vagas adicionais na mesma entrada. A pontuação
   posterior aplica o modelo de dependência configurado e avalia toda a árvore.
   `impact_probes` mostra as trocas sondadas. `inputs_varied` e
   `distinct_specs_by_input` mostram a diversidade realmente avaliada.
3. Cada comparação usa os mesmos pares origem–alvo. O erro assinado é
   `realizado − média prevista`, portanto viés positivo indica
   subestimação. Para o acumulado, some os erros assinados da janela de
   cada origem antes de tomar o módulo. Uma janela incompleta pode contribuir
   para H1 e fica de fora do acumulado. A meia-vida de seis meses reduz à
   metade o peso de uma origem seis meses mais antiga. O peso aplica-se
   apenas às métricas centrais. O CRPS e a cobertura continuam com o cálculo
   original.
4. O challenger deve ter evidência mínima e pelo menos empatar em MAE H1 e
   erro absoluto médio do acumulado **com ambas as referências** quando
   elas diferem. Entre os elegíveis, vence o menor CRPS normalizado ponderado,
   com desempate pelo identificador da combinação. `central_rejections`
   documenta os motivos de exclusão. Quando a decisão é
   `no_qualified_challenger`, `review["challenger"]` é `None` e o
   workflow mantém a combinação vigente.

Os resultados da revisão vêm das origens usadas na própria seleção. A busca
examina substituições individuais em torno da referência, por isso pode perder
interações que só aparecem ao trocar duas entradas. Valide a política nas mesmas
datas-base do benchmark de produção, com uma janela de avaliação separada quando
houver dados. Examine viés, cobertura, CRPS e contagens de origens.

## 5. Aprove quando houver evidência

A aplicação pode enviar um challenger qualificado à decisão registrada em
`app.approve_selection(workflow_id, review_id, analyst=..., rationale=...,
long_horizon_adequate=True)`. Use `long_horizon_adequate=True` depois de o
analista avaliar a evidência dos horizontes 13 a 24. A aprovação exige melhora
de pelo menos 5% no CRPS normalizado ponderado e cobertura de pelo menos 80%
no total para intervalos nominais de 95%, além de observações em cada
horizonte de 13 a 24. Os IDs das previsões já publicadas continuam consultáveis.
Após recarga retroativa, a revisão é exploratória e a aprovação continua bloqueada.

[Protocolo mensal e recarga](sqlite_e_fechamento_mensal.md) ·
[Método de composição probabilística](metodo_composicao_probabilistica.md) ·
[Contratos da API](engine_api.md)
