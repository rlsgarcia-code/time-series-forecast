# API do motor de forecasting

Com uma política de publicação ativa, um fechamento pode concluir sem nova emissão.
Consulte `get_publication()` antes de usar a última previsão como atual.
[Contratos, alternativas qualificadas, replay, calibração e novos modelos](publicacao_e_replay.md)

Veja [Como investigar uma execução mensal](investigacao_execucao.md) para integrar
`MonthlyWorkflow.inspect_execution()`, configurar `trace_level`, analisar o `ExecutionReport`
e exportar as evidências de uma emissão ou lacuna.

## 1. Objetivo

`ForecastEngine` é a fachada de aplicação do Time Series Lab. Ela coordena os modelos,
backtesting, seleção, forecasts probabilísticos, simulação, risco e monitoramento sem substituir
as funções matemáticas dos capítulos.

A biblioteca não escolhe banco, serviço HTTP, fila ou agendador. A aplicação fornece uma
implementação de `EngineRepository`, enquanto o motor preserva as regras estatísticas e causais.

## 2. Visão dos contratos

```text
aplicação
   │
   ├── TimeSeries / Observation / políticas
   ▼
ForecastEngine ─── ModelRegistry ─── ModelAdapter
   │                                  │
   │                                  └── distribuição probabilística
   ├── DetectorRegistry
   └── EngineRepository (injetado pela aplicação)
```

As principais propriedades são:

- uma instância gerencia várias séries univariadas isoladas por `series_id`;
- todo forecast referencia a revisão, o cutoff e o modelo que o produziram;
- forecasts usados no monitoramento são preservados antes da chegada do realizado;
- promoção de modelo é explícita, salvo quando uma `PromotionPolicy` autoriza automação;
- efeitos externos, como notificações, ficam a cargo da aplicação consumidora.

## 3. Início rápido

O repositório didático abaixo existe apenas em `examples/`; ele não é um backend de produção.

```python
import pandas as pd

from examples.memory_repository import MemoryRepository
from time_series_lab import (
    AR1Spec,
    BacktestConfig,
    ForecastEngine,
    LocalLevelSpec,
    PromotionPolicy,
    SelectionPolicy,
    ThresholdRisk,
    TimeSeries,
)

repository = MemoryRepository()
engine = ForecastEngine(repository=repository)

history = pd.Series(
    values,
    index=pd.date_range("2025-01-01", periods=len(values), freq="D", tz="UTC"),
)
engine.register_series(TimeSeries.from_pandas("demanda", history))

training = engine.run_training_cycle(
    "demanda",
    [AR1Spec(), LocalLevelSpec()],
    BacktestConfig(initial_train_size=100, horizon=6, step=5),
    selection=SelectionPolicy(primary_metric="crps"),
    promotion=PromotionPolicy(automatic=True),
)

forecast = engine.forecast("demanda", horizon=12)
simulation = engine.simulate("demanda", horizon=12, n_paths=10_000, seed=7)
risk = engine.assess_risk(simulation, ThresholdRisk(limit=5.0))
```

## 4. Métodos de `ForecastEngine`

| Grupo | Métodos | Resultado |
|---|---|---|
| Dados | `register_series`, `append_history`, `get_series`, `list_series` | série validada e versionada |
| Diagnóstico | `characterize`, `propose_candidates`, `diagnose`, `plot_characterization`, `plot_residuals`, `detect_changes` | perfil, plano explicável, resíduos, figuras e change-points |
| Modelagem | `fit`, `backtest`, `select`, `promote`, `run_training_cycle` | modelo, relatório, decisão e promoção auditáveis |
| Forecast | `forecast`, `get_forecast` | distribuição preditiva preservada |
| Composição | `variable`, `transform`, `backtest_expression`, `compose`, `get_composition_run`, `get_composed_forecast` | grafo, seleção derivada e árvore probabilística coerente |
| Backtest por saída | `get_backtest_metrics`, `get_backtest_rows` | métricas e células arquivadas da combinação selecionada para uma folha, grupo ou total |
| Atribuição | `explain_projection`, `explain_projection_error` | impacto de cada entrada na média projetada e no erro assinado de uma saída em um período |
| Simulação e risco | `simulate`, `assess_risk` | trajetórias conjuntas e probabilidades de evento |
| Monitoramento | `start_monitoring`, `process_observation` | surpresa, CUSUM, EWMA, alerta e próximo forecast |
| Consulta | `get_champion`, `get_model_run`, `get_status`, `list_events`, `list_alerts` | estado operacional sem mutação |

Os atributos `config`, `repository`, `models`, `detectors` e `capabilities` são públicos para
inspeção. Registries podem receber adaptadores adicionais antes de construir o motor.

### Métricas de backtest da combinação selecionada

`ForecastEngine.get_backtest_metrics(forecast, output=...)` recebe um
`ComposedForecast` ou seu ID e recupera as métricas da combinação escolhida para
o `output_name` indicado. A consulta lê a seleção arquivada da edição, sem
executar um backtest novo.

```python
resultado = engine.get_backtest_metrics(previsao, output="y")
if resultado["metrics"] is not None:
    folha = resultado["metrics"]
    print(folha["mae"], folha["rmse"], folha["crps"], folha["coverage"])
    print(folha["by_horizon"][1])
else:
    print(resultado["reason"])
```

- `metrics` inclui MAE, RMSE, CRPS, CRPS normalizado, cobertura, largura média do
  intervalo e escala. `by_horizon[h]` inclui CRPS, CRPS normalizado, cobertura
  e `n`, o número de avaliações naquele horizonte. Quando `n=0`, só a
  contagem está disponível.
- `selection_run_id` identifica a seleção arquivada. `composition_run_id`
  identifica o ajuste usado na emissão. O retorno também inclui `forecast_id`
  e `combination_id` para auditoria. Em seleções recentes, `effective_families`
  informa por entrada quantas origens usaram cada família durante a avaliação.
- Quando a edição carece de métricas arquivadas para a combinação ou para a
  expressão da saída, o método retorna `metrics=None`, com
  `reason="no_archived_scores"` ou `"output_not_scored"`. Um nome que não
  pertence à previsão gera `ValidationError`.

Para uma folha como `y = a * b * c + d`, os números avaliam a distribuição de
`y`. Para inspecionar os ajustes das entradas previstas, consulte
`previsao.selected_model_runs` e use `engine.get_model_run()`.
[Consulta pelo workflow mensal](sqlite_e_fechamento_mensal.md#consultar-o-backtest-da-seleção-por-folha)

Habilite `CompositionPolicy(store_backtest_rows=True)` no backtest para arquivar
realizado, média, limites, erro assinado e CRPS por origem, saída e horizonte.
`get_backtest_rows(composition_ref, output="y")` devolve um DataFrame. Use
`cumulative=True` para os acumulados, calculados ao somar cada trajetória desde
o primeiro alvo até o horizonte, antes de calcular os quantis. Rodadas antigas
e execuções sem esse armazenamento devolvem um DataFrame vazio. O arquivamento
é opcional porque o número de células cresce com saídas, origens e combinações.

Para avaliar um período separado, primeiro selecione as especificações em uma
amostra encerrada antes do teste. Em seguida, use
`backtest_expression(..., fixed_specs=selecao.selected_specs, evaluation_start=primeiro_alvo)`.
O motor reajusta essas especificações com a história disponível em cada corte,
estima a dependência com erros já observados e pontua a partir de `primeiro_alvo`.
A avaliação fixa independe do guardrail de seleção e não promove modelos.
[Reprodução sintética e resultados](validacao_motor_forecasting.md)

### Impacto das entradas em uma projeção

`ForecastEngine.explain_projection()` atribui a diferença entre a média publicada de uma
saída e uma referência aos insumos da sua expressão. Use o objeto da previsão ou seu ID,
e forneça a expressão usada para publicar a saída. `period` aceita um horizonte a partir de
1 ou a data exata de um alvo, por exemplo `"2024-10-31"` em uma previsão mensal.

```python
# outputs é o mapa de expressões que a aplicação passou a engine.compose().
impacto = engine.explain_projection(
    forecast_id, outputs["total"], output="total", period=1,
    baseline={"a": 10.0, "b": 1.17, "c": 4.0, "d": 2.0},
)
print(impacto.baseline_mean, impacto.forecast_mean)
print(impacto.contributions)
print(impacto.reconciliation_error)  # próximo de zero
```

Os valores de referência podem vir do último realizado, de um orçamento ou de outro
cenário de comparação escolhido pela aplicação. Uma contribuição positiva eleva a média
em relação à referência, e uma negativa a reduz. Os valores têm a unidade da saída.
Uma variável compartilhada entre folhas aparece uma vez no resultado do agregado.
Constantes da expressão permanecem fixas. Séries conhecidas podem contribuir quando o
valor futuro difere da referência.

Para o alvo $t$, o motor calcula o valor de cada subconjunto $S$ de entradas usando
as trajetórias da edição publicada. Na coluna $t$, as entradas de $S$ recebem seus
valores publicados em cada caminho e as demais recebem sua referência $b_i$. Os
valores dos outros períodos ficam fixos como publicados. Para $M$ caminhos e fórmula
$g_t$ que avalia a saída no alvo, o valor de $S$ é

$$
v(S)=\frac{1}{M}\sum_{m=1}^M g_t(X^{(m)}_{S,t},b_{-S};\ X^{(m)}_{\cdot,\ne t}).
$$

Os valores de Shapley fazem a média do efeito marginal $v(S\cup\{i\})-v(S)$ em todas
as ordens de inclusão. Assim, o impacto de uma interação como `a * b` é distribuído
entre as entradas. O alinhamento dos caminhos preserva a dependência entre as
variáveis que recebem valores publicados em cada avaliação. Em particular, a média
do produto no forecast inclui sua covariância. Esses valores descrevem a composição
do motor sob a referência escolhida. Uma interpretação causal exigiria hipóteses
adicionais sobre o sistema de negócio.
[Shapley (1953)](https://doi.org/10.1515/9781400881970-018) · [Janzing et al. (2020)](https://proceedings.mlr.press/v108/janzing20a.html)

O cálculo é exato até oito entradas que mudam em relação à referência. Acima disso,
usa permutações amostradas, com `n_permutations=128` por padrão e `seed` para reprodução.
Em ambos os casos a soma das contribuições reconcilia a diferença das médias, dentro
da precisão numérica. A atribuição atual explica a média da saída. O resultado inclui
o método, os valores de referência, o alvo, o ID da publicação e a quantidade de caminhos.

O SQLite guarda os valores simulados das entradas junto da previsão, para que a explicação
possa ser calculada após a reabertura do banco. O código das fórmulas fica na aplicação.
Previsões anteriores ao recurso continuam consultáveis. Para atribuição, use uma nova
publicação que contenha as trajetórias de entrada.

### Impacto no erro de projeção

Com os realizados das entradas no alvo, `ForecastEngine.explain_projection_error()`
usa a mesma previsão publicada e substitui, para cada subconjunto $S$, as trajetórias
das entradas de $S$ pelos respectivos realizados na coluna do alvo. Os caminhos das
demais entradas ficam conforme publicados. As contribuições Shapley distribuem a
diferença entre a média após substituir todas as entradas e a média originalmente
publicada.

```python
erro = engine.explain_projection_error(
    forecast_id, outputs["total"], output="total", period=1,
    actuals={"a": 10.2, "b": 1.18, "c": 3.7, "d": 2.1},
)
print(erro.error, erro.contributions, erro.context_gap)
```

Para ilustrar, suponha `Y = A * B` com média projetada de 13 e realizado de 8.
Se substituir só `A` elevar a média para 16 e substituir só `B` reduzir para 6,
o impacto de `A` é $((16-13)+(8-6))/2=+2{,}5$. O impacto de `B` é
$((6-13)+(8-16))/2=-7{,}5$. A soma, $-5$, é o erro assinado.

Por padrão o motor calcula o realizado com a fórmula aplicada às entradas
realizadas em uma matriz de um período. Passe `actual` se a aplicação já tiver um
valor realizado da saída. Para uma fórmula dependente de outros períodos, a média
com todas as entradas do alvo substituídas pode divergir desse realizado. A
identidade reportada é `error = sum(contributions.values()) + context_gap`.
`reconciliation_error` mede o resíduo numérico da identidade.
[Atribuição no fechamento e consulta por data-base](sqlite_e_fechamento_mensal.md#explicar-o-erro-no-fechamento-e-a-partir-de-uma-data-base)

## 5. Dados e tempo

`TimeSeries` exige:

- timestamps crescentes, únicos, regulares e com timezone;
- valores finitos;
- uma frequência pandas explícita ou inferível;
- `series_id` não vazio.

`Observation` acrescenta `observation_id`, usado para retries idempotentes. Repetir o mesmo ID e
conteúdo devolve o `CycleResult` anterior; reutilizar o ID com outro valor gera
`RepositoryConflictError`.

Observações atrasadas, duplicadas ou fora da frequência são rejeitadas. Uma correção histórica
deve gerar nova revisão da série e novo ajuste, em vez de reescrever silenciosamente a evidência.

## 6. Modelos e distribuições

### 6.1 Caracterização antes da escolha

`characterize()` devolve os números e também os vetores usados nas visualizações:

```python
profile = engine.characterize("demanda", max_lag=24)

profile.summary                 # média, escala, assimetria, curtose e tendência
profile.values                  # série original
profile.trend                   # tendência linear descritiva
profile.detrended               # série menos a tendência
profile.differences             # primeira diferença
profile.acf, profile.pacf       # nível
profile.differenced_acf         # primeira diferença
profile.squared_acf             # memória na magnitude/volatilidade
profile.adf_pvalue              # H0: raiz unitária
profile.kpss_pvalue             # H0: estacionariedade em torno de tendência
profile.arch_lm_pvalue          # heterocedasticidade condicional
profile.evidence                # leituras textuais com as famílias favorecidas
profile.suggested_models        # candidatos, não uma seleção automática

dataframe = profile.to_frame()
figure = engine.plot_characterization("demanda")
figure.savefig("caracterizacao.png", dpi=150)
```

ADF e KPSS são usados em conjunto porque possuem hipóteses nulas diferentes. ACF/PACF sugerem
ordens candidatas, mas não substituem backtest. O sinal de quebra estrutural é uma evidência para
investigação, não uma prova de regime oculto.

### 6.2 Política explicável de candidatos

```python
from time_series_lab import CandidatePolicy

policy = CandidatePolicy(
    differencing="auto",
    garch="auto",
    markov_switching="auto",
    max_ar_order=2,
    max_ma_order=2,
    max_total_order=3,
    max_candidates=12,
)
plan = engine.propose_candidates(
    "demanda",
    policy=policy,
    profile=profile,       # evita caracterizar novamente
    series_kind="level",  # ou "returns"
)
```

`CandidatePlan.candidates` alimenta diretamente `backtest()`. `plan_id` identifica de forma
determinística a política, evidências e decisões. `decisions` e `to_frame()` registram
também as exclusões, com a regra, o motivo e os valores observados. `explain()` oferece a mesma
trilha em texto. A política:

- mantém baselines simples para verificar se complexidade realmente ajuda;
- calcula a faixa aproximada de significância da ACF/PACF e limita `(p,q)`;
- classifica ADF/KPSS como `stationary`, `nonstationary` ou `ambiguous`;
- em `differencing="auto"`, abre `d=1` nos dois últimos casos;
- condiciona GARCH a retornos, ARCH-LM e amostra mínima no modo automático;
- condiciona Markov switching ao sinal de quebra e a pelo menos 36 observações — seis por cada
  parâmetro livre do modelo de dois regimes; abaixo de 80, marca a hipótese como exploratória;
- aplica `max_candidates` para controlar sobreajuste da seleção.

Os modos `always` e `compare` forçam hipóteses para comparação, mas não as promovem. A escolha
continua em `select()` depois do backtest.

### 6.3 Resíduos depois do ajuste

Após ajustar ou promover um modelo:

```python
run = engine.fit("demanda", ARIMASpec(order=(1, 1, 1)))
diagnostics = engine.diagnose("demanda", model_ref=run.model_run_id)

diagnostics.observed
diagnostics.fitted_values
diagnostics.residuals
diagnostics.standardized_residuals
diagnostics.conditional_variance
diagnostics.acf
diagnostics.pacf
diagnostics.squared_acf
diagnostics.qq_theoretical, diagnostics.qq_sample
diagnostics.tests
diagnostics.interpretation

residual_frame = diagnostics.to_frame()
figure = engine.plot_residuals("demanda", model_ref=run.model_run_id)
```

Os resíduos respeitam cada família:

- AR/ARIMA: erro observado menos valor ajustado;
- Kalman: inovação um passo à frente e sua variância preditiva;
- GARCH: retorno centrado padronizado pela volatilidade condicional;
- Markov switching: erro frente à média preditiva da mistura, incluindo incerteza entre regimes.

`tests` inclui Ljung–Box dos resíduos, Ljung–Box dos quadrados, Jarque–Bera e ARCH-LM. A escolha
deve buscar resíduos sem autocorrelação remanescente e avaliar separadamente distribuição e
volatilidade. Um p-valor baixo não determina sozinho qual modelo vencerá; essa decisão continua no
backtest fora da amostra.

### 6.4 Famílias disponíveis

Especificações concretas incluídas:

- `AR1Spec` — formulação analítica transparente;
- `ARIMASpec(order=(p,d,q))` — inclui AR, MA, ARMA e ARIMA;
- `LocalLevelSpec` — nível local com filtro de Kalman;
- `GARCH11Spec` — volatilidade condicional para retornos;
- `TwoRegimeGaussianSpec` — mistura gaussiana e cadeia de Markov com dois regimes.

Todo adaptador produz um `PredictiveDistribution` com:

```python
distribution.mean
distribution.variance
distribution.quantile([0.025, 0.5, 0.975])
distribution.cdf(values)
distribution.sample(n_paths=10_000, seed=7)
```

As implementações são `GaussianDistribution`, `GaussianMixtureDistribution` e
`EmpiricalDistribution`. `sample()` devolve matriz `(n_paths, horizon)` e conserva a dependência
temporal usada no risco de trajetória.

As equações e os sorteios de cada adaptador estão no
[guia de simulação por modelo](simulacao_modelos.md).

## 7. Backtest, seleção e promoção

O [guia de seleção mensal configurável](selecao_mensal_configuravel.md) mostra
como usar `InputCandidatePolicy` e `MonthlySelectionObjective` no grafo composto
e no workflow SQLite.

`backtest()` usa rolling-origin. Cada candidato recebe exatamente o histórico anterior à origem;
as métricas são calculadas por horizonte e de forma agregada:

- MAE e RMSE;
- cobertura e largura de intervalo;
- CRPS amostral, que funciona também para misturas e distribuições empíricas.

`select()` aplica `SelectionPolicy`, ajusta o vencedor no histórico atual e devolve uma
`SelectionDecision`. Esse resultado ainda não altera o alias operacional. `promote()` é a única
operação que troca `champion` explicitamente.

`run_training_cycle()` reúne essas etapas. `PromotionPolicy(automatic=False)` é o padrão.

## 8. Composição probabilística e hierárquica

`variable()` cria folhas com modos `forecast`, `known`, `constant` ou `scenario`. Operadores
aritméticos produzem novos `ForecastVariable`; `transform()` registra uma função privada por nome e
versão sem serializar seu código.

`backtest_expression()` executa duas etapas: reduz candidatos por entrada e avalia combinações
limitadas pelo CRPS normalizado das saídas. Séries `known` variáveis no tempo exigem vintages com
colunas `as_of`, `target`, `value`. Sem vintages, somente uma análise explicitamente não causal é
permitida, e ela não pode ser promovida. Entradas `scenario` seguem a mesma regra: usam a chave
`observed` no backtest não causal e uma chave escolhida em `compose(scenario=...)`.

`compose()` exige um `CompositionRun` congelado, confere hashes e revisões, coordena os caminhos
por uma cópula de erros PIT sincronizados e devolve `ComposedForecast`. Cada saída é uma
`EmpiricalDistribution`, portanto pode ser passada diretamente a `assess_risk()`.

Papéis das políticas, fases exatas de `backtest_expression()`, estimação causal da dependência e
conteúdo de `CompositionRun` estão detalhados em
[`composition_mechanics.md`](composition_mechanics.md).
A fundamentação estatística, suas hipóteses e limitações estão em
[`metodo_composicao_probabilistica.md`](metodo_composicao_probabilistica.md).

```python
run = engine.backtest_expression(
    {"leaf": leaf, "total": total},
    backtest=BacktestConfig(initial_train_size=40, horizon=1, step=4),
    policy=CompositionPolicy(preselect_top_k=2, max_combinations=32),
    promote_as="composition-champion",
)
result = engine.compose(
    {"leaf": leaf, "total": total},
    model_ref="composition-champion",
    horizon=12,
    n_paths=5_000,
)
```

O hash identifica a estrutura em memória, mas o payload persistido contém somente hashes,
linhagem, revisões, modelos e métricas. Alterar uma função privada exige alterar sua versão.
O Notebook 16 fornece o ciclo didático para
`dict[str, dict[str, ForecastVariable]]`: as séries primitivas recebem modelos, expressões privadas
formam as folhas e as somas constroem grupos e total com coerência caminho a caminho.

### Fator comum para entradas correlacionadas

Declare os nomes das entradas mensais em modo `forecast` com
`CompositionPolicy(common_factor=CommonFactorPolicy(inputs=("a", "b")))`.
Passe essa política a `engine.backtest_expression(..., policy=...)` ou a
`workflow.start_workflow(..., composition_policy=...)`. O backtest ajusta o fator
em cada origem, seleciona os modelos da parte própria e entrega um `CompositionRun`.
Use `engine.compose(..., model_ref=run)` para simular os níveis e avaliar o grafo.
O extrator pode ser PCA, mediana ou análise fatorial linear de um fator.
`factor_forecast="engine"` seleciona o modelo temporal por CRPS H1 em origens internas.
A [API de recuperação e ajuste do fator](ajuste_fator_comum.md) descreve
`PublicationPolicy.allow_factor_level_fallback`, `CommonFactorPolicy.log_inputs`,
`level_inputs` e `search=FactorSearchPolicy(...)`.
A [seleção conjunta](selecao_conjunta.md) é opcional em
`CompositionPolicy(joint_search=JointSearchPolicy(objective=...))`. Em
`engine.backtest_expression`, passe também `publication_policy` e
`publication_sample=(n_paths, seed)` para verificar o contrato no corte atual.
`workflow.run_monthly_backtest(..., reference="local", budgets=orcamentos)` recebe a chave de uma
política de comparação e um DataFrame opcional de orçamentos por folha e versão.
Passe `data=MonthlyData(...)` e `hierarchy=arvore` para avaliar diretamente um
conjunto de séries e seu calendário de disponibilidade. O mesmo objeto pode ser
passado como terceiro argumento de `start_workflow()` e a `close_months()`.
[Carregamento direto e registro mensal](publicacao_e_replay.md#a-partir-de-uma-tabela-de-realizados).
`ReplayReport` expõe `input_levels`, `input_comparison`, `factor_performance`,
`factor_contributions` e `economic_comparison`.
[Exemplo de integração e interpretação](fator_comum.md#replay-para-a-aplicação-consumidora)

[Parâmetros, diagnóstico da emissão e comparação em replay](fator_comum.md)

## 9. Monitoramento causal

`start_monitoring()` preserva o forecast inicial. Depois, cada `process_observation()` executa:

1. localiza o forecast emitido antes do timestamp observado;
2. calcula o PIT e o transforma para a escala normal;
3. atualiza anomalia pontual, CUSUM e EWMA;
4. registra evento e anexa a observação à série;
5. refaz o ajuste do mesmo modelo, se a política assim determinar;
6. emite o forecast do próximo ciclo.

Para uma distribuição Normal, a transformação PIT equivale ao resíduo padronizado. Para Markov
switching ela usa a CDF da mistura completa. Se não existir forecast pendente, a observação é
registrada como `observation_unscored` e não alimenta os detectores.

Alertas e recomendações de retreino são eventos. O motor não envia e-mail, webhook ou comando de
intervenção.

O ciclo de um mês novo e a interpretação dos sinais estão no
[Notebook 17](../notebooks/17_novos_dados_desvios.ipynb) e em
[`taxonomia_desvios_forecast.md`](taxonomia_desvios_forecast.md).

O [protocolo de fechamento mensal](protocolo_forecast_mensal.md) mostra como implementar a
pontuação, o reajuste e a revisão de modelos para uma composição com horizonte de 24 meses.

## 10. Contrato de persistência

`EngineRepository` define operações para:

- séries e controle otimista de `revision`;
- snapshots de modelos e aliases;
- forecasts e marcação dos alvos avaliados;
- sessões/checkpoints de monitoramento;
- eventos e resultados idempotentes de ciclo;
- execuções, aliases e forecasts de composição sem a árvore da fórmula privada.

`SQLiteRepository` implementa esse contrato, com revisões consultáveis, forecast por alvo,
transações e backup consistente. Abra-o com `open_engine("forecast.sqlite3")` ou injete
um repositório próprio em `ForecastEngine(repository=...)`. Snapshots armazenam estrutura
versionada e arrays numéricos sem pickle.

`MonthlyWorkflow` usa SQLite para coordenar o fechamento composto em uma transação.
A aplicação fornece os históricos, a árvore de negócio e as funções Python das folhas.
O serviço publica a previsão, pontua os realizados, restaura os detectores e registra a
revisão e a aprovação de modelos. [Guia de integração](sqlite_e_fechamento_mensal.md)

## 11. Extensão

Um novo modelo implementa `ModelAdapter` e declara `ModelCapabilities`. O adaptador deve ajustar
uma `TimeSeries`, produzir estado seguro, reconstruir uma distribuição e simular trajetórias.
Depois ele é registrado em `ModelRegistry`.

As APIs funcionais dos notebooks permanecem disponíveis. A fachada é uma camada de coordenação,
não uma substituição das formulações matemáticas usadas para estudo e validação.
