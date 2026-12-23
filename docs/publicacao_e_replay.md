# Publicação mensal, replay e calibração na versão 0.4.0

O realizado do mês pode estar correto mesmo quando a projeção seguinte viola um limite.
O motor grava essa distinção na decisão de publicação. O exemplo usa uma série sintética
com observações negativas e exige média não negativa nos 24 meses. Para executar na raiz,

```sh
uv sync --group dev
uv run python examples/replay_monthly.py
uv run python -m pytest tests/test_publication_replay.py tests/test_statistical_extensions.py
```

[Exemplo completo com duas folhas que compartilham uma entrada](../examples/replay_monthly.py) ·
[Construção da árvore, históricos e calendário conhecido](sqlite_e_fechamento_mensal.md)

## 1. Como fechar o mês

O bloco abaixo é autocontido para execução na raiz do projeto. A função `synthetic()` gera
58 observações mensais no fim do mês em UTC. As 50 primeiras inicializam o motor.
A variável `v` é o dicionário de entradas construído pelo workflow ao avaliar a folha.

```python
from examples.replay_monthly import synthetic
from time_series_lab import (
    AR1Spec, BacktestConfig, CompositionPolicy, EmpiricalLevelSpec, HierarchyNode,
    HierarchyVersion, InputCandidatePolicy, MonthlyWorkflow, PublicationPolicy,
    ReplayPolicy, open_engine,
)

serie = synthetic()
arvore = HierarchyVersion((HierarchyNode("r", None, "leaf", "total", "produto", "1"),))
formulas = {("produto", "1"): lambda v: 2 * v["x"] + 1}
modelos = {"x": InputCandidatePolicy((AR1Spec(), EmpiricalLevelSpec()), support="real")}
limites = {"x": {"mean_min": 0., "finite": True}}
bloquear = PublicationPolicy(inputs=limites, allow_qualified_alternatives=False)
substituir = PublicationPolicy(inputs=limites, outputs={"total": {"mean_min": 0.}},
                               max_candidate_attempts=3)

with open_engine(":memory:") as engine:
    app = MonthlyWorkflow(engine, formulas=formulas)
    inicial = app.start_workflow(
        "demo", arvore, {"x": serie.iloc[:50]}, input_policies=modelos,
        backtest=BacktestConfig(30, horizon=24, seed=11),
        composition_policy=CompositionPolicy(n_backtest_paths=100, coverage_range=None),
        publication_policy=substituir, seed=11, n_paths=500,
    )
    for mes, valor in serie.iloc[50:].items():
        resultado = app.close_month("demo", mes, {"x": valor}, {})
        decisao = resultado["publication"]
        print(mes, decisao["status"], decisao["violations"], decisao["substitutions"])
        if decisao["forecast_id"] is not None:
            emitida = engine.get_composed_forecast(decisao["forecast_id"])
            print(emitida.distributions["total"].mean)
        else:
            print("Sem nova emissão. Última válida", decisao["last_valid_forecast_id"])

    relatorio = app.run_monthly_backtest(
        "demo", start="2025-02-28", end="2025-10-31", output="total",
        cumulative_window=(1, 3),
        policies={"bloqueio": ReplayPolicy(bloquear), "alternativa": ReplayPolicy(substituir)},
    )
    print(relatorio.summary)
    print(relatorio.by_horizon.query("horizon == 1 or kind == 'cumulative'"))
```

`run_monthly_backtest()` executa os fechamentos históricos em uma base isolada e
retorna um `ReplayReport`. `replay()` continua disponível como alias, com os mesmos argumentos.

### A partir de uma tabela de realizados

`MonthlyData` recebe um DataFrame mensal ou um dicionário de `pd.Series`. Cada
coluna é uma entrada da árvore. Declare os nomes das entradas conhecidas em
`known`. As demais colunas serão previstas. O corte inicial inclui o último mês
disponível para a primeira seleção. Os meses seguintes tornam-se fechamentos.
A árvore e as fórmulas continuam declaradas no workflow. Você pode reutilizar o
objeto com qualquer árvore e fórmula que aceite as entradas fornecidas.

Para persistir os dados, abra `open_engine("forecast.sqlite3")`, construa o
`MonthlyWorkflow` com suas fórmulas e chame `app.sync_workflow(workflow_id, arvore, dados)`.
O método cria o workflow ou acrescenta os fechamentos novos ao mesmo ID. Opções
de inicialização valem na criação. Passe o mesmo corte inicial nas atualizações.
O método aponta alterações nos dados anteriores para `reload_history()` e
alterações na árvore para `activate_hierarchy()`.

`app.run_monthly_backtest(workflow_id)` avalia a configuração inicial registrada
em uma base isolada, incluindo o contrato de publicação inicial. Para comparar
outras políticas ou simular revisões de modelos, passe `policies` explicitamente.

Para uma avaliação avulsa, `from time_series_lab import run_monthly_backtest`
permite chamar `run_monthly_backtest(dados, arvore, formulas=formulas)`. A função
usa uma base temporária e, por padrão, seleciona um vencedor por entrada.
Passe `policies` para escolher outras configurações.

```python
from time_series_lab import CompositionPolicy, MonthlyData, ReplayPolicy

# realizados tem uma linha por mês e uma coluna por entrada.
# calendario é um DataFrame com input_name, target, as_of e value.
dados = MonthlyData(
    realizados,
    initial_cutoff="2025-12-31",
    known=("b1", "b2"),
    vintages=calendario,
)
top1 = CompositionPolicy(preselect_top_k=1, max_combinations=1, coverage_range=None)

# app já foi construído com o registro de fórmulas da árvore.
relatorio = app.run_monthly_backtest(
    "duas-folhas", data=dados, hierarchy=arvore,
    policies={"top1": ReplayPolicy(composition_policy=top1)},
)
print(relatorio.by_horizon.query("kind == 'point' and horizon == 1"))
```

Use `known=()` e omita `vintages` quando todas as entradas forem previstas. Aceitam-se
entradas com início tardio, desde que tenham histórico no corte inicial e os dados
sejam contínuos do primeiro ao último valor. Os índices representam fins de mês.
Sem timezone no índice dos realizados, o Lab usa UTC. Os alvos dos vintages usam
o mesmo fuso e `as_of` exige timezone explícito. A tabela de vintages representa
o calendário planejado. Os valores conhecidos na tabela de realizados representam
o que de fato ocorreu.

O Lab entrega cada versão ao primeiro fechamento em que `as_of` já passou ou
coincide com o corte. A seleção interna também respeita `as_of` em cada origem.
Forneça o calendário conhecido em cada corte para os próximos 24 meses.
Para preservar um diário de revisões retroativas, use `reload_history()` e
execute o backtest a partir do workflow registrado.

Para registrar os mesmos dados na base do workflow, use as duas operações abaixo.

```python
app.start_workflow("duas-folhas", arvore, dados, composition_policy=top1)
recibos = app.close_months("duas-folhas", dados)
```

Cada fechamento confirma sua própria transação. Se o lote for interrompido,
um reenvio idêntico reutiliza os recibos das competências já registradas.
O backtest direto usa bases isoladas, inclusive quando já existe um workflow
com o mesmo ID na base da aplicação. Use `ReplayPolicy` para especificar
candidatos, regras de publicação e outras opções da simulação.

### Configurar e consultar a publicação

Para um workflow existente, use `app.set_publication_policy("demo", substituir)` antes
da próxima emissão. Passe `None` para desativar. A alteração preserva as edições anteriores.
`get_publication("demo")` recupera a decisão mais recente, inclusive após reinício ou recarga.
`get_closing("demo", mes)` conserva a decisão original. Uma recarga posterior no mesmo corte
tem recibo próprio, obtido por `get_reload("demo", batch_id)`.

| Estado | Significado e ação da aplicação |
|---|---|
| `published` | A emissão passou nas verificações. Use o novo ID. |
| `published_with_alternative` | A combinação efetiva mudou para este corte. Mostre as substituições e mantenha o modelo aprovado. |
| `not_published` | O motor registrou o fechamento e as causas. O ID do corte é nulo. Exiba a lacuna e a data da última emissão válida, caso exista. |

`start_workflow` e `activate_hierarchy` podem retornar `None` com uma política ativa.
`get_latest_forecast` recupera a última emissão válida, que pode ser mais antiga que o corte.
O próximo fechamento avança a partir da última competência processada. Sem H1 válido,
cada nó recebe `status="missing_h1"`, realizado e PIT e z nulos. Os acumuladores de CUSUM e
EWMA permanecem parados e a sequência de sinais de mesmo sentido é interrompida.
O motor recomenda revisão após duas competências consecutivas com substituição ou uma lacuna.
O fechamento mantém os gatilhos de trimestre e persistência. Reenviar o mesmo lote devolve
o recibo gravado. Erros de dados, calendário, fórmula, concorrência e persistência continuam
abortando a transação. A inicialização ainda exige uma seleção válida e causal.

## 2. O que é verificado

- `InputCandidatePolicy` define modelos, janelas, escala, tratamento do treino e suporte
  das trajetórias. `support="real"` aceita observações e trajetórias negativas.
- `PublicationPolicy` verifica as médias das entradas previstas ou conhecidas e das
  saídas declaradas. `mean_min` e `mean_max` são inclusivos. A média deve ser finita.
  Um único horizonte inválido reprova a edição inteira. O motor preserva as trajetórias,
  sem truncamento, e recalcula a árvore sobre caminhos conjuntos em cada tentativa.
- A esperança marginal antes da reamostragem fica em
  `emitida.metadata["marginal_means"]["x"]` quando a política está ativa. Para uma distribuição
  empírica ela própria é uma média amostral. Compare com
  `emitida.input_paths["x"].mean(axis=0)`. O contrato usa a amostra final. Para uma saída
  não linear, usa a média da expressão avaliada por caminho. Em geral, $E[g(X)]$ difere de
  $g(E[X])$. Uma violação de entrada com `sampling_discrepancy=True` indica que a média
  marginal passava no limite antes da reamostragem.
- Com `balanced=True`, a normal usa pares antitéticos, com uma amostra extra se o número
  for ímpar. Distribuições empíricas usam cópias completas e o resto sem reposição.
  A cópula reordena caminhos inteiros. Ainda pode haver erro amostral na fronteira.
  As sementes das marginais dependem de nome e corte. Reordenar saídas preserva os sorteios.
  Por essa mudança, a mesma semente pode gerar caminhos diferentes dos da versão anterior.
- Para uso direto, `engine.compose(..., publication_policy=substituir)` verifica o horizonte
  solicitado e lança `PublicationError` com `violations` antes de persistir uma emissão inválida.
  A busca de contingência pertence ao workflow mensal.

## 3. Qualificação e auditoria

A versão 0.5.0 acrescenta resolução por entrada, busca orientada por violações e validação de
novas combinações. O [guia do consumidor](validacao_consumidor_05.md) descreve os recibos atuais.

O orçamento inclui a primeira tentativa com a combinação aprovada. A seleção arquiva as
especificações e a evidência em `CompositionRun.search_diagnostics["alternatives"]`.
Entre as combinações elegíveis do mesmo backtest, a política padrão exige pelo menos
4 origens H1 na raiz, cobertura da raiz de 80% ou mais e CRPS normalizado agregado até
1,25 vez o da combinação aprovada. Os parâmetros são `min_origins`, `min_coverage` e
`max_relative_crps`. O motor prioriza mudanças nas entradas afetadas e usa CRPS e ID para desempatar.
Combinações reprovadas pelo objetivo central ficam de fora. Seleções antigas sem essa
evidência e árvores recém-ativadas precisam de nova seleção para dispor de alternativas.

O motor reaproveita ajustes e erros PIT entre tentativas no mesmo corte. Reestima a
dependência quando os modelos efetivos mudam. Se uma alternativa arquivada exigir uma
substituição adicional, o conjunto efetivo precisa passar pela comparação no corte.
A seleção aprovada continua vigente. O custo de contingência cresce com o orçamento.
A política é opcional e a busca inicial continua limitada pela política de composição.

Inspecione `attempts`, `violations`, `input_revisions`, `selection_run_id`, `seed` e
`n_paths` no recibo. `get_backtest_metrics` distingue `approved_combination_id` e
`combination_id` efetivo. O campo `metrics_run_id` identifica a comparação que forneceu as métricas.
Ative `store_backtest_rows=True` na seleção para recuperar também as células históricas.

## 4. Replay de políticas

Cada `ReplayPolicy` reinicia a seleção em SQLite isolado e aplica as cargas na sequência
registrada. Primeiro reconstrói o snapshot inicial. Depois aplica realizados, novos
vintages, recargas e ativações de árvore. A sequência desempata cargas com o mesmo instante
de disponibilidade. Uma revisão recebida em outubro altera o ajuste de outubro e preserva
as previsões e os erros observados até setembro. A avaliação usa o primeiro realizado
de cada mês e a fórmula da emissão. O registro de funções precisa conter as versões usadas.
A janela de competências é inclusiva. As anteriores a `start` aquecem o estado, e um alvo
posterior a `end` fica sem pontuação. A última edição de cada corte determina a comparação.

O replay testa políticas contrafactuais. Forneça explicitamente `publication_policy`.
As opções `backtest`, `candidate_policy`, `composition_policy` e `input_policies`
substituem a configuração inicial. A seleção é refeita mesmo se houve um `selected_run`
externo. Bases antigas sem configuração inicial usam a configuração do workflow e a
árvore identificada pelas emissões. Sem diário inicial, o replay recusa a reconstrução.

Para comparar cadências, use políticas com `review_every=1` e `review_every=3`, contados
em avanços mensais desde o início do diário. Zero desliga a revisão periódica.
`review_on_signal=True` inclui persistência e alertas de publicação. `objective` aceita
`MonthlySelectionObjective` para a revisão. Por padrão a decisão é apenas registrada.
`approve_if_qualified=True` simula no banco isolado a aprovação para a próxima emissão
com as travas da API, inclusive evidência em H13–H24. Após correção retroativa, a revisão
em snapshot revisado continua exploratória. Em produção a aprovação permanece explícita.

| Tabela do relatório | Como interpretar |
|---|---|
| `events`, `reviews` | Lotes e decisões, inclusive monitoramento e aprovações simuladas. |
| `publications` | Uma linha por política e competência, incluindo as lacunas. |
| `summary` | Taxa de publicação, substituições, maior sequência sem emissão, MAE e viés H1 e acumulado, cobertura H13–H24. |
| `cells` | Previsão, realizado, erro, PIT, CRPS e limites brutos e calibrados por par. |
| `by_horizon` | `available` conta realizados, `scored` conta previsões avaliáveis e `n` conta pares comuns a todas as políticas. |

O erro é realizado menos média. O acumulado de $i$ a $j$ usa
$|\sum_{h=i}^j(y_h-\hat y_h)|$ antes da média entre origens. Os quantis são da soma
por trajetória. Uma janela parcial fica sem pontuação. O CRPS empírico usa todas as
distâncias em pares, calculadas por ordenação. O PIT usa a posição média dos empates.
Verifique o tamanho amostral ao interpretar caudas, viés e cobertura. Na ausência de
pares comuns, a métrica é indefinida. A continuidade é medida em todas as competências.

## 5. Calibração de intervalos

`calibrate_intervals` separa política, árvore, saída, horizonte e janela. Em cada corte
usa somente erros anteriores já divulgados. Para os limites brutos de 95%, calcule
$s_i=\max(L_i-y_i,y_i-U_i,0)$. A correção $q$ é o valor de ordem
$\lceil0{,}95(n+1)\rceil$ entre os $n$ escores. A faixa ajustada é $[L-q,U+q]$.
Com menos de `min_calibration=20` pares ou ordem superior a $n$, conserva-se a faixa
original e registra-se `insufficient_history`. `interval_adjustment(lower, upper, actual)`
expõe a mesma regra para usar com o histórico já disponível em produção.

Compare `coverage`, `width`, `calibrated_coverage`, `calibrated_width` e `n_calibrated`.
A correção só alarga intervalos marginais e preserva médias, CRPS, PIT e trajetórias
publicadas. Dependência temporal e mudanças de regime limitam a interpretação da cobertura.
O relatório não garante 95% de cobertura futura.

## 6. Tendência e mistura de modelos

```python
from time_series_lab import (
    EnsembleSpec, InputCandidatePolicy, LocalLinearTrendSpec, MedianSpec,
)

tendencia = LocalLinearTrendSpec(level_variance=.05, slope_variance=.005,
                                observation_variance=1., initial_variance=100.)
mistura = EnsembleSpec((tendencia, MedianSpec(12)), validation_months=6, regularization=.2)
candidatos = {"x": InputCandidatePolicy((tendencia, mistura, MedianSpec(12)))}
```

Passe `input_policies=candidatos` ao inicializar ou revisar. As duas famílias são opcionais.
A tendência linear local estima nível e inclinação por Kalman. No modelo
$y_t=\mu_t+\epsilon_t$, $\mu_t=\mu_{t-1}+\beta_{t-1}+\eta_t$ e
$\beta_t=\beta_{t-1}+\zeta_t$, as três perturbações são gaussianas independentes.
As variâncias são fornecidas na escala de ajuste e a distribuição preditiva conjunta
inclui a incerteza de nível e inclinação. O exemplo usa valores ilustrativos.
O estado inicial usa a primeira observação e inclinação zero.

A mistura sorteia um componente para **cada trajetória completa**. Use `weights=(.6, .4)`
para pesos fixos, omita pesos e janela para pesos iguais, ou informe `validation_months`
para estimá-los nas últimas origens H1 do treino. O peso é proporcional ao inverso do
CRPS somado nessas origens, com piso de $10^{-12}$ no denominador. A regularização mistura
o resultado com pesos uniformes. Todos os componentes devem ser estimáveis. Configure
escala e janela na mistura. Pesos aprendidos exigem ausência de tratamento MAD global
para evitar que o prefixo interno dependa de observações futuras.

Em `engine.diagnose`, confira `scale`, `timestamps`, `observed`, `fitted_values` e
`residuals`. No SQLite o diagnóstico recupera a revisão do ajuste. A mediana usa
sua janela, a tendência STL remove tendência e sazonalidade no diagnóstico do treino
e a mistura usa o trecho comum dos ajustes. Esses resíduos de ajuste têm finalidade
descritiva. A avaliação fora da amostra vem do replay.
