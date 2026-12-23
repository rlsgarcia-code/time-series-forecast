# Avaliação histórica da emissão e seleção mensal

## Atualizar tudo na chegada de um realizado

Use o mesmo SQLite, ID de workflow e corte inicial. A tabela de `MonthlyData`
inclui o mês novo. O caso base do README mostra a montagem dos dados e da
árvore. A chamada devolve os recibos novos e o relatório.

```python
fechamentos, relatorio = app.sync_and_report(
    workflow_id, arvore, dados,
    monthly_start="2025-01-31",
    calendar_window=("2026-01", "2026-12"),
)
relatorio.to_html("backtest.html")
```

- O fechamento compara o realizado com a previsão H1 salva antes da chegada
  do dado. `recibo["scores"]` traz a diferença entre realizado e média prevista
  em `innovation`, além de `pit`, `z`, `cusum`, `ewma` e `signals`.
  `recibo["publication"]["refit"]` descreve os ajustes e
  `recibo["review_recommended"]` indica revisão da seleção. O reajuste
  padrão de parâmetros é mensal.
- O HTML abre na última emissão válida. Os cortes anteriores combinam as
  emissões salvas e, quando compatíveis, as trajetórias do backtest da
  seleção. Um mês com emissão e trajetórias do backtest mostra a emissão.
  A legenda informa de onde vem o corte e sinaliza se o último fechamento
  ficou sem emissão.
- A seleção mês a mês começa em `monthly_start`. O SQLite reaproveita os
  ajustes por corte e a pontuação incorpora o realizado novo. Com
  `monthly_end`, o intervalo de emissões fica fixo. Por padrão, ele
  avança até o último fechamento. Para atualizar o grafo sem disparar
  a análise mensal, omita `monthly_start`.
- Use `reload_history()` para registrar correções retroativas e rode de
  novo. O modo `as_of` respeita a data de divulgação da correção.
  Use `monthly_history_mode="revised"` para analisar a base revisada.

## Explorar a emissão que já foi salva

Para criar o workflow, passe o último mês fechado como `initial_cutoff` de
`MonthlyData` e chame `sync_workflow`. A seleção ocorre uma vez e a emissão fica
no SQLite. A partir daí, o grafo pode abrir diretamente essa edição.

```python
from time_series_lab import MonthlyWorkflow, open_engine

with open_engine("forecast.sqlite3") as engine:
    app = MonthlyWorkflow(engine, formulas=formulas)
    relatorio = app.evaluate_selected_models(workflow_id, base_date="2026-11-30")
    relatorio.to_html("emissao-novembro.html")
```

Sem intervalo histórico, o HTML abre na emissão arquivada e reaproveita as
trajetórias, os ajustes e as métricas da seleção. Se houver mais de uma emissão
no mesmo mês, `base_date` escolhe a última. Use `forecast_id` para abrir uma
edição específica, ou omita ambos para abrir a previsão vigente.

## Visão 1 — Abrir os cortes já calculados na seleção

O `sync_workflow` com a configuração padrão arquiva os caminhos da
combinação vencedora no SQLite. Para uma política personalizada, passe
`CompositionPolicy(..., store_backtest_paths=True)` ao criar o workflow.
O arquivo guarda as trajetórias conjuntas de cada origem, os realizados
usados na pontuação e as substituições ocorridas nos ajustes daquele corte.

```python
with open_engine("forecast.sqlite3") as engine:
    app = MonthlyWorkflow(engine, formulas=formulas)
    relatorio = app.evaluate_selected_models(
        workflow_id,
        base_date="2026-11-30",
        historical="archived",
        calendar_window=("2026-06", "2026-11"),
    )
    relatorio.to_html("retrospectiva-novembro.html")
    print(relatorio.summary[["output", "mae_cumulative", "mape_cumulative_pct", "n_cumulative"]])
```

- O slider abre em novembro com a previsão emitida. As posições anteriores
  usam as trajetórias da seleção, sem novo ajuste nem simulação. Passe
  `start` e `end` para filtrar as origens salvas.
- Em **Acumulado**, escolha uma janela de calendário. Para jun–nov/26 inteiro,
  o último corte elegível é mai/26. As faixas vêm da soma por trajetória.
  Cada origem mantém os horizontes observados na seleção, a quantidade de
  caminhos de `n_backtest_paths` e os realizados que foram usados nela.
  Origens sem cobertura da janela ficam sem erro para aquele intervalo.
- O painel das origens arquivadas mostra a previsão, a faixa e os realizados.
  Os parâmetros estimados de cada origem não fazem parte desse arquivo.
  A ficha de ajuste da emissão original permanece disponível.
- Emissões antigas ou cujas especificações e revisões diferem do arquivo
  podem exigir reconstrução. `historical="archived"` exige trajetórias
  compatíveis. `historical="refit"` ajusta só as especificações efetivamente
  emitidas, prefixo a prefixo, e usa `n_paths` para simular. O modo padrão
  `"auto"` usa o arquivo quando existe um intervalo histórico solicitado
  e trajetórias compatíveis. Sem intervalo, abre apenas a emissão salva.

As especificações da primeira visão vêm da emissão de referência. Para um
holdout independente, congele as especificações antes do início do período
de avaliação. Para medir o desempenho de escolher novamente em cada mês,
use a Visão 2.

O texto abaixo do slider identifica a visão e a data-base. Em **Backtest →
Visão**, você pode alternar entre **Modelos da data-base** e **Seleção mês a
mês**. Ao gerar o HTML da data-base, o Lab inclui a análise mensal mais recente
salva no mesmo workflow, quando existir. Passe `monthly_analysis_id` para
escolher uma versão específica. Se ainda não houver análise mensal salva, o
seletor mostra a opção indisponível. A troca lê os dados já incluídos no HTML.

## Visão 2 — Seleção antes de cada emissão mensal

Use o mesmo workflow e o mesmo SQLite. Cada corte recomeça a seleção com
seu próprio histórico e emite H1–H24 com os vencedores daquele mês.
O Lab parte das políticas iniciais do workflow. A chamada aceita substituições
de `backtest`, `candidate_policy`, `composition_policy`, `input_policies` e `n_paths`.
Escolha a janela-alvo e até que mês consultar os realizados.

```python
with open_engine("forecast.sqlite3", n_cpus=4) as engine:
    app = MonthlyWorkflow(engine, formulas=formulas)
    analise = app.run_monthly_reselection(
        workflow_id,
        start="2025-01-31",
        end="2025-12-31",
        evaluation_end="2026-12-31",
        calendar_window=("2026-01", "2026-12"),
    )
    analise.to_html("selecao-mensal-2025.html")
    print(analise.analysis_id, analise.computed_cuts, analise.reused_cuts)
    print(analise.summary[["output", "n_cumulative", "mae_cumulative", "mape_cumulative_pct"]])
```

A emissão de jan/2025 contribui com H12–H23 e a de dez/2025 com H1–H12.
No grafo, selecione o total ou outro nó e abra **Acumulado → Comparar
acumulado por corte**. A faixa de cada corte vem da soma por trajetória.
As métricas usam as janelas com os 12 realizados. A tabela `analise.events`
registra o ID do resultado por corte, os modelos selecionados e os efetivamente
usados na emissão, o ID da emissão e possíveis falhas de publicação.

### Disponibilidade e revisões

| Modo | Dados que entram no ajuste |
| --- | --- |
| `history_mode="as_of"` (padrão) | Usa o prefixo do lote inicial e aplica os demais lotes quando já estavam disponíveis no corte. O lote inicial fornece os valores históricos sem a data original de divulgação de cada realizado. |
| `history_mode="revised"` | Usa a versão mais recente de cada realizado até o corte. Uma correção tardia pode alterar a reconstrução. O HTML identifica essa análise como feita sobre a base revisada. |

A hierarquia e as versões das entradas conhecidas respeitam a disponibilidade
em ambos os modos. O calendário precisa cobrir os 24 meses da emissão e as
origens da seleção precisam de vintages. Quando falta um vintage exigido,
o corte registra a lacuna de emissão e a análise segue para o mês seguinte. Para as métricas finais, os dois modos
comparam as previsões com os realizados mais recentes dos meses até
`evaluation_end`. O diário do workflow precisa ter esses realizados registrados.

### Reaproveitar resultados no SQLite

- Cada corte tem uma chave baseada no prefixo, vintages relevantes, hierarquia,
  expressões versionadas, políticas, configuração de simulação e versões do
  motor e dos adaptadores. O corte bem-sucedido guarda os caminhos de entrada e
  saída, IDs, modelos e evidências para renderizar o grafo. O corte com lacuna
  guarda o motivo. Cada resultado é confirmado antes de passar ao próximo corte.
- Repetir a solicitação ou retomar depois de uma interrupção reaproveita os
  cortes já confirmados. Um novo realizado que afeta só a pontuação altera as
  métricas e cria outra versão da análise, sem reajuste. No modo revisado, corrigir
  um mês de treino refaz os cortes cujo prefixo inclui esse mês.
- A versão anterior continua acessível pelo seu ID. O relatório devolve
  `parent_analysis_id`, `computed_cuts` e `reused_cuts`. A troca da janela
  de comparação ou do número de workers reaproveita os mesmos cortes.
- A seleção mensal grava na área de análise do SQLite. O diário e a previsão
  vigente do workflow continuam disponíveis para uso operacional.

Para reabrir uma versão e mudar a janela com as trajetórias salvas:

```python
with open_engine("forecast.sqlite3") as engine:
    app = MonthlyWorkflow(engine, formulas={})
    salvo = app.get_monthly_reselection(
        workflow_id, analise.analysis_id, calendar_window=("2026-03", "2026-12"),
    )
    salvo.to_html("selecao-mensal-2025.html")
```

A chamada pelo ID abre a mesma versão dos realizados usada na análise.
Para pontuar com dados corrigidos, execute novamente `run_monthly_reselection`.
`run_monthly_backtest` continua disponível para o replay das políticas do workflow.

### O que o indicador de atualização mostra

A **Seleção mês a mês** faz uma busca nova e um ajuste completo antes de cada
emissão. Para comparar **reestimação mensal** e **reestimação a cada três meses**
com a especificação vigente, use `run_monthly_backtest(..., include_graph=True)`
com duas `ReplayPolicy` que declarem as respectivas `RefitPolicy`. O texto
abaixo do slider mostra a cadência e a ação registrada no corte. O menu
**Backtest** mostra os gatilhos declarados e a política de revisão.

No replay operacional, o realizado novo atualiza o estado do modelo. O
calendário e, quando habilitados, um desvio persistente no z ou uma revisão
relevante dos dados podem disparar a reestimação de parâmetros. O motor pode
reestimar quando a atualização do estado se mostra inviável. Uma surpresa
isolada sinaliza investigação. A busca por outra especificação segue a
política de revisão de modelos.
