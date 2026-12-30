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
- Quando há uma análise mensal, o painel abre em **Seleção mês a mês** no
  último corte simulado. Para conferir o que foi publicado de fato, escolha
  **Backtest → Visão → Emissões e backtest**. Essa visão dá prioridade à emissão
  salva e identifica as origens do backtest na legenda do slider.
- A seleção mês a mês começa em `monthly_start`. O SQLite reaproveita os
  ajustes por corte e a pontuação incorpora o realizado novo. Com
  `monthly_end`, o intervalo de emissões fica fixo. Por padrão, ele
  avança até o último fechamento. Para atualizar o grafo sem disparar
  a análise mensal, omita `monthly_start`.
- Use `reload_history()` para registrar correções retroativas e rode de
  novo. O modo `as_of` respeita a data de divulgação da correção.
  Use `monthly_history_mode="revised"` para analisar a base revisada.

## Acumulado offline com um corte móvel

Abra **Acumulado** e defina **De** e **Até**. O HTML fixa as datas escolhidas ao
mover o slider e ao trocar de visão. Na seleção mensal, `calendar_window` define o período inicial.
Sem esse parâmetro e com o horizonte padrão, o painel fixa o próximo ano civil
a partir do último corte simulado. Para editar uma janela livre, escolha
**Outro período…**. O HTML calcula o acumulado e as variações offline.

Suponha que o último fechamento seja novembro e que a janela vá de maio a dezembro.

| Corte | Realizado incluído | Previsão usada |
| --- | --- | --- |
| Abril | Nenhum | Maio a dezembro, emitida em abril |
| Junho | Maio e junho | Julho a dezembro, emitida em junho |
| Novembro | Maio a novembro | Dezembro, emitida em novembro |

Os fechamentos posteriores ao corte servem para comparar previsão e realizado.
Com corte em junho, **Δ parcial** compara julho a novembro se esses cinco meses
já fecharam. Ao fechar dezembro, **Δ** compara a janela completa. Se escolher
maio a agosto no corte de novembro, o painel soma apenas os quatro realizados.
As métricas de previsão da janela completa continuam exigindo cortes anteriores
ao primeiro mês da janela nas visões de emissões e de seleção mensal.

**Emissões e backtest** preserva o horizonte de cada origem arquivada. Quando
ele termina antes de **Até**, o painel indica o último mês coberto. Se a análise
mensal incluir esse mesmo corte e cobrir o intervalo, clique em **Ver este corte
na seleção mês a mês**. O painel passa a usar a simulação mensal identificada
na tela. Uma janela com meses faltantes fica sinalizada. O realizado posterior
nunca substitui uma previsão ausente.

Para atualizar um HTML antigo, abra o SQLite com as mesmas fórmulas e exporte
as emissões com a última análise mensal salva.

```python
from time_series_lab import MonthlyWorkflow, open_engine

with open_engine("forecast.sqlite3") as engine:
    app = MonthlyWorkflow(engine, formulas=formulas)
    relatorio = app.evaluate_selected_models(workflow_id, historical="published")
    relatorio.to_html("backtest.html")
```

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

## Visão 2 — Acompanhar o acumulado de 2027 desde janeiro de 2025

O ano-alvo fica fixo enquanto o corte avança. O modo padrão `as_of` seleciona
os modelos de cada mês com o histórico e as versões das entradas disponíveis
naquela data. Essa é uma simulação da decisão mensal. A previsão que a operação
publicou naquele mês pode ter seguido outra política.

Com o workflow já carregado no SQLite, informe o primeiro corte. O último corte
acompanha o último fechamento. Para ver apenas 2025, passe `end="2025-12-31"`.
O intervalo de avaliação pode terminar antes do ano projetado.

```python
with open_engine("forecast.sqlite3", n_cpus=4) as engine:
    app = MonthlyWorkflow(engine, formulas=formulas)
    analise = app.run_monthly_reselection(
        workflow_id,
        start="2025-01-31",
        end="2025-12-31",
        calendar_window=("2027-01", "2027-12"),
    )
    analise.to_html("acumulado-2027.html")
    print(analise.analysis_id, analise.computed_cuts, analise.reused_cuts)
    anual = analise.cells.query("kind == 'cumulative' and output == 'total'")
    print(anual[["cutoff", "first_horizon", "horizon", "mean", "lower", "upper"]])
```

Troque `total` pelo nome da sua saída. Em janeiro de 2025, janeiro de 2027
é H24 e dezembro é H35. Em dezembro de 2025 os mesmos meses são H13 e H24.
O acumulado soma os 12 valores em cada trajetória conjunta. A média e os
quantis de 2,5% e 97,5% dessas somas formam o total e a faixa de 95%.

1. Em **Acumulado de**, escolha **2027**. Mova o slider ou escolha a data exata
   no menu **Backtest**. O ano permanece fixo ao navegar entre cortes e séries.
2. Abra **Comparar cortes** e clique em uma barra para ir ao mês correspondente.
   A variação mensal compara a projeção com a do mês imediatamente anterior
   para o mesmo período totalmente futuro. Uma lacuna interrompe a comparação.
3. Depois que o corte alcançar 2027, o total combina realizado e previsão.
   A pontuação do ano completo exige os 12 realizados e cortes anteriores a 2027.
   Confira em `analise.events` as falhas e as especificações escolhidas e emitidas.

### Horizonte de emissão e horizonte de seleção

A seleção mensal simula **48 meses** por padrão. Use `horizon=24` em
`run_monthly_reselection` ou `monthly_horizon=24` em `sync_and_report` quando
precisar de dois anos. O horizonte aceita inteiros de 1 a 48. A seleção de
candidatos usa o backtest de 24 meses. Projetar H25–H48 amplia o planejamento.
A qualidade desses passos só pode ser medida à medida que chegam realizados.
A emissão operacional mantém o horizonte configurado no início do workflow
(24 por padrão). Para publicar 48 meses também na operação, passe
`issue_horizon=48` ao criar o workflow. Rodar a análise histórica preserva
as publicações existentes.

O SQLite guarda as trajetórias de cada corte. A primeira execução de 48 meses
calcula os cortes que ainda só têm 24. Mudar a janela do acumulado ou abrir
o HTML depois reaproveita as previsões. O HTML inclui as estatísticas necessárias
para consultar as janelas offline. Ele dispensa reajuste, simulação e conexão
com o SQLite ao mover o slider. O tamanho do arquivo cresce com o número
de séries, de cortes e de janelas cobertas.

Para consultar um corte isolado, use a mesma data em `start` e `end`. Para incluir
novos cortes conforme a base avança, use `end=None`. Se o mês selecionado não
tiver toda a janela, o painel sinaliza o período coberto.

### Quando faltam séries ou meses

O cartão **Acumulado** mostra a causa, a série e os meses afetados no corte.
As datas são agrupadas em intervalos consecutivos. Um zero realizado conta como
observação. Se a fórmula é indefinida naquele mês, o painel identifica a saída.
Para um calendário futuro obrigatório, ele informa também as datas que impedem
a emissão, mesmo que fiquem fora do período escolhido.

- **Ver sem as folhas incompletas** soma apenas as folhas da saída selecionada
  que cobrem toda a janela. Se uma entrada faltar em duas fórmulas, saem as
  duas folhas. Cada folha preserva sua fórmula. Grupos intermediários entram
  uma única vez pela soma das folhas.
- **Ver só os meses completos** aparece quando todas as folhas têm lacunas
  e a série selecionada tem algum mês completo. A soma cobre apenas esses meses.
- **Subtotal** mostra a cobertura e as exclusões. O cálculo usa os realizados
  disponíveis até o corte e as médias da própria emissão para os meses futuros.
  Ao mudar de série, corte ou período, marque a opção novamente. A comparação
  de cortes e as métricas continuam usando as janelas completas.
- Se a árvore inteira ficou sem emissão, a janela futura depende de uma nova
  emissão válida. Sem valores utilizáveis o cartão mostra o motivo e mantém o
  acumulado vazio.

Reexporte o HTML para atualizar o painel offline. Para obter as datas de
calendário em análises mensais anteriores, execute a seleção mensal novamente
com os mesmos parâmetros. O motor salva os diagnósticos na nova análise.

### Disponibilidade e revisões

| Modo | Dados que entram no ajuste |
| --- | --- |
| `history_mode="as_of"` (padrão) | Usa o prefixo do lote inicial e aplica os demais lotes quando já estavam disponíveis no corte. O lote inicial fornece os valores históricos sem a data original de divulgação de cada realizado. |
| `history_mode="revised"` | Usa a versão mais recente de cada realizado até o corte. Uma correção tardia pode alterar a reconstrução. O HTML identifica essa análise como feita sobre a base revisada. |

A hierarquia e as versões das entradas conhecidas respeitam a disponibilidade
em ambos os modos. O calendário precisa cobrir todos os meses da emissão e as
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
        workflow_id, analise.analysis_id, calendar_window=("2028-01", "2028-12"),
    )
    salvo.to_html("acumulado-2028.html")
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
