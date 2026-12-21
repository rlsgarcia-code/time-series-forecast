# Recuperação de publicações e validação pelo consumidor na 0.5.0

A aplicação fornece o histórico, o calendário conhecido com vintages, a árvore e as funções
das folhas. Os contratos de média são declarados em `PublicationPolicy`. A política se aplica
a todos os 24 meses da emissão. Um limite sobre a média admite observações e trajetórias
negativas quando o suporte da entrada é `real`. O
[guia de publicação](publicacao_e_replay.md) mostra a montagem de um workflow executável.

## Atualizar e fechar uma competência

Instale a versão 0.5.0 no ambiente da aplicação e faça uma cópia do SQLite para o primeiro
replay. A versão 0.5.0 usa o esquema SQLite 4. A evolução de
[configurações de modelos](override_modelos.md) migra para o esquema 5. Os recibos antigos continuam acessíveis e conservam
os campos que existiam na versão que os gerou. Congele a versão do pacote, as fórmulas,
as políticas, as sementes e os parâmetros antes de comparar.

Neste bloco, `workflow` é o `MonthlyWorkflow` aberto com as fórmulas da aplicação.
`workflow_id` identifica um workflow existente. `limites_entradas` e `limites_saidas` são
mapas das chaves declaradas pela aplicação para os limites de cada variável ou saída.
`mes`, `realizados`, `realizados_conhecidos` e `vintages_novos` vêm do fechamento
seguinte no banco de origem.

```python
from time_series_lab import PublicationPolicy

politica = PublicationPolicy(
    inputs=limites_entradas,
    outputs=limites_saidas,
    max_candidate_attempts=3,
    max_local_candidates=2,
)

workflow.set_publication_policy(workflow_id, politica)
recibo = workflow.close_month(
    workflow_id, mes, realizados, realizados_conhecidos,
    vintages=vintages_novos,
)
decisao = recibo["publication"]
if decisao["forecast_id"] is not None:
    forecast = workflow.engine.get_composed_forecast(decisao["forecast_id"])
    assert len(forecast.targets) == 24
else:
    print(decisao["cutoff"], decisao["failure"], decisao["attempts"])
```

Para um workflow novo, passe `publication_policy=politica` a `start_workflow()`.
Para uma recarga, leia o mesmo campo `publication` do recibo de `reload_history()`.
O ajuste operacional usa apenas os dados do corte e tem três etapas.

1. Para cada entrada, tenta o modelo aprovado. Quando o ajuste ou a previsão marginal
   de 24 meses perde elegibilidade, tenta as especificações declaradas da entrada e
   um baseline operacional disponível. O baseline segue a lógica existente para séries
   constantes e empíricas e respeita o suporte preditivo. Essa resolução acontece
   dentro da tentativa, inclusive com alternativas de publicação desabilitadas.
2. Verifica o contrato sobre a média das trajetórias efetivas e registra a média marginal
   quando existe. Se a distribuição passar no limite marginal e a amostra final violá-lo,
   o recibo marca `sampling_discrepancy`. As sementes são fixas em cada corte e
   `balanced=True` reduz o erro de integração nos casos suportados. A amostra final
   determina a admissibilidade. Configurar mais trajetórias pode reduzir discrepâncias,
   sem garantir que uma média na fronteira passe.
3. Se a emissão falhar, prioriza alternativas arquivadas que mudam as entradas relevantes,
   preservando as demais quando possível. Para uma saída derivada, busca nas entradas
   previstas usadas pelo nó. Quando habilitado, `max_local_candidates` permite testar
   novas combinações nas entradas afetadas quando as arquivadas se esgotarem. O padrão é
   zero. O limite local cabe dentro de `max_candidate_attempts`, que inclui a primeira
   tentativa. Combinações novas ou alteradas pelo reajuste são comparadas ao primeiro
   conjunto operacional nas mesmas origens de backtest. Aplicam-se a cobertura na raiz,
   o mínimo de origens em H1 e o limite de CRPS relativo da política. Os ajustes por entrada
   e os registros PIT são reaproveitados entre tentativas no corte. Mudanças na combinação
   efetiva reestimam a dependência, que pode ter pouca evidência em séries curtas.

Uma substituição por inelegibilidade pode ter pouca evidência comparável após a transição.
O recibo identifica esse caso como `eligibility_fallback`. A recuperação nunca equivale a
uma promoção. O resultado `published_with_alternative` indica uma emissão válida com
especificação diferente da aprovada. Use `substitutions[].cause`, o
`selection_run_id`, os IDs das combinações planejada e efetiva e, quando houver,
`current_qualification` para auditar a decisão. `get_backtest_metrics()` informa o
`metrics_run_id` de onde vêm as métricas. Uma recuperação pode apresentar
`no_archived_scores` quando não houve comparação arquivada daquela combinação.

Em `not_published`, o fechamento foi gravado. O campo `failure` identifica falta de
alternativa qualificada, ausência de candidato aplicável ou limite de tentativas.
Os campos `attempts[].status`, `rejections` e `violations` mostram a causa por tentativa,
entrada, horizonte e limite. Erros de dados, calendário, fórmula e persistência abortam
a operação. `last_valid_forecast_id` é uma referência de auditoria. Use o
`forecast_id` do corte para contar uma nova emissão. Para comparar edições no mesmo corte,
consulte também `get_closing()` e `get_reload()`.

## Repetir as 22 competências

Execute a versão anterior e a 0.5.0 sobre os mesmos lotes, com a mesma árvore, as mesmas
datas-base e os mesmos vintages. Use `ec4e970` para a versão anterior do Lab,
`d1955c0` para reproduzir o incidente da 0.4.0 e uma exportação independente para
comparar com o legado. Um replay na 0.5.0 com a busca de alternativas desligada continua
a resolver inelegibilidade. Para medir a regressão da 0.4.0, execute aquele pacote.

Com o diário disponível, a API abaixo simula políticas isoladas a partir do primeiro
snapshot. Ela usa o primeiro realizado registrado por competência para avaliar a emissão.
Com dados reconstruídos, identifique o exercício como replay retrospectivo do snapshot
revisado. Preserve a informação que efetivamente tem data de divulgação e documente
onde o diário histórico original é incompleto.

```python
from dataclasses import replace
from time_series_lab import ReplayPolicy

relatorio = workflow.replay(
    workflow_id,
    start="2025-01-31",
    end="2026-10-31",
    fiscal_year_end_month=12,
    policies={
        "sem_busca": ReplayPolicy(replace(politica, allow_qualified_alternatives=False)),
        "recuperacao": ReplayPolicy(politica),
    },
)

lacunas = relatorio.publications.loc[
    relatorio.publications.forecast_id.isna(), ["policy", "cutoff", "failure", "attempts"]
]
assert relatorio.publications.groupby("policy").size().eq(22).all()
por_no = relatorio.cells.query("kind == 'point'").groupby("policy").forecast_id.agg(["size", "count"])
print(por_no, lacunas)
print(relatorio.by_publication_status)
```

O denominador esperado é de 41.712 células por política para uma árvore constante de
79 nós. Conte como recuperação uma nova emissão válida com 24 meses para todos os nós
do corte. Inspecione março de 2025, março de 2026 e abril de 2026 separadamente. Liste
cada lacuna com a causa, as entradas afetadas e os horizontes das violações. Compare
continuidade sobre todas as competências, inclusive onde não existe realizado futuro.

Com `fiscal_year_end_month=12`, o acumulado é a soma prevista do próximo mês até
dezembro. Em dezembro a janela restante é vazia. Os intervalos usam a soma de cada
trajetória. O MAE compara os totais em janelas inteiras, o que equivale a somar
os desvios assinados antes de aplicar o valor absoluto. As versões revisadas de
realizados que a aplicação precise usar como gabarito devem ser uniformes entre versões.
A API de replay usa os primeiros realizados disponíveis no diário. Se o exercício incluir
um trecho já realizado, a aplicação pode acrescentar o mesmo valor conhecido no corte a
ambas as projeções e ao realizado de referência.

Use `evaluation_end` com a data do último realizado disponível no diário quando for
posterior a `end`. Esse parâmetro acrescenta observações apenas à avaliação. H24 pode
ficar sem observações, mesmo com 22 emissões válidas.

## Comparar precisão e calibração

1. Em `relatorio.cells`, compare MAE e viés em H1 e no acumulado completo. Use
   `publication_status` para identificar emissões recuperadas. Para o legado ou
   outra versão, entregue a `relatorio.compare_reference(referencia)` um DataFrame
   com `cutoff`, `target`, `output`, `kind`, `first_horizon`, `horizon` e `mean`.
   Use datas no mesmo fuso e chaves de nós iguais. Para linhas `cumulative`, `mean`
   é a soma da janela inteira dessa referência. Filtre `paired` para calcular
   `error.abs().mean()` e `reference_error.abs().mean()` nos mesmos pares. Informe
   o número de pares com cada resultado.
2. Use `by_horizon` para comparar cobertura, largura, CRPS e PIT. `n` é o número de
   pares comuns às políticas e `covered` conta acertos nesse subconjunto. `issued`,
   `available`, `scored` e `covered_all` mostram os demais denominadores.
   `by_publication_status` permite examinar os resultados das recuperações.
3. Selecione políticas com `relatorio.select_policy()` passando `output`,
   `min_publication_rate`, `min_h1` e `min_cumulative`. Os tetos opcionais
   `max_mae_h1` e `max_mae_cumulative` usam os pares comuns do replay. A API
   ordena as políticas elegíveis por disponibilidade e depois por MAE. Selecione
   em um período e avalie a política escolhida em outro período posterior, mantendo
   os critérios fixos. Use a comparação com o legado para o aceite externo.
4. Use `calibration_lookback` para limitar a calibração ao número de erros recentes
   já divulgados em cada corte. `calibration_allow_shrink=True` permite correções
   negativas com limite para que os intervalos permaneçam ordenados. Compare a
   cobertura e a largura das faixas brutas e ajustadas em pares comuns. A
   calibração altera os intervalos relatados e preserva as trajetórias emitidas.

O backtest de seleção, o replay operacional e a avaliação futura da aplicação têm
origens e tamanhos amostrais diferentes. Informe essa origem em cada tabela. Com
quatro observações em H24, a passagem de quatro para um acerto é um sinal a investigar.
A falta de realizados ou de pares suficientes fica como evidência insuficiente.
O aceite real exige demonstrar a cobertura observada e o desempenho frente ao legado
nos pares comparáveis. Os testes do pacote usam apenas séries sintéticas.
