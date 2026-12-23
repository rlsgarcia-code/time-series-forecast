# Avaliação histórica da emissão e plano de seleção mensal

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

## Visão 1 — Especificações fixas, ajustes por corte

```python
with open_engine("forecast.sqlite3") as engine:
    app = MonthlyWorkflow(engine, formulas=formulas)
    relatorio = app.evaluate_selected_models(
        workflow_id,
        base_date="2026-11-30",
        start="2025-01-31",
        calendar_window=("2026-06", "2026-11"),
        n_paths=1000,
    )
    relatorio.to_html("retrospectiva-novembro.html")
    print(relatorio.summary[["output", "mae_cumulative", "mape_cumulative_pct", "n_cumulative"]])
```

- O slider abre em novembro. Aquele ponto usa a emissão original, com seu
  próprio número de trajetórias. `n_paths` controla as simulações históricas.
- Em um corte antigo o motor ajusta os modelos **efetivamente usados** na
  emissão, inclusive se a publicação usou um substituto. A seleção arquivada
  continua disponível para inspeção. O relatório pode ser aberto novamente
  pelo arquivo HTML, que é autossuficiente.
- A retrospectiva usa o prefixo do histórico inicial arquivado. O lote
  inicial não contém a data original de divulgação de cada realizado antigo.
  Depois do lote inicial, revisões entram conforme a disponibilidade no
  diário. Entradas conhecidas usam o calendário disponível no corte. Uma
  lacuna nesse calendário limita a previsão ao trecho consecutivo disponível.
- A dependência é estimada com surpresas de H1 já observadas até cada corte.
  A cópula pode precisar de cortes anteriores a `start` para acumular essa
  evidência. Se a emissão usa fator comum, o ajuste reestima o fator e suas
  sensibilidades no prefixo com as escolhas do fator congeladas. Cortes
  em que a especificação fixa fica inelegível aparecem com o motivo.
- Em **Acumulado**, escolha uma janela de calendário. Para jun–nov/26 inteiro,
  o último corte elegível é mai/26. O painel de barras compara projeção,
  realizado e erro por corte. Mostra MAE, MAPE e contagens com a janela completa.
  O MAPE exclui acumulados realizados iguais a zero. A faixa da janela é
  calculada sobre os acumulados de cada trajetória.
- A ficha mostra a formulação e os parâmetros do ajuste. A retrospectiva
  desativa as prévias de concorrentes e os sliders de parâmetros para
  evitar novos ajustes e simulações só para montar o HTML.

O resultado é retrospectivo. Os parâmetros de cada corte usam somente o
prefixo correspondente, mas as especificações foram escolhidas na data da
emissão. Para medir um holdout independente, congele as especificações
antes do início do período avaliado.

## Visão 2 — Plano para seleção antes de cada emissão mensal

Adicionar um segundo método que receba um intervalo explícito de cortes e,
opcionalmente, uma janela-alvo. Um caso de aceitação é selecionar de jan a
dez/2025 e comparar todas as emissões para jan–dez/2026 no mesmo explorador.
O parâmetro `evaluation_end` limita os realizados usados no cálculo dos
erros. A janela-alvo pode ser alterada no HTML.

Interface proposta para essa etapa:

```python
analise = app.run_monthly_reselection(
    workflow_id,
    start="2025-01-31",
    end="2025-12-31",
    evaluation_end="2026-12-31",
    calendar_window=("2026-01", "2026-12"),
)
analise.to_html("selecao-mensal-2025.html")
```

1. **Selecionar e emitir na ordem do corte.** Em cada competência, obter
   o prefixo, a versão das entradas conhecidas e a hierarquia disponível no
   corte. Rodar o catálogo por entrada, escolher segundo a política declarada
   e emitir a distribuição conjunta. A emissão registra qual especificação
   venceu naquele corte. O modo novo precisa selecionar antes de emitir.
   O `review_every=1` do replay atual revisa depois da emissão.
2. **Salvar por corte.** Usar uma área de análise no SQLite, com ID de
   execução, estado por competência, IDs da seleção e emissão, trajetórias
   suficientes para trocar a janela, resumo de falhas e linhagem. Confirmar
   cada corte de forma atômica. Uma execução interrompida retoma dos cortes
   faltantes. Uma revisão cria uma nova análise com vínculo para a anterior.
3. **Chave de reaproveitamento.** Calcular uma identidade para cada corte com
   o conteúdo do prefixo e dos vintages disponíveis, fórmulas versionadas,
   hierarquia, opções de seleção e emissão, semente, versões do Lab e dos
   adaptadores. O número de workers e o período escolhido no painel podem
   variar usando o mesmo resultado. Se a política futura depender do estado
   anterior, incluir também a identidade do estado que entrou naquele corte.
4. **Invalidar somente o necessário.** Uma revisão em dado de treino ou
   vintage invalida cortes cujo conjunto de informação mudou. Um realizado
   novo ou revisado que afete só a avaliação recalcula métricas e HTML
   a partir das trajetórias salvas. Um novo corte acrescenta uma emissão.
   Mudanças nas políticas, árvore, fórmulas ou versões também podem exigir
   novo ajuste. Abrir ou exportar uma análise existente deve apenas ler.
5. **Validar causalidade e cache.** Testar que mudanças pós-corte preservam
   a previsão daquele corte. Conferir que a mesma solicitação em uma nova
   sessão do processo faz zero ajustes, que uma revisão invalida os cortes
   corretos e que o run pode ser retomado. Comparar a média e a faixa da
   janela por corte com o cálculo direto sobre as trajetórias. Medir tempo
   do primeiro run e da reabertura separadamente.

A Visão 2 é um plano. A API atual `run_monthly_backtest` continua executando
um replay isolado com o comportamento já documentado.
