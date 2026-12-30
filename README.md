# Time Series Forecast

Laboratório e motor Python, em português, para caracterização de séries temporais, comparação de
modelos, forecasting probabilístico, simulação, avaliação de risco e monitoramento sequencial.

## Comece aqui com um modelo por entrada e o grafo da árvore

Com seus dados, a árvore e as fórmulas das folhas, você pode rodar o caso
básico sem configurar modelos. O Lab tenta o catálogo nativo completo para cada
entrada prevista, escolhe um modelo elegível por variável pelo CRPS individual
e avalia a árvore com essa única composição. A busca de combinações alternativas
fica fora do caso básico. Uma entrada compartilhada usa o mesmo modelo em
todas as folhas que a referenciam.

A execução padrão usa um processo. Para distribuir o backtest dos candidatos
entre variáveis, passe `n_cpus=4` a `open_engine`. Para acompanhar o início,
o avanço e a conclusão enquanto o job roda, configure o logger descrito no
[guia de investigação](docs/investigacao_execucao.md#4-logging-e-custo).
Passe `calendar_window=("2026-01", "2026-12")` ao `sync_workflow` inicial para
incluir o MAE e o MAPE do acumulado na linha de conclusão de cada variável.
No replay, o mesmo argumento inclui também o resumo do total da árvore.

### Instale no ambiente da aplicação

Use Python 3.11, 3.12 ou 3.13. Instale com `pip` a revisão que inclui
`MonthlyData` e `MonthlyWorkflow.sync_and_report`.
A partir do ambiente da aplicação, indique o checkout dessa revisão.

```bash
python -m pip install /caminho/para/time-series-forecast
```

Se você já recebeu o wheel dessa revisão, instale o arquivo diretamente.

```bash
python -m pip install /caminho/para/time_series_lab-0.5.0-py3-none-any.whl
```

### Rode o fluxo mensal com um import

Com o ambiente Python do projeto ativo, execute na raiz do repositório.
No macOS, o segundo comando abre o painel offline.

```bash
python -m examples.fluxo_mensal
open saida_lab/backtest.html
```

O [script mensal](examples/fluxo_mensal.py) importa [dados sintéticos](examples/dados_mensais.py)
e usa `MonthlyWorkflow.sync_and_report` para criar ou retomar o fluxo no SQLite
`saida_lab/forecast.sqlite3`. O painel abre no acumulado de 2027. Mova o
controle de corte de janeiro a março de 2025 para ver a projeção de cada mês
para o mesmo ano. A seleção mensal projeta 48 meses por corte.

Na primeira execução com uma base nova, janeiro é o corte inicial. O motor
fecha fevereiro e março e calcula os três cortes. Execute o mesmo comando
novamente com os mesmos dados para conferir a reutilização.

```text
Novos fechamentos: 0
Cortes calculados: 0 · reutilizados: 3
```

Para usar a sua base, troque o import de `examples.dados_mensais` no script
pelo módulo da aplicação. Por exemplo:

```python
from minha_base import arvore, dados, formulas
```

O módulo deve exportar `dados` como `MonthlyData`, `arvore` como `HierarchyVersion`
e `formulas` como um dicionário de funções por par `(id_da_formula, versao)`.
Ajuste `workflow_id`, `monthly_start` (primeiro corte simulado) e
`calendar_window` (período inicial do acumulado). O exemplo espaça as origens
do backtest interno em seis meses para acelerar a comparação de candidatos.
Remova o argumento `backtest` para usar o padrão da biblioteca na criação do fluxo.

**A cada fechamento**, acrescente os novos meses aos realizados e execute o
mesmo comando. Mantenha o SQLite, o `workflow_id` e o `initial_cutoff` originais.
Para entradas conhecidas, forneça os 48 meses futuros de cada corte e registre
em `as_of` quando cada valor ficou disponível.
Veja o [guia da seleção mensal](docs/retrospectiva_e_selecao_mensal.md).

### Rode com seus dados, sua árvore e suas fórmulas

Salve o código abaixo como `meu_forecast.py` na sua aplicação. Aqui a origem é
`realizados.csv` em formato longo,
com uma linha por mês e entrada, nas colunas `mes,entrada,valor`. Use datas
como `2025-12-31` e valores numéricos como `123.45`. Ao ler Excel, SQL ou
DataFrames existentes, adapte apenas a leitura e o mapeamento das colunas
para esse contrato. O SQLite abaixo é a base de trabalho do Lab. Ajuste as
datas ao seu histórico. O exemplo começa com a emissão de nov/2026 e usa
jan–dez/2026 como janela de comparação no grafo.

```python
from pathlib import Path

import pandas as pd
from time_series_lab import HierarchyNode, HierarchyVersion, MonthlyData, MonthlyWorkflow, open_engine

def adaptar_csv(caminho, corte):
    tabela = pd.read_csv(caminho)
    tabela["mes"] = pd.to_datetime(tabela["mes"], format="%Y-%m-%d", utc=True)
    realizados = tabela.pivot(index="mes", columns="entrada", values="valor").sort_index()
    return MonthlyData(realizados, initial_cutoff=corte)


arvore = HierarchyVersion((
    HierarchyNode("raiz", None, "total", "total"),
    HierarchyNode("grupo", "raiz", "group", "grupo_a"),
    HierarchyNode("a", "grupo", "leaf", "folha_a", "formula_a", "1"),
    HierarchyNode("b", "raiz", "leaf", "folha_b", "formula_b", "1"),
))
formulas = {
    ("formula_a", "1"): lambda v: v["volume_a"] * v["taxa"] + v["ajuste"],
    ("formula_b", "1"): lambda v: v["volume_b"] * v["taxa"],
}

def main():
    # Use no CSV os nomes de entrada que aparecem nas suas fórmulas.
    # Mantenha o corte inicial nas próximas execuções.
    dados = adaptar_csv("realizados.csv", corte="2026-11-30")
    janela = ("2026-01", "2026-12")
    destino = Path("saida_lab")
    destino.mkdir(exist_ok=True)
    workflow_id = "minha-arvore"
    # Passe n_cpus=4 para ativar o paralelismo por variável.
    with open_engine(destino / "forecast.sqlite3") as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        fechamentos, grafo = app.sync_and_report(
            workflow_id, arvore, dados, source_label="realizados.csv", calendar_window=janela,
            monthly_start="2025-01-31",
        )
        grafo.to_html(destino / "backtest.html")
        for fechamento in fechamentos:
            print(fechamento["month"].date(), fechamento["publication"]["status"],
                  "· revisão sugerida", fechamento["review_recommended"])
        if grafo.monthly_view is not None:
            mensal = grafo.monthly_view
            print(f"Cortes mensais calculados {mensal.computed_cuts} · reaproveitados {mensal.reused_cuts}")


if __name__ == "__main__":
    main()
```

```bash
python meu_forecast.py
open saida_lab/backtest.html  # macOS
```

Quando chegar dezembro, acrescente os realizados ao CSV e rode o mesmo
comando, com o mesmo SQLite, ID e corte inicial. O Lab compara os realizados
com a emissão de novembro, calcula a inovação (realizado menos média prevista)
e a surpresa `z` a partir do PIT. CUSUM e EWMA acompanham o `z`. O recibo
registra os sinais e a recomendação de revisão.
A cadência padrão reestima os parâmetros vigentes em dezembro e tenta emitir
os próximos 24 meses. Com a análise mensal salva, o grafo abre em
**Seleção mês a mês**, no último corte simulado. Escolha **2027** em **Acumulado
de** e mova o slider por 2025 para acompanhar quanto o modelo de cada mês
projetava para o mesmo ano. **Comparar cortes** mostra as projeções lado a lado.
Clique em uma barra para abrir o corte e consultar a variação desde o mês anterior.
Para consultar as emissões originais, use **Backtest → Visão → Emissões e backtest**.

A simulação mensal projeta **48 meses por corte** desde `monthly_start`.
Para abrir diretamente em 2027, informe `calendar_window=("2027-01", "2027-12")`.
O slider usa os resultados embutidos no HTML e funciona offline.
Você pode definir `monthly_horizon=24` em `sync_and_report` ou `horizon=24` em
`run_monthly_reselection`. A emissão operacional continua com 24 meses por padrão.
Na primeira execução, o Lab calcula os cortes que faltam.
Com dezembro, reaproveita os cortes anteriores, pontua suas previsões com o
novo realizado e calcula a seleção de dezembro. Para manter um intervalo
fixo de emissões, por exemplo os cortes de 2025 projetando jan–dez/2026,
adicione `monthly_end="2025-12-31"`. O realizado de dezembro entra na
pontuação mesmo com o intervalo de emissões fixo. Para exportar só as emissões
e análises já salvas, omita `monthly_start`.
[Retrospectiva da emissão e seleção mês a mês](docs/retrospectiva_e_selecao_mensal.md)

1. **Adapte a origem.** Entregue ao `MonthlyData` uma tabela com um índice
   mensal de fim de mês e uma coluna por entrada. A chave `mes,entrada` é única,
   e cada série precisa estar presente no corte inicial e em todos os meses
   seguintes. Séries podem começar em meses diferentes. Escolha um corte com
   mais de 30 meses de histórico para a seleção padrão. Se rodar a análise
   mensal, cada corte também precisa de histórico suficiente e o SQLite
   precisa conter os meses que você deseja pontuar. Os períodos sem realizado
   ficam sem erro calculável.
2. **Monte o grafo.** Dê um ID e um pai a cada nó e ligue cada folha ao par
   `(id_da_formula, versão)`. As funções recebem um dicionário de variáveis do
   Lab. Grupos e total somam seus filhos por trajetória. Aqui as duas folhas
   compartilham `taxa`. Se uma entrada for dada, passe seu nome em `known` e
   sua tabela em `vintages` ao `MonthlyData`. Use `input_name,target,as_of,value`,
   com fuso explícito e os valores conhecidos em cada corte para os 24 alvos.

[Adaptador Excel](docs/adaptador_excel.md)

### O que o caso básico avalia

| Etapa | Comportamento padrão |
| --- | --- |
| Ajustar os candidatos | Tenta as **27 especificações do catálogo nativo em cada variável prevista** e acrescenta candidatos com lags esparsos ou sazonalidade sugeridos pela ACF e pela PACF. Cada modelo precisa de dados adequados ao ajuste. Por exemplo, o constante exige uma série invariável. |
| Selecionar por variável | Compara o CRPS nos cortes internos, usando somente dados disponíveis em cada corte. Escolhe um vencedor elegível por entrada. Entradas conhecidas usam o calendário disponível na época. |
| Avaliar a árvore | Simula as entradas selecionadas, aplica as fórmulas por trajetória e avalia as folhas e os agregados. O orçamento padrão é **uma composição**, formada pelos vencedores individuais. As métricas do total avaliam essa configuração. |
| Emitir e avaliar até H24 | A emissão projeta 24 meses. As métricas de cada horizonte usam os pares de previsão e realizado que existem. H24 exige um realizado 24 meses depois do corte. O suporte de H1 e H24 pode ser bem diferente. |

As adições são testadas a partir do primeiro corte com evidência. Para entrar na
pré-seleção, precisam melhorar o CRPS do melhor candidato fixo em pelo menos três
origens comparáveis. O painel **Screening** mostra os lags, os limiares, a data da
primeira sugestão e o resultado da comparação. O critério de seleção continua
sendo o CRPS marginal. O acumulado e a calibração mensal podem ser avaliados no replay.

O catálogo inclui constante, nível empírico, mediana, tendência amortecida com
e sem STL, AR(1), ARIMA, nível local, tendência linear local, GARCH, dois regimes
e uma mistura de nível empírico com nível local. A grade ARIMA usa `d` de 0 a 1,
`p` e `q` de 0 a 2 e `p+q ≤ 3`. Use `input_policies` para declarar outras
especificações, janelas de treino ou adaptadores próprios.
[Seleção configurável por entrada](docs/selecao_mensal_configuravel.md)

### Como ler o HTML

Abra `saida_lab/backtest.html` no navegador. O HTML funciona offline e contém
valores e operações da árvore. O texto abaixo do slider identifica a visão
aberta e a origem dos resultados.

- **Corte e série.** Mova o slider para escolher a data e clique em um nó.
  A seleção também pode ser feita em **Backtest → Série**. A projeção, a faixa
  preditiva e os realizados posteriores aparecem na janela flutuante.
- **Candidatos do mês-base.** No caso base, clique em uma entrada ou folha
  e abra **Comparar modelos**. Se a folha usar mais de uma entrada, escolha
  qual comparar. O painel já inclui os candidatos testados pelo `sync`.
  H1 a H24 e **H13–H24** mostram MAE, CRPS, viés, cobertura e pares avaliáveis
  por candidato quando há realizados. A projeção exibida no grafo vem dos
  vencedores. **MAE**, na barra do grafo, mostra o erro por nível e saída.
- **Acumulado e Δ.** Escolha **De–Até** e mova o slider. O HTML soma o realizado
  até o corte com a previsão daquele corte para os meses seguintes. As datas
  escolhidas ficam fixas. O painel mostra a composição do total, a faixa de 95%
  e o desvio dos meses já comparáveis. [Exemplo offline com corte em novembro](docs/retrospectiva_e_selecao_mensal.md#acumulado-offline-com-um-corte-móvel).
- **Inspeção.** Amplie o gráfico para ver o treino e o ajuste disponível.
  A ficha do modelo emitido mostra sua formulação e seus parâmetros.
  A simulação interativa de parâmetros exige um replay com prévias calculadas.
  **Organizar janelas** distribui os painéis abertos.
- **Screening.** Abra a janela para ver ACF e PACF por entrada, os lags em
  destaque e os critérios e motivos registrados na seleção.

[Guia do painel](docs/investigacao_execucao.md#inspecione-uma-variável-ao-longo-do-backtest)

`sync_workflow()` cria o workflow se o ID ainda estiver livre nessa base. Por
padrão, seleciona um vencedor por entrada pelo CRPS no corte inicial. Para
experimentar esse padrão a partir de dados de um workflow já criado com outra
política, use um novo ID. Nas execuções seguintes, use a mesma base, ID e corte
inicial. O método confere
os dados já registrados e devolve recibos só para os fechamentos novos.
Consulte `recibo["publication"]` para saber se houve emissão.

**Reajuste mensal.** Cada fechamento incorpora o novo realizado. Por padrão,
também reestima os parâmetros dos modelos vigentes com o histórico atualizado e a
janela aprovada. Veja a política trimestral abaixo para reestimar com menor frequência.

**Nova busca.** O recibo recomenda revisão no fim do trimestre, quando o
monitoramento sinaliza um desvio persistente, quando a publicação falha ou
quando há substituições em dois fechamentos consecutivos. Consulte
`recibo["review_recommended"]` para decidir quando chamar `app.review_models()`.
A revisão explícita requer uma política de composição com espaço para a
configuração vigente e uma alternativa. A emissão básica usa um orçamento
de uma composição.
Uma troca pelo resultado da revisão exige aprovação e
vale para a próxima emissão. Após uma correção retroativa, o recibo de
`reload_history()` também pode recomendar revisão. Nesse caso, a avaliação
com o histórico revisado é exploratória.
[Gatilhos e aprovação](docs/sqlite_e_fechamento_mensal.md#revisar-e-aprovar-a-seleção).

`run_monthly_backtest()` usa o diário desse ID em uma base isolada para comparar
políticas operacionais, como as frequências de reestimação dos parâmetros.
O caso base usa `sync_and_report()`, que lê as emissões e o backtest arquivados
e chama `run_monthly_reselection()` para atualizar a visão padrão.

O mesmo fluxo aceita outras fórmulas, grupos e entradas. Se todas as entradas
forem previstas, omita `known` e `vintages`. Para declarar exatamente as famílias
que devem competir ou mudar a janela de ajuste, veja a
[seleção de candidatos por entrada](docs/selecao_mensal_configuravel.md).

Ao receber novos meses, atualize `MonthlyData` e execute `sync_and_report()` novamente.
Cada fechamento novo avalia a previsão vigente, atualiza o monitoramento e tenta
emitir os próximos 24 meses. Para corrigir valores já registrados, use
`reload_history()`. Para alterar a estrutura, use `activate_hierarchy()`.
[Operação mensal e recarga de histórico](docs/sqlite_e_fechamento_mensal.md).

### Reestime os parâmetros a cada trimestre

O Lab continua incorporando os realizados e emitindo previsões todo mês. Com
`RefitPolicy(every_months=3)`, as reestimativas programadas acontecem nos
fechamentos de março, junho, setembro e dezembro.

```python
from time_series_lab import RefitPolicy, ReplayPolicy

trimestral = RefitPolicy(every_months=3)

# Na criação, passe a política a sync_workflow.
recibos = app.sync_workflow(workflow_id, arvore, dados, refit_policy=trimestral)

# Para configurar um workflow existente a partir da próxima emissão.
app.set_refit_policy(workflow_id, trimestral)

# Compare as duas frequências no mesmo diário.
relatorio = app.run_monthly_backtest(workflow_id, policies={
    "mensal": ReplayPolicy(refit_policy=RefitPolicy()),
    "trimestral": ReplayPolicy(refit_policy=trimestral),
})
h1 = relatorio.by_horizon.query("kind == 'point' and horizon == 1")
print(h1[["policy", "output", "n", "mae", "bias", "crps", "coverage"]])
```

Use o trecho com o motor aberto. Se o workflow tem um contrato de publicação,
passe o mesmo contrato em `publication_policy` nas duas instâncias de `ReplayPolicy`.
Esse backtest reexecuta a seleção inicial com a mesma configuração nas duas
políticas. Reestimação de parâmetros e revisão da seleção são operações separadas.

- **Entre reestimativas**, AR(1) usa o último realizado, ARIMA refiltra o
  histórico com os coeficientes fixos, nível local atualiza o estado com as
  variâncias fixas e tendência amortecida ancora a previsão no nível observado,
  preservando a inclinação, o amortecimento e a distribuição dos resíduos.
  Mediana e nível empírico mantêm a distribuição estimada até o reajuste,
  pois essas famílias não têm estado dinâmico. No fator comum, a base e as
  sensibilidades ficam fixas enquanto o Lab atualiza o fator observado.
- **Desvio persistente** nos sinais do fechamento antecipa a reestimação das
  entradas previstas usadas na saída sinalizada. Configure
  `on_persistent_drift=False` para desativar esse gatilho.
- **Revisão material** via `reload_history()` antecipa a reestimação de uma entrada
  quando `|novo − anterior| > tolerância_absoluta + tolerância_relativa × |anterior|`.
  Os padrões são 0 e 5%. Uma competência histórica adicionada também dispara
  o gatilho. Use `revision_relative_tolerance=None` para desativá-lo.
- **Uma especificação nova ou sem atualização de estado compatível** recebe
  um novo ajuste. Essa alternativa também se aplica a adaptadores sem suporte
  à atualização de estado e ao tratamento de outliers por MAD, que depende do
  histórico de treino.

O campo `recibo["publication"]["refit"]` mostra a ação, o motivo e a data-base
dos parâmetros por entrada. No backtest, consulte `relatorio.events`. A avaliação
usa o realizado registrado em cada corte, incluindo a versão da base que estava
disponível naquele fechamento.

O exemplo sintético [replay_refit.py](examples/replay_refit.py) avalia os mesmos
12 meses em duas folhas e no total. Para reproduzir no ambiente de desenvolvimento,
execute `uv run python -m examples.replay_refit`.

| Reajuste | Reestimativas após a emissão inicial | MAE H1 do total | CRPS H1 do total | Cobertura H1 do total |
|---|---:|---:|---:|---:|
| Mensal | 36 | 2,930 | 2,024 | 12/12 |
| Trimestral | 12 | 3,341 | 2,337 | 10/12 |

Nesse cenário, a menor frequência reduziu as reestimativas e elevou o erro.
Use os mesmos cortes e a mesma configuração de seleção para comparar com suas séries.

## Investigação de uma execução mensal

Use `workflow.inspect_execution(workflow_id, base_date="2026-10-31")` para consultar a decisão
do corte, inclusive quando nenhuma previsão foi publicada. O [guia de integração](docs/investigacao_execucao.md)
mostra como ligar os logs, investigar modelos e fator comum, conferir a árvore e exportar JSON e HTML.
O [Notebook 18](notebooks/18_investigacao_execucao.ipynb) reproduz o fluxo até o primeiro realizado.
Para inspecionar o backtest por variável, exporte `relatorio.to_html("backtest.html")`
após `run_monthly_backtest()`. O HTML permite escolher política, série e corte para
ver a projeção, os realizados e a cobertura por horizonte.
Para abrir o grafo interativo em tela cheia, use
`app.run_monthly_backtest(workflow_id, include_graph=True)` antes de exportar.
O grafo mostra as operações e os valores no corte. Clique em um nó para
abrir sua projeção. A barra flutuante muda o corte de todo o painel.
Abra **Acumulado** para escolher o intervalo da série selecionada e **MAE** para
comparar as saídas do replay por nível e os modelos testados na seleção.
Na janela da folha, use os ícones para ampliar o gráfico com treino e ajuste
ou comparar modelos, consultar as equações e experimentar parâmetros temporários.
[Grafo, acumulado e cobertura por variável](docs/investigacao_execucao.md#inspecione-uma-variável-ao-longo-do-backtest).
Para automatizar a exportação após cada fechamento, siga o [roteiro para o agente da aplicação consumidora](docs/agente_relatorio_mensal.md).

## Publicação e replay mensal na versão 0.5.0

Quando um modelo perde elegibilidade, o motor tenta recuperar a entrada no mesmo corte.
O recibo distingue a substituição por inelegibilidade de uma alternativa para cumprir o
contrato de publicação. O [guia do consumidor](docs/validacao_consumidor_05.md) mostra como
fechar o mês, auditar as recuperações e repetir o replay com janelas fiscais e referência
externa.

A [API de publicação e replay](docs/publicacao_e_replay.md) permite exigir uma média
finita e não negativa nos 24 meses, mesmo que a série admita valores negativos.
Se a projeção falhar, o motor pode tentar uma combinação qualificada e registrar
o fechamento sem emissão quando as tentativas se esgotarem. Consulte
`resultado["publication"]` antes de exibir uma previsão como atual.

Use `workflow.run_monthly_backtest()` para executar o backtest dos fechamentos mensais.
Se você parte de um DataFrame ou de um dicionário de séries, use
[`MonthlyData`](docs/publicacao_e_replay.md#a-partir-de-uma-tabela-de-realizados)
para separar o histórico inicial, as entradas conhecidas e os fechamentos.
Execute `uv run python examples/replay_monthly.py` para comparar duas políticas
sobre os mesmos dados sintéticos. O relatório separa continuidade, MAE, viés, CRPS,
PIT e calibração de intervalos mensais e acumulados. O guia também mostra como
incluir tendência linear local e mistura probabilística na seleção.

[Histórico de versões, migração e resultados sintéticos](CHANGELOG.md)

O painel pode comparar os intervalos de uma troca de modelo, ativar a mudança e restaurar
uma entrada ou uma configuração completa. Consulte o [guia de override e rollback](docs/override_modelos.md).

Para simular entradas correlacionadas em conjunto, declare os nomes em
[CommonFactorPolicy](docs/fator_comum.md). O Lab ajusta a parte própria de cada
entrada e recompõe as trajetórias com um fator mensal compartilhado.
Com `factor_forecast="engine"`, o Lab seleciona a dinâmica de F em cada corte.
Execute `uv run python examples/replay_common_factor.py` para comparar seis políticas.
O [guia de replay para a aplicação](docs/fator_comum.md#replay-para-a-aplicação-consumidora)
mostra como medir o ganho por entrada, investigar médias negativas e calcular a
parcela do orçamento das folhas que melhoraram.
Use as [instruções para o agente da aplicação consumidora](docs/agente_replay_fator_comum.md)
para executar o experimento com dados reais e preparar o relatório comparativo.

Para investigar uma média negativa e evitar que uma entrada bloqueie toda a árvore,
consulte [recuperação em nível, diferenças logarítmicas e PCA ajustável](docs/ajuste_fator_comum.md).
Execute `uv run python examples/replay_factor_adjustment.py` para reproduzir a falha
e comparar seis políticas nos mesmos cortes.

Para escolher a direção do PCA, a dinâmica de F, as sensibilidades e os modelos
locais pelo erro de uma saída e do seu acumulado, use a [seleção conjunta](docs/selecao_conjunta.md).
Execute `uv run python examples/replay_joint_search.py` para comparar o resultado
com o modelo local e o PCA em bases isoladas.

## 1. API de alto nível para aplicações

Use `MonthlyWorkflow` para operar uma previsão hierárquica que avança um mês por vez.
A aplicação fornece as séries, o calendário conhecido, as fórmulas das folhas e a árvore.
`open_engine("forecast.sqlite3")` abre a base que preserva previsões, versões da árvore,
fechamentos e decisões de seleção entre reinícios.

| Quando | Operação | O que acontece |
|---|---|---|
| Implantação | `start_workflow()` | Valida históricos e calendário, faz o backtest das combinações e publica os próximos **24 meses** para folhas, grupos e total. |
| A cada mês fechado | `close_month()` | Compara os realizados com a **previsão de um mês à frente já publicada**, atualiza PIT, CUSUM e EWMA e emite mais 24 meses. Reajusta as especificações elegíveis e atualiza o baseline de entradas que mudaram de estado. |
| Contrato opcional | `set_publication_policy()`, `get_publication()` | Declara limites de média e recupera o resultado do corte, as violações e a última emissão válida. |
| Comparar políticas | `run_monthly_backtest()` | Processa um `MonthlyData` ou reexecuta o diário em bases isoladas. |
| Consulta e auditoria | `get_latest_forecast()`, `get_closing()`, `get_hierarchy()` | Recupera distribuições, sinais e a versão da árvore usada no fechamento. O mesmo lote reenviado retorna o resultado gravado. |
| Impacto por variável | `explain_projection()`, `analyze_month()` | Usa Shapley para explicar a projeção e o erro assinado quando há realizado. O fechamento guarda as duas atribuições, e a consulta aceita uma data-base histórica. [Exemplo mensal](docs/sqlite_e_fechamento_mensal.md#explicar-o-erro-no-fechamento-e-a-partir-de-uma-data-base) |
| Fim do trimestre ou desvio persistente | `review_models()` | Compara a combinação vigente e as alternativas nas mesmas origens e vintages. Retorna CRPS, cobertura e número de avaliações por horizonte. A aplicação decide quando disparar a revisão. |
| Métricas por folha | `get_backtest_metrics()` | Consulta o desempenho da combinação selecionada por saída e horizonte na edição atual ou histórica. [Exemplo de consulta](docs/sqlite_e_fechamento_mensal.md#consultar-o-backtest-da-seleção-por-folha) |
| Troca aprovada | `approve_selection()` | Registra a decisão do analista e usa a combinação aprovada na próxima emissão. A previsão anterior continua disponível pelo seu ID. |

Para declarar candidatos e restrições por entrada e revisar mensalmente a previsão do total
e do acumulado, consulte o [guia de seleção mensal configurável](docs/selecao_mensal_configuravel.md).

Por exemplo, para a folha $Y=A\cdot B\cdot C+D$, os realizados de $A$, $C$ e $D$ atualizam
as séries previstas. O $B$ realizado entra no cálculo de $Y$ naquele mês. As versões divulgadas
do calendário de $B$ entram na projeção seguinte.

Séries com inícios diferentes mantêm seus históricos individuais. Séries constantes
podem ter variância zero, e o backtest usa os horizontes já observados de cada saída.
[Método para históricos diferentes e séries intermitentes](docs/metodo_composicao_probabilistica.md#históricos-de-comprimentos-diferentes-e-séries-intermitentes)

O exemplo a seguir usa um banco de origem sintético. Ele percorre a árvore, lê o vínculo de
cada folha com suas entradas e busca o histórico de cada série distinta em uma única consulta
por entrada. A folha `y` usa `a`, `b`, `c` e `d`. A folha `adjustment` reutiliza `d`.
O motor entrega às fórmulas um dicionário cujas chaves são esses nomes de entrada e cujos
valores são nós `ForecastVariable`.

```python
from contextlib import closing
from pathlib import Path
from tempfile import mkdtemp

from examples.sqlite_monthly import (
    FIRST_MONTH, FORMULAS, WORKFLOW_ID, load_leaf_inputs, load_tree,
    make_demo_source, read_initial_data, read_month,
)
from time_series_lab import CandidatePolicy, CompositionPolicy, MonthlyWorkflow, open_engine

database = Path(mkdtemp(prefix="time-series-budget-")) / "budget.sqlite3"
with closing(make_demo_source()) as source, open_engine(database) as engine:
    tree = load_tree(source)
    entradas_por_folha, modes = load_leaf_inputs(source, tree)
    histories, known_actuals, vintages = read_initial_data(source, modes)
    workflow = MonthlyWorkflow(engine, formulas=FORMULAS)
    inicial = workflow.start_workflow(
        WORKFLOW_ID, tree, histories, known_actuals=known_actuals, vintages=vintages,
        candidate_policy=CandidatePolicy(max_candidates=4, simulation_paths=120),
        composition_policy=CompositionPolicy(
            max_combinations=4, n_backtest_paths=160, coverage_range=None,
        ),
    )
    mes = FIRST_MONTH
    realizados, conhecidos_mes, novas_versoes = read_month(source, modes, mes)
    fechamento = workflow.close_month(
        WORKFLOW_ID, mes, realizados, conhecidos_mes, vintages=novas_versoes,
    )
    nova = workflow.get_latest_forecast(WORKFLOW_ID)
    curva_total = nova.distributions["total"].mean
    sinais = {linha["output_name"]: linha["signals"] for linha in fechamento["scores"]}
```

No primeiro fechamento, `realizados["a"]` é o valor da série `a` em outubro de 2024. Ele
vem do lote mensal em `actuals`. `conhecidos_mes["b"]` é o valor de `b` aplicado em outubro.
Para usar dados próprios, substitua a leitura da origem sintética pela leitura do seu banco.
O SQLite do motor guarda a árvore, as séries e as previsões. No exemplo, a aplicação mantém
o cadastro explícito dos vínculos folha–entrada na origem.

O guia detalha a leitura da origem, a inicialização, o fechamento, as consultas e a aprovação. Também deriva
a distribuição da folha, o PIT, os detectores sequenciais e o critério de seleção por CRPS.
[Guia da API mensal e formulação matemática](docs/sqlite_e_fechamento_mensal.md)

O desenho das tabelas mostra como cada folha chega às suas séries de entrada e como o
motor vincula os modelos, as previsões e os fechamentos. [Relacionamentos dos bancos](docs/relacionamentos_banco.md)

Quando a origem reenvia a base completa, use `MonthlyWorkflow.reload_history()` para
registrar um lote, incorporar correções retroativas e fechar até uma competência nova.
`get_actuals_as_of()` recupera os realizados disponíveis em uma data. `score_revised_month()`
mede o efeito da revisão contra a previsão arquivada para aquele mês e preserva os alertas operacionais.
[Recarga completa e revisão retroativa](docs/sqlite_e_fechamento_mensal.md#recarga-completa-e-revisão-retroativa)

```sh
uv run python examples/sqlite_monthly.py /tmp/time-series-budget-demo.sqlite3
```

**Entrada Excel.** O guia define as abas do XLSX e ensina a mapear planilhas existentes.
Gere os arquivos de exemplo e inicialize a previsão pelo terminal. As fórmulas das folhas
ficam no módulo Python da aplicação. [Guia do adaptador Excel](docs/adaptador_excel.md)

```sh
demo_dir=$(mktemp -d)
uv run --locked --group excel python -m examples.generate_excel_monthly "$demo_dir"
uv run --locked --group excel python -m examples.excel_monthly init "$demo_dir/initial.xlsx" --db "$demo_dir/forecast.sqlite3"
```

## 2. API de baixo nível para fórmulas e árvores próprias

Use `ForecastEngine` para montar diretamente as expressões com `ForecastVariable` e definir
quais saídas entram na seleção e na previsão. Uma **entrada** é uma série prevista, um
calendário conhecido, uma constante ou um cenário. Uma **folha da árvore** é o resultado de uma função
dessas entradas. Cada série prevista recebe seu modelo marginal. A distribuição da folha
surge ao aplicar sua função aos caminhos conjuntos dessas séries.

### Definir a operação da folha

Neste exemplo, $A$, $C$ e $D$ variam entre caminhos. $B$ pode variar por mês e tem o mesmo valor
em todos os caminhos daquele mês. Para o caminho $s$ e o horizonte $h$, o motor avalia
$Y_h^{(s)}=A_h^{(s)}B_hC_h^{(s)}+D_h^{(s)}$. A coluna com todos os $Y_h^{(s)}$ é a
distribuição empírica da folha para aquele mês. Assim, a multiplicação incorpora a dependência
entre $A$ e $C$, inclusive sua contribuição para a média do produto.

Este exemplo independente reutiliza a mesma origem sintética da seção anterior.
`vintages_b_df` identifica os valores de `b` disponíveis em cada origem de backtest.

```python
from contextlib import closing

import pandas as pd

from examples.memory_repository import MemoryRepository
from examples.sqlite_monthly import CUTOFF, load_leaf_inputs, load_tree, make_demo_source, read_initial_data
from time_series_lab import ForecastEngine

with closing(make_demo_source()) as source:
    _, modes = load_leaf_inputs(source, load_tree(source))
    histories, known_actuals, vintages = read_initial_data(source, modes)

vintages_b_df = pd.DataFrame([
    {"as_of": row.as_of, "target": row.target, "value": row.value}
    for row in vintages if row.input_name == "b"
])
b_futuro = (
    vintages_b_df.loc[vintages_b_df["target"] > CUTOFF]
    .sort_values("as_of")
    .drop_duplicates("target", keep="last")
    .set_index("target")["value"]
)
calendario_b = pd.concat([known_actuals["b"], b_futuro]).sort_index()
engine = ForecastEngine(repository=MemoryRepository())
a = engine.variable("a", histories["a"], mode="forecast")
b = engine.variable("b", calendario_b, mode="known", vintages=vintages_b_df)
c = engine.variable("c", histories["c"], mode="forecast")
d = engine.variable("d", histories["d"], mode="forecast")

def custo(a, b, c, d):
    return a * b * c + d

y = custo(a, b, c, d)        # operadores constroem a expressão
ajuste = 0.2 * d
```

Para uma função NumPy própria, registre a operação como
`engine.transform("custo", custo, a, b, c, d, version="1")`. A função recebe matrizes com
eixos `(caminhos, horizonte)` e deve devolver uma matriz finita com os mesmos eixos.
Incremente a versão quando mudar a implementação. A função fica no código da aplicação.

### Conectar as folhas aos grupos e ao total

Cada grupo soma as saídas de seus filhos. O total soma os grupos. A regra vale em cada
posição da matriz, com as mesmas trajetórias compartilhadas em todas as saídas.

```python
import numpy as np
from time_series_lab import BacktestConfig, CandidatePolicy, CompositionPolicy

servico = 0.1 * a * c
grupo_operacao = y + ajuste
grupo_servicos = servico    # grupo com um único filho
total = grupo_operacao + grupo_servicos
outputs = {
    "y": y,
    "adjustment": ajuste,
    "service": servico,
    "operations": grupo_operacao,
    "services": grupo_servicos,
    "total": total,
}

run = engine.backtest_expression(
    outputs,
    backtest=BacktestConfig(initial_train_size=30, horizon=24, step=1),
    candidate_policy=CandidatePolicy(),
    policy=CompositionPolicy(preselect_top_k=2, max_combinations=32, coverage_range=None),
)
previsao = engine.compose(outputs, model_ref=run, horizon=24, n_paths=5_000, seed=42)

np.testing.assert_array_equal(
    previsao.paths["operations"], previsao.paths["y"] + previsao.paths["adjustment"],
)
np.testing.assert_array_equal(
    previsao.paths["total"], previsao.paths["operations"] + previsao.paths["services"],
)
faixa_total = previsao.distributions["total"].quantile([0.025, 0.975])
```

O motor reutiliza os mesmos caminhos de $D$ na folha `y` e na folha `adjustment`. A soma
dessas duas folhas preserva essa dependência. Quantis e risco são calculados sobre os caminhos
do total depois da soma. No baixo nível, os vínculos são as somas no código e as chaves de
`outputs` dão nomes às saídas. No alto nível, cada `HierarchyNode` declara seu `parent_id`,
e `MonthlyWorkflow` monta as somas e guarda a versão da árvore.

`CandidatePolicy` propõe modelos por série de entrada. `CompositionPolicy` controla quantos
combinar, como estimar a dependência e quais saídas pesam na seleção. `backtest_expression()`
devolve um `CompositionRun` com a seleção, as métricas e a dependência estimada.
`compose()` aplica esse resultado para simular as saídas.
[Referência técnica da composição](docs/composition_mechanics.md) ·
[Método estatístico](docs/metodo_composicao_probabilistica.md) ·
[Notebook 15 — da função à distribuição](notebooks/15_composicao_probabilistica_hierarquica.ipynb) ·
[Notebook 16 — das folhas à árvore](notebooks/16_ciclo_hierarquico_dict.ipynb)

## 3. Referência do motor univariado

### Contrato de entrada

Cada modelo marginal trabalha com uma série univariada. A camada de composição pode combinar
várias dessas distribuições sem transformá-las em um modelo multivariado. `TimeSeries` exige:

- `series_id` não vazio;
- `DatetimeIndex` crescente, único e com timezone;
- frequência regular e explícita ou inferível pelo pandas;
- valores numéricos finitos;
- ausência de gaps e duplicações.

```python
from time_series_lab import TimeSeries

series = TimeSeries.from_pandas(
    "demanda",
    pandas_series,  # pd.Series com DatetimeIndex
)
```

O contrato interno permanece estrito e não aceita `NaN`. Para entrada exploratória, o
[Notebook 14](notebooks/14_ciclo_completo_usuario.ipynb) faz uma etapa anterior e auditável de
limpeza: aceita séries curtas, remove bordas ausentes e permite escolher entre erro, preenchimento
causal pelo último valor (`ffill`) ou interpolação temporal não causal. O notebook registra quantos
valores foram tratados antes de criar `TimeSeries`.

Observações atrasadas ou revisões históricas não são sobrescritas silenciosamente. Uma alteração da
série incrementa sua `revision`, e um modelo ajustado em revisão anterior é considerado obsoleto.

Critério implementado em [`TimeSeries`](src/time_series_lab/contracts.py) e aplicado por
[`ForecastEngine.register_series()`](src/time_series_lab/engine.py).

### Como a série é caracterizada

```python
profile = engine.characterize("demanda", max_lag=24)
figure = engine.plot_characterization("demanda", max_lag=24)
```

`SeriesProfile` expõe os dados e não apenas um parecer final:

- valores, tendência linear, série detrendida e primeira diferença;
- ACF e PACF do nível;
- ACF e PACF da primeira diferença;
- ACF dos valores detrendidos ao quadrado;
- média, desvio, mediana, assimetria e excesso de curtose;
- ADF e KPSS para estacionariedade;
- Ljung–Box para dependência serial;
- ARCH-LM para agrupamento de volatilidade;
- Jarque–Bera para forma da distribuição;
- redução de custo produzida por uma possível quebra de média.

#### Regras que geram as sugestões

| Evidência | Regra atual | Famílias favorecidas |
|---|---|---|
| Estacionariedade | ADF `p < 0,05` e KPSS `p > 0,05` | AR(1), ARIMA com `d=0` |
| Possível não estacionariedade | combinação acima não satisfeita | ARIMA com diferenciação, nível local |
| Memória serial | Ljung–Box da série detrendida com `p < 0,05` | AR(1), ARIMA |
| Tendência relevante | variação da tendência linear ≥ 1 desvio-padrão da série | ARIMA, nível local |
| Volatilidade condicional | ARCH-LM com `p < 0,05` | GARCH(1,1) |
| Possível mudança estrutural | quebra única reduz ≥ 15% do custo sem quebra | Markov switching, nível local |

Essas regras produzem `profile.evidence` e `profile.suggested_models`. Elas não promovem modelos.
Quando a aplicação deseja converter as evidências em ordens concretas, usa a política explicável
descrita a seguir. O código da caracterização está em
[`diagnostics.characterize_series()`](src/time_series_lab/diagnostics.py); a fundamentação aparece
principalmente nos Notebooks [03](notebooks/03_arp_maq_arma.ipynb),
[04](notebooks/04_nao_estacionariedade_arima.ipynb),
[06](notebooks/06_arch_garch.ipynb) e [11](notebooks/11_change_point.ipynb).

#### Política explicável de candidatos

`CandidatePolicy` transforma a caracterização em um conjunto **limitado de hipóteses para
backtest**, sem declarar um vencedor:

```python
from time_series_lab import CandidatePolicy

policy = CandidatePolicy(
    differencing="auto",      # auto, compare ou never
    garch="auto",             # auto, always ou never
    markov_switching="auto",  # auto, always ou never
    max_ar_order=2,
    max_ma_order=2,
    max_candidates=12,
)
plan = engine.propose_candidates("demanda", policy=policy, profile=profile)

plan.candidates               # especificações que irão ao backtest
plan.to_frame()               # inclusões e exclusões, regras, motivos e evidências
print(plan.explain())          # explicação textual reproduzível
```

A política mantém benchmarks de média, AR(1) e nível local; usa ACF/PACF para limitar ordens;
abre `d=1` conforme ADF/KPSS; e somente inclui GARCH/Markov quando os gates conceituais,
estatísticos e amostrais forem satisfeitos. Um orçamento impede que uma grade excessiva
sobreajuste a própria janela de seleção. Cada exclusão também é registrada — por exemplo,
“GARCH automático exige retornos” ou “sinal de mudança abaixo do limiar”. Para Markov switching
de dois regimes, o mínimo padrão é 36: seis observações para cada um dos seis parâmetros livres.
Abaixo de 80, uma inclusão é marcada explicitamente como hipótese exploratória.

Caracterização e política apenas definem **quem compete**. O vencedor continua sendo determinado
por rolling-origin, guardrails de cobertura e CRPS.

### Modelos disponíveis

O motor avalia somente os objetos fornecidos em `candidates`, sejam eles declarados manualmente ou
produzidos por `CandidatePolicy`. Três ordens ARIMA diferentes são três candidatos distintos.

| Especificação | Processo representado | Forecast produzido |
|---|---|---|
| `AR1Spec()` | AR(1), com ou sem intercepto | Normal multivariada analítica |
| `ARIMASpec(order=(p,d,q))` | AR, MA, ARMA e ARIMA | distribuição empírica obtida por simulação |
| `LocalLevelSpec()` | nível local em estado-espaço/Kalman | Normal multivariada |
| `GARCH11Spec()` | GARCH(1,1), com média zero ou constante | distribuição empírica com variância condicional |
| `TwoRegimeGaussianSpec()` | Markov switching gaussiano com dois regimes | mistura gaussiana com transição de regimes |

Exemplos de equivalência pela ordem ARIMA:

```python
ARIMASpec(order=(2, 0, 0))  # AR(2)
ARIMASpec(order=(0, 0, 2))  # MA(2)
ARIMASpec(order=(1, 0, 1))  # ARMA(1,1)
ARIMASpec(order=(1, 1, 1))  # ARIMA(1,1,1)
```

As especificações públicas estão em [`contracts.py`](src/time_series_lab/contracts.py) e suas
implementações em [`adapters.py`](src/time_series_lab/adapters.py).

### Como os modelos são avaliados

`backtest()` usa rolling-origin:

1. começa com `initial_train_size` observações;
2. ajusta cada candidato somente com dados anteriores à origem;
3. prevê `horizon` passos;
4. avança `step` observações;
5. repete ajuste e forecast até o fim da janela;
6. agrega métricas globalmente e separadamente por horizonte.

```python
from time_series_lab import BacktestConfig

config = BacktestConfig(
    initial_train_size=180,
    horizon=6,
    step=5,
    confidence=0.95,
    seed=42,
)

report = engine.backtest("demanda", candidates, config)
```

Métricas registradas:

- `mae`: erro absoluto médio do forecast pontual;
- `rmse`: raiz do erro quadrático médio;
- `coverage`: proporção de realizados dentro do intervalo configurado;
- `mean_width`: largura média do intervalo;
- `crps`: qualidade da distribuição preditiva, combinando calibração e concentração.

O CRPS é calculado por amostragem para funcionar de forma uniforme com Normais, misturas e
distribuições empíricas. Os registros completos ficam em `report.rows`; agregados por modelo e
horizonte ficam em `report.scores`.

Configuração e algoritmo:

- [`BacktestConfig`](src/time_series_lab/contracts.py);
- [`ForecastEngine.backtest()`](src/time_series_lab/engine.py);
- Notebook [07 — Backtesting e seleção](notebooks/07_backtesting_selecao.ipynb).

### Critério de escolha do modelo

A política padrão é:

1. eliminar candidatos cuja cobertura agregada esteja fora de `[0,80; 1,00]`;
2. entre os elegíveis, escolher o menor `crps` agregado;
3. reajustar o vencedor usando todo o histórico disponível;
4. não promovê-lo automaticamente, salvo quando isso for solicitado explicitamente.

```python
from time_series_lab import SelectionPolicy, PromotionPolicy

decision = engine.select(
    report,
    SelectionPolicy(
        primary_metric="crps",
        coverage_range=(0.80, 1.00),
    ),
)

promotion = engine.promote(
    "demanda",
    decision.model_run_id,
    decision_id=decision.decision_id,
)
```

Ou execute backtest, seleção, ajuste final e promoção em um ciclo:

```python
training = engine.run_training_cycle(
    "demanda",
    candidates=candidates,
    backtest=config,
    selection=SelectionPolicy(primary_metric="crps"),
    promotion=PromotionPolicy(automatic=True),
)
```

Se nenhum candidato satisfizer o guardrail, a seleção falha em vez de promover o “menos ruim”. É
possível remover o filtro usando `coverage_range=None` ou trocar `primary_metric`, desde que a
métrica exista no relatório.

O critério está em [`SelectionPolicy`](src/time_series_lab/contracts.py) e
[`ForecastEngine.select()`](src/time_series_lab/engine.py).

### Diagnóstico depois do ajuste

O diagnóstico residual é uma etapa separada da seleção automática atual. Hoje os testes residuais
geram evidências e visualizações; eles não eliminam candidatos no `select()`.

```python
diagnostics = engine.diagnose(
    "demanda",
    model_ref=training.model_run.model_run_id,
    max_lag=24,
)

diagnostics.residuals
diagnostics.standardized_residuals
diagnostics.fitted_values
diagnostics.conditional_variance
diagnostics.acf
diagnostics.pacf
diagnostics.squared_acf
diagnostics.tests
diagnostics.interpretation

figure = engine.plot_residuals(
    "demanda",
    model_ref=training.model_run.model_run_id,
)
```

Testes disponíveis:

- Ljung–Box dos resíduos: dinâmica da média ainda não explicada;
- Ljung–Box dos resíduos ao quadrado: memória na magnitude;
- ARCH-LM: heterocedasticidade condicional;
- Jarque–Bera e Q–Q: incompatibilidade com a hipótese gaussiana.

Os resíduos respeitam a família: erro ajustado em AR/ARIMA, inovação em Kalman, retorno dividido
pela volatilidade em GARCH e erro frente à mistura preditiva em Markov switching.

Implementação em [`diagnose_residuals()`](src/time_series_lab/diagnostics.py).

### Forecast, simulação e risco

Veja as equações, os sorteios e a evolução das trajetórias de cada família no
[guia de simulação por modelo](docs/simulacao_modelos.md).

Todo forecast registra série, revisão, cutoff, modelo, timestamps-alvo e distribuição. O contrato
comum oferece:

```python
forecast = engine.forecast("demanda", horizon=12)

forecast.distribution.mean
forecast.distribution.variance
forecast.distribution.quantile([0.025, 0.50, 0.975])
forecast.distribution.cdf(values)
paths = forecast.distribution.sample(10_000, seed=42)
```

Para cenários conjuntos:

```python
simulation = engine.simulate(
    "demanda",
    horizon=12,
    n_paths=10_000,
    seed=42,
)
```

O risco pode ser calculado acima ou abaixo de um limite:

```python
from time_series_lab import ThresholdRisk

risk = engine.assess_risk(
    simulation,
    ThresholdRisk(limit=100.0, direction="above"),
)

risk.marginal_probability       # por horizonte
risk.any_horizon_probability    # algum horizonte cruza o limite
risk.first_passage_probability  # primeira passagem por horizonte
```

O risco de trajetória usa caminhos conjuntos; probabilidades marginais não são somadas.

### Monitoramento sequencial univariado

`start_monitoring()` emite e preserva um forecast antes de qualquer realizado. Quando a nova
observação chega, `process_observation()`:

1. recupera o forecast anteriormente emitido;
2. calcula o PIT e o transforma para escala Normal;
3. atualiza os detectores;
4. aplica cooldown e política de reset;
5. registra a observação e os eventos;
6. refaz o ajuste, se configurado;
7. emite o forecast do próximo ciclo.

Parâmetros padrão de `MonitoringPolicy`:

| Parâmetro | Padrão | Uso |
|---|---:|---|
| `point_threshold` | `3.0` | anomalia se `|surpresa| ≥ 3` |
| `cusum_reference` | `0.4` | mudança mínima acumulada pelo CUSUM |
| `cusum_threshold` | `6.0` | limite de alarme do CUSUM |
| `ewma_smoothing` | `0.15` | peso da observação atual |
| `ewma_limit_multiplier` | `3.6` | largura do limite EWMA |
| `cooldown` | `12` | ciclos mínimos entre alertas emitidos |
| `reset_on_alert` | `True` | reinicia detectores após alerta |
| `refit_each_observation` | `True` | reajusta o modelo a cada realizado |
| `forecast_horizon` | `1` | horizonte emitido a cada ciclo |

```python
from time_series_lab import MonitoringPolicy, Observation

session = engine.start_monitoring("demanda", MonitoringPolicy())

cycle = engine.process_observation(
    session.session_id,
    Observation(
        timestamp=proximo_timestamp,
        value=novo_valor,
        observation_id="observacao-001",
    ),
)
```

Uma observação sem forecast preservado é marcada como `observation_unscored` e não alimenta os
detectores. O change-point offline é retrospectivo e permanece separado de CUSUM/EWMA.

O [Notebook 17](notebooks/17_novos_dados_desvios.ipynb) mostra como receber um mês completo de
novos realizados, avaliar o forecast congelado, reproduzir a chegada prequential, priorizar pontos
incomuns e separar evento extremo, localização, escala, dinâmica, calibração e quebra estrutural.
A taxonomia está em [`docs/taxonomia_desvios_forecast.md`](docs/taxonomia_desvios_forecast.md).

Para séries mensais com horizonte de 24 meses, o
[protocolo de fechamento mensal](docs/protocolo_forecast_mensal.md) mostra como pontuar uma
folha composta, atualizar seus detectores, reajustar os modelos e decidir quando reabrir a seleção.

Critérios em [`MonitoringPolicy`](src/time_series_lab/contracts.py), detectores em
[`detectors.py`](src/time_series_lab/detectors.py) e ciclo em
[`ForecastEngine.process_observation()`](src/time_series_lab/engine.py).

### Exemplo univariado completo

O exemplo univariado a seguir usa o repositório em memória.

```python
from examples.memory_repository import MemoryRepository
from time_series_lab import (
    BacktestConfig,
    CandidatePolicy,
    ForecastEngine,
    PromotionPolicy,
    SelectionPolicy,
    TimeSeries,
)

engine = ForecastEngine(repository=MemoryRepository())
engine.register_series(TimeSeries.from_pandas("demanda", pandas_series))

profile = engine.characterize("demanda")
candidate_plan = engine.propose_candidates(
    "demanda",
    profile=profile,
    policy=CandidatePolicy(max_candidates=12),
)
print(candidate_plan.explain())

training = engine.run_training_cycle(
    "demanda",
    candidates=candidate_plan.candidates,
    backtest=BacktestConfig(initial_train_size=180, horizon=6, step=5),
    selection=SelectionPolicy(primary_metric="crps", coverage_range=(0.80, 1.00)),
    promotion=PromotionPolicy(automatic=True),
)

diagnostics = engine.diagnose("demanda")
forecast = engine.forecast("demanda", horizon=12)
simulation = engine.simulate("demanda", horizon=12, n_paths=10_000, seed=42)
```

### Onde cada regra está

| Responsabilidade | Código | Explicação didática |
|---|---|---|
| Contrato temporal e tipos | [`contracts.py`](src/time_series_lab/contracts.py) | [Notebook 08](notebooks/08_sistema_integrado.ipynb) |
| Caracterização e resíduos | [`diagnostics.py`](src/time_series_lab/diagnostics.py) | Notebooks [02](notebooks/02_estimacao_diagnostico_ar1.ipynb), [03](notebooks/03_arp_maq_arma.ipynb), [04](notebooks/04_nao_estacionariedade_arima.ipynb) e [06](notebooks/06_arch_garch.ipynb) |
| Geração explicável de candidatos | [`candidate_policy.py`](src/time_series_lab/candidate_policy.py) | [Notebook 14](notebooks/14_ciclo_completo_usuario.ipynb) |
| Modelos concretos | [`adapters.py`](src/time_series_lab/adapters.py) | Notebooks 01–06, 09 e 10 |
| Backtest e seleção | [`engine.py`](src/time_series_lab/engine.py) | [Notebook 07](notebooks/07_backtesting_selecao.ipynb) |
| Distribuições e artefatos | [`contracts.py`](src/time_series_lab/contracts.py) | [Notebook 13](notebooks/13_sistema_final.ipynb) |
| Change-point offline | [`change_points.py`](src/time_series_lab/change_points.py) | [Notebook 11](notebooks/11_change_point.ipynb) |
| CUSUM/EWMA online | [`detectors.py`](src/time_series_lab/detectors.py) | [Notebook 12](notebooks/12_cusum_ewma.ipynb) |
| Composição e hierarquia | [`composition.py`](src/time_series_lab/composition.py) | [Notebook 15](notebooks/15_composicao_probabilistica_hierarquica.ipynb) |
| Fechamento mensal hierárquico e persistência | [`monthly_workflow.py`](src/time_series_lab/monthly_workflow.py), [`sqlite_repository.py`](src/time_series_lab/sqlite_repository.py) | [Guia da API mensal](docs/sqlite_e_fechamento_mensal.md) |
| Orquestração completa | [`ForecastEngine`](src/time_series_lab/engine.py) | Notebooks [13](notebooks/13_sistema_final.ipynb) e [14](notebooks/14_ciclo_completo_usuario.ipynb) |

A referência detalhada da API está em [`docs/engine_api.md`](docs/engine_api.md). A visão do
sistema e seus limites estão em [`docs/system_vision.md`](docs/system_vision.md).

## 4. Trilha dos notebooks

| Nº | Tema | Entrega principal |
|---:|---|---|
| [01](notebooks/01_processos_estocasticos.ipynb) | Processos estocásticos | ruído, passeio aleatório, AR(1), choque e forecast probabilístico |
| [02](notebooks/02_estimacao_diagnostico_ar1.ipynb) | Estimação AR(1) | OLS, incerteza, resíduos e avaliação temporal |
| [03](notebooks/03_arp_maq_arma.ipynb) | AR(p), MA(q) e ARMA | ACF/PACF, AIC e seleção de ordens |
| [04](notebooks/04_nao_estacionariedade_arima.ipynb) | ARIMA | ADF, diferenciação e inversão |
| [05](notebooks/05_browniano_gbm_ito.ipynb) | Browniano, GBM e Itô | variação quadrática, Euler e solução exata |
| [06](notebooks/06_arch_garch.ipynb) | ARCH/GARCH | MLE, volatilidade, resíduos e VaR |
| [07](notebooks/07_backtesting_selecao.ipynb) | Backtesting | rolling-origin, CRPS, cobertura e auditoria |
| [08](notebooks/08_sistema_integrado.ipynb) | Primeiro sistema integrado | contratos, registry, artefatos e risco |
| [09](notebooks/09_estado_espaco_kalman.ipynb) | Estado-espaço | filtro, smoother, gaps e forecast |
| [10](notebooks/10_markov_switching.ipynb) | Regimes | Hamilton/Kim, MLE e mistura preditiva |
| [11](notebooks/11_change_point.ipynb) | Mudanças estruturais | CUSUM retrospectivo e segmentação penalizada |
| [12](notebooks/12_cusum_ewma.ipynb) | Detecção sequencial | ARL, falso alarme, atraso, CUSUM e EWMA |
| [13](notebooks/13_sistema_final.ipynb) | Sistema final | seleção, persistência, monitoramento, risco e API |
| [14](notebooks/14_ciclo_completo_usuario.ipynb) | Ciclo guiado | uma `pandas.Series` do usuário percorre caracterização, seleção, forecast, risco e monitoramento |
| [15](notebooks/15_composicao_probabilistica_hierarquica.ipynb) | Composição de variáveis | distribuição de $Y=g(X_1,X_2,X_3)$ com objetos de baixo nível, caminhos conjuntos, covariância e CDF empírica |
| [16](notebooks/16_ciclo_hierarquico_dict.ipynb) | Hierarquia derivada | funções de variáveis aleatórias formam folhas, grupos, total e risco |
| [17](notebooks/17_novos_dados_desvios.ipynb) | Novos realizados e desvios | avaliação fixed-origin, replay prequential, taxonomia, triagem e challenger |
| [18](notebooks/18_investigacao_execucao.ipynb) | Investigação de uma execução | seleção conjunta, fator, simulação, logs, atribuição e exportação |

Cada notebook possui plano em `docs/plano_notebook_XX.md`, funções matemáticas explícitas,
exercícios, gabarito e testes rápidos.

## 5. Ambiente de desenvolvimento e notebooks no macOS

Instale as ferramentas de linha de comando da Apple e o `uv`:

```bash
xcode-select --install
brew install uv
```

Clone e prepare o ambiente:

```bash
git clone https://github.com/rlsgarcia-code/time-series-forecast.git
cd time-series-forecast
uv sync
```

Abra os notebooks:

```bash
uv run jupyter lab
```

O ambiente é reproduzido pelas versões registradas em `uv.lock`.

## 6. Verificação

Execute testes e todos os notebooks em kernels limpos:

```bash
make check
```

Ou apenas a suíte automatizada:

```bash
uv run pytest
```

Para validar um notebook específico:

```bash
uv run python scripts/validate_notebook.py notebooks/14_ciclo_completo_usuario.ipynb
```

## 7. Estrutura

```text
time-series-forecast/
├── src/time_series_lab/        # motor, contratos, modelos e diagnósticos
├── examples/                   # SQLite mensal e repositório didático em memória
├── notebooks/                  # formulação, experimentos e exercícios
├── tests/                      # testes unitários e de integração
├── scripts/                    # geradores e validação dos notebooks
├── docs/                       # planos, referência e visão do sistema
├── pyproject.toml              # pacote e dependências
└── uv.lock                     # ambiente reproduzível
```

## 8. Limites atuais

- cada modelo marginal exige série univariada, regular e sem valores ausentes;
- diagnóstico residual ainda não é guardrail automático de seleção;
- agregados compostos não corrigem a média das folhas e não há reconciliação MinT;
- o serviço mensal monitora folhas e agregados no horizonte de um mês;
- SQLite opera com um escritor por vez. Autenticação e agendamento ficam na aplicação;
- detecção de mudança não implica antecipação causal antes de surgirem sinais observáveis.

O padrão didático do projeto está em [`docs/padrao_didatico.md`](docs/padrao_didatico.md), e os
critérios de conclusão da trilha estão em [`docs/plano_laboratorio.md`](docs/plano_laboratorio.md).
