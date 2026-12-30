# Como investigar uma execução mensal no Time Series Lab

O ponto de entrada é `MonthlyWorkflow.inspect_execution()`. O resultado é um
`ExecutionReport` consultado enquanto o motor está aberto. Ele lê o diário de lotes,
as revisões e as trajetórias arquivadas no SQLite. A consulta não treina, promove
ou publica modelos. A caracterização e os diagnósticos residuais são calculados sob demanda.

## 1. Execute um caso reproduzível

Na raiz do repositório, rode `uv sync`, `make validate-18` e `uv run jupyter lab`.
Abra o [Notebook 18](../notebooks/18_investigacao_execucao.ipynb) para observar a seleção
conjunta, o PCA, as trajetórias, a chegada de um realizado e uma lacuna.

Este exemplo menor usa a série sintética e as fórmulas de
[replay_monthly.py](../examples/replay_monthly.py). Salve o trecho na raiz e execute com
`uv run python` seguido do nome do arquivo.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from examples.replay_monthly import ALTERNATIVE, FORMULAS, initialize, synthetic
from time_series_lab import MonthlyWorkflow, open_engine

x = synthetic()
with TemporaryDirectory() as folder:
    db = Path(folder) / "demo.sqlite"
    with open_engine(db) as engine:
        app = initialize(engine, ALTERNATIVE)
        initial = app.get_publication("demo")
        app.close_month("demo", x.index[50], {"x": x.iloc[50]}, {})

    with open_engine(db) as engine:
        app = MonthlyWorkflow(engine, formulas=FORMULAS)
        current = app.inspect_execution("demo")
        print(current.summary())
        print(current.timeline())
        print(current.attempts()[["attempt", "source", "status"]])
        print(current.warnings())
        print(current.variable("x").selection())

        original = app.inspect_execution("demo", forecast_id=initial["forecast_id"])
        print(original.realized())
        print(original.analyze("total", 1)["error"].contributions)
        assert original.forecast_id != current.forecast_id
        assert current.simulation().coherence_checks().exact.all()
        current.to_html(Path(folder) / "relatorio.html", detail="full")
```

A primeira tentativa no novo corte viola a média mínima em H2. O recibo mostra
qual alternativa permitiu publicar. Repita com `BLOCK` no lugar de `ALTERNATIVE`
e proteja o acesso a `simulation()` com `if current.forecast_id is not None`.
A previsão original continua disponível para medir o erro.

## 2. Integre a aplicação

Use a mesma base e o registro de fórmulas versionadas da emissão para calcular realizados
e Shapley. Para inspecionar somente as tabelas arquivadas é possível passar `formulas={}`.
Antes de abrir uma base existente, confira o caminho. `open_engine` cria uma base se ela não existir.

```python
from pathlib import Path
from time_series_lab import MonthlyWorkflow, open_engine

def investigar(db_path, formulas, workflow_id, output, input_name, destino, *, base_date=None):
    db = Path(db_path).resolve(strict=True)
    destino = Path(destino)
    destino.mkdir(exist_ok=True, parents=True)
    with open_engine(db) as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        r = app.inspect_execution(workflow_id, base_date=base_date)
        tabelas = r.to_frames()
        tabelas["tentativas"] = r.attempts()
        tabelas["ranking"] = r.variable(input_name).candidates()
        if r.forecast_id is not None:
            tabelas["backtest"] = r.backtest(output)
            tabelas["realizados"] = r.realized()
            tabelas["comparacao"] = r.simulation().compare_correlations(horizon=1)
        nome = r.execution_id or f"lote-{r.sequence}"
        r.to_json(destino / f"{nome}.json", detail="full", include_realized=True)
        r.to_html(destino / f"{nome}.html", detail="summary")
        return tabelas
```

| Seletor | Decisão recuperada |
|---|---|
| Sem seletor | Última decisão de publicação do workflow, inclusive uma lacuna |
| `base_date="2026-10-31"` | Última decisão no fim de mês, no fuso do workflow |
| `execution_id=...` | Decisão exata, inclusive uma tentativa final sem emissão |
| `forecast_id=...` | Emissão específica, útil ao voltar a uma data-base após revisão |

Use um seletor por chamada. A consulta ignora recargas sem nova decisão e mudanças
manuais sem reemissão. Guarde o `execution_id` retornado em `get_publication()`
ou em `close_month(...)["publication"]` quando quiser distinguir reedições no mesmo dia.
Para identificar a análise que embasou uma decisão, salve também `selection_run_id`.
O identificador do ajuste efetivo pode diferir após o reajuste ou a recuperação.

### Decida o que mostrar no painel

- **published** indica que há nova previsão. Confira o horizonte e o contrato do recibo.
- **published_with_alternative** indica recuperação. Veja `r.receipt["substitutions"]`,
  `r.attempts()` e `r.metrics(output)["metrics_run_id"]`. A troca vale para essa emissão.
- **not_published** indica lacuna. Mostre `failure`, `attempts` e as violações. O campo
  `last_valid_forecast_id` pode apontar para um corte anterior. Nessa situação
  `r.forecast` é `None` e chamadas que exigem uma emissão levantam `ValidationError`.

Uma revisão de modelos sem publicação tem seu próprio recibo em `app.get_review()`.
Uma mudança manual tem histórico em `app.list_model_configs()`. Use `r.hierarchy()` para
associar saídas à árvore. Uma consulta histórica lê as revisões das variáveis previstas
e os valores conhecidos até a sequência do lote. Isso distingue recargas com a mesma
data de disponibilidade. Preserve os registros antigos de fórmulas na aplicação.

## 3. Leia as evidências na ordem da decisão

Nas consultas abaixo, `r` é o relatório de uma emissão, `nome` é uma chave de
`r.inputs` e `saida` é um nome em `r.hierarchy().output`.

### Dados e modelos

```python
v = r.variable(nome)
print(v.history().tail())
print(v.characterization().summary)
print(v.decisions())
print(v.candidates())
print(v.rejections())
print(v.selection())
print(v.forecast().head())
if v.selection()["model_run_id"]:
    diagnostico = v.residuals()
    print(diagnostico.tests, diagnostico.acf)
```

- A caracterização descreve o histórico até o corte. `decisions()` registra as regras
  da proposta automática no prefixo inicial. Uma lista declarada pelo consumidor
  dispensa essa proposta. Entradas conhecidas não têm ranking ou resíduos de ajuste.
- O ranking marginal mostra CRPS em nível, cobertura, número de origens, substituições
  e pré-seleção. Compare a amostra antes de comparar os erros. O vencedor da árvore
  pode diferir do primeiro colocado individual. Na busca conjunta o ranking se refere
  à variante selecionada. A política pode ter sido aprovada em um corte anterior.
- `selection()` distingue a especificação aprovada da efetiva e identifica o componente
  ajustado. `residuals()` descreve a escala do modelo efetivo, inclusive janela e
  transformação. Os erros fora da amostra estão em `backtest()` e `realized()`.
- Para inspecionar as linhas internas por origem e alvo, configure
  `CompositionPolicy(store_backtest_rows=True, ...)` **antes da seleção**. As métricas
  agregadas podem existir mesmo com a tabela vazia. Em overrides sem avaliação,
  consulte `r.metrics(saida)["reason"]`. Evite atribuir ao substituto métricas do aprovado.

### Fator e busca conjunta

```python
f = r.factor()
print(f.temporal(), f.explained_variance())
print(f.loadings(), f.history().tail(), f.own_history().tail())
print(f.residual_correlations(include_factor=True))
print(f.forecast().head(), v.decomposition().head())
opt = r.optimization()
print(opt.winner(), opt.iterations(), opt.objective_history(), opt.rejections())
print(r.combinations())
```

O peso de extração constrói F. O coeficiente OLS e seu multiplicador definem a
sensibilidade efetiva. A parte própria é a diferença mensal, simples ou logarítmica,
menos a sensibilidade vezes F. `residual_correlations()` mede a correlação entre
essas partes próprias. Persistência de correlação sugere dependência remanescente.
Em `temporal()`, a sazonalidade e o coeficiente de reversão descrevem a referência.
Confira `model` para identificar a família realmente utilizada. A variância explicada
é uma medida de extração PCA e pode estar ausente.

A tabela `decomposition()` reconcilia em nível a média com `last + factor + own`,
também em log, após a transformação inversa por caminho. Em uma troca para nível
direto ela fica vazia. Para investigar uma tentativa rejeitada use as colunas
`last`, `factor`, `own`, `mean` e `horizon` disponíveis em `r.warnings()`.
Se não houver trajetórias compartilhadas arquivadas de F, `f.forecast()` fica vazia.

Na [busca conjunta](selecao_conjunta.md), compare `pairs_id`, MAE de H1, MAE acumulado,
CRPS, penalidade e rejeições. `best_eligible` acompanha o menor custo admissível
na ordem das propostas avaliadas. Uma referência mantida por falta de evidência
pode estar marcada como selecionada sem ser elegível. A busca piloto usa outro custo,
descrito em [ajuste do fator](ajuste_fator_comum.md). Sem busca, use `r.combinations()`
e o ranking marginal. A seleção interna não demonstra ganho futuro.

### Simulação e realizado

```python
sim = r.simulation()
print(sim.distributions(scope="input").head())
print(sim.quantiles(saida, (.05, .5, .95)))
print(sim.coherence_checks())
print(sim.compare_correlations(horizon=6, method="spearman"))
print(r.metrics(saida)["metrics"])
print(r.backtest(saida, cumulative=True).head())
print(r.realized().head())
analise = r.analyze(saida, 1)
print(analise["projection"].contributions)
if analise["error"] is not None:
    print(analise["error"].contributions, analise["error"].context_gap)
```

1. A faixa de `distributions()` é central de 95%. Probabilidade de caminho negativo
   e violação de média mínima são medidas distintas. `coherence_checks()` verifica cada
   agregado contra os filhos em todos os caminhos e horizontes. Quantis não são aditivos.
2. `correlation_matrix("historical")` usa pares de variações mensais sincronizadas.
   `correlation_matrix("simulated", horizon=6)` usa as variações H6 menos H5
   entre caminhos. H1 usa o último nível observado. As entradas em log usam diferenças
   de log. A comparação exclui as curvas conhecidas, mostra contagens por par e deixa
   indefinida a correlação de séries constantes ou com menos de três pares.
   A correlação histórica mistura regimes e sazonalidade. A simulada é condicional ao corte.
   A matriz da cópula em `r.forecast.dependency` trata outra etapa, anterior à recomposição.
3. `realized()` usa os primeiros fechamentos disponíveis **na data da consulta** e a
   árvore da emissão, com erro realizado menos média e CRPS empírico exato.
   Os sinais H1 só aparecem quando aquela emissão foi efetivamente monitorada.
   Para usar uma revisão específica, passe `actuals_version="revised"` e
   `available_at` com fuso a `analyze()`. Em Shapley confira `context_gap` e
   `reconciliation_error`. Para comparar políticas, use [replay](publicacao_e_replay.md)
   com cortes comuns e contabilize lacunas separadamente. As execuções simuladas ficam
   na base isolada do replay. Consulte `ReplayReport.events` para os recibos desse ensaio.

## 4. Logging e custo

Configure o logger uma vez na inicialização da aplicação. O exemplo emite JSON por linha.

```python
import json
import logging

class FormatoLab(logging.Formatter):
    def format(self, record):
        return json.dumps(record.lab, ensure_ascii=False, default=str)

logger = logging.getLogger("time_series_lab.execution")
handler = logging.StreamHandler()  # Ou logging.FileHandler("execucao.jsonl", encoding="utf-8").
handler.setFormatter(FormatoLab())
logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False
```

Passe `trace_level` ao construir o `MonthlyWorkflow` que executa o corte.

| Nível | Conteúdo |
|---|---|
| `off` | Desliga a telemetria nova. Preserva recibos, métricas e ranking estatístico. |
| `summary` | Padrão. Setup, estrutura recebida, progresso por variável e competência, tempos, tentativas e decisão. |
| `full` | Acrescenta eventos DEBUG por proposta conjunta, sensibilidade e rejeições de candidatos. Configure também o nível DEBUG do logger. |

| Eventos | Como acompanhar |
|---|---|
| `sync.input`, `replay.input`, `inputs.schema` | Confira intervalo, tamanho das séries, entradas previstas e conhecidas e vintages. Em `sync_workflow(..., source_label="realizados.csv")` a aplicação informa a origem. |
| `workflow.setup`, `replay.setup`, `graph.validated` | Confira janela, horizonte, políticas, semente, número de trajetórias e processos, hierarquia e entradas de cada folha. |
| `marginal.input.planned`, `marginal.input.dispatched`, `marginal.input.completed`, `marginal.input.selected` | Veja candidatos propostos, origens avaliadas, entradas concluídas sobre o total, duração, PID e especificação pré-selecionada. `marginal.progress` informa as tarefas em andamento depois de 15 segundos sem conclusão no pool. |
| `composition.combination.*`, `refit.input.*`, `sync.month.*`, `replay.batch.*`, `replay.scoring.*` | Acompanhe avaliação conjunta, ajuste para emissão, fechamentos e cálculo de métricas e dados do gráfico. |

Use `run_id` para reunir as linhas da mesma execução. `execution_id` identifica uma
operação dentro dela. `replay_policy` identifica o cenário em comparações de políticas.
O log de progresso traz metadados sobre as entradas, como nomes, datas e contagens.

### Acompanhar o erro acumulado de uma janela fixa

Para selecionar os modelos pela primeira vez, use o último mês fechado
como `initial_cutoff` de `dados` e informe os limites inclusivos em `calendar_window`.

```python
app.sync_workflow(workflow_id, arvore, dados, calendar_window=("2025-01", "2025-12"))
```

Escolha uma janela com realizado disponível e com cortes internos capazes de
projetar todos os meses. A linha de conclusão já inclui o modelo e, quando
a janela é informada, as métricas em texto. O formatador JSON acima também
expõe os campos estruturados. Se o workflow já existir, `sync.resuming`
mostra `model_selection=unchanged`. Use `review_models(..., calendar_window=...)`
para avaliar os candidatos no corte vigente. A política da revisão precisa
comportar a combinação vigente e uma alternativa.

Para avaliar as emissões históricas e o total da árvore, informe a janela no
replay. O parâmetro também está disponível na função
`run_monthly_backtest(dados, arvore, ...)`.

```python
relatorio = app.run_monthly_backtest(
    workflow_id,
    calendar_window=("2026-01", "2026-12"),
)
```

Cada linha `marginal.input.completed` traz `preselected_model`. Com a janela
informada, a mesma linha traz `calendar_window`, `mae_cumulative`,
`mape_cumulative_pct`, `n_cuts` e `n_pct_cuts`. Essas métricas usam os cortes
internos da seleção marginal. Quando há busca de combinações, confira os
modelos da composição selecionada em `selection.applied`. O evento
`replay.completed` traz as métricas das
emissões avaliadas para a raiz, em `calendar_scores[politica][saida]`. A janela
é diagnóstica e o critério de seleção continua o mesmo.

Por exemplo, o acumulado de janeiro a dezembro corresponde a H1–H12 para
um corte no dezembro anterior e a H2–H13 para um corte em novembro. Para
cada corte com todos os meses previstos e realizados, some cada lado da
comparação antes de calcular a diferença absoluta. A média dessas diferenças
é o MAE do acumulado. O MAPE é a média de
`100 * abs(realizado_acumulado - previsto_acumulado) / abs(realizado_acumulado)`.
Cortes com realizado acumulado zero entram no MAE e ficam fora do MAPE.
Campos sem cortes válidos aparecem como `null`. Com um único corte, o log
também traz `absolute_cumulative_error`.

Use `evaluation_end` para incluir realizados posteriores ao último corte
simulado quando o diário já os contém. Por exemplo, `end="2025-12-31"` e
`evaluation_end="2026-12-31"` avaliam as emissões até dezembro de 2025 com
os realizados de 2026. Esses realizados posteriores entram na avaliação
das emissões. Os modelos de cada corte usam o histórico disponível na época.

### Ativar o paralelismo por variável

No script do README, mantenha a chamada a `main()` protegida por
`if __name__ == "__main__"` e abra o motor com `open_engine(db, n_cpus=4)`.
Para executar diretamente a partir de um snapshot, use
`run_monthly_backtest(dados, arvore, formulas=formulas, n_cpus=4)`.

`n_cpus` é um inteiro positivo com padrão `1`. Em uma seleção inicial ou revisão,
o motor distribui o ajuste e a avaliação dos candidatos por variável prevista.
Usa até o menor valor entre `n_cpus` e o número de variáveis previstas. Os
processos auxiliares recebem as séries e especificações necessárias ao ajuste.
O processo principal controla a sequência mensal, os reajustes de rotina,
a avaliação conjunta, as fórmulas privadas e as gravações no SQLite. A
configuração vale para a instância do motor e pode variar entre execuções.

Cada processo tem custo de inicialização e memória. Para jobs pequenos, compare
o tempo com `n_cpus=1`. Adaptadores personalizados e metadados enviados aos
workers precisam ser serializáveis por `pickle`. Use um script Python para
executar no macOS com subprocessos.

Os tempos em milissegundos são medidos com relógio monotônico. Etapas aninhadas
se sobrepõem. A linha do tempo arquivada vai até a decisão dentro da transação.
O logger externo também recebe a conclusão da chamada ou o tipo da exceção.
Uma operação revertida não deixa recibo persistido. O reenvio idempotente mantém
o recibo original. Os eventos resumindo as tentativas são emitidos na decisão final.
Os ajustes internos de cada origem não gravam trajetórias de todos os candidatos.

A telemetria usa o próprio recibo SQLite, sem migração. Em lotes antigos os tempos,
o identificador e os rankings adicionais podem faltar. Não há reconstrução de
decisões anteriores ao diário de lotes. O motor não serializa código das fórmulas.
Os próprios nomes, valores e parâmetros são sensíveis. Controle o acesso aos logs e arquivos.

## 5. Exportação e validação

`to_frames()` devolve um dicionário de DataFrames. `to_json()` e `to_html()` retornam
texto e opcionalmente gravam em UTF-8. O modo padrão resume decisão e saídas.
`detail="full"` inclui históricos, perfis, resíduos, busca, decomposição, backtest disponível
e correlações para `horizon` (padrão H1). `include_realized=True` adiciona a avaliação
posterior. JSON representa medidas ausentes por `null`. O HTML é autocontido.
A exportação completa pode ser grande. Faça-a sob demanda e mantenha os caminhos
brutos no repositório de origem.

### Como ler o HTML interativo

Com o motor aberto e a emissão inicial do exemplo da seção 1, grave o arquivo fora
do diretório temporário para consultá-lo depois.

```python
original = app.inspect_execution("demo", forecast_id=initial["forecast_id"])
original.to_html("execucao.html", detail="full", include_realized=True, horizon=1)
```

Abra `execucao.html` no navegador. O arquivo inclui os gráficos, estilos e um
script local para os controles. Funciona offline. Com JavaScript desativado,
a primeira série e as tabelas permanecem acessíveis. Proteja o arquivo como os dados
de origem, pois a versão completa inclui históricos e pode conter realizados.

1. **Previsão mensal.** Comece pelo total. Clique no gráfico ou escolha um mês e
   troque a série para examinar uma folha ou uma entrada. O mês permanece selecionado.
   A linha mostra a média. As faixas centrais de 50% e 95% usam os quantis
   empíricos `q25` e `q75`, `lower` e `upper`, calculados sobre os caminhos
   arquivados de cada mês. Não some os limites das folhas para obter os do total.
   O cartão das entradas com decomposição mostra o último nível e os efeitos
   acumulados do fator e da parte própria.
2. **Pontos de atenção.** Confira tentativas rejeitadas, substituições e desvios
   observados. Uma trajetória negativa pode ocorrer mesmo com média positiva.
   Verifique a regra de publicação antes de interpretar isso como violação.
   Em uma lacuna, o relatório mostra o diagnóstico sem reapresentar uma emissão antiga.
3. **Método.** Verifique o modelo efetivo de cada entrada e, quando houver,
   a sensibilidade e a projeção do fator. Compare o custo da seleção com o da
   referência nos mesmos pares. A variância explicada pelo fator mede movimento
   conjunto histórico. O ganho de previsão exige avaliação em novos cortes.
4. **Validação.** Confira a cobertura interna do total em cada horizonte junto
   com o número de pares. Com `n=0`, a cobertura é desconhecida. A avaliação
   posterior das saídas usa os fechamentos disponíveis na data da consulta.
   Um erro positivo indica subestimação. O escore `z` aparece quando o fechamento
   registrou uma surpresa para aquela emissão. Para incorporar novos realizados,
   exporte novamente com o mesmo `forecast_id`.
5. **Dados técnicos.** Os links abrem as tabelas de origem. O parâmetro
   `horizon` da exportação escolhe o mês da comparação de correlações. Mudar
   o mês no gráfico só muda a leitura da previsão. Nenhuma interação refaz o ajuste.

### Inspecione uma variável ao longo do backtest

O HTML da execução mostra a previsão arquivada de um único corte. Com
`include_realized=True`, o seletor de série também mostra, para cada entrada,
os primeiros realizados dos fechamentos posteriores e a contagem dentro da
faixa de 95%. O denominador inclui somente meses com realizado.

Para navegar pelos cortes de um backtest, exporte o resultado do replay.

```python
backtest = app.run_monthly_backtest(workflow_id)
backtest.to_html("backtest.html")
```

Para navegar pela estrutura de cálculo em tela cheia, capture o grafo ao executar
o backtest.

```python
backtest = app.run_monthly_backtest(workflow_id, include_graph=True)
backtest.to_html("backtest-grafo.html")
```

O controle flutuante **Corte** muda a data de todo o painel. O menu **Backtest**
reúne política, série, seleção direta do corte e opções para recolher ou expandir
grupos. A seleção em **Série** destaca o nó correspondente e expande seu grupo
quando necessário. Clicar em uma entrada ou saída no grafo também atualiza a
seleção em **Série**. Os nós mostram os valores disponíveis naquele corte,
incluindo entradas previstas, entradas dadas,
constantes, operações e resultados. As setas indicam a operação. Na subtração,
divisão e potência, os números indicam a ordem dos operandos. Clique em uma
entrada prevista para abrir a janela flutuante de projeção e realizados.
No desktop, arraste a janela pela barra de título ou redimensione pelo canto
inferior direito. O controle **Organizar janelas**, ao lado do zoom, distribui
os painéis abertos sem sobreposição. No desktop, reduzir o zoom também reduz os
painéis e libera espaço no canvas. Em telas estreitas,
alterne entre os painéis na barra **Janelas abertas**. O gráfico continua visível durante
o ajuste de parâmetros. Feche uma janela com o botão × ou a tecla Esc.
Uma entrada dada mostra o valor observado no nó e o calendário planejado no
gráfico. Uma operação intermediária ou constante abre seu valor no corte e
mantém a série selecionada para a projeção acumulada.

Arraste o fundo do canvas para navegar e use a roda do mouse ou os botões
para ampliar. Os nós usam posições fixas e encaixam em posições livres
durante o arraste. **Enquadrar** restaura o layout inicial. Grupos e subtotais
da árvore têm controles de expansão. Os grupos começam recolhidos quando
o grafo tem mais de 28 nós. Uma entrada compartilhada continua visível enquanto
houver um caminho visível que a use.

O botão **Acumulado** mostra a série selecionada no grafo ou no menu **Backtest**,
com o total da árvore como seleção inicial. A janela usa o intervalo inclusivo entre
**De** e **Até**. Se o intervalo atravessa o corte, soma os valores já disponíveis
no diário até o corte à projeção dos meses seguintes. Para calcular a faixa de
95%, soma os meses em cada trajetória e só depois calcula os quantis.
Um mês histórico ausente ou um horizonte sem previsão deixa o acumulado em aberto.

No **Acumulado**, o ícone de barras abre a comparação por corte para a mesma
série, janela de calendário e política selecionada. A barra de projeção usa
o realizado disponível no corte para a parte histórica e a previsão emitida
para os meses seguintes. A barra de realizado usa esse mesmo histórico e os
primeiros realizados posteriores do replay. O erro é o realizado menos a
projeção e tem escala própria no mesmo gráfico. Janelas totalmente históricas
mostram apenas o realizado. Janelas incompletas ficam sem erro, e **Valores por
corte** mostra os números exatos de cada barra.

No grafo, **Σ** mostra a projeção acumulada e **R** o realizado. Com pares
disponíveis, **Δ** indica realizado menos projeção na janela **De–Até** e
`Δ*` compara só os meses posteriores ao corte que já têm os dois valores.
Passe o mouse sobre o indicador para ver o período e a cobertura. O traço
indica cobertura incompleta. A prévia de modelo fica na inspeção.

O botão **MAE** abre o resumo em H1 por nível, ponderado pela quantidade de
pares avaliáveis de cada saída. Na mesma janela, escolha o horizonte e consulte
o MAE de cada saída do replay. A segunda tabela
mostra o MAE dos candidatos por entrada e das combinações por saída e nível,
com a evidência interna da seleção associada ao corte. Com uma política de
um vencedor por entrada, a seleção ainda testa vários candidatos individuais
e normalmente avalia uma única combinação na árvore. Os MAEs da seleção
usam as origens internas. Os MAEs do replay usam as emissões do experimento.

O grafo é opcional porque a exportação revela a estrutura das fórmulas e os
valores dos nós, o treino e os cenários calculados. O código das funções privadas fica na aplicação. Trate o HTML
como dado da mesma sensibilidade que os históricos. Um valor indisponível no
corte aparece como um traço.

Na inspeção do grafo, abra **Screening** e escolha a entrada prevista. Compare
ACF e PACF no nível, na primeira diferença, após retirar a tendência linear ou
nos resíduos do modelo emitido, quando disponíveis. As barras destacam os lags
que excedem a faixa indicativa. **Valores por lag** mostra os números.

Quando a seleção usa a política guiada, **Amostra usada pelo screening** mostra
o histórico resumido do corte usado para propor candidatos e o limiar usado
pela regra. A tabela preserva o motivo, a evidência e os candidatos pontuados.
No caso básico, o screening preserva as 27 especificações fixas e pode
acrescentar ARIMA com lags AR/MA esparsos e SARIMA. A regra usa picos de ACF/PACF
depois de retirar tendência linear ou tomar a primeira diferença. Para propor
um período sazonal, procura picos positivos no período e no dobro do período
na ACF sem tendência, com pelo menos três ciclos completos. O período pode
variar por entrada. A tabela registra o primeiro corte, o sinal e os modelos
efetivamente pontuados. Para disputar a pré-seleção, o candidato acrescentado
precisa reduzir o CRPS em ao menos três origens comuns ao melhor modelo fixo.
O replay pontua a adição somente a partir do corte em que surgiu a evidência.
A política `CandidatePolicy(exhaustive=True, max_candidates=None)` mantém a
grade fixa para comparar as duas abordagens.
Para reproduzir a seleção com a triagem num workflow criado antes dela, use
uma política de replay com `candidate_policy=CandidatePolicy.full_catalog()`.
A ficha do modelo exibe AIC, AICc e BIC quando o ajuste os fornece.

Na inspeção de uma entrada prevista ou folha derivada, o ícone **Ampliar gráfico
e mostrar treino** inclui o realizado dentro da janela de ajuste e os valores
ajustados até o corte. O ajuste de uma folha composta aplica a fórmula aos
ajustes das entradas nos meses em comum e aos valores conhecidos na época.
Nas entradas com fator comum, o ajuste recompõe o nível a partir da diferença
própria e do fator daquele mês.

O ícone **Comparar modelos** abre os candidatos da seleção associada ao corte.
Em folhas com várias entradas, escolha a variável a substituir. O MAE, CRPS,
cobertura, viés e número de pares da tabela referem-se à seleção interna
da entrada. Escolha um H específico ou **H13–H24**. A faixa agrupa pares
observados de `origem × horizonte`, e o viés é a média de realizado menos
previsão. Origens em que houve substituição ficam fora dessa comparação.
Clique em um candidato para ver a prévia e sua ficha com as
equações, os parâmetros e o estado no corte. A prévia de uma folha substitui
uma entrada por vez e mantém os demais caminhos da emissão. Quando a
especificação não está disponível ou o candidato perde elegibilidade no corte,
a tabela informa o motivo.

Em **Ajustar parâmetros**, cada slider percorre valores discretos calculados
pelo motor para o HTML offline. Cada cenário varia um parâmetro por vez.
O gráfico usa a trajetória média e a faixa de 95% do cenário. MAE, CRPS e
cobertura usam apenas os pares com realizado naquele corte. Nenhuma escolha
ou ajuste é gravado. **Voltar à emissão** restaura a previsão publicada.

Selecione **Política**, **Série** e **Data de corte**. O gráfico marca o corte
na régua de datas e mostra os meses projetados, a média, a faixa central de
95% e os realizados disponíveis. Abra **Valores de cada mês** para ver os limites
e saber se o valor ficou dentro da faixa.

**Cobertura deste corte** divide o número de realizados dentro da faixa pelo
número de meses com previsão e realizado naquele corte. **Cobertura por horizonte**
usa vários cortes da mesma política. H1 reúne todas as previsões de um mês à
frente. H2 reúne as de dois meses à frente. Um denominador zero aparece como
um traço. As contagens usam os pares disponíveis em cada política. Para comparar
somente pares comuns às políticas, use `by_horizon` para as saídas e
`input_comparison` para as entradas. Para uma entrada conhecida, a faixa pontual
mostra o valor planejado no corte e a cobertura indica se o realizado coincidiu
com esse valor.

Execute `uv run python -m pytest tests/test_execution_report.py` para conferir recarga,
identidade da emissão, causalidade, lacunas, alternativas, configuração manual e exportações.
