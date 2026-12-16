# API mensal com SQLite

Com uma política de publicação ativa, um fechamento pode concluir sem nova emissão.
Consulte `get_publication()` antes de usar a última previsão como atual.
[Contratos, alternativas qualificadas, replay, calibração e novos modelos](publicacao_e_replay.md)

A aplicação pode importar `time_series_lab` e usar `open_engine()` para abrir
`time_series_lab.sqlite3` no diretório corrente. Passe um caminho explícito para manter a
base no diretório de dados da aplicação. O construtor `ForecastEngine(repository=...)`
continua aceitando o repositório da aplicação.

## Inicializar a previsão e registrar a árvore

Uma folha da árvore é uma saída calculada por uma fórmula. Cada folha pode depender de
várias entradas, e uma entrada pode alimentar várias folhas. Neste exemplo, a folha `y`
calcula $A\cdot B\cdot C+D$, e a folha `adjustment` calcula $0{,}2D$. Ambas usam a mesma
série `d`.

| Folha | Variáveis previstas | Variáveis conhecidas |
|---|---|---|
| `y` | `a`, `c`, `d` | `b` |
| `adjustment` | `d` | — |

### Da hierarquia de negócio aos históricos

O desenho relacional identifica as chaves, as cardinalidades e os vínculos que atravessam
a carga do banco de origem para o motor. [Relacionamentos dos bancos](relacionamentos_banco.md)

No exemplo, o banco de origem tem cinco tabelas. `nodes` guarda os nós, seus pais e a
referência de fórmula nas folhas. `leaf_inputs(node_id, input_name)` associa folhas a
entradas. `inputs` identifica o modo de cada entrada. `actuals(input_name, month, value)`
guarda os valores mensais efetivamente realizados. `calendar(input_name, target, as_of, value)`
guarda as versões divulgadas de entradas conhecidas.

Antes de selecionar, a aplicação parte do nó raiz e percorre seus descendentes com uma
consulta recursiva. Em cada folha, lê os vínculos em `leaf_inputs`. Em seguida, reúne as
entradas distintas e busca o histórico de cada uma até o corte. Aqui, três séries previstas
entram na seleção. `d` é lida uma única vez, mesmo aparecendo em duas folhas. `b` traz o
realizado para o passado e os valores do calendário disponíveis em cada origem do
backtest. [Consultas e criação do banco de origem no exemplo](../examples/sqlite_monthly.py)

O banco de origem é da aplicação. Em `budget.sqlite3`, o motor persiste as versões da árvore,
os históricos previstos em `series` e `series_revisions`, os vínculos do workflow em
`workflow_series` e os dados conhecidos em `known_actuals` e `known_vintages`. A tabela
`leaf_inputs` é do exemplo de origem. A API atual recebe os históricos já carregados e
reconstrói as dependências da fórmula quando monta o grafo.

### De onde vem `x` na fórmula

Em `lambda x: x["a"] * x["b"] * x["c"] + x["d"]`, **`x` é um dicionário de
`ForecastVariable` criado pelo motor**. `MonthlyWorkflow` registra as séries passadas,
monta as entradas conhecidas e chama a função associada ao `(formula_id, formula_version)`
de cada folha, passando um dicionário com todas as entradas do workflow. A fórmula acessa
as chaves de que precisa. `x["a"]` representa a série prevista `a` e `x["b"]` representa
o histórico e o calendário conhecido de `b`. Se duas folhas têm séries distintas que o
negócio chama de A, use chaves distintas, como `item_1/a` e `item_2/a`. A função devolve uma
expressão. Quando o motor avalia a expressão, cada entrada recebe os valores do corte e
do caminho em questão. As duas fórmulas referenciam o mesmo nó para `d` e, portanto, os
mesmos valores em cada trajetória. [Montagem do grafo](../src/time_series_lab/monthly_workflow.py)

### Exemplo executável

Execute a partir da raiz do repositório. A origem sintética já contém 57 meses iniciais
e os dois lotes seguintes. O banco do motor é criado em um diretório temporário novo.
Conserve `source`, `modes` e `database` ao executar os blocos seguintes.

```python
from pathlib import Path
from tempfile import mkdtemp

from examples.sqlite_monthly import (
    CUTOFF, WORKFLOW_ID, load_leaf_inputs, load_tree, make_demo_source, read_initial_data,
)
from time_series_lab import CandidatePolicy, CompositionPolicy, MonthlyWorkflow, open_engine

source = make_demo_source()
tree = load_tree(source)
by_leaf, modes = load_leaf_inputs(source, tree)
histories, known_actuals, vintages = read_initial_data(source, modes, CUTOFF)
print(by_leaf)

formulas = {
    ("item-cost", "1"): lambda x: x["a"] * x["b"] * x["c"] + x["d"],
    ("adjustment", "1"): lambda x: 0.2 * x["d"],
}

database = Path(mkdtemp(prefix="time-series-budget-")) / "budget.sqlite3"
with open_engine(database) as engine:
    workflow = MonthlyWorkflow(engine, formulas=formulas)
    inicial = workflow.start_workflow(
        WORKFLOW_ID, tree, histories, known_actuals=known_actuals, vintages=vintages,
        candidate_policy=CandidatePolicy(max_candidates=4, simulation_paths=120),
        composition_policy=CompositionPolicy(
            max_combinations=4, n_backtest_paths=160, coverage_range=None,
        ),
    )
    print(inicial.targets[0], inicial.targets[-1], inicial.forecast_id)
```

Históricos e alvos usam o último dia do mês à meia-noite no mesmo fuso. As entradas aleatórias
são séries pandas ou `TimeSeries`. Cada entrada conhecida tem uma série de valores realizados
e uma sequência de `KnownVintage(input_name, target, as_of, value)`. O calendário disponível
no corte deve cobrir os 24 alvos. As versões históricas precisam cobrir os alvos do backtest.
Por padrão, a seleção inicial usa treino inicial de 30 meses, horizonte de 24 e avanço mensal.
Cada entrada aproveita seu histórico. Avalie a quantidade de evidência em
`get_backtest_metrics()["metrics"]["by_horizon"][h]["n"]`, quando houver métricas para a saída.
Uma entrada com somente zeros observados pode iniciar com projeção pontual em zero.
[Históricos diferentes e séries intermitentes](metodo_composicao_probabilistica.md#históricos-de-comprimentos-diferentes-e-séries-intermitentes)
`selected_run` aceita um `CompositionRun` causal compatível com o grafo, com os modelos já
armazenados na base e ajustados às revisões atuais.

`target` é o mês ao qual o valor se aplica. `as_of` é o instante em que ele ficou disponível.
Se um valor de junho foi divulgado em março e revisado em maio, uma origem de abril usa a
versão de março. Uma origem após a revisão usa a versão de maio.

Cada folha referencia uma fórmula por identificador e versão. A aplicação reenvia o registro
das fórmulas ao reiniciar. Grupos e total somam seus filhos. Uma mesma entrada pode ser usada
em várias folhas. A aplicação deve incrementar a versão se alterar a fórmula, inclusive
implementações chamadas indiretamente por ela. O banco guarda a estrutura de negócio e os
hashes das expressões. As funções Python ficam na aplicação.

## Fechar o mês

Neste exemplo, o histórico termina em setembro de 2024. O primeiro lote é outubro de
2024, com um realizado por entrada. `read_month()` separa os realizados de `a`, `c` e
`d`, o `b` aplicado naquele mês e as novas versões do calendário divulgadas entre os
dois cortes. Para retomar após uma falha ou perda da resposta, reenvie o mesmo lote.

```python
from examples.sqlite_monthly import FIRST_MONTH, read_month

mes = FIRST_MONTH
realizados, conhecidos_mes, novas_versoes = read_month(source, modes, mes)
with open_engine(database) as engine:
    workflow = MonthlyWorkflow(engine, formulas=formulas)
    result = workflow.close_month(
        WORKFLOW_ID, mes, realizados, conhecidos_mes, vintages=novas_versoes,
    )
    nova = workflow.get_latest_forecast(WORKFLOW_ID)
    pontuacao_y = next(s for s in result["scores"] if s["output_name"] == "y")
    print(pontuacao_y["actual"], pontuacao_y["pit"], pontuacao_y["signals"])
```

- O fechamento usa o forecast anterior de um passo, persiste PIT, CUSUM e EWMA e publica
  24 meses após reajustar as especificações elegíveis. Quando chega a primeira ocorrência
  em uma série antes invariável, o motor passa para o baseline empírico, até uma seleção
  posterior. A edição registra o ajuste efetivo em `selected_model_runs`, e
  `selection_run_id` preserva a decisão que a embasou. A dependência aprovada permanece
  em vigor, e caminhos pontuais mantêm variância zero.
- O commit reúne valores realizados, calendário, ajustes, previsões, estado dos detectores e
  ponteiro de publicação. Se houver falha, repita o mesmo pedido. O reenvio idêntico devolve o
  resultado anterior com `idempotent_replay=True`. Um conteúdo diferente para o mesmo mês gera
  conflito. Novas versões de calendário têm data de divulgação entre o corte anterior
  (exclusivo) e o atual (inclusivo) e podem ter alvos futuros.

## Consultar uma publicação e sua árvore

```python
with open_engine(database) as engine:
    workflow = MonthlyWorkflow(engine, formulas=formulas)
    fechamento = workflow.get_closing(WORKFLOW_ID, mes)
    publicada = engine.get_composed_forecast(fechamento["previous_forecast_id"])
    arvore = workflow.get_hierarchy(WORKFLOW_ID, publicada.metadata["hierarchy_id"])
    limites = publicada.distributions[arvore.root.output_name].quantile([0.025, 0.975])
    intervalo_para_o_mes = limites[:, 0]
```

`activate_hierarchy("budget", nova_arvore)` remonta o grafo com as mesmas entradas e
especificações, publica uma previsão no corte corrente e reinicia os detectores. Previsões
e árvores anteriores continuam acessíveis por ID. Um conjunto diferente de entradas exige
um novo workflow.

### Explicar a projeção de um mês com valores de Shapley

`MonthlyWorkflow.explain_projection()` explica uma folha, grupo ou total pelo nome
da saída. O método compara o mês escolhido com os últimos realizados de cada entrada
no corte da emissão. Os valores de referência ficam associados àquela edição,
inclusive após uma recarga retroativa.

```python
with open_engine(database) as engine:
    workflow = MonthlyWorkflow(engine, formulas=formulas)
    impacto = workflow.explain_projection(WORKFLOW_ID, output="total", period=1)
    print(impacto.target, impacto.baseline_mean, impacto.forecast_mean)
    print(impacto.contributions)
```

No exemplo, o impacto de `b` atribui a diferença entre o calendário divulgado para
o alvo e o último `b` realizado. O impacto de `d` inclui sua participação nas duas
folhas. Use `baseline={"a": 10.0, "b": 1.17, "c": 4.0, "d": 2.0}` para comparar
com valores planejados. Para consultar uma edição anterior com trajetórias arquivadas,
informe `forecast_id` e mantenha a versão original das fórmulas registrada.
[Formulação matemática e API de baixo nível](engine_api.md#impacto-das-entradas-em-uma-projeção)

### Explicar o erro no fechamento e a partir de uma data-base

O fechamento mensal inclui atribuição por variável em `score["attribution"]` para
cada folha, grupo e total. Isso vale tanto para `close_month()` quanto para uma
`reload_history()` que fecha o mês seguinte. Nos dois casos, `get_closing()` devolve
o resultado arquivado com a edição usada para pontuar o mês; reenviar o lote devolve
a mesma atribuição.

```python
with open_engine(database) as engine:
    workflow = MonthlyWorkflow(engine, formulas=formulas)
    fechamento = workflow.get_closing(WORKFLOW_ID, mes)
    score = next(s for s in fechamento["scores"] if s["output_name"] == "total")
    if score["attribution"]["status"] == "ok":
        print(score["attribution"]["projection"]["contributions"])
        print(score["attribution"]["error"]["contributions"])
```

Para analisar um mês a partir de um corte anterior, use `analyze_month()`. Aqui
`CUTOFF` é a data-base da primeira publicação e `mes` é a competência analisada.
O período também pode ser um horizonte inteiro contado a partir da edição escolhida.

```python
with open_engine(database) as engine:
    workflow = MonthlyWorkflow(engine, formulas=formulas)
    analise = workflow.analyze_month(
        WORKFLOW_ID, output="total", base_date=CUTOFF, period=mes,
    )
    print(analise["projection"].contributions)
    erro = analise["error"]
    if erro is not None:
        print(erro.forecast_mean, erro.actual, erro.error, erro.contributions)
```

`base_date` seleciona a última edição arquivada **naquele corte**. Se houve
republicação no mesmo corte, use `forecast_id` para especificar a edição que você
quer comparar. Sem esses dois argumentos, o método usa a publicação vigente.
Antes de fechar o alvo, a consulta retorna a atribuição da projeção e `error=None`.
Por padrão, depois do fechamento ela usa os realizados originais. Para usar valores
corrigidos, passe `actuals_version="revised"` e, se quiser reproduzir um ponto no
tempo, `available_at=<instante com fuso>`. A consulta lê a previsão, a árvore e os
realizados arquivados. Os detectores só avançam no fechamento operacional.

O erro é assinado, `realizado - média prevista`. Contribuições positivas indicam
quanto a entrada puxou o realizado para cima em relação à projeção. Para fórmulas
mensais como `a * b * c + d`, as contribuições somam o erro, salvo arredondamento.
Se uma transformação usar outros períodos, `context_gap` identifica a diferença
entre o contexto dos caminhos publicados e o cálculo do realizado com as entradas
da competência. Previsões antigas sem trajetórias de entrada ficam com atribuição
indisponível no fechamento. Caso uma substituição gere um valor indefinido, como
uma divisão por zero, o fechamento registra que aquela explicação está indisponível
ou incompleta e preserva a pontuação operacional.
[Método e exemplo matemático](engine_api.md#impacto-no-erro-de-projeção)

## Recarga completa e revisão retroativa

Uma extração mensal pode trazer o próximo realizado e corrigir competências já fechadas.
Por exemplo, a carga de outubro pode trazer `A[outubro]` pela primeira vez e corrigir
`D[agosto]`. A competência do valor e a data em que a revisão ficou disponível
precisam ser registradas separadamente.

`reload_history()` recebe um snapshot completo dos realizados de cada entrada declarada.
Use `close_month()` quando a origem entregar somente os realizados da competência nova.
Os dois métodos registram versões no mesmo banco e podem ser usados no mesmo workflow.

### Aplicar um snapshot completo

| Diferença encontrada na carga | Tratamento |
|---|---|
| Históricos e calendário iguais | Registrar a chegada da carga e manter a publicação vigente. O reenvio do mesmo lote devolve o resultado anterior. |
| Apenas o próximo mês | Avaliar o realizado contra a previsão já publicada para esse mês, avançar o corte e emitir os próximos 24 meses. |
| Apenas correções anteriores | Manter o corte, criar novas revisões das séries afetadas e publicar uma nova edição para os mesmos 24 alvos. |
| Próximo mês e correções anteriores | Pontuar o novo realizado contra o forecast anterior, incorporar o snapshot completo e emitir os próximos 24 meses a partir do novo corte, na mesma transação. |
| Calendário muda em um dos 24 alvos | Publicar com os valores conhecidos da nova divulgação e reutilizar os ajustes ainda compatíveis. |
| Lacuna, exclusão, duplicidade ou mudança de identidade de uma entrada | Reter a carga para validação. Ausência de um mês no arquivo pode indicar uma extração incompleta. |

1. A aplicação percorre as folhas e carrega os históricos por entrada distinta. Cada
   série deve conter valores finitos e fins de mês ordenados, únicos e sem lacunas, no
   fuso do workflow. As séries podem ter inícios diferentes e devem terminar no mesmo
   mês, vigente ou imediatamente seguinte. Para recuperar vários meses, envie snapshots
   sucessivos, cada um até o seu próprio corte e com os dados disponíveis naquele instante.
2. O motor compara o snapshot com os valores correntes. `changes` fornece `input_name`,
   `target`, `previous_value` e `new_value`. Para uma competência inédita,
   `previous_value` é `None`. `series_revisions` informa as revisões anterior e nova das
   séries previstas alteradas. A revisão de um realizado conhecido entra no mesmo histórico
   de versões. Uma nova divulgação de calendário entra em `vintages`.
3. O motor mantém as especificações e a dependência da seleção aprovada, reajusta os modelos
   que precisam de novas estimativas e, quando necessário, recompõe os 24 alvos. O calendário
   usa divulgações disponíveis até `available_at`. Para uma divulgação inédita, `as_of` deve
   estar entre a disponibilidade do último lote e a do lote recebido, inclusive. O mesmo
   instante de divulgação para a mesma entrada e alvo exige o mesmo valor.
4. A carga, os ajustes, a nova previsão e o fechamento eventual são registrados em uma única
   transação. Informe um `batch_id` estável e um `available_at` com fuso, igual ou posterior ao
   corte e à última carga. Cargas com o mesmo instante seguem a ordem de aceitação. Reenviar
   o mesmo ID e conteúdo devolve o resultado gravado com `idempotent_replay=True`. Conteúdo
   diferente sob o mesmo ID gera conflito.

O exemplo abaixo continua após o primeiro `close_month()` deste guia. A origem corrige
`d` desse mês. A recarga reemite a projeção no mesmo corte. Em produção, `available_at`
vem da extração, e o `UPDATE` ilustrativo equivale à revisão recebida do sistema de origem.

```python
import pandas as pd

valor_anterior = source.execute(
    "SELECT value FROM actuals WHERE input_name='d' AND month=?", (mes.isoformat(),)
).fetchone()[0]
source.execute(
    "UPDATE actuals SET value=? WHERE input_name='d' AND month=?",
    (valor_anterior + 0.8, mes.isoformat()),
)
source.commit()
previstas, conhecidos, calendario = read_initial_data(source, modes, mes)
recebido_em = mes + pd.Timedelta(days=2)

with open_engine(database) as engine:
    workflow = MonthlyWorkflow(engine, formulas=formulas)
    carga = workflow.reload_history(
        WORKFLOW_ID, batch_id=f"extracao-{mes:%Y-%m}-r2", available_at=recebido_em,
        histories=previstas, known_actuals=conhecidos, vintages=calendario,
    )
    print(carga["changes"], carga["previous_forecast_id"], carga["forecast_id"])
    valores_no_fechamento = workflow.get_actuals_as_of(WORKFLOW_ID, mes)
    revisado = workflow.score_revised_month(WORKFLOW_ID, mes, available_at=recebido_em)
    pontuacao = next(s for s in revisado["scores"] if s["output_name"] == "y")
    print(valores_no_fechamento["d"].loc[mes], pontuacao["original_z"], pontuacao["revised_z"])
```

### Fechar o próximo mês e corrigir um realizado no mesmo lote

Continue a partir do exemplo anterior. A segunda extração inclui os realizados de novembro
e corrige o `b` aplicado em outubro. O `b` divulgado para meses futuros continua vindo
da tabela `calendar`. O snapshot deve incluir todas as entradas até novembro, inclusive
as que só ganharam o novo mês.

```python
proximo_mes = mes + pd.offsets.MonthEnd()
source.execute(
    "UPDATE actuals SET value=value+0.02 WHERE input_name='b' AND month=?",
    (mes.isoformat(),),
)
source.commit()
previstas, conhecidos, calendario = read_initial_data(source, modes, proximo_mes)
id_lote = f"extracao-{proximo_mes:%Y-%m}-r1"

with open_engine(database) as engine:
    workflow = MonthlyWorkflow(engine, formulas=formulas)
    publicada = workflow.get_latest_forecast(WORKFLOW_ID)
    lote = workflow.reload_history(
        WORKFLOW_ID, batch_id=id_lote, available_at=proximo_mes + pd.Timedelta(days=2),
        histories=previstas, known_actuals=conhecidos, vintages=calendario,
    )
    novembro = workflow.get_closing(WORKFLOW_ID, proximo_mes)
    assert lote["closed_month"] == proximo_mes and lote["retroactive"]
    assert novembro["previous_forecast_id"] == publicada.forecast_id
    assert workflow.get_reload(WORKFLOW_ID, id_lote)["forecast_id"] == novembro["forecast_id"]
    print(lote["changes"])
```

O lote tem cinco alterações neste exemplo. Quatro são os primeiros valores de novembro
para `a`, `b`, `c` e `d`. A quinta é a correção de `b` em outubro. Os detectores processam
o realizado de novembro uma vez. Para inspecionar o efeito acumulado das correções de `b`
e `d` em outubro, consulte `score_revised_month(WORKFLOW_ID, mes)` dentro do workflow.

### Consultar o recibo e recuperar versões

`get_reload(workflow_id, batch_id)` devolve o recibo de um lote. O SQLite migra bases
anteriores na abertura e registra uma versão inicial com os dados correntes, disponível a
partir do instante da migração ou do corte existente, o que for mais tarde. Workflows novos
registram a primeira base como disponível no corte inicial. `get_actuals_as_of()` sinaliza
indisponibilidade se a consulta for anterior à primeira base registrada. Para `close_month()`,
que recebe apenas a competência, o diário usa o fim do mês ou a última disponibilidade já
registrada, o que for mais tarde. Use a recarga se a origem informar o instante da entrega.

### Monitoramento e backtest após a revisão

O PIT operacional de um mês usa o realizado recebido naquele fechamento e a
distribuição que já havia sido publicada para ele. Uma correção posterior fica
associada a esse mês como **revisão de dado**. Para medir seu efeito, recalcule (Y)
com os novos realizados e compare-o à **mesma distribuição arquivada**, em uma
avaliação revisada. `score_revised_month()` faz essa comparação sob demanda, usando a
árvore e a previsão do fechamento arquivado. Reabra o serviço com as versões históricas
das fórmulas necessárias. CUSUM e EWMA operacionais avançam uma vez por competência nova.

Para seleção de modelos, uma origem histórica deve receber as versões que já
estavam disponíveis naquela data. Usar a base corrigida de hoje em todos os cortes
produz uma avaliação retrospectiva sobre a base atualizada. Uma alteração da base de
avaliação torna obsoletas as aprovações ainda pendentes. Após uma revisão retroativa,
`review_models()` identifica seus resultados como exploratórios e `approve_selection()`
bloqueia a promoção. A seleção com reconstrução de dados por origem fica para uma próxima etapa.
[Relacionamentos e histórico de cargas](relacionamentos_banco.md#3-cargas-com-revisões-retroativas)

## Consultar o backtest da seleção por folha

`MonthlyWorkflow.get_backtest_metrics()` consulta as métricas que embasaram a
seleção associada a uma previsão. Use o nome da saída cadastrado na árvore.

```python
with open_engine(database) as engine:
    workflow = MonthlyWorkflow(engine, formulas=formulas)
    resultado = workflow.get_backtest_metrics(WORKFLOW_ID, output="y", base_date=CUTOFF)
    if resultado["metrics"] is not None:
        folha = resultado["metrics"]
        print(folha["crps"], folha["coverage"])
        print(folha["by_horizon"][24])
```

Sem data-base ou ID, a consulta usa a publicação vigente. `base_date` escolhe
a última edição daquele corte. Use `forecast_id` para escolher uma edição
específica. Reajustes mensais mantêm o vínculo com o backtest da seleção.
Quando uma troca de fórmula ou de árvore gera uma edição sem backtest
arquivado, o método retorna `metrics=None` e informa o motivo em `reason`.
[Campos do retorno e API do motor](engine_api.md#métricas-de-backtest-da-combinação-selecionada)

Com `CompositionPolicy(store_backtest_rows=True)`, consulte as células da edição
com `workflow.get_backtest_rows(WORKFLOW_ID, output="y", base_date=CUTOFF)`.
Passe `cumulative=True` para os erros e intervalos acumulados a partir de cada
origem. O histórico fica vinculado à seleção publicada.

## Revisar e aprovar a seleção

`review_models()` compara a combinação vigente e alternativas nas mesmas origens e versões do
calendário. A revisão reaproveita as políticas iniciais por padrão. O fechamento recomenda
revisão no fim do trimestre ou se um sinal de CUSUM ou EWMA acompanhar três surpresas
consecutivas na direção do sinal. A aplicação decide quando rodar o backtest.
A [revisão configurável por entrada](selecao_mensal_configuravel.md) também pode ser
executada após cada fechamento e acrescenta critérios de H1 e do acumulado.

```python
with open_engine(database) as engine:
    workflow = MonthlyWorkflow(engine, formulas=formulas)
    revisao = workflow.review_models(WORKFLOW_ID)
    atual, alternativa = revisao["incumbent"], revisao["challenger"]
    raiz = revisao["root_output"]
    desempenho = alternativa["by_output"][raiz]
    print(atual["aggregate_normalized_crps"], alternativa["aggregate_normalized_crps"])
    print(desempenho["coverage"], desempenho["by_horizon"][24])
    gravada = workflow.get_review(WORKFLOW_ID, revisao["review_id"])
```

Após a revisão humana, registre a decisão enquanto o corte e a árvore da avaliação ainda
estiverem vigentes. A aprovação exige melhora de pelo menos 5% no CRPS normalizado ponderado,
cobertura de pelo menos 80% no nó raiz para intervalos nominais de 95% e evidência avaliada
pelo analista em todos os horizontes de 13 a 24.

```python
def registrar_aprovacao(analista, justificativa, horizonte_longo_validado):
    with open_engine(database) as engine:
        workflow = MonthlyWorkflow(engine, formulas=formulas)
        return workflow.approve_selection(
            WORKFLOW_ID, gravada["review_id"],
            analyst=analista, rationale=justificativa,
            long_horizon_adequate=horizonte_longo_validado,
        )
```

O motor aplica a troca na próxima emissão. Uma revisão perde validade após mudança de corte,
árvore ou seleção. Com 57 observações, treino inicial de 30 e horizonte de 24 meses, há
quatro origens completas. Use `by_horizon[h]["n"]` ao avaliar a evidência disponível.

Exemplo executável, com dois fechamentos e reabertura do banco entre eles:

```sh
uv run python examples/sqlite_monthly.py /tmp/time-series-budget-demo.sqlite3
```

Na segunda execução com o mesmo arquivo, os fechamentos são recuperados por idempotência.
[Código do exemplo](../examples/sqlite_monthly.py)

## Formulação matemática do fluxo mensal

### Da distribuição das entradas à distribuição da árvore

No corte $t$, cada modelo marginal fornece uma distribuição para os meses $t+1,\ldots,t+24$.
O motor amostra trajetórias completas. A cópula residual reordena as trajetórias com base
em erros PIT sincronizados das entradas. Com poucos erros emparelhados, a dependência usa
independência. O calendário usa a última versão divulgada até $t$ para cada alvo.

$$
Y_{t+h}^{(s)} = A_{t+h}^{(s)} B_{t+h\mid t} C_{t+h}^{(s)} + D_{t+h}^{(s)}, \quad
J_{t+h}^{(s)} = 0.2D_{t+h}^{(s)}, \quad
S_{t+h}^{(s)} = 0.1A_{t+h}^{(s)}C_{t+h}^{(s)}.
$$

O grupo de operações soma $Y^{(s)}+J^{(s)}$, serviços contém $S^{(s)}$ e o total soma
os dois grupos para o mesmo par $(s,h)$. As folhas $Y$ e $J$ compartilham os caminhos
de $D$. Para o produto,
condicionalmente ao corte, $\mathbb E[AC]=\mathbb E[A]\mathbb E[C]+\operatorname{Cov}(A,C)$.
Logo,

$$
\mathbb E[Y_{t+h}\mid t]
= B_{t+h\mid t}\bigl(\mathbb E[A_{t+h}\mid t]\,\mathbb E[C_{t+h}\mid t]
+ \operatorname{Cov}(A_{t+h}, C_{t+h}\mid t)\bigr)+\mathbb E[D_{t+h}\mid t].
$$

Para qualquer nó $v$, a CDF empírica no horizonte $h$ é
$\widehat F_{v,t+h\mid t}(x)=M^{-1}\sum_{s=1}^M \mathbf{1}\{v_{t+h}^{(s)}\le x\}$.
A média, os quantis e as probabilidades de risco são calculados da distribuição do próprio
nó. [CDF marginal, cópula e propagação](metodo_composicao_probabilistica.md)

### Pontuação prequential e detectores

Ao fechar o mês $t$, calcule o realizado pela mesma fórmula com os valores efetivamente
aplicados, inclusive $b_t$. Para cada nó, use a CDF de um mês à frente publicada no corte
$t-1$. O PIT indica a posição do realizado na distribuição e $z_t$ a exprime na escala
da normal padrão. Essa transformação permite monitorar as surpresas mesmo quando a
distribuição da folha é assimétrica.

$$
u_t=\widehat F_{t\mid t-1}(y_t), \qquad
z_t=\Phi^{-1}\!\bigl(\operatorname{clip}(u_t,\epsilon,1-\epsilon)\bigr).
$$

Com $k=0.4$, $\lambda=0.15$ e estados iniciais em zero, as recorrências são

$$
\begin{aligned}
C^+_t &= \max(0,C^+_{t-1}+z_t-k),\\
C^-_t &= \min(0,C^-_{t-1}+z_t+k),\\
E_t &= \lambda z_t+(1-\lambda)E_{t-1}.
\end{aligned}
$$

O ponto recebe sinal se $|z_t|\ge 3$. O CUSUM usa limites $\pm 6$. O limite bilateral da EWMA
é $\pm 3.6\sqrt{\frac{\lambda}{2-\lambda}[1-(1-\lambda)^{2n}]}$, com $n$ igual ao número de
escores processados desde a inicialização do detector. O estado é persistido por nó no
mesmo commit do fechamento. [Protocolo e cálculo dos sinais](protocolo_forecast_mensal.md)

### Reajuste e seleção pelos resultados compostos

No fechamento, os parâmetros marginais são reajustados com o histórico atualizado,
mantendo ordens e famílias aprovadas. Na revisão, o motor simula cada combinação nas mesmas
origens do backtest. Para a distribuição preditiva de uma saída e realizado $y$, o CRPS mede
a distância entre distribuição e observação. Com $X,X'$ sorteios independentes da mesma
distribuição marginal, sua forma populacional é

$$
\operatorname{CRPS}(F,y) = \mathbb E|X-y|-\tfrac12\mathbb E|X-X'|.
$$

O motor estima o valor com trajetórias simuladas. Em cada saída $v$, faz a média sobre pares
origem–horizonte e divide pela escala $s_v$ dos realizados. A escala usa a variação absoluta
média da sequência de realizados avaliada, com desvio padrão e 1 como alternativas quando
necessário. Com pesos $w_v$ iguais por padrão, o critério é

$$
Q = \frac{\sum_v w_v \,\overline{\operatorname{CRPS}}_v/s_v}
         {\sum_v w_v}.
$$

A cobertura é a fração de realizados contidos no intervalo nominal. As métricas por horizonte
permitem examinar separadamente os meses 13–24 antes de uma troca.
[Seleção e métricas da composição](metodo_composicao_probabilistica.md#10-seleção-do-conjunto)

## Armazenamento e operação

Veja como as tabelas abaixo se relacionam desde a entrada da folha até a distribuição
publicada. [Relacionamentos no SQLite do motor](relacionamentos_banco.md#2-sqlite-do-motor)

| Dados | Tabelas principais |
|---|---|
| Séries, snapshots, modelos e forecasts univariados | `series`, `series_revisions`, `model_runs`, `model_aliases`, `forecasts`, `forecast_targets` |
| Monitoramento univariado e auditoria | `monitoring_sessions`, `monitoring_events`, `cycle_results`, `events` |
| Composições e árvore | `composition_runs`, `composition_models`, `composition_aliases`, `composed_forecasts`, `composed_outputs`, `hierarchy_versions`, `hierarchy_nodes` |
| Fechamento e calendário | `workflows`, `workflow_series`, `known_actuals`, `known_vintages`, `monthly_closings`, `monthly_scores`, `detector_checkpoints` |
| Trocas de modelos | `model_reviews`, `selection_approvals` |

O adaptador usa SQLite em disco local, uma conexão por leitor ou worker, WAL, chaves
estrangeiras, `synchronous=FULL` e espera de cinco segundos por bloqueios. A aplicação
opera um escritor por vez. O backtest de revisão calcula em um snapshot e revalida o corte
antes de gravar. Banco e formato dos registros têm versões independentes. Estados são
codificados em JSON e arrays numéricos em NPY dentro de BLOBs, com leitura sem pickle.
O adaptador serializa as famílias e distribuições nativas.

Use `engine.repository.backup("backup.sqlite3")` após o commit para uma cópia consistente
dos dados, inclusive quando existem escritas no WAL. O destino deve ser novo. Para retomar,
abra a base com o mesmo registro de fórmulas e consulte o fechamento antes de reenviar.
Com operações univariadas de baixo nível, agrupe o ciclo em
`with engine.repository.transaction():` para incluir todas as escritas no mesmo commit.

[Contrato do engine](engine_api.md#10-contrato-de-persistência) ·
[Protocolo e cálculo dos sinais](protocolo_forecast_mensal.md)
