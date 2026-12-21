# Relacionamentos dos bancos no fechamento mensal

A aplicação guarda a relação entre **folha e entrada** no banco de origem. O SQLite do
motor guarda a árvore versionada, as séries usadas pelo workflow e o histórico das
previsões e fechamentos. A passagem entre os bancos é feita pela aplicação ao iniciar
o workflow, com os mesmos nomes de entrada que as fórmulas usam.

## 1. Banco de origem da aplicação

O exemplo cria este banco em memória. As tabelas abaixo descrevem o cadastro que uma
aplicação pode manter em sua própria origem. No desenho, `0..1` indica que um nó pode
ter nenhum pai ou um pai, e `0..N` significa nenhum, um ou vários.

```text
nodes (pai)   0..1 ─────── 0..N nodes (filho)
nodes (folha)    1 ─────── 0..N leaf_inputs
inputs          1 ─────── 0..N leaf_inputs
inputs          1 ─────── 0..N actuals
inputs          1 ─────── 0..N calendar
```

| Tabela | Chave primária | Referências e significado |
|---|---|---|
| `nodes` | `node_id` | `parent_id → nodes.node_id`. A raiz tem pai nulo. A referência `(formula_id, formula_version)` de uma folha aponta para o registro de funções Python da aplicação. |
| `inputs` | `input_name` | Identifica a entrada. `mode` indica se é prevista (`forecast`) ou conhecida (`known`). |
| `leaf_inputs` | `(node_id, input_name)` | `node_id → nodes.node_id` e `input_name → inputs.input_name`. Implementa a relação **muitos para muitos** entre folhas e entradas. O exemplo associa somente nós folha. |
| `actuals` | `(input_name, month)` | `input_name → inputs.input_name`. Um realizado por entrada e mês, inclusive para entradas conhecidas. |
| `calendar` | `(input_name, target, as_of)` | `input_name → inputs.input_name`. Guarda valores divulgados de entradas conhecidas. Um mesmo `target` pode ter várias divulgações em datas `as_of` diferentes. |

As chaves compostas impedem repetir o mesmo vínculo, o mesmo realizado mensal ou a
mesma divulgação para uma entrada. A distinção entre raiz, grupo e folha é validada
por `HierarchyVersion`. O cadastro de origem do exemplo tem uma árvore corrente
identificada por `node_id`.

### Exemplo de navegação e seleção

```text
total
└── group
    ├── y           (item-cost, versão 1)  → a, b, c, d
    └── adjustment  (adjustment, versão 1) → d
```

| `leaf_inputs.node_id` | `leaf_inputs.input_name` | Origem dos valores |
|---|---|---|
| `y` | `a` | Realizados mensais de `a` |
| `y` | `b` | Realizados de `b` e calendário divulgado de `b` |
| `y` | `c` | Realizados mensais de `c` |
| `y` | `d` | Realizados mensais de `d` |
| `adjustment` | `d` | A mesma série `d` da folha `y` |

1. A aplicação percorre `parent_id` a partir da raiz e consulta `leaf_inputs` para as
   folhas encontradas.
2. Reúne as chaves de entrada distintas e lê `actuals` até o corte. Para `b`, também
   lê `calendar`. Em cada origem histórica, o motor usa a última divulgação de cada
   alvo que satisfaz `as_of <= corte`.
3. A aplicação entrega `a`, `c` e `d` em `histories`, e `b` em `known_actuals`
   e `vintages`. O motor monta o dicionário `x` de `ForecastVariable`, chama a
   fórmula de cada folha e soma os filhos para formar grupo e total.
4. O motor ajusta candidatos para as três entradas previstas. O backtest compara as
   combinações pelo desempenho das saídas. Como `d` tem uma única identidade, as
   duas folhas usam os mesmos valores de `d` em cada trajetória. Para duas séries
   distintas que o negócio chama de A, use chaves diferentes, como `item_1/a`
   e `item_2/a`.

[DDL e consultas do banco de origem](../examples/sqlite_monthly.py#L31) ·
[Exemplo de inicialização](sqlite_e_fechamento_mensal.md#inicializar-a-previsão-e-registrar-a-árvore)

## 2. SQLite do motor

### Identidade, versões e modelos

| Relação | Cardinalidade | Chave ou vínculo |
|---|---|---|
| Workflow → versões da árvore | 1 para várias | `hierarchy_versions.workflow_id` identifica o workflow por convenção da aplicação. `workflows.hierarchy_id` é a chave estrangeira para a versão ativa. |
| Versão da árvore → nós | 1 para vários | `hierarchy_nodes.version_id → hierarchy_versions.id`. O nó é identificado por `(version_id, node_id)`. O pai é referenciado pelo par `(version_id, parent_id)`, dentro da mesma versão. |
| Workflow → séries previstas | 1 para várias | `workflow_series` tem chave `(workflow_id, input_name)`. `series_id` referencia `series.id` e é único no cadastro de workflows. Com uma `pd.Series`, a API gera um ID como `budget-demo/d`. |
| Série prevista → revisões | 1 para várias | `series_revisions` tem chave `(series_id, revision)`. `series.revision` aponta para a revisão corrente. Cada revisão guarda um snapshot do histórico. |
| Revisão da série → ajustes | 1 para vários possíveis | Cada `model_runs` referencia `(series_id, revision)`. Assim o modelo mantém o vínculo com o histórico usado no ajuste. |
| Workflow → realizados e divulgações conhecidas | 1 para vários | `known_actuals` guarda o realizado corrente pela chave `(workflow_id, input_name, target)`. `known_vintages` acrescenta `as_of` à chave e guarda as versões divulgadas do calendário. |
| Composição → modelos ajustados | 1 por variável prevista na composição | `composition_models` tem chave `(composition_id, variable)`. Seu `run_id` referencia `model_runs.id`. `workflows.champion_id` aponta para a seleção vigente. |

O registro da versão da árvore inclui os identificadores e as versões das fórmulas. O
código Python é fornecido pela aplicação. A relação explícita **folha ↔ entrada** do
banco de origem não é copiada para uma tabela do motor. Para consultar em SQL quais
entradas uma folha usava numa **versão passada**, a origem pode versionar o cadastro
com uma chave como `(versao, node_id, input_name)` e guardar a correspondência com a
versão publicada pelo motor. Esse versionamento do vínculo é uma extensão ao esquema
simples do exemplo.

### Publicação, fechamento e auditoria

| Relação | Cardinalidade | Chave ou vínculo |
|---|---|---|
| Composição → previsões compostas | 1 para várias possíveis | `composed_forecasts.run_id → composition_runs.id`. O cabeçalho guarda os alvos, a linhagem e `metadata["hierarchy_id"]`. |
| Workflow → publicações por data-base | 1 para várias | `workflow_publications` vincula `workflow_id`, `cutoff` e `forecast_id`. `sequence` ordena edições no mesmo corte e a consulta por ID escolhe uma edição específica. |
| Previsão → distribuições | 1 para várias | `composed_outputs` tem chave `(forecast_id, name)`. `name` corresponde ao `output_name` do nó na versão indicada pelo cabeçalho. A distribuição contém os horizontes da saída. |
| Workflow → fechamentos | 1 para vários | `monthly_closings` tem chave `(workflow_id, month)`. Cada fechamento tem três referências: versão da árvore, previsão avaliada (`previous_forecast_id`) e previsão emitida (`forecast_id`). |
| Fechamento → pontuações | 1 por nó avaliado | `monthly_scores` tem chave `(workflow_id, month, node_id)` e referência ao fechamento. A versão do nó vem de `monthly_closings.hierarchy_id`. O registro inclui realizado, PIT, sinais e atribuição da saída quando disponível. |
| Workflow e nó → estado do detector | 1 estado corrente por nó monitorado | `detector_checkpoints` tem chave `(workflow_id, node_id)`. Guarda os acumuladores usados no próximo fechamento. |
| Workflow → revisões de modelo → aprovações | Várias revisões, 0 ou 1 aprovação por revisão | `model_reviews` referencia o workflow e a composição candidata. `selection_approvals.review_id` é chave primária e referência à revisão. |

Desde o esquema 4, `workflows.forecast_id` aponta para a última edição válida e pode ser
nulo até a primeira publicação. O corte dos realizados avança mesmo com essa referência
inalterada. `monthly_closings.forecast_id` e `source_batches.forecast_id` ficam nulos
quando não há emissão válida no corte. `monthly_closings.previous_forecast_id` fica nulo
sem H1 elegível. `workflow_publications` registra apenas edições válidas. As decisões e
tentativas ficam nos registros do workflow, dos fechamentos e das cargas. A ativação de
árvore também gera um evento em `source_batches`. A abertura migra o esquema em transação
e verifica as chaves estrangeiras. Faça backup antes da atualização.

Para investigar
por que `y` sinalizou em outubro de 2024, recupere o fechamento desse mês, abra
`previous_forecast_id` e localize a distribuição `y`. A pontuação está em
`monthly_scores` para o nó `y`. O `forecast_id` do mesmo fechamento identifica a
projeção recalculada após incorporar outubro.

Os vínculos de linhagem no cabeçalho e o nome da saída são interpretados pela
aplicação. As referências materializadas por chaves estrangeiras estão no DDL.
[DDL do motor](../src/time_series_lab/sqlite_repository.py#L17) ·
[Montagem do grafo e gravação do fechamento](../src/time_series_lab/monthly_workflow.py)

No esquema 5, cada workflow tem um histórico próprio em **model_config_versions**.
Cada versão registra as especificações, a ação, o autor, a justificativa e a referência
à versão anterior. Uma restauração identifica também a origem da configuração.
O payload de **workflows** aponta para a configuração ativa. As emissões novas
registram esse vínculo em seus metadados. A tabela **hierarchy_versions** continua
registrando a estrutura da árvore. Consulte o [guia de override](override_modelos.md).

## 3. Cargas com revisões retroativas

O esquema SQLite preserva os valores recebidos pela recarga completa e pelo
fechamento incremental. A mesma competência pode aparecer em várias cargas, com
valores diferentes.

| Tabela | Chave | Relação |
|---|---|---|
| `source_batches` | `sequence` e restrição única `(workflow_id, batch_id)` | Um workflow recebe várias cargas. Cada carga guarda disponibilidade, corte, hash do conteúdo e ID da publicação vigente ao concluir o lote. `sequence` resolve empates de disponibilidade. |
| `actual_versions` | `(workflow_id, input_name, target, batch_id)` | Uma entrada e competência podem ter versões em várias cargas. Cada versão aponta para a carga que introduziu aquele valor. Vale para entradas previstas e para realizados de entradas conhecidas. |
| `batch_series_revisions` | `(workflow_id, batch_id, series_id)` | Uma carga pode alterar vários históricos previstos. Cada vínculo registra a revisão de origem e a nova revisão em `series_revisions`. Na base inicial, o vínculo aponta apenas para a revisão registrada. |

`get_actuals_as_of()` filtra as versões cuja carga já estava disponível no instante
da consulta e seleciona a última por entrada e competência. As versões do calendário
ficam em `known_vintages` com as datas de divulgação de cada plano. `score_revised_month()`
reconstrói as pontuações revisadas sob demanda, ligando a árvore e a previsão de
`monthly_closings` aos realizados selecionados em `actual_versions`.

Uma correção de `D[agosto]`, recebida na carga de outubro, tem dois vínculos
independentes. O ajuste novo aponta para a revisão que contém o `D[agosto]`
corrigido. A previsão que havia sido publicada para agosto continua ligada ao
ajuste e aos dados originais. Pela relação folha–entrada, a mesma revisão de
`D` alcança `y` e `adjustment` e, por soma, o grupo e o total.

[Protocolo da recarga completa](sqlite_e_fechamento_mensal.md#recarga-completa-e-revisão-retroativa)
