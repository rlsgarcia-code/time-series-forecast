# Configuração de modelos, override e rollback

O `MonthlyWorkflow` mantém um histórico de configurações de modelos separado das
versões da árvore e das edições de previsão. Cada configuração registra a especificação
de todas as entradas previstas, a versão anterior e a origem da alteração. Uma emissão
registra `metadata["model_config_id"]` e os IDs dos ajustes efetivamente usados.
Nos fechamentos seguintes, a recuperação automática pode substituir um modelo que
perde elegibilidade naquele corte, preservando a configuração aprovada.

## Comparar um modelo no painel

O exemplo pressupõe `app`, um `MonthlyWorkflow` aberto com as fórmulas da aplicação, e
`workflow_id`, o identificador de um workflow já inicializado. A string
`entrada_id` identifica uma entrada prevista. Uma entrada compartilhada pode
afetar várias folhas e seus agregados.

```python
from time_series_lab import MedianSpec

candidato = MedianSpec(lookback=12)
previa = app.preview_model_override(workflow_id, entrada_id, candidato)

total = previa["comparison"].query("scope == 'output' and name == 'total'")
curvas = total[[
    "target", "mean", "lower_95", "upper_95", "width_95",
    "published_mean", "published_lower_95", "published_upper_95", "published_width_95",
]]
print(curvas)
print(previa["violations"])
```

O DataFrame contém uma linha por entrada ou saída e mês-alvo. O campo `scope` distingue
entradas e saídas de mesmo nome. As colunas `published_*` usam a última emissão válida
quando as datas-alvo coincidem com as da prévia. Quando o corte ainda não tem uma edição
comparável, elas ficam vazias. Use `comparison_forecast_id` para identificar o comparativo.

A prévia ajusta os modelos no corte atual e usa o calendário vigente. A faixa do total
vem dos quantis das trajetórias conjuntas do total. `previa["forecast"]` disponibiliza
as trajetórias e distribuições em memória. A prévia pode mostrar violações da política e
lança erro de inelegibilidade se uma especificação não puder ser ajustada ou prevista.
Uma prévia mantém a base e a publicação vigentes intactas.

## Ativar e reverter

```python
troca = app.override_model(
    workflow_id, entrada_id, candidato,
    analyst="Ana", rationale="Aprovação da especificação após avaliação",
    expected_version_id=previa["version_id"],
    preview_token=previa["preview_token"],
)
print(troca["version_id"], troca["parent_id"], troca["forecast_id"])
```

A configuração passa a valer na próxima emissão. Defina `reissue=True` para validar e
gravar uma nova edição dos 24 meses do corte atual na mesma transação. Use o
`forecast_id` devolvido para atualizar o painel. Os IDs das edições anteriores continuam
válidos. A aplicação fornece o autor autenticado e decide quem tem permissão para alterar
uma configuração.

A confirmação exige `expected_version_id` para detectar alterações concorrentes.
Quando fornecido, o `preview_token` vincula a confirmação ao candidato, corte, árvore,
revisões, política e edição comparada na prévia. Uma confirmação obsoleta retorna
`RepositoryConflictError`. A validação usa os modelos solicitados e os contratos atuais.
Um `IneligibleModelError`, `PublicationError` ou erro de contrato preserva a versão
ativa e as edições existentes. O override é uma decisão explícita do analista. As métricas
da seleção anterior não são atribuídas à nova composição.

```python
historico = app.list_model_configs(workflow_id)
ativa = app.get_model_config(workflow_id)

reversao = app.rollback_model_config(
    workflow_id,
    version_id=troca["parent_id"],
    input_name=entrada_id,
    analyst="Ana",
    rationale="Restaurar a especificação anterior desta entrada",
    expected_version_id=ativa["version_id"],
    reissue=True,
)
print(reversao["restored_from"], reversao["forecast_id"])
```

Com `input_name`, a operação restaura somente essa entrada e conserva as demais
especificações da versão ativa. Omitir `input_name` restaura a configuração completa.
O rollback cria uma versão com seu próprio autor, justificativa e referência à origem.
Ele reajusta os modelos com os dados, a árvore e o calendário vigentes.

## Persistência e replay

O esquema SQLite 5 cria `model_config_versions`. A migração registra uma versão inicial a
partir da seleção ativa de cada workflow existente. As emissões antigas preservam seus
metadados originais. Faça backup antes de atualizar uma base operacional.

No replay, `ReplayPolicy(apply_model_config_changes=True)` reaplica as decisões manuais do
diário no corte registrado, incluindo a reemissão quando solicitada. O valor padrão permite
comparar uma política sem intervenção manual. Uma configuração que falhe na validação sob a
política do replay gera erro com a causa. As aprovações de seleção simuladas continuam
governadas pela própria política de replay.

Para validar a integração no consumidor, compare a prévia de uma entrada compartilhada,
confirme a troca, faça uma segunda troca em outra entrada e reverta somente a primeira.
Confira os IDs das edições, a configuração efetiva do próximo fechamento, a soma por
trajetória e as larguras das faixas no painel. Teste também uma restauração que ficou
inelegível após novos realizados. Ela deve preservar a configuração ativa e a última edição.
