# Instruções para o agente da aplicação consumidora · Replay do fator comum

Execute o experimento no repositório da aplicação consumidora com seu diário real. Responda a três perguntas.

1. Quais séries melhoram quando usam o movimento comum?
2. O ganho chega às folhas de maior orçamento, aos grupos, ao total e ao acumulado do exercício?
3. Qual política oferece a melhor combinação de precisão, calibração e continuidade de publicação?

Entregue uma recomendação fundamentada. Mantenha a configuração de produção e as emissões arquivadas intactas durante o experimento.

## 1. Preparar os dados e a referência

- Confirme que a dependência `time-series-lab` contém o [commit 5f841bc](https://github.com/rlsgarcia-code/time-series-forecast/commit/5f841bc967c96070bf5e65afdc0b287e804ee527). Se necessário, atualize o ambiente do experimento. Registre a revisão usada. Consulte o [guia de integração](fator_comum.md#replay-para-a-aplicação-consumidora), a [API](engine_api.md) e o [exemplo executável](../examples/replay_common_factor.py).
- Localize o workflow, seu banco SQLite e as versões das fórmulas. Mapeie cada unidade à entrada `forecast` que representa a variável de interesse, por exemplo o custo médio. Se a aplicação normaliza a série antes de aplicar reajustes, use a chave efetivamente prevista. Elimine duplicatas entre as chaves compartilhadas e documente exclusões.
- Congele a lista de entradas antes de consultar o período de avaliação. Preserve os demais modelos candidatos, a árvore, as entradas conhecidas e seus vintages, os contratos de publicação, o número de trajetórias, as sementes e o horizonte de 24 meses.
- Registre a primeira e a última competência, os realizados disponíveis e o mês de encerramento do exercício. Se o diário foi reconstruído com dados revisados, explique quais versões históricas estão disponíveis e a limitação para reproduzir decisões passadas.

## 2. Executar seis políticas nos mesmos cortes

| Chave | Extração | Projeção temporal de F |
|---|---|---|
| `local` | Fator desativado | Referência univariada com a política de dependência do workflow |
| `pca_seasonal` | PCA | Sazonal |
| `pca_ar1` | PCA | Sazonal com reversão |
| `median_ar1` | Mediana | Sazonal com reversão |
| `fa_ar1` | Análise fatorial linear | Sazonal com reversão |
| `pca_engine` | PCA | Competição por CRPS de F em H1 |

Use a função abaixo com o `MonthlyWorkflow` aberto pela aplicação. Passe em `entradas` os nomes mapeados, em `contrato` a `PublicationPolicy` vigente e em `fim_exercicio` o número do mês de encerramento.

```python
from time_series_lab import CommonFactorPolicy, ReplayPolicy

def executar_replay(workflow, workflow_id, entradas, contrato, fim_exercicio,
                    *, orcamentos=None, inicio=None, fim=None, avaliar_ate=None):
    nomes = tuple(sorted(set(entradas)))
    opcoes = dict(publication_policy=contrato)
    politicas = {"local": ReplayPolicy(disable_common_factor=True, **opcoes)}
    for chave, extrator, temporal in (
        ("pca_seasonal", "pca", "seasonal"),
        ("pca_ar1", "pca", "seasonal_ar1"),
        ("median_ar1", "median", "seasonal_ar1"),
        ("fa_ar1", "factor_analysis", "seasonal_ar1"),
        ("pca_engine", "pca", "engine"),
    ):
        fator = CommonFactorPolicy(
            inputs=nomes, extractor=extrator, factor_forecast=temporal,
        )
        politicas[chave] = ReplayPolicy(common_factor=fator, **opcoes)

    return workflow.replay(
        workflow_id, policies=politicas, reference="local", budgets=orcamentos,
        start=inicio, end=fim, evaluation_end=avaliar_ate,
        fiscal_year_end_month=fim_exercicio,
    )
```

O exemplo reajusta os modelos locais a cada fechamento. Se a operação também revisa modelos mensalmente, reproduza essa regra em todas as políticas por meio de `opcoes`. Registre as decisões em `report.reviews`. Use `evaluation_end` para incorporar realizados posteriores à última emissão avaliada, dentro do diário. Esses meses servem apenas à pontuação.

Prepare `orcamentos` como um DataFrame com `output` (nome da saída da folha), `target` (competência), `as_of` (disponibilidade da versão) e `value` (valor finito e não negativo em moeda comum). Use datas com fuso e chave tripla única. O replay usa a última versão disponível em cada decisão. Os valores servem à avaliação econômica. Se faltarem versões, reporte a cobertura e deixe a parcela desconhecida como ausente.

## 3. Investigar os resultados

Use `report` para o retorno de `executar_replay`.

### Séries e fator

- Compare `report.input_levels` e `report.input_comparison` em H1, H3, H6, H12 e H24. Por unidade, apresente MAE da referência e da alternativa, ganho percentual, viés, CRPS, cobertura de 95%, largura, sensibilidade e contagem de pares. Multiplique `gain` por 100. Se o MAE de referência for zero, informe os erros absolutos.
- Conte as unidades que melhoraram, empataram e pioraram. Declare a tolerância usada para empate. Compare `active` e `issued` e identifique os cortes em que o modelo individual assumiu a previsão por falta de evidência para o fator.
- Em `report.factor_performance`, compare MAE, CRPS e os ganhos frente a zero e à persistência por horizonte e mês-alvo. Examine a sazonalidade e a reversão. O realizado de F é uma estimativa obtida com o extrator congelado na origem. Compare extratores pela qualidade das séries e da árvore, pois seus alvos latentes diferem.
- Em `report.publications`, consulte `common_factor` para recuperar `explained_variance` do PCA, `loadings`, `temporal_model`, `temporal_scores`, `temporal_rejections`, `temporal_fallback` e `fallback` quando disponíveis. Mostre a estabilidade das sensibilidades e a frequência de escolha de cada modelo.
- Use `report.factor_diagnostics` para comparar correlações de Spearman das diferenças realizadas em meses comuns com a mediana simulada por corte e horizonte. Informe o número de meses e pares válidos. A mediana simulada se repete por entrada da mesma emissão.

### Publicações e médias negativas

Conte competências, emissões válidas, recuperações e lacunas em `report.publications`. Mantenha todas as competências no denominador. Uma emissão antiga preservada pertence ao corte original. Para cada tentativa rejeitada, localize a primeira violação do limite inferior por entrada.

```python
falhas = report.factor_contributions.query("status == 'rejected' and rule == 'mean_min'")
primeiras = falhas.sort_values("horizon").groupby(
    ["policy", "cutoff", "attempt", "input"], as_index=False
).head(1)
print(primeiras[["policy", "cutoff", "attempt", "input", "horizon", "target",
                 "last", "factor", "own", "mean", "limit", "sampling_discrepancy"]])
```

Para entradas com fator, confira `mean ≈ last + factor + own`. As parcelas são acumuladas até o horizonte indicado. Identifique se a queda vem de F, da parte própria ou da soma. Confira a média marginal quando houver divergência amostral. Investigue falhas de ajuste, violações nas saídas e recuperação de cada competência em `attempts`, `status` e `failure` do recibo.

### Teste adicional quando uma média negativa bloqueia a emissão

Execute a [comparação de recuperação, escala e sensibilidades](ajuste_fator_comum.md) nos mesmos cortes. Use [compare_adjustment](../examples/replay_factor_adjustment.py) com `positive` limitado às entradas estritamente positivas por contrato. Passe uma tupla vazia se nenhuma cumprir essa hipótese. Preserve a regra de publicação, os candidatos e as sementes. Mantenha uma referência com `allow_factor_level_fallback=False` para separar o efeito da recuperação do ganho de modelagem.

Para cada lacuna informe primeira violação, causa, modelos, evidência pareada e estado final. Confira `report.input_levels.factor_level_fallback`, a escala efetiva e a evolução de `loading` frente a `ols_loading`. Mostre separadamente as recuperações por nível, as emissões obtidas com o próprio fator e os cortes sem emissão. Avalie a calibração e o erro individual mesmo quando o total melhora.

### Experimento de seleção conjunta pelo total

Aplique [comparar e inspecionar](selecao_conjunta.md) em um replay separado, com a mesma árvore, datas, conjuntos candidatos, limites de publicação, escala e sementes em todas as políticas. Compare `local`, `pca`, `etapas` e `conjunta`. Comece sem revisões e passe à revisão mensal com o mesmo protocolo em todos os braços. Registre duração, número de avaliações, `joint_id`, famílias e pesos efetivos. Confirme os pares internos por `pairs_id`. Informe quantas entradas tiveram exposição testada e quantas permaneceram sem alternativa dentro do orçamento. Separe seleção sugerida, aprovação, emissão e recuperação. Reporte ganhos de H1 e do acumulado no período externo e destaque eventuais perdas nas entradas individuais.

### Resultado financeiro e qualidade da árvore

- Compare `report.summary`, `report.by_horizon` e `report.cells` nas folhas, grupos e total. Priorize MAE H1, erro acumulado do exercício nas janelas completas, viés, CRPS, cobertura e largura por horizonte. Verifique a coerência das somas por trajetória em uma emissão disponível.
- Em `report.economic_comparison`, compare erro bruto das folhas, erro líquido consolidado, WAPE e `budget_share_improved`. Esta última mede a parcela do orçamento das folhas cujo erro absoluto caiu naquele par de origem e alvo. Informe o número de cestas completas. Mostre onde erros de sinais opostos se compensaram.
- Para comparar as seis políticas, mantenha os mesmos pares de origem, alvo, saída e janela. Use `cells.common` nas saídas. Nas entradas, `input_comparison` compara cada política com `local` e pode ter amostras distintas. Para um ranking comum, interseccione os pares observados e publicados das seis políticas em `input_levels`. Relate também os casos exclusivos das recuperações.
- Quando houver referência legada, use `report.compare_reference` com as chaves e médias correspondentes. Classifique como inconclusivos os horizontes com evidência insuficiente.

## 4. Entregar o relatório

Inclua o comando reproduzível, as configurações e o intervalo avaliado. Apresente o ranking das seis políticas com os critérios de ordenação, a distribuição dos ganhos individuais e o mapa de calor por unidade e horizonte. Mostre o histórico e as previsões do fator, as decomposições das médias negativas e as faixas de 95% do total com os realizados.

Conclua quais unidades se beneficiaram, quanto do orçamento elas representam e se o ganho chegou ao acumulado. Explique eventuais perdas de disponibilidade ou calibração. Registre as limitações encontradas na API e exemplos reproduzíveis para o mantenedor do Lab. Deixe a decisão de adoção para revisão do responsável pela aplicação.
