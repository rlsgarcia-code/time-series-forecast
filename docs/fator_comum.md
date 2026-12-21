# Fator comum entre entradas previstas

Use `CompositionPolicy(common_factor=CommonFactorPolicy(...))` para declarar um
conjunto de entradas mensais que compartilham um movimento. Os nomes são as
chaves passadas em `histories` ao iniciar o workflow ou os nomes das variáveis
`forecast` no grafo. O conjunto pode atravessar a hierarquia. As fórmulas
recebem as trajetórias dos níveis nas unidades originais.

## Configurar o motor

Neste exemplo, `workflow` é um `MonthlyWorkflow` existente em memória, aberto
com o registro de fórmulas. `arvore` é uma `HierarchyVersion` e `historicos`
é o mapa de séries mensais terminadas no mesmo corte. Declare o fator ao
iniciar um workflow novo. Para comparar políticas em um workflow já existente,
use o replay abaixo.

```python
from time_series_lab import CommonFactorPolicy, CompositionPolicy

fator = CommonFactorPolicy(
    inputs=("a", "b", "c"),
    extractor="pca",                # ou "median"
    factor_forecast="seasonal_ar1",  # ou "seasonal"
    min_overlap=24,
    seasonal_shrinkage=2.0,
)
composicao = CompositionPolicy(common_factor=fator, coverage_range=None)

workflow.start_workflow(
    "projecao", arvore, historicos, composition_policy=composicao,
)
```

Use `known_actuals`, `vintages`, `input_policies` e `publication_policy`
normalmente. Para as entradas participantes, políticas individuais exigem
`scale="identity"` e `support="real"` na série própria. Declare restrições
sobre a média reconstruída em `PublicationPolicy`. O mesmo objeto
`CompositionPolicy` funciona em `engine.backtest_expression(..., policy=composicao)`.
O `CompositionRun` resultante carrega os parâmetros necessários para
`engine.compose(..., model_ref=run, horizon=24)`.

## Referência da configuração

| Campo | Padrão | Efeito |
|---|---|---|
| `inputs` | Obrigatório | Nomes de pelo menos duas entradas distintas em modo `forecast`. |
| `extractor` | `"pca"` | Primeiro componente das diferenças padronizadas. Use `"median"` para a mediana mensal das diferenças padronizadas. |
| `factor_forecast` | `"seasonal_ar1"` | Estima o padrão mensal e a persistência do desvio. Use `"seasonal"` para manter apenas o padrão mensal. |
| `min_overlap` | `24` | Número mínimo de diferenças mensais usadas para estimar o fator e o coeficiente de cada entrada. |
| `seasonal_shrinkage` | `2.0` | Penalidade positiva que aproxima o efeito de cada mês da média global. |
| `shared` | `True` | Usa a mesma trajetória do fator nas entradas participantes. `False` sorteia uma trajetória por entrada para comparação no replay. |

A opção fica em `CompositionPolicy.common_factor`. Sem essa declaração, o workflow
segue a política de composição já configurada. O replay pode herdar o fator do
workflow, substituí-lo com `ReplayPolicy(common_factor=...)` ou desativá-lo com
`ReplayPolicy(disable_common_factor=True)`.

## Como funciona

Em cada origem do backtest e em cada corte, o motor extrai o fator com os dados
disponíveis naquele instante. O PCA usa diferenças centradas e padronizadas em
meses comuns. A mediana usa diferenças centradas pela mediana e escaladas pela
MAD, com desvio padrão quando a MAD é zero. Cada mês da mediana precisa de
pelo menos duas entradas com dados. O sinal do primeiro componente é
orientado para que a soma dos pesos seja positiva e o fator é recentrado
e reescalado para desvio padrão unitário.

O histórico da parte própria é $u_{i,t}=\Delta X_{i,t}-\lambda_i F_t$.
O coeficiente $\lambda_i$ é estimado por regressão nos meses em comum,
na unidade original da diferença. Cada modelo candidato treina nessa parte
própria. O CRPS de pré-seleção é calculado após a reconstrução do nível,
e as combinações finalistas competem nas saídas compostas.

A previsão temporal usa efeitos mensais regularizados. Em
`seasonal_ar1`, os efeitos e o coeficiente autorregressivo são ajustados
alternadamente por mínimos quadrados penalizados. A simulação usa
reamostragem de inovações centradas do fator e compartilha um sorteio por
mês e trajetória entre as entradas participantes. As partes próprias são
amostradas pelos adaptadores do Lab; a cópula existente reúne as outras
entradas entre si. As fórmulas são avaliadas depois da acumulação das
diferenças simuladas a partir do último nível observado.

Para o alvo de mês civil $m$, a previsão do fator evolui segundo

$$
F_{t+1}^{(s)} = s_{m(t+1)} + \rho(F_t^{(s)} - s_{m(t)}) + \eta_{t+1}^{(s)}.
$$

O modo `seasonal` usa $\rho=0$. Cada entrada recebe a mesma realização de
$F_{t+1}^{(s)}$ multiplicada pela sua sensibilidade $\lambda_i$. O nível simulado
soma a parte própria e a parte comum em cada passo.

## Inspecionar a emissão

O mesmo registro de ajuste pode ser consultado em
`forecast.metadata["common_factor"]` e em `run.common_factor`.

| Campo | Como interpretar |
|---|---|
| `policy.inputs` | Entradas solicitadas na configuração. |
| `loadings`, `overlap` | Sensibilidades efetivas na escala das diferenças e contagens de meses usados por entrada. |
| `fallback` | Entradas que seguiram o fluxo univariado e o motivo. |
| `pca_core`, `explained_variance` | Núcleo usado no PCA e fração da variância explicada no painel padronizado. |
| `factor_index`, `factor_values` | Datas e valores da série histórica estimada. |
| `seasonal`, `seasonal_counts` | Efeitos de janeiro a dezembro e número de observações de cada mês. |
| `rho`, `innovations` | Persistência do desvio sazonal e erros centrados usados na simulação. |

Quando o fator fica indisponível no corte, confira `fallback`. Os campos de ajuste
podem estar ausentes. Para obter a projeção em nível de cada entrada, use
`forecast.input_paths[nome]`. Os ajustes armazenados de entradas participantes
descrevem a parte própria nas diferenças.
Uma troca manual de modelo em entrada participante troca o ajuste da
parte própria; a prévia recompõe toda a árvore com o fator do corte.

A primeira versão usa um único fator. O calendário das séries segue o
contrato regular do Lab e aceita inícios diferentes. Entradas constantes
ou sem sobreposição suficiente seguem o fluxo univariado. Lacunas internas
continuam sujeitas ao contrato de `TimeSeries`. A estimativa usa parâmetros
pontuais e reamostra os erros observados. O número de meses por época do ano
limita a evidência de sazonalidade e a amostra limita a estimação de extremos.

## Comparar políticas no replay

O trecho abaixo pressupõe um workflow com o ID `workflow_id` e ao menos
um fechamento arquivado. As políticas usam as mesmas origens, vintages
e critérios de publicação declarados para o experimento. Se houver um contrato de
publicação, passe o mesmo `publication_policy=...` em cada `ReplayPolicy` para
comparar a disponibilidade sob a mesma regra.

```python
from dataclasses import replace

from time_series_lab import ReplayPolicy

relatorio = workflow.replay(
    workflow_id,
    policies={
        "referencia": ReplayPolicy(disable_common_factor=True),
        "pca_sazonal": ReplayPolicy(common_factor=replace(fator, factor_forecast="seasonal")),
        "pca_reversao": ReplayPolicy(common_factor=fator),
        "mediana_reversao": ReplayPolicy(common_factor=replace(fator, extractor="median")),
        "pca_independente": ReplayPolicy(common_factor=replace(fator, shared=False)),
    },
    fiscal_year_end_month=12,
)
print(relatorio.summary)
print(relatorio.by_horizon)
print(relatorio.factor_diagnostics.query("horizon == 1"))
```

`shared=False` mantém a mesma lei marginal do fator para cada entrada e
sorteia trajetórias separadas. Compare as faixas compostas com as obtidas
pelo fator compartilhado. A seleção de modelos da parte própria continua
ativa nas duas políticas.

Em `factor_diagnostics`, cada linha identifica a política, corte,
horizonte e entrada. Compare `actual_delta` com `mean`, `lower` e
`upper`. Conte os casos com `actual_delta` observado. Use o mesmo conjunto
de meses para comparar correlações observadas entre séries. Por corte e
horizonte, `simulated_rank_median` resume as correlações de postos entre as
diferenças simuladas nos pares com variância. O valor se repete para as
entradas daquela emissão. Use `factor_active` e `fallback` para inspecionar
a cobertura do ajuste.

Use as métricas do replay do total e do acumulado fiscal para avaliar ganho
operacional. Compare MAE, CRPS, cobertura e largura das faixas nos pares
comuns. Veja a continuidade no denominador de todas as competências.
Use `evaluation_end` para acrescentar realizados posteriores à avaliação
dos horizontes longos. Documente o número de pares antes de interpretar o
ganho em um horizonte ou mês do ano.
