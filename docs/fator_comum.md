# Fator comum entre entradas previstas

Use `CompositionPolicy(common_factor=CommonFactorPolicy(...))` para declarar um
conjunto de entradas mensais que compartilham um movimento. Os nomes são as
chaves passadas em `histories` ao iniciar o workflow ou os nomes das variáveis
`forecast` no grafo. O conjunto pode atravessar a hierarquia. As fórmulas
recebem as trajetórias dos níveis nas unidades originais.

Consulte [médias negativas, recuperação e PCA ajustável](ajuste_fator_comum.md)
para escolher a escala por entrada e comparar sensibilidades no replay.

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
    extractor="factor_analysis",   # ou "pca" ou "median"
    factor_forecast="seasonal_ar1",  # também "seasonal" ou "engine"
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
| `extractor` | `"pca"` | Use `"pca"` para o primeiro componente, `"median"` para a mediana mensal ou `"factor_analysis"` para análise fatorial linear de um fator. |
| `factor_forecast` | `"seasonal_ar1"` | Estima o padrão mensal e a persistência do desvio. Use `"seasonal"` para manter apenas o padrão mensal ou `"engine"` para selecionar por CRPS. |
| `factor_candidates` | `("ar1", "local_level", "empirical_level", "seasonal_ar1")` | Grade temporal quando `factor_forecast="engine"`. |
| `log_inputs` | `()` | Diferenças logarítmicas para entradas estritamente positivas. |
| `level_inputs` | `()` | Mantém as entradas na extração e prevê seus níveis diretamente. |
| `search` | `None` | `FactorSearchPolicy` ajusta direção e sensibilidades do PCA em origens internas. |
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

### Análise fatorial linear

Com `extractor="factor_analysis"`, o motor padroniza as diferenças no mesmo
tipo de painel mensal em comum usado pelo PCA. Ajusta
$z_{i,t}=\ell_i F_t+\epsilon_{i,t}$, com variância unitária para o fator
na etapa de extração e uma variância de ruído $\psi_i$ para cada entrada.
O ajuste gaussiano usa máxima verossimilhança por EM, com piso de
0,01 para $\psi_i$ na escala padronizada. O escore que alimenta a previsão
temporal é a média condicional

$$
\widehat F_t=
\frac{\sum_i \ell_i z_{i,t}/\psi_i}
     {1+\sum_i \ell_i^2/\psi_i}.
$$

Para uma mesma sensibilidade, entradas com menor ruído próprio têm mais
peso no escore. O motor normaliza a série estimada e aplica a mesma
projeção sazonal, com ou sem reversão, e a mesma reamostragem de inovações
usadas pelos outros extratores. A hipótese gaussiana pertence à extração.
Os modelos da parte própria continuam escolhidos pelo backtest.

O núcleo exige ao menos três entradas variáveis com meses em comum.
Com duas, a covariância entre elas informa apenas o produto dos dois
coeficientes, e o modelo com duas variâncias próprias fica subidentificado.
Se não houver núcleo elegível, variação comum identificável ou convergência,
o recibo explica o fallback para os modelos individuais. A configuração
da política continua registrada para o próximo corte.

O histórico da parte própria é $u_{i,t}=\Delta X_{i,t}-\lambda_i F_t$.
O coeficiente $\lambda_i$ é estimado por regressão nos meses em comum,
na unidade original da diferença. Cada modelo candidato treina nessa parte
própria. O CRPS de pré-seleção é calculado após a reconstrução do nível,
e as combinações finalistas competem nas saídas compostas.

A previsão temporal padrão usa efeitos mensais regularizados. Em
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
| `factor_analysis` | Núcleo, coeficientes e variâncias de ruído padronizados, iterações, log-verossimilhança média e variância condicional do fator na extração. |
| `factor_index`, `factor_values` | Datas e valores da série histórica estimada. |
| `seasonal`, `seasonal_counts` | Efeitos de janeiro a dezembro e número de observações de cada mês. |
| `rho`, `innovations` | Persistência do desvio sazonal e erros centrados usados na simulação. |

Os `factor_analysis.loadings` pertencem à escala padronizada do estimador.
Use os `loadings` do nível superior para a reconstrução em unidades originais.
A variância condicional registrada descreve o ajuste estático. O simulador
da dinâmica temporal usa os escores pontuais e as inovações reamostradas.

Quando o fator fica indisponível no corte, confira `fallback`. Os campos de ajuste
podem estar ausentes. Para obter a projeção em nível de cada entrada, use
`forecast.input_paths[nome]`. Os ajustes armazenados de entradas participantes
descrevem a parte própria nas diferenças.
Uma troca manual de modelo em entrada participante troca o ajuste da
parte própria; a prévia recompõe toda a árvore com o fator do corte.

A primeira versão usa um único fator. O calendário das séries segue o
contrato regular do Lab e aceita inícios diferentes. Entradas constantes
ou sem sobreposição suficiente seguem o fluxo univariado. Lacunas internas
continuam sujeitas ao contrato de `TimeSeries`. O modelo sazonal usa parâmetros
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
        "pca": ReplayPolicy(common_factor=replace(fator, extractor="pca")),
        "mediana": ReplayPolicy(common_factor=replace(fator, extractor="median")),
        "analise_fatorial": ReplayPolicy(common_factor=replace(fator, extractor="factor_analysis")),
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

O uso de `replace(fator, extractor=...)` conserva as entradas, a dinâmica
temporal, a regularização e a política de compartilhamento. A seleção
dos modelos da parte própria é refeita em cada configuração. Confira em
`relatorio.publications` se o extrator esteve ativo em cada corte. Uma
política pode ter publicado com fallback por falta de evidência no núcleo.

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

## Replay para a aplicação consumidora

Para reproduzir o experimento a partir da raiz do repositório, use Python 3.11 a 3.13 e o ambiente travado do projeto.

```bash
uv sync --locked
uv run python examples/replay_common_factor.py
uv run pytest tests/test_common_factor.py tests/test_publication_replay.py
```

O [exemplo completo](../examples/replay_common_factor.py) cria um SQLite em memória, gera dados com seed fixa, registra 60 meses de treino e oito fechamentos e compara nove emissões de 24 meses. Há oito realizados em H1 e três janelas completas H1–H6. Com tão poucos alvos, use o exemplo para conferir a integração. A escolha para produção depende do diário real.

### Executar no SQLite da aplicação

Use o mesmo registro de fórmulas e suas versões históricas. Os nomes em `entradas` são as chaves das séries previstas no workflow. Escolha séries cujas **variações mensais** apresentem movimento comum. As demais entradas continuam no grafo. O replay cria bases isoladas a partir do diário de ingestão. Ele respeita os fechamentos, recargas e calendários disponíveis em cada corte. A comparação usa o primeiro realizado registrado, inclusive quando uma revisão posterior o modifica.

O trecho seguinte pode ser copiado para a aplicação. Os argumentos são o caminho do banco, o ID do workflow, o mapa de funções usado em `MonthlyWorkflow`, os nomes das entradas, o contrato de publicação e, opcionalmente, um DataFrame de orçamentos. Declare o mesmo contrato explicitamente em todas as políticas. O valor padrão de `ReplayPolicy.publication_policy` é `None`.

```python
from time_series_lab import CommonFactorPolicy, MonthlyWorkflow, ReplayPolicy, open_engine

def avaliar_fator(banco, workflow_id, formulas, entradas, contrato, orcamentos=None, **periodo):
    nomes = tuple(entradas)
    opcoes = dict(publication_policy=contrato)
    politicas = {"local": ReplayPolicy(disable_common_factor=True, **opcoes)}
    for nome, extrator, modelo in (
        ("pca_seasonal", "pca", "seasonal"),
        ("pca_ar1", "pca", "seasonal_ar1"),
        ("median_ar1", "median", "seasonal_ar1"),
        ("fa_ar1", "factor_analysis", "seasonal_ar1"),
        ("pca_engine", "pca", "engine"),
    ):
        fator = CommonFactorPolicy(inputs=nomes, extractor=extrator, factor_forecast=modelo)
        politicas[nome] = ReplayPolicy(common_factor=fator, **opcoes)

    with open_engine(banco) as engine:
        app = MonthlyWorkflow(engine, formulas=formulas)
        return app.replay(
            workflow_id, policies=politicas, reference="local", budgets=orcamentos,
            **periodo,
        )
```

Passe `start` e `end` para limitar as competências das emissões. Use `evaluation_end` entre `end` e o último fechamento do diário para pontuar alvos posteriores. Esses realizados extras ficam fora do ajuste. Para o acumulado, use `cumulative_window=(1, 6)` ou `fiscal_year_end_month=12` para os meses restantes até dezembro. A opção fiscal prevalece. Omitir `output` inclui todas as saídas em `summary`, `by_horizon` e `cells`. Com `output="total"`, use o nome real da raiz. A comparação econômica ainda percorre todas as folhas.

A política local desliga o fator e mantém a configuração de dependência das demais entradas. As políticas acima selecionam os modelos locais no início e os reajustam a cada fechamento. Para simular também as revisões mensais, adicione `review_every=1, approve_if_qualified=True` a `opcoes` para as seis políticas. Verifique `reviews` para distinguir revisão de aprovação. Em dados com revisões retroativas a revisão de modelos pode ser exploratória.

### Como o Lab escolhe o modelo temporal de F

`factor_forecast="engine"` repete a seleção temporal em cada corte, inclusive nas origens do backtest da composição. Compara o CRPS em H1 do fator nas últimas doze origens mensais possíveis. Exige pelo menos quatro origens com fator estimável. Cada origem interna reestima o extrator e os parâmetros de escala só com o histórico então disponível. O alvo é a diferença realizada do painel projetada pelo extrator congelado nessa origem. No PCA, por exemplo, o Lab usa os pesos, médias e desvios da origem para transformar a nova observação. Por isso o alvo é uma estimativa do fator latente, na escala da emissão.

A grade padrão contém `seasonal_ar1`, `ar1`, `local_level` e `empirical_level`. A primeira opção usa a dinâmica sazonal do Lab e as demais usam os adaptadores do engine. Para mudar a grade, forneça `factor_candidates=("seasonal_ar1", "ar1", "median", "arima")`. As duas opções adicionais correspondem à mediana dos últimos 12 meses e a ARIMA(1,0,1). O contrato aceita os nomes dessas seis opções. A ordem da lista é irrelevante. O CRPS interno usa duas amostras de 384 caminhos, com sementes comuns aos candidatos em cada origem.

O vencedor precisa ser elegível nas mesmas origens e conseguir projetar 24 meses no corte. Ganha o menor CRPS médio com desempate pelo nome. Com pouca evidência ou nenhum vencedor elegível, o modelo temporal usa `seasonal_ar1` e registra `temporal_fallback`. Falta de núcleo para extrair F é outra situação, registrada em `fallback` por entrada. Para inspecionar o que ocorreu, use o resultado de `avaliar_fator` em `r`.

```python
for row in r.publications.query("policy == 'pca_engine'").itertuples():
    estado = row.common_factor or {}
    print(row.cutoff, row.status, estado.get("temporal_model"),
          estado.get("temporal_scores"), len(estado.get("temporal_origins", ())),
          estado.get("temporal_rejections"), estado.get("temporal_fallback"),
          estado.get("fallback"))
```

As trajetórias de F são compartilhadas por caminho e mês. Cada parte própria continua concorrendo pelo nível reconstruído. A aprovação de um conjunto de modelos locais e a regra automática de F têm ciclos distintos. A escolha de F por H1 pode perder em H12 ou no acumulado. O replay externo mede esse efeito e preserva a comparação com o modelo sazonal fixo.

### Ler os resultados

1. **Disponibilidade.** Compare `months`, `gaps`, `substitutions` e `publication_rate` em `r.summary`. Confira o status e as tentativas em `r.publications`. Uma lacuna permanece no denominador. A emissão preservada de outro corte não é pontuada como nova.
2. **Árvore.** Compare MAE H1, viés e MAE acumulado em `summary`. Consulte `by_horizon` para CRPS, largura, cobertura e contagem. Menor MAE ou CRPS é melhor. Viés positivo significa subestimação. Para o intervalo nominal de 95%, examine cobertura e largura juntas. `n` conta pares comuns a todas as políticas. `n=0` significa ausência de evidência. O acumulado usa a soma em cada trajetória e exige a janela realizada completa.
3. **Entradas.** `input_levels` traz os níveis previstos e realizados por origem, alvo e entrada. `input_comparison` compara cada política com `reference` nos pares disponíveis para ambas. O padrão é a primeira política com fator desabilitado ou, na ausência dela, a primeira declarada. `gain = 1 − MAE / reference_mae`. Um ganho de 0,12 representa redução de 12%. Referência com MAE zero produz ganho indefinido. Compare `planned`, `issued`, `observed`, `active` e `n`. Os pares podem variar entre políticas. O diagnóstico legado `factor_diagnostics` mede diferenças e correlação simulada de postos.
4. **Fator.** `factor_performance` registra a projeção compartilhada, seu alvo congelado, CRPS, erro assinado e faixa por mês. `mae_gain_vs_zero` é a redução absoluta de erro frente a prever zero na escala padronizada. `mae_gain_vs_persistence` usa o último valor de F como previsão. Valores médios positivos indicam ganho contra a respectiva referência. Compare sazonalidade por mês-alvo e horizonte dentro do mesmo extrator. Cada extrator define seu próprio alvo. Compare extratores pelos níveis originais e pela árvore. A política local, o controle `shared=False` e cortes sem uma emissão com fator compartilhado ficam fora desta tabela.
5. **Impacto econômico.** `economic_comparison` soma os erros absolutos das folhas em `gross_error` e os erros assinados em `net_error`. Erro líquido pequeno com erro bruto grande indica compensação. `wape` divide o bruto pela soma absoluta dos realizados. `improved_share` é a fração de folhas com erro absoluto menor que o da referência naquele par. A comparação exige todas as folhas pareadas. Acompanhe `leaves` e `paired`.

```python
print(r.summary)
print(r.by_horizon.query("kind == 'point' and horizon in [1, 6, 12, 24]"))
h1 = r.input_comparison.query("horizon == 1 and n > 0 and active > 0")
print(h1.assign(melhorou=h1.mae < h1.reference_mae).groupby("policy").melhorou.agg(["sum", "count"]))
f = r.factor_performance.dropna(subset=["actual"])
print(f.groupby(["policy", "horizon"]).agg(
    n=("error", "count"), mae=("error", lambda err: err.abs().mean()),
    ganho=("mae_gain_vs_zero", "mean"), crps=("crps", "mean"),
))
print(r.economic_comparison.query("horizon == 1").groupby("policy")[
    ["gross_error", "net_error", "budget_share_improved"]
].mean())
```

Para a visão por orçamento, passe `budgets` com uma linha por versão de cada folha. Colunas obrigatórias são `output` (nome da saída da folha), `target` (mês-alvo), `as_of` (data de disponibilidade) e `value` (orçamento finito, não negativo, em moeda comum). As duas datas são colunas pandas com fuso. A chave tripla deve ser única. Para cada alvo vale a última versão disponível até `available_at`. `budget_share_improved` divide o orçamento das folhas que melhoraram pelo total da cesta. Empate não conta como melhora. Falta de versão, total zero ou cesta sem comparação completa produz NaN. Sem orçamento, ainda é possível comparar a magnitude dos erros em moeda. Os orçamentos servem à avaliação externa e não alteram a seleção.

### Investigar uma média negativa

```python
c = r.factor_contributions
falhas = c.query("status == 'rejected' and rule == 'mean_min'")
print(falhas.sort_values("horizon").groupby(
    ["policy", "cutoff", "attempt", "input"], as_index=False
).head(1))
```

Para uma participante, `mean ≈ last + factor + own`. As duas parcelas são acumuladas até o horizonte indicado. Veja qual parcela puxou a média para baixo. Compare com `marginal_mean` e `sampling_discrepancy` para identificar quando só a média amostral cruzou o limite. A tabela inclui as entradas participantes publicadas e os pontos de entrada que violaram o contrato em cada tentativa, inclusive em cortes recuperados. Falhas de ajuste, violações nas saídas compostas e causas de esgotamento ficam em `publications.attempts` e `publications.failure`. Um valor negativo isolado em uma trajetória pode coexistir com média válida.
