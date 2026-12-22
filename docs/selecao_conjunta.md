# Seleção conjunta do fator e dos modelos pelo resultado da árvore

Use esta opção quando a aplicação já conhece o conjunto de séries correlacionadas e quer decidir se usar o fator melhora uma saída calculada. A saída pode ser uma folha, um grupo ou o total. O Lab recalcula as fórmulas em cada trajetória. Assim, um produto preserva o termo de covariância, e os desvios das folhas podem se compensar no total.

O modo é opcional. Sem `CompositionPolicy.joint_search` permanece a [seleção por etapas](ajuste_fator_comum.md). As regras de promoção e a validação de publicação continuam independentes da escolha do candidato.

## Reproduzir

Na raiz do repositório, execute uma árvore sintética com produto, soma, uma entrada externa compartilhada e uma constante. O primeiro comando simula revisões mensais em uma árvore pequena. O segundo usa 64 entradas no fator e seleciona as famílias uma vez.

```sh
uv run python examples/replay_joint_search.py --review-every 1
uv run python examples/replay_joint_search.py --series 64 --months 3 --evaluations 12
uv run python -m pytest tests/test_joint_search.py
```

Os 60 meses iniciais fornecem 12 origens internas a partir de um treino inicial de 48 meses. Com três fechamentos externos, há quatro decisões de emissão, três realizados em H1 e uma janela H1–H3 completa. Use esse ensaio para validar o fluxo. A amostra externa é curta demais para escolher um modelo de produção.

### Resultado sintético com 64 séries

O segundo comando acima produziu os seguintes erros absolutos médios no total, em unidades sintéticas. Os quatro cortes incluem a emissão inicial. As famílias locais ficaram fixas após a seleção, com reajuste de parâmetros nos três fechamentos.

| Política | Emissões | H1 (3 pares) | Acumulado H1–H3 (1 janela) |
|---|---:|---:|---:|
| Local | 4/4 | 255,64 | 628,51 |
| PCA com seleção temporal | 4/4 | 106,00 | 20,60 |
| Conjunta | 4/4 | 95,85 | 90,46 |

A busca conjunta avaliou 12 configurações, conservou PC1 com sazonalidade e reversão e reduziu pela metade a exposição de uma entrada. Obteve menor erro em H1 e perdeu para o PCA na única janela acumulada. Os limites internos de seleção não asseguram o mesmo resultado em meses externos. Ainda não há observações para medir cobertura de H13 a H24 nesse ensaio.

## Aplicar ao diário da aplicação

O exemplo assume um `MonthlyWorkflow` aberto com o registro de fórmulas, o ID do workflow, a política de composição e o contrato de publicação da aplicação. Passe as chaves de `histories` que integram o fator. Declare em `positivas` apenas entradas estritamente positivas. Mantenha em `base` o mesmo número de trajetórias, política de dependência, pesos das saídas e critérios de cobertura usados no experimento.

```python
from dataclasses import replace
from time_series_lab import (
    BacktestConfig, CommonFactorPolicy, FactorSearchPolicy, JointSearchPolicy,
    MonthlySelectionObjective, ReplayPolicy,
)

def comparar(workflow, workflow_id, base, contrato, entradas, positivas, saida,
             treino_inicial=36, revisar_a_cada=1, **datas):
    objetivo = MonthlySelectionObjective(
        output=saida, cumulative_window=(1, 6), min_origins=4,
        half_life_months=12,
    )
    fator = CommonFactorPolicy(
        inputs=tuple(entradas), log_inputs=tuple(positivas),
        factor_forecast="engine",
        factor_candidates=("seasonal_ar1", "ar1", "local_level", "empirical_level"),
    )
    grade = FactorSearchPolicy(
        coordinates=(-.25, 0., .25), sensitivity_grid=(0., .5, 1., 1.25),
        rotation_penalty=.05, sensitivity_penalty=.02,
    )
    conjunta = JointSearchPolicy(
        objective=objetivo, max_evaluations=48, local_combinations=3,
        h1_weight=1., cumulative_weight=1., crps_weight=1.,
    )
    comum = dict(
        backtest=BacktestConfig(treino_inicial, horizon=24, step=1, seed=42),
        objective=objetivo, publication_policy=contrato,
        review_every=revisar_a_cada, approve_if_qualified=True,
    )
    local = replace(base, common_factor=None, joint_search=None)
    pca = replace(local, common_factor=fator)
    etapas = replace(pca, common_factor=replace(fator, search=grade))
    configuracoes = {
        "local": local,
        "pca": pca,
        "etapas": etapas,
        "conjunta": replace(etapas, joint_search=conjunta),
    }
    politicas = {k: ReplayPolicy(composition_policy=v, **comum)
                 for k, v in configuracoes.items()}
    return workflow.replay(
        workflow_id, policies=politicas, reference="local", output=saida,
        cumulative_window=objetivo.cumulative_window, **datas,
    )
```

Para um teste inicial de custo, use `revisar_a_cada=0`. Nesse caso há seleção inicial e reajustes a cada corte. A revisão mensal com aprovação simulada só afeta emissões posteriores dentro da base isolada. Se o treino inicial for 36 e a janela terminar em H6, são necessários ao menos 45 meses disponíveis para quatro janelas completas. Verifique também o início mais tardio das entradas e os vintages disponíveis. Passe o fator apenas dentro de `composition_policy` ao usar a busca conjunta.

Para um novo workflow, use a política `configuracoes["conjunta"]` em `start_workflow(..., composition_policy=..., publication_policy=...)` com origens mensais. Para o grafo avulso, use `engine.backtest_expression` com `policy`, `backtest`, `input_policies`, `publication_policy` e opcionalmente `publication_sample=(n_paths, seed)`. Na ausência da amostra explícita, o teste do contrato usa os caminhos e a semente do backtest. Na emissão real, passe o contrato de novo a `engine.compose`. Para avaliar uma configuração fixa, reconstrua `CommonFactorPolicy(**run.common_factor["policy"])`, coloque-a em uma política com `joint_search=None` e use `fixed_specs=run.selected_specs`.

## O que compete

1. O controle combina PC1, sensibilidades por mínimos quadrados e sazonalidade com reversão. A revisão inclui também a configuração vigente, mesmo se as famílias locais coincidirem com as do controle.
2. Para cada direção e família de F, o motor refaz a extração e as sensibilidades em cada prefixo. Os modelos das partes próprias e das entradas externas concorrem com suas declarações habituais. A pré-seleção usa CRPS em nível. A busca local testa a referência marginal e substituições priorizadas pelo impacto em H1 e no acumulado. A cada troca o motor simula a árvore inteira. Modelos inelegíveis e direções ambíguas ficam registrados.
3. O motor testa as famílias em `factor_candidates`, sempre incluindo a referência sazonal. Cada família é pontuada pela árvore. As direções seguem a ordem de distância ao PC1. A busca reserva parte do orçamento para variar uma sensibilidade por vez em torno da melhor configuração encontrada, reabrindo a competição local. Prioriza violações de entrada e o impacto estimado no alvo. Reduções precedem ampliações. O mesmo fator atende a todo o conjunto selecionado.
4. A configuração guarda a família temporal, as coordenadas da rotação e os multiplicadores selecionados. O fechamento mensal recalcula a base, os coeficientes e os parâmetros com os dados disponíveis, mantendo essas escolhas até uma revisão aprovada. O rollback completo restaura também a configuração do fator.

`max_evaluations` limita o número de combinações completas pontuadas. `local_combinations` limita quantas são testadas por proposta, respeitando `max_combinations` e reservando espaço para a vigente nas revisões. Uma avaliação contém muitos ajustes e origens. Uma grade grande pode ficar parcialmente explorada. Os campos de janela do piloto de P2 não governam a seleção conjunta. Aqui o calendário vem de `BacktestConfig`, a janela e o mínimo de evidência de `MonthlySelectionObjective`. A grade de P2 fornece coordenadas, multiplicadores, pesos de prioridade e penalidades.

## Custo e critérios

Para cada configuração, calcule os erros em unidades da saída indicada, realizado menos média das trajetórias. O acumulado soma os erros com sinal antes do valor absoluto e exige a janela completa. A meia-vida, quando declarada, pondera as origens pela idade em meses. O CRPS agrega as saídas com os pesos fixos de `output_weights`.

```text
L₁ = MAE(H1) / escala
L₂ = MAE(acumulado) / (escala × meses da janela)
L₃ = CRPS normalizado agregado
J  = (w₁ L₁ + w₂ L₂ + w₃ L₃) / (w₁ + w₂ + w₃)
     + penalidade de rotação + penalidade de sensibilidade
```

A escala comum é a escala de CRPS da saída de referência, calculada sobre os realizados das células internas. A penalidade de rotação multiplica a soma dos quadrados das coordenadas. A de sensibilidade multiplica a média ponderada de (multiplicador − 1)². `input_weights` pondera essa penalidade e a prioridade das entradas. Orçamentos versionados em `budgets` continuam sendo uma avaliação externa.

Para ser elegível, uma proposta precisa ter os mesmos pares de origem, alvo e saída das referências, respeitar a cobertura configurada, ter evidência suficiente e não piorar nenhum dos dois MAEs frente ao controle e à vigente. Esses limites valem mesmo quando algum peso é zero. Com contrato declarado, o motor ainda verifica a amostra da árvore no corte atual em todo o horizonte, inclusive sem realizado. A decisão minimiza J entre as opções elegíveis. Em caso de empate, favorece menor penalidade e a configuração vigente ou a referência.

Se faltar evidência na inicialização, `reference_fallback` mantém o controle sob a validação final de publicação. Na revisão, `no_qualified_challenger` mantém a vigente. O Lab exige os critérios habituais de promoção, incluindo evidência em H13–H24. Se a dinâmica aprovada perder elegibilidade, o fechamento pode tentar o controle PC1 arquivado dentro do orçamento de tentativas e dos limites de qualidade. Procure `source="factor_reference"`. A recuperação é temporária. Se uma média violar o contrato, continua disponível a [recuperação em nível](ajuste_fator_comum.md).

## Auditar o resultado

```python
def inspecionar(report):
    import pandas as pd
    cortes = report.publications.query("policy == 'conjunta'")
    print(cortes[["cutoff", "status", "failure", "factor_variant"]])
    busca = cortes.iloc[0]["joint_search"]
    print(busca["decision"], busca["evaluations"], busca["stop"])
    tabela = pd.DataFrame(busca["candidates"])
    print(tabela[["joint_id", "variant", "central", "crps", "loss", "rejections"]])
    print(report.summary)
    return tabela
```

O identificador `joint_id` distingue configurações com as mesmas famílias locais e fatores diferentes. `pairs_id` identifica a cesta de comparação. `search_diagnostics["joint_search"]` no `CompositionRun` contém as mesmas informações, além da referência e das rejeições de propostas antes da pontuação. `report.reviews` registra decisões posteriores. `factor_variant` representa a regra aprovada e `common_factor` mostra o ajuste efetivo do corte. Confira as substituições antes de atribuir um ganho ao fator.

Compare disponibilidade em todos os cortes e qualidade em pares comuns. Registre também erros e calibração por entrada, folha, grupo e horizonte. Use `report.cells.common` para as saídas e interseccione os alvos publicados de `report.input_levels` para as entradas. Com poucos meses, registre o tamanho da amostra e reserve um período externo para decidir se vale adotar o método. O custo interno mede seleção, sem garantir ganho futuro.
