# Médias negativas, recuperação e PCA ajustável

Uma média negativa em H4 pode bloquear uma emissão de 24 meses mesmo com H1 correto. Primeiro localize a causa em `report.factor_contributions`. A média é a soma do último nível com duas contribuições acumuladas. No [exemplo executável](../examples/replay_factor_adjustment.py), o primeiro corte tem último nível 0,506, contribuição comum +0,214 e parte própria −0,808. O resultado é −0,088. Reduzir a exposição ao fator positivo, mantendo o restante fixo, agravaria a queda.

## Executar e comparar

Na raiz do repositório, execute o exemplo sintético e os testes de regressão.

```sh
uv run python examples/replay_factor_adjustment.py
uv run python -m pytest tests/test_factor_adjustment.py tests/test_common_factor.py
```

Para uma aplicação com `workflow` já aberto, use a função do exemplo ou copie o trecho abaixo. Substitua o ID e as chaves por nomes de entradas previstas, preservando **todas** as regras reais em `contrato`. As chaves de fórmulas e os identificadores dos nós podem ser diferentes dos nomes das entradas.

```python
from dataclasses import replace
from time_series_lab import CommonFactorPolicy, FactorSearchPolicy, PublicationPolicy, ReplayPolicy

workflow_id = "demo"
contrato = PublicationPolicy(inputs={"a": {"mean_min": 0}}, max_candidate_attempts=3)
pca = CommonFactorPolicy(inputs=("a", "b", "c"), factor_forecast="engine")
log = replace(pca, log_inputs=("a",))
busca = FactorSearchPolicy(
    coordinates=(-.25, 0., .25), sensitivity_grid=(0., .5, 1., 1.25),
    horizon=3, lookback=12, min_origins=4,
    input_weights={"a": 2., "b": 1., "c": 1.},
)
opcoes = dict(publication_policy=contrato)
politicas = {
    "local": ReplayPolicy(disable_common_factor=True, **opcoes),
    "pca_original": ReplayPolicy(common_factor=pca, publication_policy=replace(
        contrato, allow_factor_level_fallback=False)),
    "pca_recovery": ReplayPolicy(common_factor=pca, **opcoes),
    "pca_log": ReplayPolicy(common_factor=log, **opcoes),
    "pca_log_sensitivities": ReplayPolicy(common_factor=replace(
        log, search=replace(busca, coordinates=(0.,))), **opcoes),
    "pca_log_adjusted": ReplayPolicy(common_factor=replace(log, search=busca), **opcoes),
}
report = workflow.replay(workflow_id, policies=politicas, reference="local",
                         fiscal_year_end_month=12)
print(report.publications.groupby(["policy", "status"]).size())
print(report.factor_contributions.query("status == 'rejected'").head())
print(report.input_levels.query("input == 'a' and horizon == 4")[
    ["policy", "cutoff", "mean", "factor_scale", "ols_loading", "loading",
     "sensitivity_multiplier", "factor_level_fallback"]])
```

O exemplo de linha de comando usa pesos iguais. Nos dois cortes sintéticos, a referência PCA aditiva sem recuperação ficou sem emissão em ambos. A recuperação publicou duas vezes com alternativa. As três políticas em log publicaram nos dois cortes sem troca. Há apenas um realizado em H1. Esses resultados verificam a mecânica e são insuficientes para escolher uma política pela precisão.

Para iniciar um novo workflow use `composition_policy=CompositionPolicy(common_factor=replace(log, search=busca), coverage_range=None)` e `publication_policy=contrato` em `start_workflow`. Importe `CompositionPolicy` de `time_series_lab`. O replay usa bases isoladas e preserva o workflow de origem. A busca roda de novo a cada reajuste, inclusive sem revisão de famílias. Para simular nova seleção mensal das famílias, use `review_every=1` em todas as políticas e declare a regra de aprovação separadamente.

## P1.1 · Recuperar a emissão em nível

Com `allow_qualified_alternatives=True` e `allow_factor_level_fallback=True` (padrões), a primeira tentativa que usa o ajuste de referência identifica violações das médias de entradas com fator. O workflow reserva uma vaga dentro de `max_candidate_attempts` para uma tentativa conjunta em nível. Com uma única tentativa, só cabe o ajuste inicial. As alternativas convencionais usam as vagas anteriores. A recuperação independe de `max_local_candidates`. Para reproduzir o comportamento anterior, desligue `allow_factor_level_fallback`.

1. As entradas afetadas continuam informando a extração de F. Somente sua previsão muda para o nível direto. O motor conserva as especificações das demais entradas. Para testar essa configuração explicitamente, use `level_inputs=("a",)` em `CommonFactorPolicy`.
2. Para cada entrada afetada, o Lab testa as especificações declaradas ou, na ausência de declaração, o modelo de referência, nível local e nível empírico disponíveis. Ordena pelo CRPS individual entre os admissíveis no corte, com origens suficientes. Uma mesma família ajustada no nível e na parte própria corresponde a previsões distintas.
3. O Lab refaz o backtest das duas configurações e exige os mesmos pares por saída, origem e alvo. Aplica `min_origins` em H1 e `min_coverage` na raiz e compara o CRPS normalizado agregado com `max_relative_crps` vezes a referência. A qualificação interna reutiliza dados de seleção e precisa de avaliação externa no replay.
4. A dependência das entradas em nível volta ao tratamento da composição. As demais participantes conservam F compartilhado. A árvore inteira é recalculada e todas as regras são verificadas na amostra final. O Lab não corta valores em zero. Uma violação exclusiva de saída segue a busca convencional.

No recibo, procure `attempts[*].source == "factor_level"`, `level_inputs`, `current_qualification`, `reference_run_id` e `comparison_run_id` dentro da qualificação, ou o motivo de evidência insuficiente. A troca bem-sucedida tem `status="published_with_alternative"` e `substitutions[*].cause="factor_level_fallback"`. A troca vale para o corte. A próxima competência começa pela seleção aprovada. Em caso de falha, confira `failure`, as tentativas e `forecast_id`. A última emissão preservada continua vinculada ao corte anterior.

## P1.2 · Diferenças logarítmicas

Declare em `log_inputs` apenas séries com domínio estritamente positivo. Zero ou valor negativo no histórico usado gera `ValidationError`. Para uma série que aceita zero ou sinal, mantenha as diferenças usuais. A parte própria admite sinal em ambos os casos e continua com `scale="identity"` e `support="real"`.

Para cada entrada participante em log, o motor estima o fator usando a diferença dos logaritmos e reconstrói cada trajetória r antes de agregar.

```text
d(i,t) = log X(i,t) − log X(i,t−1)
u(i,t) = d(i,t) − λ(i) F(t)
X(i,t+h,r) = X(i,t) exp[ Σⱼ₌₁…ₕ (λ(i) F(t+j,r) + u(i,t+j,r)) ]
```

A previsão central é a média dos níveis simulados. A exponencial da média dos logaritmos em geral dá outro valor. Para atribuição, sejam C e U os efeitos acumulados no log e D = C + U. A parcela comum em nível é C vezes a variação de nível dividida por D, usando o limite X(i,t) para a razão quando D tende a zero. O restante é a parcela própria. As duas parcelas são médias por trajetória. A média marginal analítica e a divergência amostral ficam ausentes no log.

A positividade decorre da reconstrução exponencial enquanto o fator participa. Uma entrada em nível direto, inclusive por histórico curto, segue o modelo de nível e o contrato de publicação. `mean_min=0` restringe a média. Trajetórias negativas individuais ainda podem ocorrer em modelos aditivos.

## P2 · Escolher direção e sensibilidade por erro de previsão

`search=None` mantém o extrator original. A busca opcional exige PCA. Cada origem interna refaz a padronização, a base, a dinâmica e a decomposição com o prefixo disponível. Para cada par da grade, o motor calcula um único fator.

```text
v = normalizar(v₁ + α v₂ + β v₃)
F = padronizar(Z v)
λ_OLS(i) = Cov(dᵢ,F) / Var(F)
λ(i) = m(i) λ_OLS(i)
```

PC1 usa a orientação original. Os demais eixos têm sinal fixado pela maior coordenada absoluta. Eixos ausentes, de posto insuficiente ou com valores singulares quase empatados são rejeitados quando solicitados. A direção (0,0) e o multiplicador 1 são obrigatórios. As grades aceitam até nove valores distintos cada, coordenadas em [−1,1] e multiplicadores em [0,2]. O padrão testa nove direções e quatro sensibilidades por entrada. Cada entrada recebe um único coeficiente efetivo. Com m=0, a parte própria passa a explicar toda a diferença. Prever o nível diretamente é outro experimento.

A busca usa até `lookback` origens com todos os alvos de H1 a `horizon` já conhecidos. Cada entrada precisa de `min_origins` origens comparáveis. Sem evidência, conserva-se OLS. Para cada direção, o custo individual é o MAE dos níveis dividido em cada origem pela média das variações absolutas do treino, acrescido de `sensitivity_penalty * (m−1)²`. Escolhe-se o menor custo por entrada. O custo da direção é a média ponderada desses custos mais `rotation_penalty * (α²+β²)`. Os pesos são positivos e fixos, com padrão 1. Defina-os antes do replay. Os orçamentos versionados enviados a `budgets` continuam restritos à avaliação externa.

A busca usa uma distribuição empírica das variações próprias como modelo de referência barato. Para o log, integra o efeito próprio por momentos exponenciais e o fator por 256 trajetórias com semente fixa. Depois de escolher direção e sensibilidades, o motor testa os modelos da parte própria pelo fluxo normal da composição. Para reabrir a competição das famílias a cada mudança do fator e comparar pelo erro do total e do acumulado, habilite a [seleção conjunta](selecao_conjunta.md).

Em `report.publications.common_factor`, inspecione `search` com `rotation`, `multipliers`, `origins`, `selected_losses`, `objective`, `baseline_objective`, `scores`, `rejections` e `fallback` quando disponíveis. Aumentar ou reduzir λ pode deixar a parte própria correlacionada com F. Verifique `own_factor_correlations`, a estabilidade dos coeficientes e a calibração dos agregados, porque o simulador ainda sorteia as partes próprias separadamente.

Compare primeiro a disponibilidade nos mesmos cortes. Depois avalie MAE, viés, CRPS, cobertura e largura por entrada, folha e total nos mesmos pares observados. Para o acumulado use janelas completas. Separe os casos recuperados e as lacunas. Um custo interno menor não garante melhora no replay externo.
