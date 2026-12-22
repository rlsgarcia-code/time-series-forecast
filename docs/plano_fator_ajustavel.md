# Plano de implementação · Fator comum ajustado pelo erro de previsão

**Implementado até P3.** O [guia de recuperação e ajuste](ajuste_fator_comum.md) cobre a seleção em etapas. O [guia da seleção conjunta](selecao_conjunta.md) mostra a API executável para comparar configurações completas pelo erro da saída, acumulado e CRPS. O plano abaixo é histórico. Continuam em aberto os pesos financeiros versionados dentro da seleção e a verificação integral de publicação em cada origem interna com horizonte parcialmente observado.

**Estado** — Proposta de evolução do Lab. A API nova abaixo é um desenho para implementação. A referência é o checkout local de `279608b` com as mudanças locais de análise fatorial linear. Os 35 testes existentes de fator, publicação/replay, seleção mensal e configuração de modelos passaram nessa base.

## Decisão a tomar com o replay

O ganho procurado é emitir previsões válidas que reduzam o erro dos níveis individuais e do acumulado, preservando a distribuição conjunta. Primeiro medir o efeito de selecionar o modelo de previsão do fator mantendo o PCA fixo. Depois liberar a direção do PCA. A segunda mudança só justifica seu custo se superar a primeira em cortes externos. Uma terceira experiência, isolada, testa redução de exposição em entradas com falhas recorrentes.

A unidade de seleção passa a ser a configuração completa **(regra de extração, modelo temporal do fator, modelos das partes próprias, modelos das demais entradas)**. Cada política de busca tem um orçamento e registra alternativas avaliadas, motivos de rejeição e resultados por origem. O modo atual continua sendo o padrão. A ponderação econômica opcional permite que uma área com maior orçamento influencie mais a escolha do fator e dos modelos locais. O orçamento financeiro de cada área e o limite computacional de avaliações são configurações independentes.

## 1. Contrato matemático

Em cada origem mensal t, formar Z com diferenças padronizadas pelo prefixo disponível, reaproveitando o núcleo elegível de [common_factor.py](../src/time_series_lab/common_factor.py). Guardar nomes, datas, centros, escalas e exclusões. Séries com início tardio podem receber sensibilidade no trecho comum. Constantes e entradas sem evidência suficiente seguem o tratamento univariado do Lab.

Com v₁, v₂ e v₃ direções ortonormais do PCA de Z, definir

```text
v(α, β) = normalizar(v₁ + α v₂ + β v₃)
F        = padronizar(Z v(α, β))
λᵢ       = Cov(ΔXᵢ, F) / Var(F)
uᵢ       = ΔXᵢ − λᵢ F
```

A busca produz **um único fator**. (0, 0) reproduz o PC1 atual. Usar direções antes de padronizar o fator final. Com a base congelada, cada nova direção altera F histórico, as sensibilidades e os dados dos ajustes locais. Calcular λᵢ com os pares mensais válidos da entrada. Preservar em uᵢ a deriva da série.

**Estabilidade da base.** Inicializar a orientação do PC1 pela convenção atual. Escolher sinal determinístico para os demais e alinhar por produto interno com a base do prefixo anterior nas colunas comuns. Registrar espectro, sobreposição, mudança de núcleo e alinhamento. Se PC2/PC3 forem indistinguíveis, usar alinhamento ortogonal do bloco com uma referência anterior confiável ou suspender os eixos ambíguos. Se a fronteira PC3/PC4 for instável, excluir o eixo instável. Com posto insuficiente, restringir a busca às direções identificáveis, até PC1. Se o próprio PC1 for inelegível, registrar o fallback vigente. Fixar tolerâncias e testar o alinhamento antes do replay externo. Reconstruir as referências em ordem cronológica para reproduzir execuções sem estado prévio.

Para a trajetória r no horizonte h, calcular

```text
Xᵢ(r,h) = Xᵢ(t) + Σⱼ₌₁…ₕ [λᵢ F(r,j) + uᵢ(r,j)]
```

Sortear trajetórias temporais inteiras do modelo do fator. Cada entrada participante recebe a mesma realização (r,j). Aplicar as fórmulas da árvore por trajetória e calcular os intervalos a partir dos resultados. Usar o mecanismo de dependência existente nas entradas externas. Medir a dependência remanescente entre as partes próprias, hoje simuladas com choques independentes. Se ela for material, investigar a calibração antes de promover.

## 2. API proposta

Estender `CommonFactorPolicy` com uma única política opcional de busca. Manter em `CompositionPolicy` as opções de composição e em `InputCandidatePolicy` os contratos de cada entrada. Valores abaixo ilustram o primeiro experimento.

```python
from time_series_lab import (
    AR1Spec, CommonFactorPolicy, EmpiricalLevelSpec,
    FactorSearchPolicy, InputCandidatePolicy, LocalLevelSpec, ReplayPolicy,
)

def configurar(entradas, *, ajustar_pca):
    eixo = (-0.25, 0.0, 0.25) if ajustar_pca else (0.0,)
    return CommonFactorPolicy(
        inputs=tuple(entradas),
        extractor="pca",
        factor_forecast="engine",
        search=FactorSearchPolicy(
            coordinates=eixo,
            factor_candidates=InputCandidatePolicy(
                models=(AR1Spec(), LocalLevelSpec(), EmpiricalLevelSpec()),
            ),
            max_rounds=2,
            max_evaluations=96,
            rotation_penalty=0.05,
        ),
    )
```

O produto cartesiano dos dois eixos fornece até nove direções. Incluir sempre a origem e o modelo sazonal com reversão atual como referência temporal. Oferecer também geração automática pela `CandidatePolicy` quando não houver lista explícita. Os modelos do fator operam em escala original com suporte real. Reutilizar adaptadores, critérios de elegibilidade e amostragem do motor. O fator é uma série interna versionada, separada dos nomes de negócio, das entradas conhecidas e das fórmulas privadas.

Propor um argumento opcional `publication_policy` em `backtest_expression` para reproduzir as regras do workflow na seleção. Encaminhar o contrato ativo na inicialização, revisão e qualificação de alternativas. Validar grade finita com zero, limites, suporte dos modelos e coerência entre busca, extrator e dinâmica. Suportar reconstrução a partir de mapas e leitura de artefatos anteriores.

## 3. Objetivo e busca

Para cada candidato, guardar métricas antes de agregar. Usar erro assinado realizado − média prevista em conformidade com o Lab. Comparar candidatos nos mesmos pares de origem e alvo. Usar escalas positivas comuns calculadas com o treino da origem e regra explícita para escala degenerada.

```text
J = w₁ MAE normalizado dos níveis das entradas
  + w₂ MAE normalizado do acumulado da saída escolhida
  + w₃ CRPS normalizado das saídas
  + w₄ perda das áreas ponderada pela participação no orçamento
  + η (α² + β²)
```

Normalizar pesos ativos e declarar seus valores no manifesto do experimento. Proposta inicial de pesos iguais entre os termos ativos, com média por série antes de agregar as entradas. Ativar o acumulado quando a saída e a janela estiverem declaradas. Somar os desvios da janela antes do valor absoluto. Para intervalos, somar as trajetórias antes dos quantis. Janela incompleta fica fora do termo acumulado para todos os concorrentes. Evidência insuficiente para um objetivo exigido impede qualificação. Reutilizar `MonthlySelectionObjective` para H1, janela completa, mínimo de origens e peso temporal. Preservar os critérios existentes de cobertura, qualificação e aprovação.

Separar **qualidade** de **disponibilidade**. Avaliar a média reconstruída de cada entrada e saída com contrato em todos os 24 horizontes gerados, inclusive sem realizado. Verificar vintages necessárias para saídas compostas. Identificar verificações impossíveis por falta de dados. Medir por configuração taxa de cortes válidos e causas das violações. Entre opções com evidência e qualidade qualificadas, priorizar continuidade histórica e depois menor J. Para a emissão efetiva o contrato do corte é obrigatório, aplicado à amostra final. Nenhum corte difícil pode desaparecer do denominador.

### Como o tamanho de cada área influencia a otimização

O termo opcional w₄ mede o erro de cada **saída econômica** depois de aplicar sua fórmula em cada trajetória. Uma série individual que já representa o valor da área pode ser exposta diretamente como saída. Para uma folha composta, medir a média das trajetórias de g, inclusive quando houver produtos de variáveis. Uma taxa, uma razão e uma quantidade podem ter magnitudes muito distintas do orçamento que representam.

Declarar um conjunto de áreas disjuntas no mesmo critério contábil, por exemplo todas as folhas ou grupos sem sobreposição. Rejeitar a combinação de ancestral e descendente na mesma cesta. No grafo livre, exigir uma lista explícita de saídas economicamente disjuntas. Calcular cada entrada compartilhada uma vez por trajetória e contabilizar seu efeito em cada área afetada. O orçamento da área entra uma vez por saída, independentemente da quantidade de entradas da fórmula. O erro líquido do total continua disponível no termo w₂.

Para cada origem t, alvo t+h e área a, definir uma magnitude B em unidade monetária comum, conhecida no corte. Usar uma de duas fontes declaradas para toda a cesta.

- **Orçamento** — último valor aprovado para o alvo com `as_of` disponível na origem. Versionar por saída, alvo, data de disponibilidade e revisão. Um orçamento anual comum às áreas pode definir participações anuais repetidas em cada mês do exercício. Declarar essa periodicidade explicitamente.
- **Nível histórico** — quando a própria saída está em unidade monetária comparável, usar a média dos valores absolutos dos últimos 12 meses disponíveis até a origem. Reconstruir o histórico da saída com a versão de dados e fórmula disponível no corte. Registrar a amostra mínima e os meses usados. Essa modalidade é uma aproximação explícita para casos sem orçamento formal.

```text
pₐ = Bₐ / Σᵦ Bᵦ
qₐ = (1 − γ) / número_de_áreas + γ pₐ
L(t,h) = Σₐ qₐ |realizadoₐ − média_previstaₐ| / Sₐ
L_áreas = média de L(t,h) nos pares comuns, com pesos temporais declarados
```

Usar como escala Sₐ o nível absoluto médio histórico da área no treino, com piso positivo comum declarado na unidade da moeda para níveis próximos de zero. A opção γ=0 aplica pesos iguais, γ=1 aplica a participação integral e valores intermediários reservam influência às áreas menores. w₄ determina a importância do termo no custo conjunto. Com a opção desativada, w₄=0. Manter o PCA padronizado. A ponderação orienta a rotação e a escolha dos modelos pelo custo final.

Quando Bₐ = Sₐ em todas as áreas com escala positiva e γ=1, a expressão se reduz a Σ|erroₐ| / ΣBₐ. Assim um desvio de mesmo valor monetário tem o mesmo custo em qualquer área, e erros relativos iguais custam mais onde há mais recursos. Multiplicar novamente o erro bruto em moeda por Bₐ daria peso duplicado ao tamanho da área.

**Exemplo de inversão da escolha.** Duas áreas têm orçamento e nível médio de 90 e 10 milhões. Todos os demais termos e condições de publicação são iguais.

| Configuração | Erro relativo A | Erro relativo B | Média uniforme | Ponderada 90/10 | Soma dos erros absolutos |
|---|---:|---:|---:|---:|---:|
| P | 1% | 8% | 4,5% | 1,7% | 1,7 milhão |
| Q | 3% | 2% | 2,5% | 2,9% | 2,9 milhões |

A média uniforme escolhe Q. A ponderada escolhe P. O replay também deve expor os 8% de erro em B e verificar as tolerâncias por área.

**Contrato proposto.** Estender `CompositionPolicy` com `area_weighting` opcional e persistir a política e a versão das fontes no diário. O exemplo usa nomes de saídas genéricos e valores em unidades de moeda. `budget_rows` contém registros com `output`, `target`, `as_of` e `value` provenientes da tabela de orçamentos versionados. Passar as linhas ao iniciar o workflow e anexar revisões no fechamento ou na recarga. O backtest direto recebe as mesmas linhas. A seleção resolve uma tabela de pesos por origem e alvo, compartilhada por todos os candidatos.

```python
from time_series_lab import AreaWeightingPolicy, CompositionPolicy

def ponderar(fator, participacao):
    return CompositionPolicy(
        common_factor=fator,
        area_weighting=AreaWeightingPolicy(
            outputs=("area_a", "area_b"),
            source="budget",  # ou "historical_level"
            lookback=12,
            min_history=6,
            scale_floor=1.0,
            share=participacao,  # γ
            loss_weight=1.0,    # w₄ antes de normalizar os termos
        ),
    )
```

Validar nomes, unidade comum, valores finitos e não negativos, chaves únicas e participação entre zero e um. Um orçamento zero explícito é válido quando a soma é positiva. Com total zero, linha ausente ou histórico insuficiente, registrar a causa e marcar o par como indisponível para todos os concorrentes. Exigir cobertura mínima de pares completos predefinida para qualificação ponderada e divulgar as lacunas. Evitar preencher dados com revisões posteriores ou eliminar áreas silenciosamente. A emissão vigente continua sujeita ao contrato de publicação para todas as entradas e saídas, inclusive as de peso zero.

O campo existente [`CompositionPolicy.output_weights`](../src/time_series_lab/composition.py) pondera o CRPS normalizado e a cobertura agregada com pesos fixos por saída. Manter sua semântica e registrar eventuais pesos explícitos separadamente. Aplicar as participações econômicas ao termo w₄ uma única vez. Usar a variação desse termo ao priorizar trocas de modelos locais sob orçamento de busca limitado, incluindo todas as áreas afetadas por uma entrada compartilhada.

### Algoritmo de uma seleção

1. Fixar origens internas, calendário, alvos disponíveis, vintage por origem, candidatos, regras, sementes e orçamento. Gerar propostas com informações disponíveis no prefixo correspondente. Congelar a cesta, as escalas e os pesos econômicos de cada par com a informação daquele corte. Incluir a configuração vigente e a referência PC1 com dinâmica atual.
2. Para cada origem, calcular a base PCA uma vez. Para cada direção avaliada, reextrair F, recalcular λ e u e ajustar os candidatos. Rejeitar inelegibilidade no escopo correto. Erros de contrato devem chegar ao chamador.
3. Começar pelo PC1. Para cada candidato temporal do fator, pontuar os modelos locais sobre os níveis reconstruídos com esse fator. Formar uma referência por fator, manter os melhores locais e explorar substituições por impacto na saída com o mecanismo existente. Pontuar na árvore completa.
4. Fixar temporariamente as especificações vencedoras. Variar a direção, reajustando os modelos nas séries transformadas. Reabrir a competição temporal e local nas melhores direções. Reservar orçamento para testar ao menos uma direção alternativa com nova seleção local, pois uma troca isolada pode esconder um ganho conjunto.
5. Encerrar por estabilização, limite de rodadas ou orçamento. Uma avaliação equivale a uma configuração completa pontuada nas origens internas. Registrar também número de ajustes, tempo, memória e motivos de parada. Deduplicar propostas, ordenar desempates por menor rotação e identificador estável. O resultado é o melhor candidato avaliado, com busca limitada.
6. Reajustar a configuração escolhida até o corte e gerar a distribuição completa. Guardar alternativas qualificadas e suas evidências. Na ausência de candidato qualificado, seguir o fluxo de revisão ou falha explícita cabível.

Reutilizar ajustes por revisão dos dados, origem, base alinhada, direção, entrada e especificação. Alterar apenas o modelo temporal permite reaproveitar as trajetórias próprias. Alterar a direção exige recalcular os ajustes afetados. Sementes comuns por origem, papel e entrada, independentes da ordem da busca. Processar uma direção por vez e limitar o cache de caminhos.

## 4. Integração e ordem das entregas

| Etapa | Onde atuar | Entrega e condição para avançar |
|---|---|---|
| 0 · Linha de base | [Testes do fator](../tests/test_common_factor.py), [replay](../src/time_series_lab/replay.py) | Congelar resultados com seeds fixas. Gerar um painel mensal reproduzível e registrar o primeiro horizonte de violação por entrada, inclusive em tentativas rejeitadas. |
| 1 · Extração | [common_factor.py](../src/time_series_lab/common_factor.py) | Separar preparo do painel, extração, sensibilidades e dinâmica. Reproduzir PC1 em (0,0), testar bases degeneradas e reconstrução exata das diferenças. |
| 2 · Modelo de F | [common_factor.py](../src/time_series_lab/common_factor.py), [composition.py](../src/time_series_lab/composition.py) | Usar o registro de modelos para ajustar e simular F. Compartilhar a mesma função de projeção em backtest, emissão, prévia e cálculo da média marginal. Hoje a emissão também calcula a média sazonal diretamente. Verificar igualdade por seed depois de reabrir o SQLite. |
| 3 · Seleção | [composition.py](../src/time_series_lab/composition.py), [selection_config.py](../src/time_series_lab/selection_config.py) | Extrair avaliador reutilizável de combinação fixa. Adicionar busca em módulo próprio. Integrar perda por área, prioridade das trocas, orçamento de busca, filtros e diagnóstico ao `CompositionRun`. Verificar por enumeração em painel pequeno. |
| 4 · Operação | [monthly_workflow.py](../src/time_series_lab/monthly_workflow.py), [operational.py](../src/time_series_lab/operational.py), [publication.py](../src/time_series_lab/publication.py), [model_config.py](../src/time_series_lab/model_config.py) | Fechar, revisar, recuperar, recarregar, sobrescrever e restaurar a configuração completa. Versionar orçamentos e reproduzir pesos de cada corte. Testar falha de ajuste e violação da média separadamente. |
| 5 · Avaliação | [replay.py](../src/time_series_lab/replay.py), [exemplo mensal](../examples/replay_monthly.py), [guia do fator](fator_comum.md), [API](engine_api.md) | Comparar políticas, disponibilizar relatório reproduzível, documentar a decisão de adoção e executar a suíte completa. |

**Identidade e persistência.** Uma função comum deve gerar o ID da combinação a partir de contratos, regra da direção, modelo temporal e especificações locais. Aplicar em busca, revisão, qualificação, tentativas, override e rollback. Diferenciar configurações com modelos locais idênticos. Separar esse ID estável do ID do ajuste, que incorpora revisão, corte, núcleo, base, direção realizada e ajustes. Armazenar em `CompositionRun.common_factor` a base, o alinhamento, os parâmetros escolhidos, sensibilidades, referência do ajuste temporal e motivos de fallback. Guardar a evolução da busca em `search_diagnostics`. Transferir também o ajuste do fator do repositório temporário de revisão. Testar leitura dos IDs legados e dos estados salvos anteriormente. Atualizar contratos de serialização e exportações públicas.

**Ciclo mensal.** A inicialização escolhe a configuração. A cada fechamento, reestimar a base com o prefixo disponível, aplicar a direção aprovada na base alinhada e reajustar os modelos aprovados. Uma revisão explícita pode buscar outra direção e outros modelos dentro da política ativa. Reavaliar a configuração vigente nas mesmas origens. Manter a promoção sujeita às regras atuais. Um override local herda a direção e o modelo temporal aprovados. O rollback recupera a receita versionada e a valida no corte atual. Invalidar caches afetados por recarga retroativa. Emissões arquivadas permanecem auditáveis.

**Recuperação.** Se a configuração falhar, testar alternativas completas qualificadas dentro do orçamento de publicação. Distinguir falha do ajuste do fator, ajuste local inelegível, divergência amostral e violação do nível reconstruído. Uma troca de direção exige reconstruir o painel e os ajustes afetados. O comprovante registra a configuração aprovada e a efetiva, a origem da alternativa, cada rejeição e, para as entradas participantes, último nível, parcelas acumuladas do fator e da parte própria, média final e limite por horizonte. A recuperação vale para aquela emissão. Se esgotada a busca, registrar a lacuna e a causa. Usar o nível e a média obtidos das trajetórias originais, sem truncamento.

## 5. Replay causal e decisão de adoção

Fixar antes da comparação os pesos, penalidade, orçamento, limiares de materialidade, janelas e mínimo de observações de cada métrica. Separar o período de desenvolvimento dos cortes finais de avaliação. Toda decisão simulada no corte T usa apenas o diário conhecido até T. As origens internas t usam cada uma seu prefixo, incluindo escalas, PCA, séries próprias e vintages. A perda interna só usa alvos observados até T. Aplicar revisões de dados quando entraram no diário. Identificar análises exploratórias sobre bases reconstruídas.

| Política | Extração | Projeção de F | Pergunta |
|---|---|---|---|
| A | Sem fator | — | Qual o desempenho do fluxo univariado? |
| B | PCA fixo | Sazonal com reversão atual | Qual a referência implantada para o fator? |
| C | Mediana | Mesma de B | Qual o efeito da extração robusta? |
| D | Análise fatorial | Mesma de B | Qual o efeito de modelar ruídos heterogêneos? |
| E | PCA fixo | Seleção conjunta pelo engine | O que se ganha com a competição temporal e local? |
| F | PCA ajustável | Mesma busca de E | Qual o ganho incremental da direção aprendida? |

**Experimento de ponderação.** Repetir E e F com w₄ ativo e igual entre as execuções. Para cada uma, comparar γ=0 e γ=1, mantendo fonte, áreas, sementes, contratos, limites de busca e demais parâmetros. Usar γ=0,5 como experiência intermediária predefinida se necessário. Avaliar todas as políticas pelas mesmas métricas uniformes e ponderadas. O contraste entre w₄=0 e w₄ ativo com γ=0 mede o efeito de incluir o termo das áreas. O contraste entre γ=0 e γ=1 isola a escolha dos pesos. Para a API de replay abaixo, criar variantes via `ReplayPolicy(composition_policy=...)` substituindo `area_weighting` na política vigente com `dataclasses.replace` e preservando as opções de composição.

Usar o mesmo conjunto de modelos temporais e locais em E/F. Assegurar avaliação do vencedor de E dentro de F nas origens internas. Reportar custo computacional incremental. Quando o resultado de E divergir de B, repetir com direção fixa, novo objetivo e apenas a dinâmica temporal de B para separar o efeito do objetivo do efeito da competição temporal.

### Uso pretendido da API de replay

O exemplo usa a função `configurar` acima. O chamador fornece um workflow com diário, contrato de publicação, entradas participantes e saída da árvore. `inicio` e `fim` delimitam emissões. `avaliar_ate` amplia só os alvos observados até o limite do diário.

```python
from time_series_lab import BacktestConfig, MonthlySelectionObjective

def comparar(workflow, workflow_id, entradas, contrato, saida, inicio, fim, avaliar_ate):
    nomes = tuple(entradas)
    comum = dict(
        publication_policy=contrato,
        backtest=BacktestConfig(30, horizon=24, step=1, seed=42),
        objective=MonthlySelectionObjective(output=saida, cumulative_window=(1, 6)),
        review_every=1,
        approve_if_qualified=True,
    )
    politicas = {"A": ReplayPolicy(disable_common_factor=True, **comum)}
    for chave, metodo in (("B", "pca"), ("C", "median"), ("D", "factor_analysis")):
        fator = CommonFactorPolicy(inputs=nomes, extractor=metodo)
        politicas[chave] = ReplayPolicy(common_factor=fator, **comum)
    for chave, ajustar in (("E", False), ("F", True)):
        fator = configurar(nomes, ajustar_pca=ajustar)
        politicas[chave] = ReplayPolicy(common_factor=fator, **comum)
    return workflow.replay(
        workflow_id, policies=politicas, output=saida, start=inicio, end=fim,
        evaluation_end=avaliar_ate, cumulative_window=(1, 6),
    )
```

A aprovação acima simula a regra vigente dentro do replay isolado. Distinguir no relatório a configuração sugerida, a aprovada e a aplicada. A revisão após o fechamento vale para emissões subsequentes. Usar a mesma política de recuperação, número de caminhos e sementes para todas as comparações.

### Relatório mínimo

- **Disponibilidade** — todas as competências no denominador, novas emissões válidas, recuperações, lacunas, tentativas e primeiro horizonte violado. Verificar cobertura dos nós e dos 24 alvos por emissão. Identificar fallback sem fator.
- **Qualidade** — parear por corte, alvo, saída ou entrada e janela. Comparar F com E e B em pares comuns, incluindo MAE e viés por entrada e por horizonte, acumulado completo, CRPS, cobertura de 95%, largura e contagem. Mostrar casos recuperados e casos exclusivos de cada política. Usar `publications`, `cells`, `by_horizon` e `by_publication_status`. Acrescentar ao diagnóstico de entradas níveis e parcelas acumuladas além das diferenças já disponíveis.
- **Impacto econômico** — por área, origem e horizonte, guardar fonte, versão, B, S, q, contribuição individual para a perda e erro em moeda. Exibir soma dos erros absolutos das áreas, erro líquido do total, erro relativo uniforme e ponderado, pior área e desempenho por faixa de orçamento. Aceitar a ponderação se reduzir o erro econômico externo frente à variante uniforme dentro das tolerâncias pré-fixadas de qualidade por área, disponibilidade e calibração. Registrar comparações inconclusivas.
- **Dependência** — por horizonte comparar estatísticas de Spearman das variações observadas e simuladas em meses e pares compatíveis, dependência remanescente das partes próprias, dispersão dos agregados e frequência de extremos. Informar meses úteis e pares válidos. Identificar amostra insuficiente.
- **Estabilidade e custo** — por corte mostrar direção, alinhamento, variação dos pesos, sensibilidade, modelo de F, trocas locais, custo por parcela, avaliações, ajustes e tempo. Auditar concentração dos ganhos em poucos cortes e sensibilidade à seed.

**Regra de decisão proposta.** Aceitar a rotação apenas com ganho externo material de disponibilidade ou de qualidade relativamente a E, respeitando as tolerâncias pré-fixadas para continuidade, MAE H1 e acumulado, CRPS e calibração frente a E e à referência operacional. Se houver empate, preferir o modelo mais simples. Se faltar amostra, registrar o resultado como inconclusivo. Exemplo de limite amostral com 60 níveis completos e primeiro treino de 30 meses, antes de reservar cortes externos, há no máximo 30 pares H1 e 7 pares H24 por série. Reportar os números efetivos. Meses sobrepostos e séries com o mesmo choque não são réplicas independentes.

## 6. Aceite técnico e entregáveis

- Gerar painel sintético determinístico com 64 séries, cerca de 60 meses, sazonalidade, reversão, ruído de cauda pesada, entradas tardias, constantes e uma árvore com produto e soma. Repetir com fator imprevisível e com uma direção de menor variância que contenha sinal previsível.
- Garantir que trocar dados posteriores à origem preserve a extração e as previsões daquela origem para uma configuração fixa. Trocar dados posteriores ao corte externo deve preservar também a escolha daquele corte. Testar ordenação das colunas e dos candidatos, sinais, posto, degeneração, faltas de cobertura e limites da busca.
- Reproduzir a inversão P/Q do exemplo, a equivalência com soma dos erros absolutos quando B=S, a invariância a mudança de unidade com piso convertido, as participações mensais e o efeito de uma revisão conhecida só no mês seguinte. Testar nível histórico, histórico curto, orçamento zero ou ausente, entrada compartilhada, hierarquia sobreposta e ausência de dupla ponderação. Confirmar que alterar o orçamento futuro desconhecido preserva as decisões anteriores.
- Controle algébrico com o mesmo operador linear fixo para fator e partes próprias. A previsão central reconstruída deve ser invariante à rotação, dentro da tolerância numérica. Em grade pequena, comparar com enumeração completa e quantificar a diferença da busca limitada.
- Reproduzir queda de uma entrada em H2 e depois H1, alternativa temporal com modelos locais iguais, modelo inelegível e ausência de alternativa válida. Validar horizontes parcialmente observados, vintages, coerência por trajetória e recibos das tentativas rejeitadas.
- Testar reabertura SQLite, dados anteriores, reprocessamento idempotente, revisão concorrente, recarga, override, rollback e integridade das emissões. Rodar a suíte integral com `uv run pytest`.
- Entregar exemplo reproduzível, guia de configuração, manifesto de parâmetros, tabelas do replay sintético e instruções para comparação no ambiente consumidor. A eficácia em dados reais exige execução com o diário do consumidor.

A exposição individual ajustável fica para um experimento posterior se o diagnóstico apontar erros concentrados em poucas séries. Reestimar cada parte própria afetada e comparar com F antes de ampliar o espaço de busca.
