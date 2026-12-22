# Histórico de versões

## Em desenvolvimento

- [Investigação de execuções mensais](docs/investigacao_execucao.md) com telemetria estruturada,
  ranking marginal, fator e busca conjunta, correlações das variações e coerência por trajetória.
  Inclui exportações JSON/HTML, DataFrames e o Notebook 18.

- Análise fatorial linear de um fator como opção de extração, com variância própria por
  entrada, diagnóstico de ajuste e comparação com PCA e mediana no replay.

- Fator comum mensal opcional para entradas nomeadas, com PCA ou mediana, sazonalidade,
  reversão e comparação de políticas em replay. [Guia de uso](docs/fator_comum.md)

- Histórico independente de configurações de modelos, prévia da árvore, override por entrada
  e rollback seletivo ou integral. O esquema SQLite 5 inclui o histórico de versões.
  [Guia de integração](docs/override_modelos.md)

## 0.5.0

- O fechamento resolve a perda de elegibilidade por entrada com o contrato de publicação ativo.
- A busca de alternativas usa os diagnósticos do corte, reaproveita ajustes e permite validar
  combinações locais com um orçamento explícito. O recibo distingue as especificações aprovadas,
  planejadas e efetivas.
- O replay compara políticas por disponibilidade e precisão, exporta pares para a comparação com
  o legado e calcula janelas pelo calendário fiscal. Realizados posteriores podem ser usados na
  avaliação das emissões, mantendo o corte dos ajustes.
- A calibração pode usar uma janela de erros recentes e permitir redução de intervalos.
- O caso sintético de uma entrada inicialmente nula recuperou 22 de 22 competências com a
  política ativa. A validação da árvore real cabe ao consumidor.

[Guia de uso e validação pelo consumidor](docs/validacao_consumidor_05.md)

## 0.4.0 — 16 de dezembro de 2026

O motor passou a separar o fechamento dos realizados da publicação da próxima previsão.
A aplicação pode exigir limites para a média de cada um dos 24 meses e consultar a
decisão de cada corte. A política de publicação é opcional.

### Etapas implementadas

| Etapa | Entrega | Como verificar |
|---|---|---|
| 0. Consistência estatística | O diagnóstico respeita a janela, a escala e a revisão do ajuste no SQLite. A ordem das saídas preserva as sementes. A política distingue a média marginal da média simulada. | `engine.diagnose()`, `metadata["marginal_means"]` e `sampling_discrepancy` |
| 1. Contratos de publicação | O motor verifica limites de média por entrada e saída em cada horizonte. A série e as trajetórias podem conter valores negativos. | `PublicationPolicy` e `PublicationError.violations` |
| 2. Continuidade | O fechamento tenta combinações qualificadas sem trocar o modelo aprovado. Se nenhuma passar, grava a lacuna e mantém a última previsão válida. | `get_publication()`, `get_closing()` e `get_reload()` |
| 3. Replay operacional | Cada política reprocessa o diário em SQLite isolado, incluindo vintages, correções retroativas e revisões simuladas. | `MonthlyWorkflow.replay()`, `ReplayPolicy` e `ReplayReport` |
| 4. Calibração | O relatório compara intervalos brutos e ajustados por horizonte e janela acumulada, usando erros já divulgados em cada corte. | `calibrate_intervals()` e `interval_adjustment()` |
| 5. Modelos | A seleção aceita tendência linear local com Kalman e misturas com pesos fixos ou aprendidos em validação temporal. Cada caminho da mistura usa um único componente. | `LocalLinearTrendSpec` e `EnsembleSpec` |

### Atualização de aplicações

- Faça backup antes de abrir a base na nova versão. A migração automática do
  [esquema SQLite](docs/relacionamentos_banco.md) de 3 para 4 permite referências
  nulas quando falta uma emissão. A migração foi testada com uma base sintética
  criada na revisão `ec4e970` e a verificação de chaves estrangeiras passou.
- Com a política ativa, confira `resultado["publication"]["status"]`. Se o estado for
  `not_published`, o fechamento foi registrado e o ID da nova emissão é nulo.
  `get_latest_forecast()` pode devolver uma edição anterior ou `None`. Sem H1 válido,
  o próximo fechamento registra `missing_h1` e preserva os acumuladores dos detectores.
- As novas sementes podem mudar as simulações ao repetir um experimento da versão anterior.
  Seleções anteriores sem evidência de alternativas precisam de nova seleção para
  disponibilizar substituições qualificadas. A promoção em produção continua explícita.

### Validação e limites

A suíte passou nos 179 testes, incluindo 15 novos casos de
[publicação e replay](tests/test_publication_replay.py) e
[diagnósticos, calibração e modelos](tests/test_statistical_extensions.py).

No [exemplo sintético](examples/replay_monthly.py), a projeção de maio de 2025 teve
média negativa em março (H2) e abril (H1). O replay comparou nove competências, de
fevereiro a outubro de 2025, incluindo o corte inicial.

| Medida | Bloqueio | Alternativas qualificadas |
|---|---:|---:|
| Competências com publicação | 7 de 9 | 9 de 9 |
| Substituições temporárias | 0 | 2 |
| MAE do total em H1, 6 pares comuns | 0,665561 | 0,665561 |
| MAE acumulado do total em H1–H3, 4 janelas comuns | 0,408134 | 0,408134 |

As duas emissões recuperadas aumentaram a continuidade. Como a política de bloqueio
não emitiu nesses cortes, eles ficaram fora da comparação de MAE. O exemplo curto
não tem realizados em H13–H24. Um teste separado com 60 observações verificou
cinco origens avaliáveis em H24 e manteve os intervalos originais por falta de
amostra para calibração nesse horizonte. A qualidade com dados reais permanece em aberto.

Para reproduzir na raiz do repositório, execute os comandos abaixo.
O [guia da API](docs/publicacao_e_replay.md) explica os critérios de qualificação,
a comparação por pares e o uso dos novos modelos.

```sh
uv sync --locked --group dev
uv run python examples/replay_monthly.py
uv run python -m pytest
```
