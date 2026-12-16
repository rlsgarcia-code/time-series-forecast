# Protocolo de fechamento mensal para previsões compostas

Com uma política de publicação ativa, um fechamento pode concluir sem nova emissão.
Consulte `get_publication()` antes de usar a última previsão como atual.
[Contratos, alternativas qualificadas, replay, calibração e novos modelos](publicacao_e_replay.md)

Em aplicações, use a [API mensal com SQLite](sqlite_e_fechamento_mensal.md). Os blocos
deste documento expõem as etapas separadamente para explicar a mecânica do fechamento.

O ciclo mensal começa pela avaliação da previsão publicada no fechamento anterior. Após
registrar os realizados, reajuste os parâmetros das especificações em uso e emita uma nova
previsão para os próximos 24 meses. Reabra a seleção de modelos em uma revisão programada ou
quando o monitoramento indicar desvio persistente.

| Etapa | Quando | Resultado |
|---|---|---|
| Avaliar | Quando chega o realizado do mês | PIT, surpresa padronizada e estado dos detectores |
| Reajustar | Em cada fechamento | Novo ajuste das especificações em uso e nova previsão de 24 meses |
| Revisar a seleção | A cada trimestre ou diante de sinal persistente | Comparação entre a combinação em uso e os challengers |
| Aprovar uma troca | Após comparar as alternativas | Nova combinação em uso, com a decisão registrada |

Ao fechar janeiro de 2025, a previsão cobre fevereiro de 2025 a janeiro de 2027. Em fevereiro,
pontue o realizado contra o primeiro horizonte da previsão de janeiro. Em seguida, emita
março de 2025 a fevereiro de 2027 e preserve a previsão anterior pelo seu identificador.

## 1. Montar a folha e selecionar as especificações iniciais

O exemplo usa a folha `Y = A * B * C + D`. As entradas `A`, `C` e `D` são aleatórias
e recebem modelos probabilísticos. `B` é determinístico e pode variar por mês. Cada cenário
simulado de `Y` combina os valores do mesmo caminho e do mesmo mês.

```text
Y[caminho, mes] = A[caminho, mes] * B_conhecido[mes] * C[caminho, mes] + D[caminho, mes]
```

Os blocos abaixo usam os seguintes dados, fornecidos pela aplicação:

- `hist_a`, `hist_c` e `hist_d` são séries numéricas mensais, indexadas pelo fim do mês,
  com o mesmo fuso e corte. O backtest usa as datas em comum.
- `b_realizado` contém o valor de `B` efetivamente aplicado nos meses fechados.
- `vintages_b` é um DataFrame com `as_of`, `target` e `value`. `as_of` é o instante
  em que a versão do calendário ficou disponível. `target` é o fim do mês a que o valor se
  refere. Use timestamps com fuso e o mesmo calendário dos alvos. O exemplo trata o próprio
  corte como o instante de disponibilidade da informação.

Por exemplo, se o valor de junho foi anunciado em março e revisado em maio, a previsão de
março usa a primeira versão. A previsão de maio usa a revisão. Quando junho fecha, a pontuação
usa o valor efetivamente aplicado em junho e a distribuição publicada no corte que se deseja
avaliar.

```python
import numpy as np
import pandas as pd
from scipy.stats import norm

from examples.memory_repository import MemoryRepository
from time_series_lab import (
    BacktestConfig, CandidatePolicy, CompositionPolicy, CompositionRun,
    CusumDetector, EwmaDetector, ForecastEngine, Observation,
)
from time_series_lab.contracts import content_id

H, N_PATHS, SEED = 24, 5_000, 42
repository = MemoryRepository()
engine = ForecastEngine(repository=repository)

a = engine.variable("a", hist_a, mode="forecast")
c = engine.variable("c", hist_c, mode="forecast")
d = engine.variable("d", hist_d, mode="forecast")


def montar_saidas(corte):
    alvos = pd.date_range(corte + pd.offsets.MonthEnd(), periods=H, freq="ME")
    disponivel = (
        vintages_b.loc[vintages_b["as_of"] <= corte]
        .sort_values("as_of")
        .drop_duplicates("target", keep="last")
        .set_index("target")["value"]
    )
    b_futuro = disponivel.reindex(alvos)
    if not np.isfinite(b_futuro.to_numpy(dtype=float)).all():
        raise ValueError("O calendário de B precisa cobrir os 24 alvos do corte.")

    calendario_b = pd.concat([b_realizado.loc[:corte], b_futuro]).sort_index()
    b = engine.variable("b", calendario_b, mode="known", vintages=vintages_b)
    return {"y": a * b * c + d}


def avaliar_candidatos(saidas):
    return engine.backtest_expression(
        saidas,
        backtest=BacktestConfig(
            initial_train_size=30, horizon=H, step=1, seed=SEED,
        ),
        candidate_policy=CandidatePolicy(),
        policy=CompositionPolicy(
            preselect_top_k=2,
            max_combinations=8,
            confidence=0.95,
            coverage_range=None,  # A cobertura será inspecionada no placar.
        ),
    )


corte = engine.get_series("a").cutoff
saidas = montar_saidas(corte)
champion = avaliar_candidatos(saidas)  # Use como champion após a revisão inicial.
previsao = engine.compose(
    saidas, model_ref=champion, horizon=H, n_paths=N_PATHS, seed=SEED,
    metadata={"cutoff": corte.isoformat()},
)

print(champion.selected_specs)
```

`CandidatePolicy` propõe modelos para cada entrada aleatória. A pré-seleção considera o
desempenho marginal, e a comparação final considera a distribuição de `Y`. Para selecionar
pelo resultado de uma hierarquia, inclua folhas, grupos e total nas saídas e defina os pesos
de negócio em `CompositionPolicy.output_weights`.

O backtest usa os vintages de `B` em cada corte simulado e o `B` realizado para construir os
alvos históricos. O forecast operacional usa os valores de `B` em `calendario_b`, que o exemplo
monta explicitamente a partir das versões disponíveis no corte corrente.

[API de composição](engine_api.md#8-composição-probabilística-e-hierárquica) ·
[Simulação por modelo](simulacao_modelos.md)

## 2. Pontuar o realizado e atualizar os detectores

Use a distribuição de um mês à frente publicada no fechamento anterior. O PIT empírico é a
fração das trajetórias do mês com valor menor ou igual ao realizado. A função quantil da normal
padrão converte esse percentil em `z`. A distribuição prevista de `Y` pode ter qualquer forma
produzida pelo grafo.

```text
y_real[t] = a_real[t] * b_realizado[t] * c_real[t] + d_real[t]
pit[t]    = proporção de valores simulados de Y no mês t <= y_real[t]
z[t]      = quantil_normal_padrao(clip(pit[t], 0.000001, 0.999999))
```

Valores altos de `z` indicam realizados na cauda superior. Valores muito negativos indicam a
cauda inferior. A quantidade de caminhos limita a resolução do PIT nas caudas. O clipping
mantém o escore finito quando todas as trajetórias ficam de um só lado do realizado.

```text
C_positivo[t] = max(0, C_positivo[t-1] + z[t] - k)
C_negativo[t] = min(0, C_negativo[t-1] + z[t] + k)
EWMA[t]       = lambda * z[t] + (1 - lambda) * EWMA[t-1]

Limite EWMA = L * sqrt(lambda / (2 - lambda) * (1 - (1 - lambda)^(2 * n)))
```

O CUSUM bilateral acumula surpresas na mesma direção com tolerância `k`. A EWMA dá mais peso
aos meses recentes. Na fórmula do limite, `n` é o número de escores processados desde a
inicialização ou o reinício do detector. Os dois métodos começam em zero. Para `k = 0.4` e
limiar 6, quatro escores consecutivos de +2 levam o CUSUM positivo a 1,6, 3,2, 4,8 e 6,4.
Calibre os limiares em um replay histórico antes de usá-los operacionalmente.

```python
# Inicialize uma vez por saída. Restaure os estados ao retomar um fechamento.
cusum_y = CusumDetector(reference=0.4, threshold=6.0)
ewma_y = EwmaDetector(smoothing=0.15, limit_multiplier=3.6)


def pontuar_fechamento(previsao_anterior, mes, a_real, c_real, d_real):
    if mes != previsao_anterior.targets[0]:
        raise ValueError("Use a previsão de um mês à frente para este fechamento.")

    y_real = float(a_real * float(b_realizado.loc[mes]) * c_real + d_real)
    if not np.isfinite(y_real):
        raise ValueError("O resultado realizado precisa ser finito.")

    valores = previsao_anterior.distributions["y"].paths[:, 0]
    pit = float(np.mean(valores <= y_real))
    z = float(norm.ppf(np.clip(pit, 1e-6, 1 - 1e-6)))
    cusum, sinais_cusum = cusum_y.update(z)
    ewma, sinais_ewma = ewma_y.update(z)

    return {
        "mes": mes,
        "forecast_id": previsao_anterior.forecast_id,
        "y_real": y_real,
        "pit": pit,
        "z": z,
        "cusum_positivo": cusum["positive"],
        "cusum_negativo": cusum["negative"],
        "ewma": ewma["statistic"],
        "limite_ewma": ewma["limit"],
        "sinais": sinais_cusum + sinais_ewma,
    }
```

Processe um escore por mês e por saída, sempre no horizonte de um mês para esse monitor.
Guarde o registro e os estados de `cusum_y.snapshot()` e `ewma_y.snapshot()` junto ao
identificador do fechamento. Use `restore()` para continuar depois de um reinício. Se
quiser estudar erros a 12 ou 24 meses, mantenha o histórico separado por horizonte.
Um sinal persistente indica desvio frente à previsão. A confirmação de uma inversão de
tendência exige comparar as inclinações antes e depois da possível virada.

[Código dos detectores](../src/time_series_lab/detectors.py#L33) ·
[Taxonomia de desvios](taxonomia_desvios_forecast.md)

## 3. Reajustar e emitir 24 meses com as mesmas especificações

Neste protocolo, os parâmetros de `A`, `C` e `D` são reestimados até o novo corte.
A dependência estimada entre as entradas fica fixa entre revisões da seleção. O calendário
futuro de `B` é atualizado a cada fechamento.

`compose()` verifica as revisões das entradas e os ajustes que o `CompositionRun` referencia.
O helper abaixo usa `engine.fit()` para produzir os novos ajustes e registra uma nova
execução de composição. As métricas do backtest ficam vinculadas à seleção original.

```python
def reajustar_e_emitir(champion, saidas, corte):
    series = {nome: engine.get_series(nome) for nome in champion.selected_specs}
    if any(s.cutoff != corte for s in series.values()):
        raise ValueError("Todas as entradas previstas devem estar no mesmo corte.")

    ajustes = {
        nome: engine.fit(nome, spec)
        for nome, spec in champion.selected_specs.items()
    }
    model_runs = {nome: ajuste.model_run_id for nome, ajuste in ajustes.items()}
    revisoes = {nome: ajuste.series_revision for nome, ajuste in ajustes.items()}
    run_mensal = CompositionRun(
        composition_run_id=content_id(
            "refit", {"selecao": champion.composition_run_id, "modelos": model_runs}
        ),
        expression_ids=champion.expression_ids,
        selected_model_runs=model_runs,
        selected_specs=champion.selected_specs,
        input_revisions=revisoes,
        metrics={},
        scores=(),
        dependency=champion.dependency,
        causal=champion.causal,
    )
    repository.save_composition_run(run_mensal)
    return engine.compose(
        saidas, model_ref=run_mensal, horizon=H, n_paths=N_PATHS, seed=SEED,
        metadata={
            "cutoff": corte.isoformat(),
            "selection_run_id": champion.composition_run_id,
        },
    )


# A aplicação já recebeu a_real, c_real, d_real e atualizou b_realizado e vintages_b.
mes = previsao.targets[0]
saidas = montar_saidas(mes)  # Valide a extensão de B antes da ingestão.
observacoes = {
    nome: Observation(mes, float(valor), f"{nome}/{mes.isoformat()}")
    for nome, valor in {"a": a_real, "c": c_real, "d": d_real}.items()
}
for nome, observacao in observacoes.items():
    engine.get_series(nome).append(observacao)  # Valida em memória, sem gravar.

registro = pontuar_fechamento(previsao, mes, a_real, c_real, d_real)
for nome, observacao in observacoes.items():
    engine.append_history(nome, [observacao])

previsao = reajustar_e_emitir(champion, saidas, mes)
```

O exemplo utiliza um repositório em memória. Na aplicação, associe o estado dos detectores, as
observações das três entradas e a emissão ao mesmo identificador de fechamento. A persistência
precisa permitir retomar uma falha parcial sem gravar observações nem pontuar o mesmo mês duas
vezes. Guarde a previsão anterior mesmo depois de publicar a próxima.

[Validação de revisões em `compose()`](../src/time_series_lab/composition.py#L1057)

## 4. Revisar a seleção e decidir se troca

| Situação | Regra inicial |
|---|---|
| Fechamento normal | Reajuste as especificações em uso e publique os próximos 24 meses. |
| Extremo isolado | Confira os realizados, as fontes e o `B` aplicado. Registre a ocorrência. |
| Revisão trimestral | Compare a combinação em uso com novos candidatos. |
| Sinal de CUSUM ou EWMA e três surpresas recentes na direção do sinal | Antecipe a revisão e investigue se o desvio vem de uma entrada, da dependência ou da composição. |
| Challenger supera o modelo em uso | Considere a troca se a melhora de CRPS for de pelo menos 5%, a cobertura observada do intervalo nominal de 95% for de pelo menos 80% e houver evidência adequada nos meses 13–24. |

Esses valores são critérios iniciais. Compare champion e challenger nas mesmas origens,
horizontes, versões de `B` e com a mesma configuração de avaliação. Se a combinação em uso
ficar de fora da pré-seleção de `backtest_expression()`, o placar ainda não permite a comparação.
Inclua explicitamente essa combinação na avaliação antes de aplicar o critério de troca.

```python
def pode_trocar(score_atual, score_novo, *, horizonte_longo_adequado):
    crps_atual = score_atual["aggregate_normalized_crps"]
    crps_novo = score_novo["aggregate_normalized_crps"]
    return (
        crps_atual > 0
        and crps_novo <= 0.95 * crps_atual
        and score_novo["by_output"]["y"]["coverage"] >= 0.80
        and horizonte_longo_adequado
    )
```

`horizonte_longo_adequado` representa a revisão registrada pelo analista. O placar de
composição expõe métricas agregadas por saída. A análise dos meses 13–24 requer uma
avaliação estratificada por horizonte. Guarde o número de previsões avaliadas em cada faixa.
Com 57 observações, treino inicial de 30 e passo 1, há quatro origens com a janela completa
de 24 meses. Essas janelas se sobrepõem, o que também limita a força da evidência.

[Avaliação por origens móveis — Tashman](https://www.sciencedirect.com/science/article/pii/S0169207000000650) ·
[Método de composição probabilística](metodo_composicao_probabilistica.md)
