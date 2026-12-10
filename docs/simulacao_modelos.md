# Simulação de trajetórias por modelo

Este guia descreve como os cinco adaptadores nativos do motor transformam um modelo ajustado
em trajetórias futuras. As equações estão em blocos de texto para leitura no GitHub e em
editores Markdown.

## Do ajuste aos sorteios

O histórico até o corte fornece os parâmetros estimados e o ponto de partida da simulação.
Cada caminho evolui usando os sorteios e o estado daquele próprio caminho. Em uma série
mensal, cada passo representa um mês. A matriz `paths` tem formato `(n_paths, horizon)`.
Uma linha é uma trajetória completa e uma coluna reúne os valores simulados para um mês-alvo.

Nas equações, `Z[t]` é um novo sorteio de uma normal padrão, com média zero e desvio padrão
1. Na simulação padrão, os parâmetros estimados ficam fixos. Quando o estado no corte é
incerto, o adaptador pode sortear esse estado inicial.

| Família | O que é sorteado | O que segue para o próximo mês | Distribuição de `forecast()` |
|---|---|---|---|
| AR(1) | Choque gaussiano | Último valor simulado | Normal conjunta |
| ARIMA | Inovação gaussiana na representação em espaço de estados | Estado com memória de valores, choques e diferenças | Empírica |
| Nível local | Nível inicial e ruídos gaussianos de estado e observação | Nível latente | Normal conjunta |
| GARCH(1,1) | Choque gaussiano na escala condicional do mês | Choque e variância condicionais | Empírica |
| Markov switching | Regime discreto e valor gaussiano condicionado ao regime | Regime sorteado | Mistura de normais por horizonte |

## AR(1)

```text
choque[t] = sigma * Z[t]
X[t] = c + phi * X[t-1] + choque[t]
```

O primeiro mês parte do último valor observado. Nos meses seguintes, `X[t-1]` é o último
valor simulado na mesma trajetória. O parâmetro `phi` determina quanto de um choque se
propaga para os próximos meses. A média e a covariância da previsão conjunta são calculadas
a partir da mesma dinâmica.

Por exemplo, com `c=2`, `phi=0.8`, `sigma=5` e último realizado de 100, o primeiro mês
tem média prevista de 82. Choques de +3 e −4 produzem valores de 85 e 78 em duas trajetórias.
No segundo mês, as respectivas médias condicionais antes dos novos choques são 70 e 64,4.

[Implementação de AR(1)](../src/time_series_lab/adapters.py#L81)

## ARIMA(p, d, q)

```text
W[t] = X[t] após remover o termo determinístico e aplicar d diferenças
choque[t] = sigma * Z[t]

W[t] = phi1 * W[t-1] + ... + phip * W[t-p]
     + choque[t]
     + theta1 * choque[t-1] + ... + thetaq * choque[t-q]
```

O novo sorteio é a inovação do mês. A parte AR usa valores anteriores de `W`, e a parte MA
usa choques anteriores. Quando `d > 0`, a integração recupera a trajetória no nível de
`X`. Com `d = 0`, a mesma família cobre AR, MA e ARMA.

O adaptador delega a simulação ao Statsmodels na representação em espaço de estados, com
`anchor="end"`. As equações acima descrevem a dinâmica que essa representação implementa.
A CDF usada pelo motor é empírica, calculada a partir dos caminhos simulados.

[Adaptador ARIMA](../src/time_series_lab/adapters.py#L164) ·
[Equação do ARIMA](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html) ·
[Simulação no Statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMAResults.simulate.html)

## Nível local com filtro de Kalman

```text
nivel_inicial = média filtrada + sqrt(variância filtrada) * Z_inicial
nivel[t]      = nivel[t-1] + sqrt(q) * Z_estado[t]
X[t]          = nivel[t]   + sqrt(r) * Z_observacao[t]
```

`q` é a variância do choque no nível e `r` é a variância do ruído de observação. Na
simulação direta, cada caminho sorteia seu nível inicial e, a cada mês, usa sorteios
independentes para os dois ruídos. O choque de estado altera o nível levado para os meses
seguintes. O ruído de observação afeta o valor observado daquele mês. A média da previsão
emitida em um único corte é constante ao longo do horizonte.

[Adaptador de nível local](../src/time_series_lab/adapters.py#L240)

## GARCH(1,1)

```text
variancia[t] = omega + alfa * choque[t-1]^2 + beta * variancia[t-1]
choque[t]    = sqrt(variancia[t]) * Z[t]
X[t]         = media + choque[t]
```

O caminho parte do último retorno centrado e da última variância condicional estimada.
A cada mês, calcula a variância antes de sortear `Z[t]`. Um choque grande em qualquer
direção pode ampliar a dispersão dos meses seguintes. A média nesta implementação é
constante ou zero. A CDF é empírica.

[Adaptador GARCH](../src/time_series_lab/adapters.py#L326)

## Markov switching gaussiano com dois regimes

```text
regime[1] = sorteio com as probabilidades filtradas no corte
            avançadas um passo pela matriz de transição P
regime[t] = sorteio com probabilidades P[regime[t-1], :] para t >= 2
X[t]      = media[regime[t]] + sigma[regime[t]] * Z[t]
```

O primeiro sorteio do mês escolhe o regime. O segundo gera o valor observado usando a média
e o desvio padrão daquele regime. Cada trajetória carrega o regime sorteado para o mês
seguinte. A CDF de um mês é a soma das CDFs gaussianas ponderadas pelas probabilidades
previstas de cada regime.

[Adaptador Markov switching](../src/time_series_lab/adapters.py#L424)

## Simular uma série pela API

Com a série mensal `a` registrada e um `model_run` ajustado para o corte atual:

```python
sim = engine.simulate(
    "a",
    model_ref=model_run.model_run_id,
    horizon=24,
    n_paths=5_000,
    seed=42,
)

primeiro_mes = sim.paths[:, 0]  # 5.000 valores possíveis no mesmo mês
trajetoria = sim.paths[0, :]    # um futuro possível de 24 meses
```

`simulate()` solicita ao adaptador o número de caminhos indicado. Já
`forecast.distribution.sample()` amostra da distribuição que o forecast entregou. No ARIMA
e no GARCH, essa distribuição é formada por `simulation_paths` caminhos e a chamada a
`sample()` reamostra linhas inteiras com reposição. Por exemplo, pedir 5.000 amostras de
uma distribuição construída com 300 caminhos reutiliza esses 300 caminhos.

[API de simulação](engine_api.md) ·
[Amostragem da distribuição empírica](../src/time_series_lab/contracts.py#L402)

## Combinar os sorteios em uma folha derivada

Considere `Y = A * B * C + D`. As entradas `A`, `C` e `D` podem usar famílias
diferentes. O motor amostra seus caminhos marginais e os coordena segundo a dependência
registrada no `CompositionRun`. O calendário `B` pode variar de um mês para outro e
fornece o mesmo valor a todos os caminhos daquele mês.

```text
Y[caminho, mês] = A[caminho, mês] * B_conhecido[mês] * C[caminho, mês] + D[caminho, mês]
```

Com `a`, `c` e `d` declaradas em modo `forecast`, `b` em modo `known` e `run`
ajustado para esse grafo e corte:

```python
import numpy as np

result = engine.compose(
    {"y": a * b * c + d},
    model_ref=run,
    horizon=24,
    n_paths=5_000,
    seed=42,
)

valores_do_mes = result.distributions["y"].paths[:, 0]
p05, mediana, p95 = np.quantile(valores_do_mes, [0.05, 0.50, 0.95])

# Quando chegar o realizado do mês-alvo result.targets[0]
pit = float((valores_do_mes <= y_real).mean())
```

Cada valor de `Y` resulta da fórmula aplicada aos sorteios conjuntos das entradas.
Quando chega o realizado, o PIT informa sua posição na distribuição prevista para o
mesmo mês. A transformação posterior para a escala normal padrão fornece o escore usado
no CUSUM e na EWMA.

[Mecânica da composição](composition_mechanics.md) ·
[PIT e monitoramento de desvios](taxonomia_desvios_forecast.md)
