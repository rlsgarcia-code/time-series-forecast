# Taxonomia de desvios em forecasts probabilísticos

## 1. Finalidade

Esta referência organiza o que pode ser inferido quando novos realizados são comparados aos
forecasts emitidos anteriormente. Ela separa **sinal estatístico**, **hipótese de diagnóstico** e
**ação operacional**. Um detector sinaliza incompatibilidade com um padrão de referência; ele não
identifica sozinho a causa do desvio.

O [Notebook 17](../notebooks/17_novos_dados_desvios.ipynb) executa esta taxonomia sobre um mês de
novos dados. Os fundamentos do PIT estão em
[`metodo_composicao_probabilistica.md`](metodo_composicao_probabilistica.md).

## 2. Duas linhas do tempo

### 2.1 Avaliação fixed-origin

Um forecast completo é congelado no cutoff $t$ e avaliado contra todos os horizontes:

$$\widehat F_{t,1},\ldots,\widehat F_{t,H}.$$

Ela mede a qualidade do artefato realmente emitido e responde perguntas de planejamento. A
incerteza normalmente cresce com $h$ e os scores entre horizontes são dependentes.

### 2.2 Avaliação prequential

Para cada novo instante, a previsão existe antes do realizado:

```text
forecast para t+1 → realizado t+1 → score → atualização → forecast para t+2
```

Ela mede o que seria detectável operacionalmente. Um arquivo recebido em lote pode ser reproduzido
nessa ordem, desde que nenhum ponto futuro entre no ajuste anterior à sua vez.

As duas avaliações respondem perguntas diferentes e devem ser preservadas.

## 3. Quantidades básicas

Para um realizado $y_t$ e a CDF que existia antes de observá-lo:

$$u_t=\widehat F_t(y_t),\qquad z_t=\Phi^{-1}(u_t).$$

- $u_t$ é o PIT;
- $z_t$ é a surpresa em escala normal;
- o sinal de $z_t$ indica realizado acima ou abaixo da distribuição central;
- $|z_t|$ mede intensidade relativa à incerteza prevista.

A probabilidade bilateral de cauda usada na triagem é

$$p_t^{\mathrm{cauda}}=2\min(u_t,1-u_t).$$

Ela não é a probabilidade de que o modelo esteja errado. É a massa de cauda associada àquela
realização sob o forecast.

## 4. Taxonomia

### 4.1 Qualidade de dados

**Sinais:** timestamp duplicado ou fora de ordem, ausência, unidade diferente, revisão inesperada,
valor impossível.

**Ação:** interromper o score ou marcar explicitamente imputação/revisão. Um valor imputado não deve
ser promovido a evidência de evento extremo.

### 4.2 Evento pontual extremo

**Sinais:** $|z_t|$ alto, PIT próximo de 0 ou 1, realizado fora de intervalo preditivo.

Convenção de triagem, não lei universal:

| Faixa | Rótulo |
|---|---|
| $|z|<1{,}645$ | esperado |
| $1{,}645\le|z|<1{,}96$ | atenção |
| $1{,}96\le|z|<3$ | incomum |
| $|z|\ge3$ | extremo |

**Hipóteses:** evento real raro, outlier, erro de medição, cauda marginal mal especificada.

**Ação:** validar fonte e evento; não concluir mudança estrutural com um ponto.

### 4.3 Mudança persistente de localização

**Sinais:** sequência de $z_t$ com mesmo sinal, CUSUM positivo/negativo, EWMA de localização fora
dos limites.

CUSUM bilateral:

$$C_t^+=\max(0,C_{t-1}^++z_t-k),$$

$$C_t^-=\min(0,C_{t-1}^-+z_t+k).$$

**Hipóteses:** viés, drift gradual, novo nível, covariável omitida, mudança de processo.

**Ação:** investigar causas; comparar janelas; abrir seleção/reestimação quando persistente.

### 4.4 Mudança de escala ou volatilidade

**Sinais:** crescimento persistente de $z_t^2$, cobertura menor e intervalos estreitos, EWMA de
$q_t=z_t^2-1$ positiva.

Sob $z_t\sim N(0,1)$:

$$E[z_t^2-1]=0,\qquad \operatorname{Var}(z_t^2-1)=2.$$

**Hipóteses:** heterocedasticidade, regime de alta volatilidade, caudas pesadas, incerteza prevista
subestimada.

**Ação:** testar GARCH/regimes, recalibrar escala e intervalos. Um detector de localização pode
também disparar em caudas assimétricas; cruzar evidências.

### 4.5 Dinâmica temporal ausente

**Sinais:** autocorrelação dos $z_t$, Ljung–Box significativo, padrões sazonais nos erros.

**Hipóteses:** ordens AR/MA insuficientes, sazonalidade, atraso, covariáveis ou regime dinâmico
omitidos.

**Ação:** revisar caracterização e candidatos. Aumentar apenas a variância não remove memória.

### 4.6 Falha de calibração probabilística

**Sinais:** PIT não uniforme, cobertura incompatível com o nominal, viés do PIT, intervalos
sistematicamente largos ou estreitos.

**Hipóteses:** marginal errada, parâmetros instáveis, distribuição de inovação inadequada,
incerteza de parâmetros ignorada.

**Ação:** avaliar calibração e sharpness por janela/horizonte. Em lotes curtos, testes de
uniformidade têm baixa potência.

### 4.7 Quebra estrutural retrospectiva

**Sinais:** segmentação penalizada encontra divisão que reduz o custo suficientemente.

**Hipóteses:** mudança abrupta de média ou regime. Sazonalidade, tendência e outliers agrupados
podem imitar uma quebra.

**Ação:** tratar como candidato a investigação. Como usa observações posteriores ao breakpoint,
não deve ser relatado como alerta que existia naquele momento.

### 4.8 Mudança de dependência multivariada

**Sinais:** PITs marginais aceitáveis, mas PITs sincronizados/coocorrências mudam; correlação
realizada diverge da dependência congelada.

**Hipóteses:** nova associação entre entradas, dependência de cauda ou regime conjunto.

**Ação:** reestimar dependência/cópula e avaliar saídas compostas. Não reajustar marginais apenas
porque a dependência mudou.

### 4.9 Desvio em uma saída derivada

Para $Y=g(X_1,\ldots,X_p)$, uma realização extrema pode surgir mesmo quando nenhuma entrada é
individualmente extrema. Produtos, razões, limiares e configurações conjuntas raras amplificam
desvios moderados. A investigação deve manter quatro níveis separados:

1. scores marginais das entradas primitivas;
2. dependência dos PITs sincronizados;
3. valor realizado e distribuição de cada folha derivada;
4. contribuições de folhas para grupo e total.

Um total extremo pode ser acúmulo de muitas folhas moderadas; várias folhas com mesmo sinal podem
indicar fator compartilhado; uma única folha extrema pode resultar da não linearidade de $g$.
Essas leituras orientam atribuição, mas não estabelecem causalidade.

## 5. Múltiplas observações e triagem

Com $m$ realizações e intervalos marginais de 95%, o número esperado de violações sob calibração é
$0{,}05m$. Sob independência, a probabilidade de ao menos uma é

$$1-0{,}95^m.$$

Por isso, um lote mensal quase sempre contém algum ponto visualmente incomum. O procedimento de
Benjamini–Hochberg pode ordenar as probabilidades de cauda e controlar FDR sob suas condições. Em
séries autocorrelacionadas, deve ser usado como triagem operacional; a garantia clássica pode não
se aplicar literalmente.

## 6. Evidências que devem ser combinadas

| Pergunta | Evidência mínima |
|---|---|
| Qual ponto revisar primeiro? | cauda/PIT, severidade, FDR, qualidade da fonte |
| Há viés persistente? | sinal de $z$, CUSUM/EWMA, janela temporal |
| A incerteza mudou? | $z^2$, cobertura, largura, escala por horizonte |
| Falta dinâmica? | ACF/Ljung–Box dos $z$ e dos $z^2$ |
| Há quebra? | detector sequencial + segmentação retrospectiva + contexto |
| Deve retreinar? | persistência, backtest challenger, cobertura e estabilidade |
| Deve promover? | melhoria fora da amostra + guardrails + decisão explícita |

## 7. Fluxo operacional recomendado

1. preservar forecast, modelo, cutoff e revisão originais;
2. validar o lote e registrar IDs idempotentes;
3. avaliar o artefato fixed-origin;
4. priorizar observações sem ignorar multiplicidade;
5. reproduzir chegada prequential;
6. separar sinais de localização, escala, dinâmica e calibração;
7. investigar change-points retrospectivamente;
8. anexar novos dados;
9. construir challenger em backtest causal atualizado;
10. promover somente após guardrails e aprovação.

## 8. Limitações

- thresholds dependem de custo de falso alarme e atraso;
- CUSUM/EWMA clássicos assumem referência aproximadamente estável;
- autocorrelação altera ARL e limites nominais;
- amostras mensais pequenas têm baixa potência;
- múltiplos detectores elevam a chance de algum alerta;
- drift estatístico não identifica causalidade;
- refit contínuo pode absorver uma mudança e reduzir sinais posteriores;
- uma política deve distinguir alerta, investigação, retreinamento e promoção.

## 9. Referências

- Page, E. S. (1954), [*Continuous Inspection Schemes*](https://doi.org/10.1093/biomet/41.1-2.100),
  formulação clássica do CUSUM.
- Roberts, S. W. (1959), [*Control Chart Tests Based on Geometric Moving
  Averages*](https://doi.org/10.1080/00401706.1959.10489860), origem do EWMA de controle.
- Ljung, G. M. e Box, G. E. P. (1978), [*On a Measure of Lack of Fit in Time Series
  Models*](https://doi.org/10.1093/biomet/65.2.297).
- Benjamini, Y. e Hochberg, Y. (1995), [*Controlling the False Discovery Rate: A Practical and
  Powerful Approach to Multiple Testing*](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
- Diebold, Gunther e Tay (1998), [*Evaluating Density Forecasts with Applications to Financial
  Risk Management*](https://doi.org/10.2307/2527342), avaliação por PIT.
