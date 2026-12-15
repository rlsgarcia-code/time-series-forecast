# Validação sintética do motor de forecasting

## Como reproduzir

Execute a partir da raiz do repositório. Os casos usam sementes fixas, séries sintéticas
e SQLite temporário ou em memória.

```sh
uv sync --locked
uv run python -m scripts.benchmark_forecasting ar1
uv run python -m scripts.benchmark_forecasting tree
uv run python -m scripts.benchmark_forecasting order
uv run python -m scripts.benchmark_forecasting calibration --output /tmp/forecast-calibration
uv run python -m scripts.benchmark_forecasting attribution --sizes 12 36 72 --paths 300 --permutations 8
uv run python -m scripts.benchmark_forecasting attribution --sizes 72 --paths 300 --permutations 1
uv run pytest tests/test_forecasting_regressions.py
```

Para executar os mesmos casos de regressão contra a referência histórica, extraia o
Git em um diretório temporário. O ambiente Python do checkout atual fornece as
dependências. `PYTHONPATH` carrega o motor da revisão extraída.

```sh
reference=$(mktemp -d)
git archive 81acbb4 | tar -x -C "$reference"
cp scripts/benchmark_forecasting.py "$reference/benchmark.py"
for case in ar1 tree order; do
    PYTHONPATH="$reference/src" uv run --no-sync python "$reference/benchmark.py" "$case"
done
```

## AR(1), cobertura do calendário e estabilidade da seleção

| Caso sintético | Revisão `81acbb4` | Implementação atual |
|---|---|---|
| Série de 40 pontos, horizonte 16 | O ajuste aceita `phi ≈ -56,53`. O forecast falha na validação da covariância. | O ajuste devolve `IneligibleModelError` com o valor de `phi`. Ajustes antigos explosivos também são rejeitados no forecast e na simulação. |
| Árvore de 56 meses, treino inicial 30 e horizonte 24 | A seleção aborta no passo mensal e no bimestral. | O mesmo corte de 40 pontos registra uma rejeição e usa o baseline empírico para aquela entrada. O total tem 26 e 13 avaliações H1, respectivamente, e cada saída publica 24 alvos. |
| Mesmas duas combinações em ordens A/B e B/A | O CRPS normalizado agregado mudou de 5,01785 para 5,00843 em A e de 3,91716 para 3,94925 em B. | Os scores de cada combinação e a seleção ficam idênticos nas duas ordens. |

O teste integrado também inclui uma folha com início tardio, uma entrada conhecida
com vintages, erro de fórmula, falha de elegibilidade após o ajuste e reajuste
mensal. O diagnóstico distingue coeficiente explosivo, perda de precisão e erro
de contrato. A tolerância de oito epsilons em torno de `|phi|=1` trata apenas
arredondamento na fronteira. O motor mantém a validação da covariância e os
avisos dos ajustes existentes.

A avaliação usa sementes vinculadas ao corte, ao fluxo de geração e, quando
aplicável, ao nome da entrada ou saída. Assim, modelos comparados na mesma
origem compartilham os sorteios, inclusive os normais usados para reordenar
as trajetórias na cópula. `search_diagnostics` mostra quantas combinações foram
testadas, quantas entradas tinham alternativas e quantas efetivamente variaram.
Na calibração com duas entradas e duas opções por entrada, aumentar o orçamento
de 2 para 8 permitiu avaliar as quatro combinações possíveis e variar duas
entradas em vez de uma. Esse caso mede diversidade sob o orçamento.

## Calibração em dados de teste

O comando `calibration` usa 72 meses para selecionar as especificações e os 32
seguintes para avaliação rolling-origin, com políticas marginais fixadas no fim
da seleção. Em cada origem, os parâmetros e a dependência só usam observações
disponíveis naquele corte. Compara inovações independentes e correlacionadas
(`rho=0,85`), usando calendário e sementes comuns em cada par. Uma execução
limita a janela a oito erros, abaixo do mínimo de 12. Outra usa todos os erros
causais disponíveis.

Exemplo medido para o total com treino inicial de 40 meses. Cada linha contém
32 origens e 492 pares origem–horizonte, incluindo as janelas parciais. Os pares
com alvos sobrepostos são dependentes entre si.

| Inovações | Evidência para a cópula | Distribuição conjunta | Cobertura de 95% | Largura | Viés (realizado − média) | CRPS |
|---|---|---|---:|---:|---:|---:|
| Independentes | Oito erros | Ambas, com fallback independente | 88,62% | 5,027 | 0,140 | 0,803 |
| Independentes | Pelo menos 12 | Cópula estimada | 88,21% | 5,024 | 0,140 | 0,799 |
| Correlacionadas | Oito erros | Ambas, com fallback independente | 80,08% | 4,928 | 0,171 | 1,117 |
| Correlacionadas | Pelo menos 12 | Cópula estimada | 81,71% | 5,031 | 0,171 | 1,112 |

No controle independente com a janela completa, a execução sem cópula também
teve cobertura de 88,62%. Com inovações correlacionadas, o controle teve 80,08%.
A cópula ajudou modestamente nesse caso e a cobertura continuou aquém de 95%.
Os CSVs gerados contêm as células e o resumo por saída e horizonte com `n`,
cobertura, largura, viés e CRPS. O ensaio sustenta a comparação nessas sementes.
A causa da cobertura observada e o desempenho em dados do consumidor seguem em aberto.

## Atribuição e custos no fechamento

O comando mede, em segundos, ajuste dos modelos, persistência dos ajustes,
simulação e composição, persistência da previsão, leitura da referência e
atribuição. Usa folhas com produtos entre entradas compartilhadas e total
aditivo. Os tempos dependem do ambiente, da quantidade de trajetórias, das
famílias e do número de permutações. O teste de aditividade soma as contribuições
das folhas por **nome de entrada**, usando uma única previsão e a mesma referência.

Medição local com 300 caminhos, oito permutações no total e cálculo exato por
folha. Os tempos abaixo são de uma execução e servem para localizar o custo.

| Entradas | Ajustes | Gravação dos ajustes | Simulação e composição | Gravação da previsão | Leitura da referência | Atribuição do total | Atribuição das folhas |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 0,002 | 0,019 | 0,193 | 0,057 | 0,011 | 0,056 | 0,007 |
| 36 | 0,006 | 0,048 | 0,633 | 0,163 | 0,030 | 0,416 | 0,014 |
| 72 | 0,014 | 0,108 | 1,231 | 0,344 | 0,079 | 5,328 | 0,055 |

Em outra execução com 72 entradas e uma permutação, a atribuição direta levou
0,397 s. Essas medições mostram que tanto a composição quanto a atribuição
podem pesar, segundo a configuração. O tempo do fechamento real segue em aberto.

A soma das folhas reconciliou o delta do total com erro menor que
`1,4e-14` nas três árvores sintéticas. Os valores por entrada diferiram da
aproximação direta com oito permutações. A aplicação dessa identidade a uma
árvore exige que o agregado some as folhas e que os jogos usem a mesma
referência e valores compartilhados. O benchmark mede a alternativa. A
implementação mantém o cálculo de produção sem uma nova otimização de Shapley.
