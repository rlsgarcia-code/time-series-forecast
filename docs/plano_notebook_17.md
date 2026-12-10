# Plano — Notebook 17: novos dados, desvios e atualização

## Objetivo

Mostrar o ciclo correto quando todas as realizações do mês seguinte ficam disponíveis: avaliar o
forecast emitido no cutoff anterior, reproduzir causalmente a chegada diária, priorizar pontos
incomuns, classificar padrões de desvio e decidir entre investigação, refit e nova seleção.

## Decisões didáticas e técnicas

- Uma única célula editável retorna histórico e mês novo como `pd.Series`.
- O exemplo usa um forecast mensal fixed-origin e um replay prequential separado.
- PIT, surpresa normal e probabilidade bilateral de cauda sustentam a triagem pontual.
- Benjamini–Hochberg demonstra multiplicidade sem transformar FDR em certeza sob dependência.
- CUSUM e EWMA do motor classificam padrões de localização.
- Uma EWMA explícita de $z^2-1$ demonstra mudança de escala.
- PIT/KS, cobertura, Ljung–Box e change-point cobrem calibração, dinâmica e quebra retrospectiva.
- A taxonomia separa sinal estatístico, hipótese e ação, incluindo qualidade de dados e dependência
  multivariada.
- O mês é anexado com IDs idempotentes; um challenger é selecionado sem promoção automática.
- Um helper genérico pontua folhas derivadas, grupos e total de um `ComposedForecast`.
- A taxonomia composta separa anomalia marginal, amplificação por $g$, fator compartilhado e
  acúmulo no agregado.
- A fundamentação completa fica em `taxonomia_desvios_forecast.md`.

## Critérios de conclusão

- Executar integralmente em kernel limpo e sem dados externos.
- Garantir que o forecast fixed-origin foi criado no cutoff anterior.
- Garantir que cada replay encontrou um forecast emitido antes do realizado.
- Destacar o evento sintético extremo e ao menos um padrão sequencial.
- Diferenciar explicitamente localização, escala, dinâmica, calibração e quebra.
- Encerrar com um challenger não promovido e checklist operacional.
- Integrar README, plano do laboratório, Makefile e testes estruturais.
