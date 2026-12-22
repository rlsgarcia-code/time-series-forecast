# Instruções ao agente da aplicação consumidora para gerar relatórios mensais

Implemente na aplicação a geração automática do relatório HTML interativo e do JSON
de investigação de cada decisão mensal do Time Series Lab. Preserve os modelos, as
fórmulas, os contratos, a seleção e as regras de publicação existentes. Use a API
pública do Lab e o HTML que ela produz. Entregue a integração, os testes e um exemplo
de relatório com dados sintéticos.

## 1. Localize o fluxo atual

Verifique se a dependência instalada contém o commit `2ad01a8` ou sucessor com
`MonthlyWorkflow.inspect_execution`. Confira o arquivo de dependências e o lock da
aplicação. Consulte o [guia da API](investigacao_execucao.md) e o
[Notebook 18](../notebooks/18_investigacao_execucao.ipynb).

Localize a abertura do motor, o registro de fórmulas versionadas, a seleção,
o fechamento e as reemissões. Configure `trace_level="full"` no `MonthlyWorkflow`
que **executa** as operações. Para guardar o backtest por origem e alvo, use
`dataclasses.replace(composition_policy, store_backtest_rows=True)` antes da
próxima seleção. Essas opções não recuperam eventos ausentes de execuções antigas.
Para logs externos, use o logger `time_series_lab.execution` conforme o guia da API.

## 2. Capture o recibo exato após a confirmação da operação

| Operação | Recibo a guardar |
|---|---|
| Inicialização | `app.get_publication(workflow_id)` imediatamente após `start_workflow`, antes de outra operação |
| Fechamento | `resultado["publication"]` devolvido pelo `close_month` já existente |
| Reemissão | Recibo da nova publicação devolvido pela operação |
| Alteração sem reemissão | Preserve o histórico da alteração sem criar uma emissão |

Guarde `workflow_id`, `execution_id`, competência, `selection_run_id`, `forecast_id`
quando houver e o estado da publicação. Use `execution_id` para a consulta exata,
inclusive em lacunas e reemissões na mesma data. Se faltar o identificador em um
registro antigo, sinalize a limitação. Passar `None` pode selecionar outra decisão.

## 3. Exporte o original e o acompanhamento separadamente

O exemplo recebe o workflow aberto e o resultado **já persistido** de um fechamento.
Use a mesma base e as versões originais das fórmulas. A aplicação fornece uma pasta
privada por workflow, com permissões de acesso e nomes de caminho seguros.

```python
from pathlib import Path
from tempfile import TemporaryDirectory


def exportar(app, workflow_id, pasta, *, execution_id=None, forecast_id=None):
    if bool(execution_id) == bool(forecast_id):
        raise ValueError("Informe exatamente um identificador válido")
    consulta = ({"execution_id": execution_id} if execution_id
                else {"forecast_id": forecast_id})
    r = app.inspect_execution(workflow_id, **consulta)
    opcoes = dict(detail="full", include_realized=bool(forecast_id), horizon=1)
    destino = Path(pasta)
    if destino.exists():
        if all((destino / nome).is_file() for nome in ("relatorio.html", "investigacao.json")):
            return destino
        raise FileExistsError(f"Exportação incompleta em {destino}")
    destino.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destino.parent) as tmp:
        temporario = Path(tmp)
        r.to_html(temporario / "relatorio.html", **opcoes)
        r.to_json(temporario / "investigacao.json", **opcoes)
        temporario.rename(destino)
    return destino


def apos_fechamento(app, workflow_id, resultado, pasta_workflow):
    recibo = resultado["publication"]
    chave = recibo["execution_id"]
    if not chave:
        raise ValueError("Recibo sem execution_id")
    base = Path(pasta_workflow) / recibo["cutoff"].strftime("%Y-%m") / chave
    exportar(app, workflow_id, base / "original", execution_id=chave)
    anterior = resultado.get("previous_forecast_id")
    if anterior:
        exportar(app, workflow_id, base / "avaliacao-anterior", forecast_id=anterior)
```

Chame `apos_fechamento` após o retorno de `close_month`. Para a emissão inicial e
as reemissões, reutilize `exportar` com o novo `execution_id`. O original preserva
a decisão sem dados posteriores. Vincule a avaliação ao `forecast_id` anterior no
índice da aplicação. Ela usa os realizados disponíveis **na data da consulta**.
Registre essa data. No replay, exporte em cada corte antes de avançar para o
seguinte. Para avaliar outros horizontes sob demanda, consulte a emissão pelo
`forecast_id` original e grave uma nova versão datada.

Isole a exportação da transação mensal. Controle a concorrência por workflow,
execução e tipo de artefato. Registre separadamente sucesso, duração e falha de
cada exportação. Em caso de erro, permita refazer apenas o artefato pelo ID salvo.
Se a operação mensal for revertida sem recibo, registre a exceção no log da aplicação.
Nunca atribua a decisão anterior à operação que falhou.

## 4. Disponibilize a investigação no painel

Liste competência, versão, situação, tentativas e substituições. Ofereça acesso
ao HTML original, ao acompanhamento e ao JSON mediante autorização. Os arquivos
completos incluem históricos e podem conter realizados. Preserve a política de
segurança do HTML e valide o funcionamento dos controles no navegador.

| Estado | O que apresentar |
|---|---|
| `published` | Nova previsão, faixas centrais de 50% e 95%, modelos e métricas disponíveis |
| `published_with_alternative` | Destaque a recuperação temporária e os modelos aprovado e efetivo |
| `not_published` | Mostre a causa, tentativas e violações. Não substitua a lacuna por uma emissão antiga |

Use `r.summary()`, `r.timeline()`, `r.attempts()` e `r.warnings()` para o painel.
Com emissão, explore `r.simulation().coherence_checks()` e `r.metrics(saida)`.
Para investigar uma entrada consulte `r.variable(nome).selection()` e, quando
aplicável, `decomposition()`. Para a atribuição da projeção e do erro, consulte
`r.analyze(saida, horizonte)`. Diferencie a cobertura interna por horizonte
dos resultados posteriores. Ausência de pares significa evidência insuficiente.

## 5. Teste e entregue

- Cubra emissão inicial, fechamento normal, recuperação, lacuna e duas versões no mesmo corte.
- Repita um fechamento e reinicie a aplicação. Confira que os arquivos originais
  permanecem intactos e os links apontam para os IDs corretos.
- Com um novo realizado, confira o erro da previsão anterior e a ausência de
  realizados posteriores no original. Verifique os controles de série e de mês.
- Simule falha de escrita e regenere o arquivo sem refazer o fechamento.
  Verifique que não houve nova previsão, seleção ou promoção.
- Informe onde acessar o histórico, como regenerar uma exportação, quais testes
  passaram e quanto tempo e espaço a exportação consumiu no replay disponível.
  Identifique os resultados sintéticos e qualquer validação real pendente.
