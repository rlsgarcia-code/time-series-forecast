# Da planilha Excel à previsão mensal

Use o Excel para entregar os dados, a árvore e os vínculos de cada folha. Use um módulo
Python para registrar as funções de negócio. A aplicação lê a planilha, resolve os vínculos
e chama a API `MonthlyWorkflow`. O SQLite guarda as previsões publicadas, as revisões e os
fechamentos entre execuções. [API mensal e regras da recarga](sqlite_e_fechamento_mensal.md)

## Executar a demonstração

Rode os comandos na raiz do repositório. O gerador produz uma base inicial com 57 meses e
um segundo Excel com a competência seguinte e uma correção do realizado de `b` no mês anterior.
As fórmulas são exemplos sintéticos.

```sh
uv sync --locked --group excel
demo_dir=$(mktemp -d)
uv run --locked python -m examples.generate_excel_monthly "$demo_dir"
uv run --locked python -m examples.excel_monthly validate "$demo_dir/initial.xlsx"
uv run --locked python -m examples.excel_monthly init "$demo_dir/initial.xlsx" --db "$demo_dir/forecast.sqlite3"
uv run --locked python -m examples.excel_monthly validate "$demo_dir/reload.xlsx"
uv run --locked python -m examples.excel_monthly reload "$demo_dir/reload.xlsx" --db "$demo_dir/forecast.sqlite3"
uv run --locked python -m examples.excel_monthly reload "$demo_dir/reload.xlsx" --db "$demo_dir/forecast.sqlite3"
uv run --locked python -m examples.excel_monthly show budget-demo --db "$demo_dir/forecast.sqlite3" > "$demo_dir/forecast.csv"
```

O primeiro `reload` registra cinco alterações, quatro novos realizados e a correção de `b`.
O segundo devolve o mesmo ID de previsão com `replay=True`. O CSV contém 24 previsões por
saída, com média e quantis de 2,5% e 97,5%, e linhas de fechamento com realizado, PIT, z e
sinais. Nas linhas de fechamento, `forecast_id` identifica a edição usada para pontuar.

## Montar o XLSX de referência

Preencha a primeira linha de cada aba com os nomes das colunas da tabela. As seis abas são
obrigatórias. As colunas podem mudar de ordem. A aba `calendar` pode conter só o cabeçalho
quando o arquivo não fornece divulgações.

| Aba | Colunas | Chave e significado |
|---|---|---|
| `config` | `schema_version`, `workflow_id`, `timezone`, `cutoff`, `batch_id`, `available_at` | Uma linha. Use a versão numérica `1` e um fuso IANA, como `America/Bahia`. |
| `nodes` | `node_id`, `parent_id`, `kind`, `output_name`, `formula_id`, `formula_version` | `node_id` e `output_name` únicos. A raiz tem `parent_id` vazio. Use `total`, `group` ou `leaf`. |
| `inputs` | `input_name`, `mode` | Uma linha por entrada. Use `forecast` para séries previstas e `known` para séries conhecidas. |
| `leaf_inputs` | `node_id`, `input_name` | Um vínculo por par folha–entrada. Compartilhe o mesmo `input_name` quando folhas usam a mesma série. |
| `actuals` | `input_name`, `month`, `value` | Um realizado por entrada e mês, incluindo o realizado das entradas `known`. |
| `calendar` | `input_name`, `target`, `as_of`, `value` | Um valor por entrada `known`, mês-alvo e instante de divulgação. |

- **Competências.** Use datas nativas do Excel ou texto `AAAA-MM-DD` no último dia do mês.
  O adaptador interpreta `cutoff`, `month` e `target` à meia-noite no fuso de `config`.
  As séries podem começar em meses diferentes. Cada uma deve ser contínua e terminar no corte
  declarado. Uma série pode ter apenas um mês, inclusive com zero observado. Uma célula
  vazia indica dado ausente. Use números finitos e exporte valores calculados como valores simples.
- **Disponibilidade.** Use texto ISO 8601 com fuso explícito, por exemplo
  `2024-11-02T09:00:00-03:00`. `as_of` identifica quando um plano foi divulgado.
  `available_at` identifica quando a extração ficou disponível. A data de competência
  de um valor e a data em que ele ficou disponível são campos independentes.
- **Identidade.** Formate IDs e versões de fórmula como texto, inclusive a versão `1`.
  Preserve zeros à esquerda. Deixe células opcionais vazias. Folhas referenciam uma
  fórmula. Grupos e total somam os filhos, e a versão da fórmula fica vazia nesses nós.

Na inicialização, deixe `batch_id` e `available_at` vazios. O backtest padrão começa após
30 meses no calendário da série mais longa e avalia os alvos disponíveis de cada folha
até o horizonte de 24 meses. Se o histórico ainda não permite pontuação, o motor pode
publicar o baseline e a consulta de métricas indica a ausência de scores. Para as entradas
conhecidas, informe os 24 alvos operacionais com `as_of <= cutoff` e as divulgações
disponíveis em cada origem avaliável. [Método de composição](metodo_composicao_probabilistica.md#históricos-de-comprimentos-diferentes-e-séries-intermitentes)

Na recarga, preencha os dois campos e preserve o `workflow_id`, os IDs das entradas e a
árvore ativa. Envie todo o histórico até o corte vigente ou o próximo mês. A aba
`calendar` pode trazer só as divulgações novas. O motor combina essas divulgações com as
já arquivadas. Reenvie o mesmo arquivo com o mesmo ID e instante para repetir uma entrega.
Uma correção adicional exige um novo ID. Mudanças na árvore seguem o fluxo explícito
de `activate_hierarchy()`. Mudanças no conjunto de entradas exigem um novo workflow.
[Relacionamentos e histórico no SQLite](relacionamentos_banco.md)

## Registrar as fórmulas da aplicação

Por exemplo, crie `minhas_formulas.py` em um diretório importável. A chave contém os
mesmos valores que aparecem em `nodes.formula_id` e `nodes.formula_version`.

```python
from time_series_lab import ForecastVariable


def custo(x: dict[str, ForecastVariable]) -> ForecastVariable:
    return x["volume"] * x["tarifa"] + x["ajuste"]


def encargo(x: dict[str, ForecastVariable]) -> ForecastVariable:
    return 0.2 * x["ajuste"]


FORMULAS = {("custo", "1"): custo, ("encargo", "1"): encargo}
```

Nesse caso, `leaf_inputs` liga a folha de custo a `volume`, `tarifa` e `ajuste` e a
folha de encargo a `ajuste`. O motor passa o mapa `x` para cada função e atribui o
mesmo valor de `ajuste` a ambas as folhas em cada trajetória. Uma taxa fixa, como
`0.2`, pode fazer parte da expressão Python. Uma taxa mensal conhecida precisa de
realizados e calendário, como `tarifa`.

Escreva funções que apenas constroem a expressão a partir de `x`, sem depender do
tipo de fonte ou dos valores armazenados no nó. Preserve as versões históricas no
registro Python e incremente a versão quando a lógica mudar. A planilha referencia
as funções pelo par ID–versão. A CLI carrega o módulo indicado pelo operador.

```sh
uv run --locked python -m examples.excel_monthly --formulas minhas_formulas validate entrada.xlsx
uv run --locked python -m examples.excel_monthly --formulas minhas_formulas init entrada.xlsx --db forecast.sqlite3
```

## Adaptar uma planilha existente

O ponto de substituição é a leitura da origem. `load_workbook(path, *, formulas)`
devolve um `WorkbookInput` com `config: WorkbookConfig`, `hierarchy: HierarchyVersion`,
`histories: dict[str, pd.Series]`, `known_actuals: dict[str, pd.Series]` e
`vintages: tuple[KnownVintage, ...]`. Seu leitor pode montar o mesmo resultado ou
gerar o XLSX de referência e reaproveitar `load_workbook()`.
[Código do adaptador](../examples/excel_monthly.py)

Suponha uma aba `Realizados` com `codigo_serie` e uma coluna por mês. Converta o
formato largo para o longo depois de escolher as colunas de dados. Neste exemplo,
os cabeçalhos de competência são textos ISO.

```python
import re

import pandas as pd

origem = pd.read_excel("planilha_do_negocio.xlsx", sheet_name="Realizados",
                      dtype={"codigo_serie": str}, engine="openpyxl")
meses = [coluna for coluna in origem if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(coluna))]
actuals = origem.melt(
    id_vars="codigo_serie", value_vars=meses, var_name="month", value_name="value",
).rename(columns={"codigo_serie": "input_name"})
```

1. Use o cadastro da aplicação para mapear cada código a um `input_name` estável.
   Se as linhas forem identificadas por folha e métrica, resolva o par pelo mapa
   folha–entrada antes de gerar `actuals`. Quando duas folhas compartilharem a mesma
   série, confira que os registros repetidos concordam antes de gerar um único
   registro por entrada e mês.
2. Forneça `nodes`, `inputs` e `leaf_inputs` a partir do cadastro da árvore. Inclua
   apenas séries que participam da árvore. Se dois departamentos tiverem volumes
   distintos, use códigos como `norte/volume` e `sul/volume`.
3. Preserve os valores aplicados de `tarifa` em `actuals`. Importe cada publicação
   do planejador para `calendar`, com seu `as_of`. Um Excel com apenas a tabela atual
   do plano não permite reconstruir as divulgações históricas do backtest.
4. Execute a validação antes de escrever no banco. O leitor indica a aba, a linha
   e o campo do primeiro erro. Em um layout próprio, preserve a localização da linha
   da origem durante a normalização. A recarga ainda depende das validações do
   motor sobre o que já está gravado, como lacunas, corte, IDs e versões de calendário.

Para integrar em outro processo Python, o fluxo inicial é o mesmo usado pela CLI.
Partindo de um banco novo, o exemplo abaixo usa os arquivos da demonstração.

```python
from examples.excel_monthly import BACKTEST, load_workbook
from examples.sqlite_monthly import FORMULAS
from time_series_lab import MonthlyWorkflow, open_engine

entrada = load_workbook("initial.xlsx", formulas=FORMULAS)
with open_engine("outra_previsao.sqlite3") as engine:
    workflow = MonthlyWorkflow(engine, formulas=FORMULAS)
    forecast = workflow.start_workflow(
        entrada.config.workflow_id, entrada.hierarchy, entrada.histories,
        known_actuals=entrada.known_actuals, vintages=entrada.vintages, backtest=BACKTEST,
    )
    print(forecast.targets[0], forecast.distributions["total"].mean[0])
```

Para a recarga, carregue `reload.xlsx` com o mesmo registro de fórmulas, compare a
árvore do arquivo com `workflow.get_hierarchy(workflow_id)` e chame
`workflow.reload_history()` com `batch_id`, `available_at`, históricos, realizados
conhecidos e vintages. O código de referência contém essa sequência e o mapeamento
dos resultados para o CSV. [CLI de referência](../examples/excel_monthly.py)
