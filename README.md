# FapespIC

Repositório do projeto de pesquisa com dados processados de EEG, rotinas de selecao estrutural via MRF, pipelines de predicao probabilistica e artefatos de validacao.

## Visao Geral

O projeto esta organizado em quatro blocos principais:

- `src/`: codigo-fonte das rotinas analiticas.
- `data/`: insumos processados e tabelas intermediarias usadas pelos pipelines.
- `results/`: saidas geradas pelos experimentos e relatorios.
- `docs/`: espaco reservado para documentacao complementar.

## Estrutura do Repositorio

```text
FapespIC/
|-- README.md
|-- LICENSE
|-- data/
|   |-- README.md
|   |-- raw/processed_data/
|   |-- metrics/
|   `-- Test/
|-- docs/
|   `-- README.md
|-- results/
|   |-- README.md
|   |-- Complexity_Analysis/
|   |-- Graphics/
|   |-- Prediction_Tests/
|   |-- Stability_Tests/
|   `-- Test/
`-- src/
    |-- README.md
    `-- core/
        |-- README_CORE.md
        |-- Core.py
        |-- prediction/
        |-- reporting/
        |-- structure_selection/
        `-- validation/
```

## O Que Existe em Cada Pasta

### `data/raw/processed_data/`

Base principal do projeto. Para cada voluntario ha arquivos como:

- `volXXalpha_data.csv`: series ou atributos de EEG.
- `volXXbehavior.csv`: comportamento e alvo `gk_ch`.
- `volXXgraph_input.csv`: matriz de entrada usada nas rotinas de modelagem.
- `volXXmount.csv`: metadados auxiliares de montagem.
- `volXX_meta.json`: metadados do voluntario.

### `data/metrics/`

Tabelas intermediarias consolidadas, incluindo:

- `binary.csv`
- `multiclass.csv`
- `Estimação/metricas_finais_cv_calibrado.csv`
- `Estimação/modelos_escolhidos.csv`

Essas tabelas funcionam como ponte entre a selecao estrutural e os pipelines posteriores.

### `data/Test/`

Saidas de estimacao MRF binaria em formato tabular. Aqui ficam arquivos como:

- `tabelas/modelos_escolhidos.csv`
- `tabelas/metricas_finais_cv_calibrado.csv`
- `tabelas/predicoes_teste.csv`
- `graficos/roc/`

### `results/Prediction_Tests/`

Resultados do pipeline de predicao probabilistica, com tabelas comparativas entre modelos binarios e multiclasse.

### `results/Stability_Tests/`

Saidas da validacao de estabilidade preditiva, incluindo:

- `tables/resumo_geral.csv`
- `pointwise/*.csv`
- `bootstrap/*.csv`
- `report/binary/`
- `report/ternary/`

### `results/Complexity_Analysis/`

Resultados da analise de complexidade estrutural por `k_max`, com tabelas agregadas e figuras.

### `results/Graphics/`

Figuras consolidadas usadas em relatorios e paines visuais.

## Modulos Principais

### `src/core/Core.py`

Biblioteca central do projeto para:

- configuracao compartilhada;
- carga e integracao EEG + comportamento;
- screening inicial de eletrodos;
- modelo MRF binario;
- selecao estrutural por score penalizado e validacao cruzada temporal.

### `src/core/structure_selection/`

Scripts de estimacao MRF e analise de complexidade.

### `src/core/prediction/`

Pipeline de predicao probabilistica binaria e multiclasse, metricas e testes estatisticos.

### `src/core/validation/`

Rotinas de validacao temporal, estabilidade e suficiencia de vizinhanca.

### `src/core/reporting/`

R Markdown para composicao de relatorios e graficos finais.

## Fluxo Tipico

1. Os dados processados sao lidos de `data/raw/processed_data/`.
2. A estimacao MRF seleciona vizinhancas e salva tabelas em `data/Test/` ou em outro diretorio de saida configurado.
3. O pipeline em `src/core/prediction/` consome vizinhancas e gera resultados em `results/Prediction_Tests/`.
4. As validacoes de estabilidade e suficiencia geram relatorios em `results/Stability_Tests/`.
5. Graficos consolidados ficam em `results/Graphics/`.

## Observacoes Importantes

- O repositorio contem artefatos versionados de execucoes anteriores; nem toda pasta corresponde ao caminho padrao atual de cada script.
- Alguns modulos em `validation/` e `prediction/` coexistem com implementacoes legadas e experimentais. Os `README`s locais indicam quando um script depende de tabelas preexistentes ou quando representa um fluxo antigo.
- `docs/` existe, mas hoje funciona como area reservada; a maior parte da documentacao operacional esta nos `README`s distribuidos pelas pastas.

## Documentacao Local

Para navegacao rapida, consulte:

- [`data/README.md`](data/README.md)
- [`results/README.md`](results/README.md)
- [`src/README.md`](src/README.md)
- [`src/core/README_CORE.md`](src/core/README_CORE.md)
