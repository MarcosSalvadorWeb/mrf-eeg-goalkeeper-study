# Prediction

Esta pasta contem o pipeline de predicao probabilistica do projeto.

## Arquivos Principais

- `config.py`: constantes, caminhos, dataclasses e configuracao global do pipeline.
- `binary_models.py`: modelos e wrappers para alvos binarios.
- `multiclass_models.py`: modelos e composicoes para `gk_ch`.
- `metrics.py`: metricas probabilisticas, calibracao e analise por observacao.
- `statistical_tests.py`: testes de permutacao, comparacoes pareadas e inferencia.
- `pipeline.py`: orquestrador principal do fluxo de predicao.
- `pvalue_gk_ch.R` e `pvalue_gk_ch2.R`: analises estatisticas complementares em R para o alvo multiclasse.

## Saidas Relacionadas

Os resultados consolidados versionados desta camada estao em:

- `results/Prediction_Tests/`

O pipeline tambem reconhece caminhos em:

- `data/Test/`
- `data/metrics/Estimação/`

para carregar tabelas de vizinhanca previamente estimadas.

## Observacao de Nomenclatura

Esta camada usa aliases em ingles para parte dos targets:

- `bin_left` <-> `bin_esquerda`
- `bin_center` <-> `bin_meio`
- `bin_right` <-> `bin_direita`

Os detalhes de cada modulo estao nos `README`s especificos desta pasta.
