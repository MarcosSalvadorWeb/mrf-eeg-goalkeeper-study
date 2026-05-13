# Structure Selection

Esta pasta concentra os scripts de selecao estrutural do MRF binario.

## Arquivos

- `Estimation.py`: estima vizinhancas MRF em lote e salva tabelas de modelos, metricas e predicoes.
- `Complexity.py`: compara o efeito de diferentes limites `k_max` sobre desempenho e complexidade.
- `README_ESTIMATION.md`: guia do fluxo de estimacao em lote.
- `README_COMPLEXIDADE.md`: guia da analise de complexidade.

## Saidas Relacionadas

- `data/Test/` quando a estimacao e executada com a configuracao usada neste repositorio.
- `results/Complexity_Analysis/` para os artefatos consolidados versionados da analise de complexidade.

## Observacao

Os scripts aceitam parametros de saida; portanto, o caminho versionado no repositorio pode nao ser o mesmo do default atual do codigo.
