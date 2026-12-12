# Analise Temporal com `autocorrelation.py`

## Objetivo

[`autocorrelation.py`](autocorrelation.py) executa a analise temporal dos alvos binarios do projeto:

- `bin_esquerda`
- `bin_meio`
- `bin_direita`

O foco e medir memoria temporal, estacionariedade e ganho de informacao ao longo dos lags.

## O Que o Script Calcula

- testes de estacionariedade como ADF e KPSS;
- ACF do alvo;
- comparacao entre ACF do alvo e EEG medio;
- entropia, entropia condicional e informacao mutua por lag;
- estatisticas moveis e ADF em janela.

## Dependencias de Dados

O script usa o core para carregar dados em `data/raw/processed_data/`.

## Saidas

O diretorio de saida e configuravel no script. A documentacao original referia `Resultados_Analise_Temporal/`; se esse fluxo for executado novamente, os arquivos esperados incluem:

- `rolling_stats_<variavel>.csv`
- `rolling_adf_<variavel>.csv`
- `acf_comparativa_<variavel>.png`
- `rolling_mean_adf_<variavel>.png`
- consolidados por voluntario e globais

## Observacao

Este modulo descreve uma analise temporal auxiliar. Os resultados nao estao versionados em uma pasta dedicada no estado atual do repositorio.
