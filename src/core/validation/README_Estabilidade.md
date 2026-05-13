# Validacao de Estabilidade Preditiva

## Arquivo

Esta documentacao descreve [`ESTABILIDADE.py`](ESTABILIDADE.py).

## Objetivo

Comparar o desempenho de modelos com todos os eletrodos (`Full Brain`) contra modelos restritos aos vizinhos escolhidos pelo MRF.

## Escopo Atual

Targets aceitos:

- `bin_esquerda`
- `bin_meio`
- `bin_direita`
- `gk_ch`

## Entradas

- tabela de vizinhos em `data/Test/tabelas/metricas_finais_cv_calibrado.csv`;
- dados processados em `data/raw/processed_data/`.

## Saidas Versionadas

Os artefatos existentes no repositorio estao em `results/Stability_Tests/`:

- `tables/resumo_geral.csv`
- `pointwise/*.csv`
- `bootstrap/*.csv`
- `report/binary/*.csv`
- `report/ternary/*.csv`
- `config_snapshot.json`
- `LEIA_ME.txt`

## Testes e Indicadores

O script agrega, entre outros:

- Wilcoxon empirico;
- bootstrap MBB e CBB para LR;
- Diebold-Mariano;
- FBST aproximado;
- informacao mutua;
- teste de otimalidade por permutacao.

## Observacao

`results/Graphics/analise_estabilidade/` contem figuras derivadas desse fluxo, separadas da pasta principal de tabelas.
