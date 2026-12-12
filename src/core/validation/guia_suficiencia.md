# Analise de Suficiencia de Vizinhanca

## Arquivo

Esta documentacao descreve [`sufficiency.py`](sufficiency.py).

## Objetivo

Avaliar se a sub-rede de eletrodos selecionada pelo MRF retém capacidade preditiva comparavel ao uso de todos os eletrodos.

## Metodo

O script compara:

- modelo logistico com todos os eletrodos;
- modelo logistico apenas com os vizinhos selecionados.

As comparacoes usam:

- log-loss;
- Brier score;
- divergencia KL;
- informacao mutua;
- Wilcoxon com correcao por blocos baseada na autocorrelacao.

## Estado Atual

Este script preserva características de uma implementação mais antiga:

- mantém convenções antigas de preparação de dados e nomes de saída;
- usa convencoes de saida legadas como `MODELO11-suf-*`;
- nao ha artefatos versionados nesta pasta do repositorio que documentem esse fluxo ponta a ponta.

## Recomendacao

Trate `sufficiency.py` como fluxo legado/experimental, separado do pipeline principal. O arquivo foi preservado para reprodutibilidade histórica; seus resultados não são usados na síntese principal do relatório final.
