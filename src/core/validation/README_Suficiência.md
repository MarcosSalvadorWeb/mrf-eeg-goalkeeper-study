# Analise de Suficiencia de Vizinhanca

## Arquivo

Esta documentacao descreve [`Suficiencia.py`](Suficiencia.py).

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

Este script preserva caracteristicas de uma implementacao mais antiga:

- importa `Core` e `Preds` por nomes que nao refletem a organizacao atual de `src/core/`;
- usa convencoes de saida legadas como `MODELO11-suf-*`;
- nao ha artefatos versionados nesta pasta do repositorio que documentem esse fluxo ponta a ponta.

## Recomendacao

Use este arquivo como referencia metodologica, mas trate `Suficiencia.py` como fluxo legado/experimental ate que seus imports e caminhos sejam atualizados para o layout atual do projeto.
