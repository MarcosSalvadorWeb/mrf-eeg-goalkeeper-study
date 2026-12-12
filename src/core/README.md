# Núcleo analítico

O core reúne a biblioteca comum e os módulos de seleção MRF, predição, validação e relatórios.

## Fluxo de dados e código

1. `mrf_core.py` carrega e integra EEG e comportamento e constrói alvos binários direcionais.
2. `structure_selection/` seleciona eletrodos e estima vizinhanças MRF usando dados de treino.
3. `prediction/` ajusta modelos binários/multiclasse, calcula probabilidades e compara previsões.
4. `validation/` avalia autocorrelação, estabilidade e suficiência das vizinhanças.
5. `reporting/` reúne documentos R Markdown para tabelas e gráficos.

O score estrutural usado pelo fluxo MRF é `LL_treino - c0 × 2^k × log(n_treino)`, combinando ajuste e penalização pelo tamanho da vizinhança. A divisão temporal evita embaralhar a ordem das observações.

Os nomes anteriores (`Core.py`, `Estimation.py`, `Complexity.py`, `ACF.py`, `ESTABILIDADE.py` e `Suficiencia.py`) continuam disponíveis como wrappers finos para preservar comandos e imports antigos. Os nomes canônicos estão em `snake_case`.

## Módulos

- [Seleção estrutural](structure_selection/README.md)
- [Predição](prediction/README.md)
- [Validação](validation/README.md)
- [Relatórios](reporting/README.md)

## Execução

Os dados de participantes não são incluídos. Configure os caminhos de entrada e saída localmente nos arquivos de configuração indicados pelos guias. Para validar importação e opções dos pontos de entrada, use os comandos de [testes](../../docs/testes.md).
