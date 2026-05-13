# Codigo-Fonte

Esta pasta reune os modulos analiticos do projeto.

## Estrutura

### `core/`

Nucleo do repositorio. Contem:

- `Core.py`: biblioteca compartilhada para carga de dados, MRF binario e selecao estrutural.
- `structure_selection/`: scripts de estimacao e analise de complexidade.
- `prediction/`: pipeline de predicao probabilistica e testes estatisticos.
- `validation/`: analises de ACF, estabilidade e suficiencia.
- `reporting/`: R Markdown para relatorios.

## Observacoes

- a maior parte dos scripts foi escrita para ser executada a partir do proprio diretorio ou da raiz do projeto; caminhos relativos importam.
- coexistem modulos mais recentes e trechos legados. Os `README`s locais indicam o status e o papel de cada bloco.
- `__pycache__/` nao faz parte da documentacao funcional do projeto.
