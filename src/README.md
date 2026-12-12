# Código-fonte

O código analítico do projeto está em `core/`. Os módulos são organizados por etapa para facilitar leitura e execução.

| Pasta/arquivo | Responsabilidade |
| --- | --- |
| [`core/Core.py`](core/Core.py) | Leitura e preparação dos dados, alvos binários e componentes comuns do MRF |
| [`core/structure_selection/`](core/structure_selection/README.md) | Seleção de vizinhança e análise de complexidade |
| [`core/prediction/`](core/prediction/README.md) | Predição probabilística e testes estatísticos |
| [`core/validation/`](core/validation/README.md) | Diagnósticos temporais e validação metodológica |
| [`core/reporting/`](core/reporting/README.md) | Relatórios e figuras em R Markdown |

Os programas esperam entradas de pesquisa locais. Consulte cada guia antes de execução e o [guia de instalação e uso](../README.md#instalação) na raiz do projeto.
