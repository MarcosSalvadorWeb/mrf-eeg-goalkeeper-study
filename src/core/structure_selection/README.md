# Seleção de estrutura

Scripts para selecionar vizinhanças de modelos MRF direcionais e estudar como a complexidade (`k_max`) afeta os resultados.

## Arquivos

- `estimate_neighborhoods.py`: executa estimação de vizinhanças para alvos e voluntários configurados e grava tabelas de saída.
- `analyze_complexity.py`: compara configurações de complexidade e resume resultados de validação.
- [Guia de estimação](guia_estimacao.md): argumentos, fluxo de entrada e saídas.
- [Guia de complexidade](guia_complexidade.md): parâmetros e interpretação da análise.

## Uso

Execute da raiz do projeto para que os imports `core.*` funcionem:

```bash
PYTHONPATH=src python src/core/structure_selection/estimate_neighborhoods.py --help
PYTHONPATH=src python src/core/structure_selection/analyze_complexity.py --help
```

Os dados de EEG e comportamento precisam estar disponíveis localmente e os caminhos devem ser ajustados na configuração do projeto. Os scripts não baixam nem incluem esses dados.
