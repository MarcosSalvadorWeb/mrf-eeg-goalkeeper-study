# Validação

Rotinas de diagnóstico temporal e de comparação entre modelos completos e reduzidos às vizinhanças MRF.

| Arquivo | Função | Guia |
| --- | --- | --- |
| `autocorrelation.py` | Examina autocorrelação e propriedades temporais dos alvos | [Autocorrelação](guia_autocorrelacao.md) |
| `stability.py` | Compara desempenho e ajuste de versões completas/reduzidas | [Estabilidade](guia_estabilidade.md) |
| `sufficiency.py` | Analisa suficiência da vizinhança selecionada | [Suficiência](guia_suficiencia.md) |

## Execução

Leia o guia correspondente antes de executar. As rotinas esperam dados e resultados de estimação locais; configure os caminhos no script/configuração e não armazene arquivos de participantes no repositório público. As verificações de software estão em [`tests/`](../../../tests/) e são descritas em [`docs/testes.md`](../../../docs/testes.md).
