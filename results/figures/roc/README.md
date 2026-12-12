# Curvas ROC individuais

Esta pasta reúne **60 curvas ROC**, correspondentes a 20 participantes pseudonimizados e três alvos direcionais (`esquerda`, `meio`, `direita`). Os gráficos foram produzidos pela etapa preditiva complementar do projeto.

## Como ler

Cada arquivo apresenta a curva ROC para um participante e um alvo. O código no nome do arquivo é pseudônimo; não identifica diretamente a pessoa. A curva mostra a relação entre taxa de verdadeiros positivos e taxa de falsos positivos nos limiares do classificador. O valor de AUC exibido no gráfico resume essa discriminação para aquele caso.

Essas figuras são resultados individuais derivados e foram incluídas com autorização do responsável pela pesquisa. Não contêm os sinais EEG brutos. Interprete-as como análise complementar: os resultados centrais da pesquisa são a estimação e a comparação das vizinhanças MRF descritas no [relatório final](../../../docs/relatorios/relatorio_final_sintese.md).

## Arquivos

Padrão: `roc_<código pseudonimizado>_<direção>.png`.

Há um gráfico para cada combinação de participante e direção. Os arquivos são mantidos separados para permitir consulta pontual sem sobrecarregar a página principal.

## Origem e reprodução

As imagens foram recuperadas dos artefatos da análise preditiva já versionados no histórico do projeto e incorporadas à árvore atual. A implementação de geração está em [`src/core/mrf_core.py`](../../../src/core/mrf_core.py) e nas rotinas de análise em [`src/core/structure_selection/estimate_neighborhoods.py`](../../../src/core/structure_selection/estimate_neighborhoods.py). A reprodução exige os dados e configurações locais autorizados, que não são distribuídos neste repositório.
