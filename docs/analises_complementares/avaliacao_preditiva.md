# Avaliação preditiva complementar

Este relatório apresenta as medidas agregadas do relatório científico final da iniciação científica. Foram transcritos os valores publicados na tabela de comparação entre o modelo multiclasse One-vs-Rest (OvR) e a referência aleatória. A média e o desvio padrão são calculados sobre 20 voluntários; os valores-p são os informados pelo relatório para a comparação pareada.

## Desempenho preditivo

| Medida | Modelo OvR (média ± DP) | Referência aleatória (média ± DP) | Valor-p reportado |
| --- | ---: | ---: | ---: |
| ROC AUC | 0,5656 ± 0,0505 | 0,5000 ± 0,0003 | 4,77 × 10⁻⁶ |
| Acurácia balanceada | 0,5381 ± 0,0341 | 0,5001 ± 0,0002 | 3,41 × 10⁻⁴ |
| F1 | 0,4121 ± 0,0763 | 0,3523 ± 0,0667 | 6,67 × 10⁻⁵ |
| Brier (menor é melhor) | 0,3342 ± 0,0263 | 0,3589 ± 0,0204 | 1,34 × 10⁻⁴ |

O relatório descreve os valores-p como resultados do teste de Wilcoxon pareado. O resumo numérico reflete aquele relatório final; não representa uma nova execução feita a partir deste repositório.

## Estrutura das vizinhanças

O relatório final descreve cardinalidade média próxima de 1,85 eletrodos nas vizinhanças unidirecionais e redução dimensional superior a 94%. Para o modelo multiclasse conjunto, informa redução de 86,25% no número de variáveis e retenção de 101,32% da log-verossimilhança do modelo completo. A retenção acima de 100% é uma razão entre ajustes observados; não é uma probabilidade.

## Figuras

### Desempenho preditivo agregado

![Comparação agregada do modelo OvR com a referência aleatória em três medidas](../../results/figures/desempenho_ovr_vs_acaso.png)

*Resumo visual da tabela do relatório final. Os pontos individuais do gráfico original foram substituídos por médias para manter a apresentação agregada.*

### Frequência de eletrodos por direção

![Mapa agregado de frequência dos eletrodos selecionados por direção](../../results/figures/frequencia_eletrodos_por_direcao.png)

*Visualização agregada das seleções registradas nos resultados da pesquisa; não apresenta séries EEG nem identificadores de participantes.*

### Efeito do parâmetro de regularização

![Perda relativa de desempenho conforme o parâmetro de regularização](../../results/figures/efeito_regularizacao_desempenho.png)

*Figura exploratória de validação cruzada. Valores menores indicam desempenho mais próximo do melhor valor observado dentro de cada cenário.*

## Arquivos consolidados

A tabela CSV acompanha os valores publicados acima e facilita reutilização em análises e gráficos: [`desempenho_ovr_agregado.csv`](../../results/tables/desempenho_ovr_agregado.csv). O diretório de resultados inclui um README com a origem e o padrão dos nomes.

## Fonte e apresentação

Os valores foram conferidos com a tabela de desempenho do relatório científico final, mantido na pasta privada de pesquisa. Os documentos de SIICUSP disponíveis publicamente estão na [página do evento](../siicusp/README.md). A gravação da apresentação está disponível [no YouTube a partir de 21:30](https://www.youtube.com/watch?v=7AGeL-L34Vc&t=1290s).
