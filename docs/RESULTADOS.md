# Resultados públicos do projeto

## Projeto

**Campos Markovianos em grafos com evolução temporal e aplicações à neurociência** é um projeto de iniciação científica apoiado pela FAPESP (processo 2025/06138-1), desenvolvido no Instituto de Matemática, Estatística e Ciência da Computação da Universidade de São Paulo, sob orientação de Florência Graciela Leonardi. O relatório científico final cobre junho de 2025 a maio de 2026.

O estudo investiga dependências espaço-temporais em sinais de EEG do experimento Jogo do Goleiro. A estratégia estima vizinhanças em grafos MRF e as avalia para inferência de direção de resposta. Os dados individuais permanecem fora desta publicação; os números abaixo são agregados conforme o relatório final.

## Desempenho multiclasse reportado

O relatório compara um modelo One-vs-Rest (OvR) com uma referência aleatória em 20 voluntários. Valores apresentados como média ± desvio padrão:

| Métrica | OvR | Referência aleatória | Valor-p reportado |
| --- | ---: | ---: | ---: |
| ROC AUC | 0,5656 ± 0,0505 | 0,5000 ± 0,0003 | 4,77 × 10⁻⁶ |
| Acurácia balanceada | 0,5381 ± 0,0341 | 0,5001 ± 0,0002 | 3,41 × 10⁻⁴ |
| F1 | 0,4121 ± 0,0763 | 0,3523 ± 0,0667 | 6,67 × 10⁻⁵ |
| Brier (menor é melhor) | 0,3342 ± 0,0263 | 0,3589 ± 0,0204 | 1,34 × 10⁻⁴ |

Os valores-p são do teste de Wilcoxon pareado descrito no relatório; para Brier, a alternativa considera erro menor no modelo real. O relatório caracteriza o ganho como consistente, porém modesto e heterogêneo entre voluntários. Isso limita a generalização de uma média agregada.

## Estrutura e redução

Segundo o relatório final, as vizinhanças unidirecionais selecionadas tiveram cardinalidade média próxima de 1,85 eletrodos, com redução dimensional superior a 94%. O modelo multiclasse conjunto reduziu o total de variáveis em aproximadamente 86,25% e reteve 101,32% da log-verossimilhança do modelo completo na comparação reportada. Valores de retenção superiores a 100% decorrem da comparação de ajustes observados e não devem ser interpretados como uma probabilidade acima de 1.

O relatório também descreve diferenças topográficas entre direções. Essas associações são exploratórias e não estabelecem causalidade neural.

## Interpretação e limites

- As métricas resumem os resultados apresentados no relatório final, não uma nova execução independente deste checkout.
- O estudo reporta evidência preditiva acima do acaso, mas o AUC médio permanece próximo de 0,5; magnitude e heterogeneidade importam junto aos valores-p.
- Resultados agregados não substituem intervalos, análises por participante ou validação externa.
- O código versionado inclui parâmetros e fluxos experimentais diferentes dos descritos em partes do relatório. Para reproduzir os números, é necessário identificar a configuração exata usada na análise original.
- Este resumo deliberadamente omite dados linha a linha, identificadores e arquivos brutos ou processados de participantes.

## Documentos consultados

Este resumo foi elaborado a partir do relatório científico final e do relatório parcial localizados na pasta de pesquisa do autor, além dos artefatos agregados versionados em `results/`. Os PDFs integrais não foram adicionados ao repositório. Confirme com a equipe a referência bibliográfica e as condições de divulgação antes de reutilizar os resultados em publicação externa.
