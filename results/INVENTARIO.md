# Inventário de resultados

Este índice reúne tabelas e figuras publicáveis e explica de onde vêm, o que contam e como devem ser lidas. O eixo principal é a **estrutura das vizinhanças e dos grafos MRF**. Não há dados de EEG individuais nesta pasta.

## Leitura rápida

| Pergunta | Resposta resumida | Tabela ou figura |
| --- | --- | --- |
| Qual o tamanho típico das vizinhanças? | `k` médio entre 1,75 e 2,00, conforme o alvo | [`resumo_estrutural_por_direcao.csv`](tables/resumo_estrutural_por_direcao.csv) |
| Quanto a estrutura foi reduzida? | Redução dimensional de 93,75% a 94,53% por direção | [`resumo_estrutural_por_direcao.csv`](tables/resumo_estrutural_por_direcao.csv) |
| Quais canais reaparecem? | Direita: CP6, F3, F7 e FT10 (3/20); Meio: P7 (4/20); Esquerda: P7 (4/20) | [Frequências por alvo](tables/frequencia_vizinhos_por_direcao.csv) · [gráfico](figures/frequencia_eletrodos_por_direcao.png) |
| Como `c` afeta o tamanho selecionado? | Em `c = 0,3`, 35,83% têm `k=1`, 54,17% `k=2` e 10% `k=3` | [`distribuicao_cardinalidade_por_penalidade.csv`](tables/distribuicao_cardinalidade_por_penalidade.csv) |
| Há diferenças na composição topográfica? | Sim, o relatório reporta associação global (`p < 0,001`; `ω = 0,6873`) e resíduos destacados por direção | [`associacoes_topograficas_reportadas.csv`](tables/associacoes_topograficas_reportadas.csv) |
| O que a figura de grafo representa? | Canais selecionados em pelo menos 3 de 20 vizinhanças de cada alvo | [Grafo agregado](figures/grafo_consenso_por_direcao.png) |

## Resultados centrais por direção

| Alvo | Modelos | Vizinhos médios (`k`) | Redução dimensional | Divergência KL média | Eletrodos de maior recorrência |
| --- | ---: | ---: | ---: | ---: | --- |
| Direita | 20 | 1,75 | 94,53% | 0,0169 | CP6, F3, F7 e FT10 (3 cada) |
| Meio | 20 | 1,85 | 94,22% | 0,0235 | P7 (4); O1, P3 e T8 (3 cada) |
| Esquerda | 20 | 2,00 | 93,75% | 0,0237 | P7 (4); CP2, O1, Oz e P8 (3 cada) |

Os 32 canais candidatos formam o espaço de variáveis original. A redução dimensional expressa a diminuição do conjunto de vizinhos em relação a esse espaço. A frequência é o número de vizinhanças em que o canal foi incluído, **não** intensidade do sinal ou atividade cerebral. A média aritmética do `k` nas três linhas é 1,87; o texto narrativo do relatório a resume como aproximadamente 1,85.

## Cardinalidade e penalidade

Percentual de seleções por cardinalidade `k`, conforme a tabela do relatório final:

| `k` | `c = 0,1` | `c = 0,2` | `c = 0,3` | `c = 0,4` | `c = 0,5` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12,50% | 12,92% | 35,83% | 57,71% | 70,83% |
| 2 | 12,50% | 30,21% | 54,17% | 41,04% | 29,17% |
| 3 | 12,50% | 46,46% | 10,00% | 1,25% | 0,00% |
| 4 | 12,50% | 10,42% | 0,00% | 0,00% | 0,00% |
| 5 | 29,38% | 0,00% | 0,00% | 0,00% | 0,00% |
| 6 | 20,62% | 0,00% | 0,00% | 0,00% | 0,00% |
| 7 | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |

Em `c = 0,3`, todas as seleções ficaram em `k ≤ 3`; 90% tinham um ou dois vizinhos. Essa escolha sustenta o teto `k_max = 3` descrito para as análises direcionais.

## Diferenças topográficas reportadas

| Direção | Eletrodos destacados | Resíduo ajustado (`z`) |
| --- | --- | ---: |
| Direita | F3 | 2,53 |
| Direita | FC1, FT9, Cz e CP5 | cerca de 2,05 para o grupo reportado |
| Meio | T8 | 2,98 |
| Meio | F8 | 2,42 |
| Esquerda | CP2 e P8 | cerca de 2,12 para o grupo reportado |

O teste global reporta associação entre alvo e composição (`p < 0,001`, `ω = 0,6873`). São associações relativas na distribuição de seleções. Não representam ativação cerebral nem causalidade.

## Figuras

| Figura | O que mostra | Como interpretar |
| --- | --- | --- |
| [`grafo_consenso_por_direcao.png`](figures/grafo_consenso_por_direcao.png) | Ligações recorrentes por direção | Cada aresta indica seleção em pelo menos 3 das 20 vizinhanças; não é um grafo individual |
| [`frequencia_eletrodos_por_direcao.png`](figures/frequencia_eletrodos_por_direcao.png) | Canais mais frequentes por alvo | Contagens agregadas em 20 vizinhanças |
| [`frequencia_eletrodos_por_direcao_mapa.png`](figures/frequencia_eletrodos_por_direcao_mapa.png) | Mapa topográfico agregado | Localização e frequência de seleção |
| [`efeito_regularizacao_desempenho.png`](figures/efeito_regularizacao_desempenho.png) | Mudança de desempenho conforme a penalidade | Complementa a escolha da complexidade |

## Resultados complementares

| Conjunto | O que contém | Separação necessária |
| --- | --- | --- |
| [`tables/complementares/`](tables/complementares/README.md) | Resumos de estabilidade/suficiência e classificação de 60 combinações alvo-modelo | Classes Fraca, Boa e Excelente são rótulos analíticos do modelo, não classes neurais ou de participantes |
| [`figures/complementares/`](figures/README.md) | Figuras adicionais de estabilidade, frequências e desempenho | Não misturar frequências com as contagens do relatório principal |
| [Avaliação preditiva complementar](../docs/analises_complementares/avaliacao_preditiva.md) | Métricas ROC/AUC e comparação preditiva | Resultado secundário, fora do foco estrutural principal |

## Proveniência e privacidade

Os números de cardinalidade, resumo estrutural e contrastes topográficos foram transcritos do relatório científico final. As frequências por eletrodo foram agregadas a partir das vizinhanças registradas para 20 participantes e três alvos. A análise complementar veio de saídas de estabilidade/suficiência com 60 combinações alvo-modelo; seu escopo é distinto.

Dados EEG, resultados por participante, previsões linha a linha e curvas individuais permanecem fora do pacote público, preservados na organização local privada e nas pastas de origem. Os arquivos publicados são agregados. Para ver a estrutura das pastas locais, consulte o índice privado da pesquisa no computador.
