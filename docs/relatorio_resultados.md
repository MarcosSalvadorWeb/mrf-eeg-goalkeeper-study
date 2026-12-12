# Resultados estruturais das vizinhanças MRF

Este relatório reúne os resultados centrais sobre **seleção de vizinhanças, tamanho dos grafos e distribuição topográfica**. Os valores foram conferidos com as tabelas e figuras do relatório científico final. A unidade de análise é a vizinhança estimada para um alvo e um participante; os números abaixo são agregados para os 20 participantes descritos no relatório.

## Síntese por direção

| Direção | Casos | `k` médio | Redução dimensional | Eletrodos mais recorrentes na vizinhança |
| --- | ---: | ---: | ---: | --- |
| Direita | 20 | 1,75 | 94,53% | CP6, F3, F7 e FT10 (3 ocorrências cada) |
| Meio | 20 | 1,85 | 94,22% | P7 (4); O1, P3 e T8 (3 cada) |
| Esquerda | 20 | 2,00 | 93,75% | P7 (4); CP2, O1, Oz e P8 (3 cada) |

`k` é o número de eletrodos na vizinhança. A redução dimensional é calculada em relação aos 32 eletrodos candidatos. A média de `k` entre as três direções é aproximadamente **1,87**; o texto de síntese do relatório a arredonda para cerca de 1,85. O valor por direção evita esconder diferenças entre alvos.

### Frequência dos eletrodos selecionados

![Frequência dos eletrodos recorrentes por direção](../results/figures/frequencia_eletrodos_por_direcao.png)

As barras mostram os oito eletrodos mais frequentes por direção. A frequência é o número de vizinhanças, entre 20, em que o eletrodo foi selecionado; ela não é uma medida de intensidade elétrica nem de atividade cerebral.

### Grafo agregado de recorrência

![Grafo agregado com eletrodos selecionados em pelo menos três de 20 vizinhanças](../results/figures/grafo_consenso_por_direcao.png)

O diagrama liga cada alvo aos eletrodos que aparecem em pelo menos 3 das 20 vizinhanças daquele alvo. A espessura varia com a recorrência. É uma síntese dos grafos estimados ao longo dos casos, não uma rede individual nem uma afirmação causal.

### Mapa topográfico do relatório

![Mapa topográfico da frequência de seleção dos eletrodos](../results/figures/frequencia_eletrodos_por_direcao_mapa.png)

O mapa mostra a distribuição espacial dos eletrodos selecionados. Ele complementa a tabela de recorrências: posição no couro cabeludo e frequência de inclusão são aspectos diferentes da estrutura estimada.

## Escolha da complexidade

O relatório comparou a penalidade `c` entre 0,1 e 0,5. A tabela apresenta a porcentagem de seleções de cada cardinalidade `k` em cada valor de penalidade.

| `k` selecionado | `c = 0,1` | `c = 0,2` | `c = 0,3` | `c = 0,4` | `c = 0,5` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 12,50% | 12,92% | 35,83% | 57,71% | 70,83% |
| 2 | 12,50% | 30,21% | 54,17% | 41,04% | 29,17% |
| 3 | 12,50% | 46,46% | 10,00% | 1,25% | 0,00% |
| 4 | 12,50% | 10,42% | 0,00% | 0,00% | 0,00% |
| 5 | 29,38% | 0,00% | 0,00% | 0,00% | 0,00% |
| 6 | 20,62% | 0,00% | 0,00% | 0,00% | 0,00% |
| 7 | 0,00% | 0,00% | 0,00% | 0,00% | 0,00% |

Em `c = 0,3`, todas as vizinhanças ficaram em `k ≤ 3`; 90% tinham um ou dois vizinhos. Esse padrão motivou o uso de `k_max = 3` nas análises direcionais subsequentes. A tabela original em CSV está em [`distribuicao_cardinalidade_por_penalidade.csv`](../results/tables/distribuicao_cardinalidade_por_penalidade.csv).

## Diferenças topográficas entre direções

O relatório final descreve uma associação entre a direção e a composição dos eletrodos (teste global de qui-quadrado, `p < 0,001`; tamanho de efeito reportado `ω = 0,6873`). A tabela resume os resíduos padronizados ajustados destacados no texto, com limiar de referência `|z| > 2`.

| Direção | Eletrodos destacados | Resíduo ajustado reportado |
| --- | --- | ---: |
| Direita | F3 | 2,53 |
| Direita | FC1, FT9, Cz e CP5 | cerca de 2,05 para o grupo reportado |
| Meio | T8 | 2,98 |
| Meio | F8 | 2,42 |
| Esquerda | CP2 e P8 | cerca de 2,12 para o grupo reportado |

Os resíduos são associações relativas na distribuição de seleções. Eles localizam contrastes no mapa de eletrodos; não indicam que uma região foi “ativada” nem identificam mecanismo neural causal. A tabela transcrita também está em [`associacoes_topograficas_reportadas.csv`](../results/tables/associacoes_topograficas_reportadas.csv).

## Modelo multiclasse por união das vizinhanças

Como etapa estrutural adicional, o relatório reuniu as vizinhanças direcionais para modelar conjuntamente as três respostas. O modelo global usou em média 4,40 eletrodos e reportou redução de 86,25% no número de variáveis. A retenção de log-verossimilhança foi 101,32% na comparação descrita no relatório; esse quociente de ajustes observados não é uma probabilidade.

## Como ler e reproduzir os arquivos

Os dados de EEG e os resultados linha a linha não fazem parte do repositório público. As tabelas públicas aqui são agregadas e vêm de duas fontes: (1) tabelas do relatório científico final e (2) frequência de eletrodos contada a partir das vizinhanças registradas em `Results/frequencia_eletrodos_por_direcao.csv`. A origem, unidade, cobertura e interpretação de cada arquivo estão no [inventário de resultados](../results/INVENTARIO.md).

Para refazer a estimação no seu ambiente, siga o [guia de seleção estrutural](../src/core/structure_selection/README.md), informe os dados autorizados localmente e registre os parâmetros (`c`, `k_min`, `k_max`, divisão temporal) junto às saídas.

## Resultado preditivo complementar

A avaliação multiclasse de predição existe como análise adicional, mas não é o foco desta síntese estrutural. Ela foi mantida separadamente em [Avaliação preditiva complementar](analises_complementares/avaliacao_preditiva.md).
