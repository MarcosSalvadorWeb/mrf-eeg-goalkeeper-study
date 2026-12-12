# Tabelas de resultados

As tabelas estão divididas entre resultados estruturais principais e análises complementares. Os CSVs usam UTF-8, vírgula como separador e ponto decimal.

## Resultados principais

| Arquivo | Conteúdo | Unidade de análise | Fonte |
| --- | --- | --- | --- |
| [`resumo_estrutural_por_direcao.csv`](resumo_estrutural_por_direcao.csv) | Tamanho médio da vizinhança, redução dimensional, divergência e comparações de desempenho | 20 modelos por direção | Tabela A.3 do relatório final |
| [`frequencia_vizinhos_por_direcao.csv`](frequencia_vizinhos_por_direcao.csv) | Contagem de seleção de cada eletrodo | Vizinhanças de 20 participantes, por alvo | Agregação de vizinhanças registradas |
| [`distribuicao_cardinalidade_por_penalidade.csv`](distribuicao_cardinalidade_por_penalidade.csv) | Percentual de seleções por `k` e penalidade `c` | Seleções avaliadas no estudo | Tabela 2.1 do relatório final |
| [`associacoes_topograficas_reportadas.csv`](associacoes_topograficas_reportadas.csv) | Eletrodos e resíduos ajustados destacados | Contrastes entre direções | Seção topográfica do relatório final |

## Análise preditiva complementar

| Arquivo | Conteúdo | Fonte |
| --- | --- | --- |
| [`desempenho_ovr_agregado.csv`](desempenho_ovr_agregado.csv) | Acurácia balanceada, F1, Brier e ROC AUC agregados | Tabela de desempenho do relatório final |

Essa avaliação é adicional ao objetivo estrutural. Sua interpretação está separada em [`avaliação preditiva complementar`](../../docs/analises_complementares/avaliacao_preditiva.md).

## Tabelas complementares

Os arquivos em [`complementares/`](complementares/) pertencem a uma análise posterior de estabilidade e suficiência. Ela resume 60 combinações alvo-modelo classificadas por regras analíticas. As classes Fraca, Boa e Excelente descrevem a qualidade atribuída ao modelo por essas regras; não são grupos de participantes nem categorias biológicas. Não combine essas contagens com as frequências do relatório principal.

Consulte o [inventário geral](../INVENTARIO.md) para escopo, interpretação e ressalvas de cada conjunto.
