# Exposição dos resultados

Esta página oferece uma leitura curta dos **resultados finais** do projeto, em formato de relatório científico e sem diagramas de redes MRF. A interpretação completa, incluindo método, contexto, referências e agradecimentos, está na [síntese do relatório final](relatorios/relatorio_final_sintese.md).

## Estrutura das seleções

| Direção | `k` médio | Redução dimensional | KL média |
| --- | ---: | ---: | ---: |
| Direita | 1,75 | 94,53% | 0,0169 |
| Meio | 1,85 | 94,22% | 0,0235 |
| Esquerda | 2,00 | 93,75% | 0,0237 |

Com `c = 0,3`, 35,83% das seleções tiveram um vizinho, 54,17% tiveram dois e 10% tiveram três. Assim, a configuração direcional reportada trabalha com no máximo três vizinhos.

## Composição por direção

O teste global indicou associação entre direção e composição de canais (`p < 0,001`; `ω = 0,6873`). Os resíduos ajustados destacados foram F3 para Direita, T8 e F8 para Meio e CP2 e P8 para Esquerda. Esses resultados são associações na seleção de canais; não são evidência causal nem medidas de ativação cerebral.

## Modelo multiclasse final

A união das informações direcionais teve média de 4,40 eletrodos e redução dimensional de 86,25%. A retenção de log-verossimilhança reportada foi 101,32%. O resumo final caracteriza o modelo reduzido como equivalente em acurácia e superior em calibração probabilística, segundo os testes descritos no relatório.

## Figuras do experimento

As imagens abaixo ilustram a tarefa e a regra probabilística geradora das direções. A matriz é uma descrição do mecanismo do jogo, não um resultado empírico dos participantes.

![Tela do Jogo do Goleiro](images/jogo_do_goleiro_original.jpg)

![Probabilidades das próximas direções por contexto do jogo](images/transicoes_decisao_jogo.png)

## Tabelas e proveniência

Consulte o [inventário de resultados](../results/INVENTARIO.md), o [catálogo de tabelas](../results/tables/README.md) e as [curvas ROC por participante e direção](../results/figures/roc/README.md) para detalhes de unidade de análise e origem. Os registros EEG e apêndices integrais não são publicados.
