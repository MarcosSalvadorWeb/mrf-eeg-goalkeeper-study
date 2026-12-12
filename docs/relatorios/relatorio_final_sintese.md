# Relatório científico final

## Campos Markovianos em grafos com evolução temporal e aplicações à neurociência

**Síntese pública do relatório final de iniciação científica** · IME-USP · junho de 2025 a maio de 2026

[Abrir o recorte público do relatório final em PDF](relatorio_final_publico.pdf) · [Índice de relatórios](README.md)

### Resumo

Investigamos dependências espaço-temporais em sinais de EEG coletados durante o Jogo do Goleiro usando Campos Aleatórios de Markov (MRF). A análise avaliou se subconjuntos pequenos de canais poderiam representar dependências associadas às decisões de esquerda, meio e direita, preservando informação do conjunto completo. No relatório final, as vizinhanças direcionais tiveram entre 1,75 e 2,00 eletrodos em média e reduziram o conjunto de 32 canais em aproximadamente 94%. A etapa multiclasse conjunta reduziu as variáveis em 86,25% e preservou a log-verossimilhança reportada. A análise topográfica encontrou associação entre direção e composição de canais. Os resultados são agregados; não são publicados os registros EEG nem tabelas de participantes.

**Palavras-chave:** EEG; Campos Aleatórios de Markov; seleção de vizinhanças; dependência temporal; Jogo do Goleiro.

## 1. Pergunta e contexto

O Jogo do Goleiro é uma tarefa sequencial na qual a pessoa participante prevê se o próximo pênalti será direcionado à esquerda, ao meio ou à direita. A pesquisa pergunta se a dinâmica dos sinais EEG contém dependências que possam ser representadas por vizinhanças MRF compactas e se essas vizinhanças retêm informação útil para caracterizar as escolhas.

![Interface do Jogo do Goleiro usada nos materiais da pesquisa](../images/jogo_do_goleiro_original.jpg)

### Regra de geração das decisões da tarefa

A figura resume a matriz descrita no relatório para o próximo chute, dadas as condições de contexto. Ela descreve a regra de geração da tarefa; não é uma estimativa da frequência de escolhas humanas nem uma medida de desempenho dos participantes.

![Matriz de probabilidades de transição entre contexto e direção do chute](../images/transicoes_decisao_jogo.png)

## 2. Dados e método

O relatório final considera **20 participantes**, **32 canais EEG** no sistema 10–20 e três alvos direcionais. A potência na banda alfa (8–13 Hz) foi transformada em uma sequência binária de variações entre ensaios. As escolhas foram representadas em alvos binários direcionais e integradas posteriormente no modelo multiclasse.

Para cada direção, o procedimento seleciona uma vizinhança por pseudo-log-verossimilhança condicional penalizada. A validação preserva a ordem temporal dos ensaios. A penalidade foi comparada entre `c = 0,1` e `c = 0,5`; o relatório adotou `c = 0,3` e `k_max = 3` para as análises direcionais subsequentes.

## 3. Resultados finais

### 3.1 Estrutura das vizinhanças direcionais

| Direção | Casos | `k` médio | Redução dimensional | Divergência KL média |
| --- | ---: | ---: | ---: | ---: |
| Direita | 20 | 1,75 | 94,53% | 0,0169 |
| Meio | 20 | 1,85 | 94,22% | 0,0235 |
| Esquerda | 20 | 2,00 | 93,75% | 0,0237 |

Em `c = 0,3`, a distribuição reportada foi: `k=1` em 35,83% das seleções, `k=2` em 54,17% e `k=3` em 10%. Nenhuma seleção excedeu três vizinhos nesse ponto da análise. Os resumos dos testes por direção indicam taxas de não rejeição entre 70% e 85%, conforme o teste e a direção.

### 3.2 Diferenças na composição topográfica

O teste global reportou associação entre direção e composição dos canais (`p < 0,001`; `ω = 0,6873`). Os resíduos ajustados destacados foram F3 para Direita (`z = 2,53`), T8 e F8 para Meio (`z = 2,98` e `z = 2,42`) e CP2 e P8 para Esquerda (`z = 2,12`). Para Direita, o relatório também destaca FC1, FT9, Cz e CP5, com resíduo em torno de `2,05`.

Esses resultados descrevem associações na distribuição de canais selecionados. Não demonstram causalidade e não devem ser descritos como ativação cerebral.

### 3.3 Modelo multiclasse conjunto

| Indicador final | Resultado reportado |
| --- | ---: |
| Número médio de eletrodos | 4,40 |
| Redução dimensional | 86,25% |
| Retenção da log-verossimilhança | 101,32% |
| Divergência KL média | 0,0365 |
| Diferença média de acurácia (`reduzido − completo`) | 0,0071; equivalência/não inferioridade TOST, `p = 0,0409` |
| Diferença média de Log-Loss (`reduzido − completo`) | −0,0143; TOST, `p = 0,0268` |
| Diferença média de Brier (`reduzido − completo`) | −0,0093; TOST, `p < 0,0001` |

O relatório conclui que a combinação reduziu substancialmente o número de variáveis, manteve desempenho equivalente em acurácia e apresentou resultados favoráveis de calibração. A retenção de log-verossimilhança acima de 100% é uma razão entre ajustes observados; não é uma probabilidade.

## 4. Interpretação

Em conjunto, os resultados finais mostram que a informação estrutural usada na análise pôde ser resumida com conjuntos pequenos de canais, com padrões de composição que variam entre as direções. A etapa multiclasse indica que a integração das vizinhanças direcionais preserva informação relevante segundo as comparações do relatório. A interpretação deve permanecer associativa e vinculada à tarefa e aos procedimentos descritos.

## 5. Fundamentação da implementação

Os algoritmos e as decisões metodológicas foram guiados por referências de modelos gráficos, recuperação de estrutura e seleção de vizinhanças em MRFs:

- **Frondana (2016)** e **Leonardi & Severino (2025)** fundamentam a seleção de modelos MRF e o tratamento de dependência temporal sob condição de mistura.
- **Leonardi, Carvalho & Frondana (2024)** tratam da recuperação de estrutura em MRFs discretos parcialmente observados.
- **Lauritzen (1996)** e **Koller & Friedman (2009)** apoiam os conceitos de independência condicional e modelos gráficos probabilísticos.
- **Hernández, Galves e colaboradores (2024)** estudam predição probabilística e árvores de contexto no Jogo do Goleiro; **Cabral-Passos e colaboradores (2024)** analisam tempos de resposta e erros de predição no jogo.

Esses trabalhos são as bases teóricas e de contexto citadas no projeto; a implementação computacional deste repositório é descrita nos módulos e guias do código.

## Agradecimentos

Agradecemos ao **CEPiX/NeuroMat** pela infraestrutura física e computacional, ao **NUMEC/IME-USP** pelo ambiente acadêmico e apoio institucional e à **FAPESP** pelo financiamento da pesquisa. Agradecemos à orientadora **Florência Graciela Leonardi** e ao coorientador **Paulo Roberto Cabral Passos** pela orientação, acompanhamento e discussão dos aspectos teóricos e metodológicos.

## Referências

1. Leonardi, F.; Carvalho, R.; Frondana, I. “Structure recovery for partially observed discrete Markov random fields on graphs under not necessarily positive distributions”. *Scandinavian Journal of Statistics*, 51(1), 64–88, 2024. [DOI: 10.1111/sjos.12674](https://doi.org/10.1111/sjos.12674).
2. Frondana, I. M. *Model selection for discrete Markov random fields on graphs*. Tese de doutorado, IME-USP, 2016.
3. Leonardi, F.; Severino, M. T. F. “Model selection for Markov random fields on graphs under a mixing condition”. *Stochastic Processes and their Applications*, 180, 104523, 2025.
4. Lauritzen, S. L. *Graphical Models*. Oxford University Press, 1996.
5. Koller, D.; Friedman, N. *Probabilistic Graphical Models: Principles and Techniques*. MIT Press, 2009.
6. Hernández, N.; Galves, A.; García, J. et al. “Probabilistic prediction and context tree identification in the goalkeeper game”. *Scientific Reports*, 14, 2024.
7. Cabral-Passos, P. et al. “Response times are affected by mispredictions in a stochastic game”. *Scientific Reports*, 14, 2024.

## Acesso aos materiais

- [Relatórios da pesquisa](README.md)
- [Inventário dos resultados agregados](../../results/INVENTARIO.md)
- [Materiais do SIICUSP e gravação](../siicusp/README.md)
- [Código-fonte e instruções](../../src/README.md)
