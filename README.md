# Campos Markovianos e decisões no Jogo do Goleiro

**Iniciação científica · EEG · modelos probabilísticos · Universidade de São Paulo**

![Capa ilustrada a partir da imagem do Jogo do Goleiro usada na pesquisa](docs/images/capa_jogo_goleiro.png)

[Relatório científico final](docs/relatorios/relatorio_final_sintese.md) · [Resultados](docs/relatorio_resultados.md) · [Código](src/README.md) · [Apresentação no SIICUSP](docs/siicusp/README.md)

[![Testes automatizados](https://github.com/MarcosSalvadorWeb/mrf-eeg-goalkeeper-study/actions/workflows/tests.yml/badge.svg)](https://github.com/MarcosSalvadorWeb/mrf-eeg-goalkeeper-study/actions/workflows/tests.yml)

## A pesquisa

Este projeto estuda dependências espaço-temporais em sinais de eletroencefalografia (EEG) durante o **Jogo do Goleiro**. Usamos Campos Aleatórios de Markov (MRF) para estimar conjuntos compactos de eletrodos associados às escolhas de **esquerda, meio e direita**.

A pergunta central é se uma representação reduzida dos canais preserva informação relevante para descrever as decisões observadas, mantendo a sequência temporal dos ensaios. O foco desta página é o desenho científico e os resultados finais agregados.

## Em resumo

| Elemento | Resultado do relatório final |
| --- | --- |
| Participantes analisados | 20 |
| Canais EEG candidatos | 32 |
| Direções modeladas | Esquerda, meio e direita |
| Penalidade escolhida | `c = 0,3` |
| Vizinhos médios nos modelos direcionais | `k = 1,75–2,00` por direção |
| Redução dimensional direcional | `93,75%–94,53%` |
| Modelo conjunto multiclasse | Média de `4,40` eletrodos; redução de `86,25%` |

## Resultados finais

As vizinhanças direcionais foram pequenas em relação aos 32 canais disponíveis. Com `c = 0,3`, todas as seleções tiveram no máximo três vizinhos; 90% tiveram um ou dois. A composição variou entre direções: F3 foi o destaque para Direita; T8 e F8 para Meio; CP2 e P8 para Esquerda, conforme os resíduos ajustados descritos no relatório.

| Direção | `k` médio | Redução dimensional | Divergência KL média |
| --- | ---: | ---: | ---: |
| Direita | 1,75 | 94,53% | 0,0169 |
| Meio | 1,85 | 94,22% | 0,0235 |
| Esquerda | 2,00 | 93,75% | 0,0237 |

Na etapa multiclasse, a união das informações direcionais produziu uma redução de 86,25% no número de variáveis e reteve 101,32% da log-verossimilhança do modelo completo. O relatório conclui que o modelo reduzido foi equivalente em acurácia e superior em calibração probabilística nos testes reportados. A retenção acima de 100% é uma razão entre ajustes observados, não uma probabilidade.

O relatório científico final apresenta os métodos, critérios estatísticos e resultados agregados com mais detalhe. O repositório também disponibiliza as curvas ROC individuais por participante e direção, organizadas em [figuras complementares](results/figures/roc/README.md); elas são um resultado preditivo adicional, não o foco central da pesquisa.

## A tarefa experimental

![Imagem da interface do Jogo do Goleiro usada nos materiais da pesquisa](docs/images/jogo_do_goleiro_original.jpg)

Na tarefa, a pessoa prevê a direção do próximo pênalti. A figura abaixo resume a regra probabilística usada para gerar as direções em função do contexto descrito no relatório final; ela não representa a frequência empírica de respostas dos participantes.

![Matriz de transições das direções geradas por contexto](docs/images/transicoes_decisao_jogo.png)

## Como a análise foi feita

Os sinais de 32 eletrodos foram representados pela variação temporal da potência na banda alfa (8–13 Hz). Para cada direção, a seleção de vizinhos usa pseudo-log-verossimilhança condicional com penalização por complexidade e validação cruzada temporal. As estruturas direcionais são depois integradas na etapa multiclasse.

Os achados indicam associação entre direção e composição topográfica (`p < 0,001`; `ω = 0,6873`). Essa associação descreve diferenças relativas na seleção de canais; não permite concluir causalidade nem interpretar os resultados como ativação cerebral.

## Relatórios e materiais

- [Relatório científico final — síntese pública](docs/relatorios/relatorio_final_sintese.md) · [PDF público](docs/relatorios/relatorio_final_publico.pdf): pergunta, método, resultados agregados, agradecimentos e referências.
- [Relatório parcial — síntese](docs/relatorios/relatorio_parcial_sintese.md) · [PDF público](docs/relatorios/relatorio_parcial_publico.pdf): evolução do projeto até a etapa intermediária.
- [Inventário de resultados](results/INVENTARIO.md): tabelas, fontes e escopo de cada conjunto.
- [Pôster, resumo, slides e vídeo do SIICUSP](docs/siicusp/README.md).

Os PDFs integrais dos relatórios permanecem na área privada local. Os recortes publicados omitem os apêndices individuais. As curvas ROC identificadas por códigos pseudonimizados foram publicadas separadamente com autorização do responsável pela pesquisa; os registros EEG brutos continuam privados.

## Implementação e fundamentos

O código está organizado por seleção estrutural, validação, predição e geração de relatórios. Consulte [estrutura e execução](src/README.md), [testes](docs/testes.md) e [revisão da implementação](docs/revisao_codigo.md). Os módulos renomeados seguem `snake_case`; os caminhos Python anteriores permanecem como wrappers de compatibilidade.

A implementação se apoia em trabalhos de **Frondana**, **Leonardi e Severino**, **Leonardi, Carvalho e Frondana**, **Lauritzen** e **Koller e Friedman** sobre seleção e recuperação de estrutura em MRFs e modelos gráficos. Para o contexto experimental, o relatório também discute **Hernández, Galves e colaboradores** sobre árvores de contexto no Jogo do Goleiro, e **Cabral-Passos e colaboradores** sobre tempos de resposta e erros de predição. As referências e a relação com cada etapa estão no [relatório final](docs/relatorios/relatorio_final_sintese.md).

## Agradecimentos

Agradecemos ao **CEPiX/NeuroMat** pela infraestrutura física e computacional e ao **NUMEC/IME-USP** pelo ambiente de pesquisa e apoio institucional. Agradecemos também à FAPESP pelo apoio financeiro, à orientadora **Florência Graciela Leonardi** e ao coorientador **Paulo Roberto Cabral Passos** pela orientação e discussão metodológica.

## Uso do código

```bash
git clone https://github.com/MarcosSalvadorWeb/mrf-eeg-goalkeeper-study.git
cd mrf-eeg-goalkeeper-study
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Os dados EEG brutos não são distribuídos. As curvas ROC individuais publicadas são resultados derivados e pseudonimizados; as demais saídas por participante continuam locais. Configure os caminhos para dados autorizados seguindo os guias antes de executar análises. Para verificar apenas os argumentos dos programas:

```bash
PYTHONPATH=src python3 -m core.structure_selection.estimate_neighborhoods --help
PYTHONPATH=src python3 -m core.structure_selection.analyze_complexity --help
```

