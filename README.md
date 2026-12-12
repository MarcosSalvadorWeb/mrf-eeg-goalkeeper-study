<div align="center">

![Banner: Campos de Markov e grafos para sinais de EEG](docs/images/banner_grafos_eeg.png)

# Campos de Markov em grafos com evolução temporal

**Estimação de vizinhanças e padrões topográficos em sinais de EEG**

[Resultados estruturais](docs/relatorio_resultados.md) · [Código e execução](src/README.md) · [SIICUSP](docs/siicusp/README.md) · [Referências](docs/referencias.md)

</div>

[![Testes automatizados](https://github.com/MarcosSalvadorWeb/-MarcosSalvador--FAPESP-IC/actions/workflows/tests.yml/badge.svg)](https://github.com/MarcosSalvadorWeb/-MarcosSalvador--FAPESP-IC/actions/workflows/tests.yml)

## Sobre a pesquisa

O projeto investiga como estimar, com Campos Aleatórios de Markov (MRF), quais canais de EEG formam vizinhanças informativas para cada direção de resposta no Jogo do Goleiro. O foco é a **estrutura do grafo**: selecionar conjuntos pequenos de eletrodos, comparar sua composição entre direções e verificar se as vizinhanças reduzidas preservam a dependência observada no sistema completo.

| Desenho do estudo | Configuração reportada |
| --- | ---: |
| Participantes incluídos no relatório final | 20 |
| Canais EEG candidatos | 32 |
| Alvos direcionais | Direita, Meio e Esquerda |
| Penalidade selecionada | `c = 0,3` |
| Teto de vizinhos nas análises direcionais | `k_max = 3` |

## Principais achados estruturais

- As vizinhanças direcionais tiveram em média **1,85 eletrodos**; a redução dimensional média reportada foi de aproximadamente **94%**.
- Com `c = 0,3`, as seleções ficaram entre `k = 1` e `k = 3`: 35,83% tinham um vizinho, 54,17% tinham dois e 10% tinham três.
- A composição topográfica variou conforme a direção. F3 se destacou na direção Direita; T8 e F8 na direção Meio; CP2 e P8 na direção Esquerda, conforme a análise de resíduos ajustados do relatório final.
- A união das três vizinhanças formou uma estrutura multiclasse mais compacta, descrita no relatório como redução de 86,25% no total de variáveis.

![Grafo agregado de recorrência: ligações com eletrodos selecionados em pelo menos três de 20 vizinhanças](results/figures/grafo_consenso_por_direcao.png)

O diagrama mostra **recorrência entre modelos**, não um grafo individual. A frequência completa e o mapa topográfico estão no [relatório de resultados](docs/relatorio_resultados.md); a origem e o significado de cada arquivo estão no [inventário](results/INVENTARIO.md).

## Como a estrutura é estimada

Para cada alvo direcional, o algoritmo avalia subconjuntos de canais e seleciona a vizinhança que maximiza a pseudo-log-verossimilhança condicional penalizada:

```text
score(W) = LL_condicional(W) - c · 2^|W| · log(n)
```

`W` é o conjunto candidato de vizinhos, `|W|` seu tamanho, `n` o número de observações de treino e `c` controla a penalidade por complexidade. A validação preserva a ordem temporal. O fluxo está detalhado em [`src/core/README.md`](src/core/README.md) e nos guias de [seleção estrutural](src/core/structure_selection/README.md).

## Materiais do SIICUSP

O trabalho foi apresentado no primeiro dia da etapa do IME-USP. [Assista à apresentação a partir de 21:30](https://www.youtube.com/watch?v=7AGeL-L34Vc&t=1290s).

| Material | Acesso |
| --- | --- |
| Pôster final | [PDF](docs/siicusp/poster_siicusp_2026.pdf) |
| Resumo | [PDF](docs/siicusp/resumo_siicusp_2026.pdf) |
| Slides | [PDF](docs/siicusp/apresentacao_siicusp_2026.pdf) |

Veja a [página SIICUSP](docs/siicusp/README.md) para a prévia visual e contexto da apresentação.

## Navegação do repositório

```text
docs/                    metodologia, relatório estrutural e SIICUSP
results/                 figuras, tabelas e inventário de resultados
src/core/                 estimação MRF, predição e validação
tests/                    verificações automatizadas do código
```

Cada diretório tem um README próprio. Consulte [instalação e uso](docs/README.md), [testes](docs/testes.md) e o [inventário completo dos resultados](results/INVENTARIO.md).

## Instalar e executar

```bash
git clone https://github.com/MarcosSalvadorWeb/-MarcosSalvador--FAPESP-IC.git
cd -MarcosSalvador--FAPESP-IC
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Os dados EEG e os arquivos individuais não são distribuídos. Configure entradas e saídas locais conforme os guias. Os exemplos usam IDs ilustrativos; informe somente os identificadores do seu conjunto autorizado ao executar:

```bash
PYTHONPATH=src python src/core/structure_selection/Estimation.py \
  --voluntarios id_exemplo \
  --variaveis bin_direita bin_meio bin_esquerda \
  --c0 0.3 --k-min 1 --k-max 3 --saida data/Test
```

`id_exemplo` é apenas um marcador de formato; substitua-o por um identificador presente nos seus dados locais autorizados.

Para conferir os argumentos sem iniciar uma análise:

```bash
PYTHONPATH=src python src/core/structure_selection/Estimation.py --help
PYTHONPATH=src python src/core/structure_selection/Complexity.py --help
(cd src/core/prediction && python pipeline.py --help)
```

## Verificações

```bash
MPLCONFIGDIR=/tmp/matplotlib python -m unittest discover -s tests -v
python -m compileall -q src/core tests
```

O workflow do GitHub também verifica os pontos de entrada Python a cada push e pull request. A avaliação de AUC/ROC está registrada separadamente como **resultado preditivo complementar**; ela não representa o objetivo principal do projeto.

## Organização de dados e resultados

As tabelas e figuras publicadas nesta árvore são consolidadas. Dados de EEG, listas por participante, arquivos de predição ponto a ponto e saídas bootstrap ficam na área privada de pesquisa. Os PDFs finais do SIICUSP foram mantidos junto à documentação pública; relatórios completos e materiais administrativos permanecem privados.

## Descrição e apresentação sugeridas para o GitHub

**Descrição curta:** `Iniciação científica sobre estimação de grafos MRF em sinais de EEG: vizinhanças, padrões topográficos e validação estrutural.`

**Tópicos:** `markov-random-fields`, `probabilistic-graphical-models`, `eeg`, `graph-structure`, `time-series`, `statistics`, `undergraduate-research`.

O banner exibido no início deste README também serve como imagem de apresentação do repositório. Uma prévia e as instruções de uso estão em [`docs/apresentacao_github.md`](docs/apresentacao_github.md).
