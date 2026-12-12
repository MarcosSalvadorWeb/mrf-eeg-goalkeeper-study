# Campos de Markov e EEG

Projeto de iniciação científica sobre seleção de vizinhanças em modelos de campos aleatórios de Markov (MRF) e predição de respostas a partir de sinais de EEG.

[![Testes automatizados](https://github.com/MarcosSalvadorWeb/-MarcosSalvador--FAPESP-IC/actions/workflows/tests.yml/badge.svg)](https://github.com/MarcosSalvadorWeb/-MarcosSalvador--FAPESP-IC/actions/workflows/tests.yml)

## Visão geral

O código organiza o estudo em quatro etapas: estimação de vizinhanças, predição, validação estatística e geração de relatórios. Esta versão pública contém código, documentação, resultados agregados e materiais do SIICUSP. Não contém dados de participantes nem tabelas individuais.

## Resultados principais

No relatório científico final, a avaliação multiclasse OvR foi comparada a uma referência aleatória em 20 voluntários. A tabela completa, a interpretação das medidas e as figuras estão em [Resultados da pesquisa](docs/relatorio_resultados.md).

| Medida | Modelo OvR | Referência aleatória |
| --- | ---: | ---: |
| ROC AUC | 0,5656 ± 0,0505 | 0,5000 ± 0,0003 |
| Acurácia balanceada | 0,5381 ± 0,0341 | 0,5001 ± 0,0002 |
| F1 | 0,4121 ± 0,0763 | 0,3523 ± 0,0667 |
| Brier (menor é melhor) | 0,3342 ± 0,0263 | 0,3589 ± 0,0204 |

## Apresentação no SIICUSP

O trabalho foi apresentado na primeira fase do 34º SIICUSP, no IME-USP. [Vídeo da apresentação a partir de 21:30](https://www.youtube.com/watch?v=7AGeL-L34Vc&t=1290s).

- [Pôster final (PDF)](docs/siicusp/poster_siicusp_2026.pdf)
- [Resumo final (PDF)](docs/siicusp/resumo_siicusp_2026.pdf)
- [Apresentação (PDF)](docs/siicusp/apresentacao_siicusp_2026.pdf)

## Navegação

```text
.
├── docs/                    # guias, relatório de resultados e materiais do SIICUSP
├── results/
│   ├── figures/             # figuras agregadas com nomes descritivos
│   └── tables/              # tabela consolidada publicada
├── src/core/
│   ├── structure_selection/ # estimação MRF e análise de complexidade
│   ├── prediction/          # modelos, métricas e testes estatísticos
│   ├── validation/          # autocorrelação, suficiência e estabilidade
│   └── reporting/           # relatórios e gráficos em R Markdown
└── tests/                   # testes automatizados de regressão
```

Cada diretório principal tem um `README.md` com sua função e instruções. Comece por [guia do código](src/README.md), [documentação](docs/README.md) e [inventário de resultados](results/README.md).

## Instalação

Requer Python 3.10 ou superior. Na raiz do repositório:

```bash
git clone https://github.com/MarcosSalvadorWeb/-MarcosSalvador--FAPESP-IC.git
cd -MarcosSalvador--FAPESP-IC
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

No Windows, ative o ambiente com `.venv\\Scripts\\activate`.

## Como executar

Os scripts de análise precisam de tabelas de EEG e comportamento que não são distribuídas neste repositório. Configure caminhos locais em `src/core/Core.py` e `src/core/prediction/config.py`; mantenha esses arquivos fora de commits se incluírem caminhos privados. Coloque os dados apenas em armazenamento local autorizado.

Para consultar opções sem iniciar uma análise:

```bash
PYTHONPATH=src python src/core/structure_selection/Estimation.py --help
PYTHONPATH=src python src/core/structure_selection/Complexity.py --help
(cd src/core/prediction && python pipeline.py --help)
```

O fluxo é: (1) carregar e integrar EEG e comportamento; (2) selecionar eletrodos/vizinhanças no conjunto de treino; (3) ajustar e avaliar os modelos em partição temporal; (4) salvar resultados no diretório de saída configurado. Os guias locais descrevem argumentos, formatos esperados e diferenças entre o core MRF binário e o pipeline preditivo.

## Verificações automatizadas

```bash
MPLCONFIGDIR=/tmp/matplotlib python -m unittest discover -s tests -v
python -m compileall -q src/core tests
PYTHONPATH=src python src/core/structure_selection/Estimation.py --help
PYTHONPATH=src python src/core/structure_selection/Complexity.py --help
(cd src/core/prediction && python pipeline.py --help)
```

O GitHub Actions executa essas verificações em pushes e pull requests. Consulte [como validar o projeto](docs/testes.md).

## Organização e proteção de dados

O conteúdo de `results/` publicado aqui é agregado e foi selecionado para apresentação. Arquivos por participante, dados de EEG, respostas individuais, caches e saídas linha a linha devem ficar em armazenamento privado. O `.gitignore` bloqueia caminhos comuns de dados e resultados locais; confira `git status` antes de publicar qualquer arquivo.

## Citação e licença

Consulte [LICENSE](LICENSE). Para citação acadêmica, use os dados bibliográficos aprovados pela equipe do projeto.
