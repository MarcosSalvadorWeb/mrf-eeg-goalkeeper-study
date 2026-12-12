# FapespIC

Projeto de iniciação científica para investigar a relação entre sinais de EEG e respostas comportamentais com modelos probabilísticos baseados em campos aleatórios de Markov (MRF).

O repositório reúne dados processados por voluntário, código de seleção de vizinhanças e predição, análises de estabilidade e complexidade, além de tabelas e figuras produzidas em execuções anteriores.

## Visão geral

O fluxo principal é:

```text
EEG + comportamento
        ↓
integração e construção do alvo
        ↓
screening de eletrodos candidatos
        ↓
seleção da vizinhança MRF
        ↓
predição temporal e avaliação
        ↓
análises de complexidade, estabilidade e relatório
```

O core atual estima alvos binários direcionais: `bin_esquerda`, `bin_meio` e `bin_direita`. O pipeline em `src/core/prediction/` inclui modelos binários e multiclasse, alimentados pelas vizinhanças estimadas.

### Resultados em destaque

O relatório científico final registra, em 20 voluntários, ROC AUC médio de **0,5656 ± 0,0505** para o modelo multiclasse OvR, comparado a **0,5000 ± 0,0003** para a referência aleatória. O ganho é descrito como estatisticamente significativo, mas modesto e variável entre voluntários. Consulte [resultados agregados, métricas e limitações](docs/RESULTADOS.md). Este repositório não publica registros individuais.

### SIICUSP 2026

O trabalho foi apresentado na primeira fase do 34º SIICUSP no IME-USP, em 13 de outubro de 2026. [Assista à apresentação a partir de 21:30](https://www.youtube.com/watch?v=7AGeL-L34Vc&t=1290s). O [pôster final (PDF A0)](docs/siicusp/poster-final.pdf), o [resumo final (PDF)](docs/siicusp/resumo-final.pdf) e os [slides da apresentação](docs/siicusp/apresentacao-final.pdf) estão disponíveis em `docs/siicusp/`. A [página oficial do SIICUSP no IME](https://www.ime.usp.br/siicusp/) documenta a programação da edição.

## Estrutura

```text
FapespIC/
├── data/
│   ├── raw/processed_data/  # entradas processadas por voluntário
│   ├── metrics/             # tabelas intermediárias e métricas consolidadas
│   └── Test/                # saídas de estimação de referência
├── docs/                    # documentação e relatórios metodológicos
├── results/
│   ├── Complexity_Analysis/
│   ├── Graphics/
│   ├── Prediction_Tests/
│   ├── Stability_Tests/
│   └── Test/
└── src/core/
    ├── Core.py              # carga, MRF, seleção e utilitários compartilhados
    ├── structure_selection/ # estimação e análise de complexidade
    ├── prediction/          # modelos, métricas e testes estatísticos
    ├── validation/          # autocorrelação, estabilidade e suficiência
    └── reporting/           # relatórios e gráficos em R Markdown
```

Veja também os guias de [código](src/README.md), [core](src/core/README_CORE.md), [dados](data/README.md) e [resultados](results/README.md).

## Método

Para cada voluntário e alvo, o fluxo de seleção usa uma divisão temporal treino/teste, ordena os eletrodos candidatos por correlação absoluta e avalia vizinhanças de tamanho `k`. A escolha final documentada maximiza o score penalizado no treino completo:

```text
score = LL_treino - c0 × 2^k × log(n_treino)
```

`LL_treino` mede o ajuste, `k` representa o número de vizinhos, e `c0` controla a penalização de complexidade. A validação temporal e as métricas no teste são usadas para avaliar generalização; não confundir essas avaliações com o critério de seleção final.

## Requisitos e preparação

O projeto usa Python e também inclui análises em R/R Markdown. Dependências Python devem ser instaladas a partir de `requirements.txt`, quando esse arquivo estiver presente na versão consultada. Os relatórios R requerem os pacotes indicados nos próprios documentos.

Clone o repositório e crie um ambiente virtual:

```bash
git clone https://github.com/MarcosSalvadorWeb/FapespIC.git
cd FapespIC
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

No Windows, ative o ambiente com `.venv\Scripts\activate`. Antes de executar, confira `CAMINHO_DADOS`, `CAMINHO_SAIDA` e os caminhos relativos configurados no script. Alguns padrões do código refletem o ambiente original de desenvolvimento.

## Execução

Estimação MRF em lote:

```bash
python src/core/structure_selection/Estimation.py \
  --voluntarios vol04 vol43 \
  --variaveis bin_esquerda bin_meio bin_direita \
  --c0 0.3 --k-min 1 --k-max 3 --jobs 2 \
  --saida data/Test
```

Análise de complexidade e demais opções:

```bash
cd src/core/structure_selection
python Complexity.py --help
python Estimation.py --help
cd ../../..
```

O pipeline preditivo consome tabelas de vizinhanças estimadas, por padrão em `data/Test/` ou `data/metrics/Estimação/`. Consulte `src/core/prediction/README.md` e `README_Config.md` para selecionar alvos, modelos e caminhos. Execute o pipeline a partir de `src/core/prediction/` (`python pipeline.py --help`), pois seus imports são relativos ao diretório. Os scripts de seleção também devem ser executados a partir de `src/core/structure_selection/` para que `core.Core` seja importado corretamente.

## Dados e resultados

Cada voluntário costuma ter arquivos `volXXgraph_input.csv` (EEG), `volXXbehavior.csv` (comportamento), `volXXmount.csv` e `volXX_meta.json`; há também variantes de atributos e regiões. Os dados em `data/raw/processed_data/` já estão processados, não são gravações brutas.

As saídas incluem vizinhanças escolhidas, screening de eletrodos, predições ponto a ponto, métricas, curvas ROC, comparações de modelos, resultados de bootstrap e figuras. `results/` e `data/metrics/` contêm artefatos versionados de experimentos anteriores; eles não são necessariamente reproduzidos pelos parâmetros padrão atuais. Consulte os READMEs de cada área para interpretar os arquivos.

O diretório `data/` contém arquivos de participantes e derivados por indivíduo e **não deve ser publicado**. Antes de tornar o repositório público, remova esses arquivos do controle de versão e, se já publicados, considere o histórico Git e as regras institucionais de dados. Métricas agregadas para apresentação estão em [`docs/RESULTADOS.md`](docs/RESULTADOS.md); resultados linha a linha não devem ser tratados como agregados.

## Testes e validação

Os diretórios incluem análises de autocorrelação, estabilidade, suficiência e testes estatísticos, além de resultados persistidos dessas execuções. Para reproduzir uma análise, use o script correspondente em `src/core/validation/` ou `src/core/prediction/` e confira primeiro suas opções, entradas e caminhos. Resultados já versionados não equivalem, por si só, a uma execução reproduzível no ambiente atual.

Execute a suíte automatizada e os checks básicos localmente:

```bash
MPLCONFIGDIR=/tmp/matplotlib python3 -m unittest discover -s tests -v
python3 -m compileall -q src/core tests
PYTHONPATH=src python3 src/core/structure_selection/Estimation.py --help
PYTHONPATH=src python3 src/core/structure_selection/Complexity.py --help
(cd src/core/prediction && python3 pipeline.py --help)
```

O GitHub Actions executa as mesmas verificações a cada push e pull request.

## Estado e limitações conhecidas

- A configuração padrão do core restringe a lista de voluntários a `vol04`; passe `--voluntarios` explicitamente para outros participantes.
- O core de seleção trabalha com os três alvos binários direcionais. O suporte multiclasse pertence a outro pipeline.
- Alguns módulos preservam fluxos antigos ou experimentais; seus READMEs indicam dependências e limitações conhecidas.
- Caminhos absolutos e relativos podem exigir ajuste fora do ambiente de desenvolvimento original.
- Dados e resultados podem estar sujeitos a restrições éticas ou de compartilhamento; verifique autorizações antes de redistribuí-los.

## Licença e citação

Consulte [`LICENSE`](LICENSE) para os termos de uso. Se utilizar o método ou os resultados, cite a produção científica associada ao projeto; os metadados bibliográficos devem ser confirmados com os responsáveis antes da publicação.
