# README - Analise de Complexidade por k_max

## Objetivo

`analise_complexidade_k.py` avalia se permitir vizinhancas maiores no MRF melhora a generalizacao ou apenas aumenta a complexidade estrutural. O eixo principal da analise e `k_max`, isto e, o maior numero de eletrodos vizinhos que o modelo pode escolher.

O script usa o `mrf_core.py` como biblioteca para carregar dados, integrar EEG + comportamento, selecionar eletrodos, estimar MRF e calcular log-verossimilhanca.

## Metodo de selecao

A selecao final do modelo usa sempre o treino completo:

```text
score = LL_treino - c0 * 2^k * log(n_treino)
```

O modelo escolhido e aquele com maior score penalizado dentro do intervalo `k_min <= k <= k_max`.

Importante: `Score_CV_MEAN` e `LL_CV_MEAN` aparecem nas tabelas apenas como diagnosticos. Eles nao escolhem a estrutura final.

## Pipeline

1. Carrega os arquivos do voluntario pelo `CarregadorDados`.
2. Monta uma matriz com colunas EEG e a ultima coluna como alvo binario.
3. Separa treino e teste de forma temporal, sem embaralhar.
4. Rankeia eletrodos por correlacao absoluta com o alvo no treino.
5. Para cada `c0` e cada `k_max`, escolhe a vizinhanca pelo score penalizado no treino completo.
6. Avalia o modelo no teste.
7. Avalia a vizinhanca escolhida em validacao cruzada temporal diagnostica.
8. Salva tabelas detalhadas, resumo agregado e graficos.

## Argumentos principais

```bash
python analyze_complexity.py \
  --voluntarios vol01 vol02 \
  --variaveis bin_esquerda bin_meio bin_direita \
  --c0-grid 0.4 0.5 \
  --k-max-grid 1 2 3 4 5 6 7 8 \
  --saida ./analise_complexidade_k
```

Use `--voluntarios todos` para detectar voluntarios com arquivo `behavior.csv` no diretorio de dados.

Argumentos relevantes:

- `--voluntarios`: IDs dos voluntarios analisados.
- `--variaveis`: alvos binarios. Use apenas `bin_esquerda`, `bin_meio`, `bin_direita`.
- `--c0-grid`: valores da penalizacao estrutural.
- `--k-max-grid`: limites maximos de vizinhanca testados.
- `--k-min`: menor tamanho de vizinhanca permitido.
- `--pct-treino`: proporcao inicial da serie usada como treino.
- `--n-splits-cv`: numero alvo de folds da validacao cruzada temporal diagnostica.
- `--max-treino-cv`: tamanho maximo do treino em cada fold de CV.
- `--gap-cv`: intervalo temporal entre treino e validacao na CV.
- `--alpha-laplace`: suavizacao usada nas probabilidades preditivas.
- `--jobs-combinacoes`: paralelismo na avaliacao de combinacoes.
- `--data-dir`: diretorio dos dados processados.
- `--cache-dir`: diretorio de cache das combinacoes de eletrodos.
- `--saida`: diretorio raiz das tabelas e graficos.

## Saidas

O diretorio depende do argumento `--saida`.

No conjunto de artefatos versionados deste repositorio, os resultados consolidados estao em:

```text
results/Complexity_Analysis/tabelas/
```

Arquivos gerados:

- `analise_complexidade_k_detalhada.csv`: uma linha por voluntario, variavel, `c0` e `k_max`.
- `analise_complexidade_k_resumo.csv`: medias, desvios e medianas agregadas por metodo, `c0` e `k_max`.
- `screening_eletrodos_complexidade_k.csv`: ranking de eletrodos por correlacao absoluta.

As figuras versionadas ficam em:

```text
results/Complexity_Analysis/figuras/
```

Arquivos gerados:

- arquivos de tendencia por `c0`, como `fig_tendencia_c0_geral.png` e `fig_tendencia_c0_facet.png`.

Observacao:

- os nomes exatos dos graficos podem variar conforme a versao do script e os parametros usados na execucao.

## Como interpretar

Se `NLL_Teste` diminui quando `k_max` aumenta, a maior complexidade esta ajudando a generalizacao. Se `NLL_Treino` melhora, mas `NLL_Teste` piora ou o `Gap_Generalizacao` cresce, o modelo pode estar sofrendo overfitting estrutural.

Se `k_escolhido` encosta frequentemente em `k_max`, o limite imposto ainda esta ativo. Se `k_escolhido` estabiliza abaixo de `k_max`, aumentar mais o limite provavelmente nao muda a estrutura escolhida.

## Funcoes principais

- `ParametrosAnaliseComplexidade`: concentra todos os parametros da analise.
- `criar_configuracao_core`: converte parametros locais em `Configuracao` do core.
- `analisar_voluntario`: executa todas as variaveis de um voluntario.
- `estimar_para_kmax`: estima e avalia um modelo para um par `c0` e `k_max`.
- `avaliar_vizinhanca_em_cv`: calcula metricas diagnosticas em CV temporal.
- `salvar_resultados`: escreve as tabelas finais.
- `gerar_graficos`: cria os graficos comparativos.

## Relacao com o mrf_core.py

Este script nao duplica regras centrais. Ele usa:

- `CarregadorDados` para carregar e integrar dados;
- `SeletorEletrodos` para screening;
- `SeletorModelos` para escolher a estrutura;
- `ModeloMRF` para log-verossimilhanca e predicoes.

Assim, qualquer ajuste metodologico no core tende a se refletir aqui sem reescrever o pipeline.
