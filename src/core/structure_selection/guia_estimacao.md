# Estimacao MRF em Lote

## Arquivo

Esta documentacao descreve o script [`estimate_neighborhoods.py`](estimate_neighborhoods.py).

## Objetivo

Estimar modelos MRF binarios em lote para os alvos:

- `bin_esquerda`
- `bin_meio`
- `bin_direita`

O script usa [`../mrf_core.py`](../mrf_core.py) para carregar dados, selecionar eletrodos, ajustar o MRF empirico e gerar predicoes no conjunto de teste.

## O Que o Script Faz

Para cada par `voluntario` e `variavel`:

1. carrega EEG e comportamento;
2. constroi o alvo binario;
3. faz split temporal treino/teste;
4. ranqueia eletrodos por correlacao absoluta;
5. avalia combinacoes entre `k_min` e `k_max`;
6. escolhe a melhor vizinhanca no treino completo;
7. gera probabilidades no teste;
8. calcula metricas finais;
9. salva tabelas e curvas ROC.

## Criterio de Escolha

A estrutura final e escolhida por score penalizado no treino completo:

```text
score = LL_treino - c0 * 2^k * log(n_treino)
```

Logo:

- `LL_Treino` mede ajuste;
- `Penalizacao` controla complexidade;
- `c0` define o rigor da penalizacao;
- `k` e o tamanho da vizinhanca.

## Parametros Principais

- `--voluntarios`
- `--variaveis`
- `--c0`
- `--k-min`
- `--k-max`
- `--k` como atalho legado para `--k-max`
- `--jobs`
- `--saida`

## Exemplos

Execucao padrao:

```bash
python3 src/core/structure_selection/estimate_neighborhoods.py
```

Execucao com subconjunto:

```bash
python3 src/core/structure_selection/estimate_neighborhoods.py \
  --voluntarios vol01 vol02 \
  --variaveis bin_esquerda bin_meio bin_direita \
  --c0 0.3 \
  --k-min 1 \
  --k-max 3 \
  --jobs 2 \
  --saida data/Test
```

`vol01` e `vol02` são exemplos ilustrativos de formato. Substitua-os pelos identificadores disponíveis no seu conjunto de dados local; nenhum identificador de participante é preconfigurado no repositório.

## Saidas Geradas

O diretorio depende de `--saida`. No estado atual do repositorio, as tabelas versionadas correspondem a `data/Test/`.

Subpastas:

- `tabelas/`
- `graficos/roc/`

Arquivos gerados:

- `screening_eletrodos.csv`
- `modelos_escolhidos.csv`
- `cv_resultados_maxtrain.csv`
- `predicoes_teste.csv`
- `metricas_finais_maxtrain.csv`
- `metricas_finais_cv_calibrado.csv`
- `erros_estimativa.csv` quando houver falhas por voluntario/alvo

## Observacao de Compatibilidade

`cv_resultados_maxtrain.csv` e `metricas_finais_cv_calibrado.csv` sao mantidos por compatibilidade com etapas posteriores do projeto, embora a escolha final do modelo seja feita no treino completo pelo score penalizado.
