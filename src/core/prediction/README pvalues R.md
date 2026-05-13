# Scripts de p-values em R para `gk_ch`

Este arquivo descreve os scripts [`pvalue_gk_ch.R`](pvalue_gk_ch.R) e [`pvalue_gk_ch2.R`](pvalue_gk_ch2.R), usados para analises estatisticas complementares dos modelos multiclasse.

=========================================================
VISÃO GERAL
=========================================================

Estes scripts realizam analises estatisticas e comparacoes
entre modelos probabilisticos multiclasse aplicados ao alvo:

    gk_ch

O objetivo principal é verificar se os modelos:
- realmente aprendem padrões do EEG/comportamento,
- superam o acaso,
- possuem estabilidade estatística,
- e quais apresentam melhor desempenho global.

Os scripts utilizam predicoes geradas anteriormente
pelo pipeline principal:

    results/Prediction_Tests/predicoes_modelos.csv

Observacao:

- em alguns fluxos de teste, a origem pode estar em `results/Test/Prediction_Tests/`.


=========================================================
SCRIPT 1 — pvalue_gk_ch2.R
=========================================================

OBJETIVO
---------------------------------------------------------

Avaliar UM modelo específico contra uma distribuição nula
aleatória usando:
- permutação,
- métricas probabilísticas,
- métricas de classificação,
- Wilcoxon pareado,
- visualizações individuais por voluntário.


MODELO AVALIADO
---------------------------------------------------------

Por padrão:

    OvR_Logistic_Union


O QUE ESTE SCRIPT FAZ
---------------------------------------------------------

1. Carrega predições do pipeline
---------------------------------------------------------

Arquivo esperado:

    results/Test/Prediction_Tests/predicoes_modelos.csv

Filtra:
- Target == "gk_ch"
- Partition == "test"
- Model == modelo_alvo


2. Calcula métricas multiclasse
---------------------------------------------------------

Métricas utilizadas:

HARD PREDICTIONS
Baseadas em y_pred

- F1-Score
- Balanced Accuracy

SOFT PREDICTIONS
Baseadas nas probabilidades:

    prob_0
    prob_1
    prob_2

Calcula:
- ROC AUC multiclasse
- Multiclass LogLoss
- Brier Score


3. Cria distribuição nula via permutação
---------------------------------------------------------

Para cada voluntário:
- embaralha y_true
- recalcula métricas
- repete B_perm vezes

Isso gera a distribuição do acaso.


4. Compara Real vs Acaso
---------------------------------------------------------

Usa:

    wilcox.test(...)

Teste de Wilcoxon pareado.

Direção do teste:
- métricas maiores são melhores:
    - ROC AUC
    - F1
    - Accuracy

- métricas menores são melhores:
    - LogLoss
    - Brier


5. Gera gráficos
---------------------------------------------------------

Visualizações:
- pontos individuais por voluntário
- média global
- comparação Real vs Acaso
- linhas conectando o mesmo sujeito


SAÍDAS GERADAS
---------------------------------------------------------

Diretório:

    results/Test/Prediction_Tests/pvalue_gk_ch2/


Arquivos:
---------------------------------------------------------

res_COMPLETO_<modelo>.csv

Contém:
- métricas reais
- métricas do acaso
- valores por voluntário

Estrutura:

| ID | Tipo | ROC AUC | F1 | LogLoss | Brier |

Onde:
- Tipo = Real
- Tipo = Acaso


O QUE O SCRIPT NÃO FAZ
---------------------------------------------------------

Este script NÃO:
- treina modelos
- recalcula probabilidades
- altera o pipeline

Ele apenas:
- lê resultados já gerados
- executa testes estatísticos
- produz tabelas e gráficos


INTERPRETAÇÃO
---------------------------------------------------------

Se:

    p < 0.05

então:
- o modelo supera significativamente o acaso.

Especialmente importante:
- LogLoss baixo
- Brier baixo
- ROC AUC alto



=========================================================
SCRIPT 2 — pvalue_gk_ch.R
=========================================================

OBJETIVO
---------------------------------------------------------

Comparar VÁRIOS modelos multiclasse entre si.

Este script funciona como:
- benchmark global,
- ranking estatístico,
- seleção do melhor modelo.


MODELOS COMPARADOS
---------------------------------------------------------

- DirectionalLogistic
- MultinomialLR_Union
- OvO_Logistic_Union
- EmpiricalMRF_Union
- OvR_Logistic_Union


O QUE ESTE SCRIPT FAZ
---------------------------------------------------------

1. Calcula métricas por voluntário
---------------------------------------------------------

Para cada:
- voluntário
- modelo

Calcula:
- Accuracy
- Macro F1
- LogLoss
- Brier Score


2. Teste de Permutação
---------------------------------------------------------

Para cada modelo:
- embaralha y_true
- gera distribuição nula
- calcula:

    p_value


3. Ranking Global
---------------------------------------------------------

Gera médias por modelo:
- Accuracy média
- F1 médio
- LogLoss médio
- Brier médio
- quantidade de voluntários significativos


4. Wilcoxon Global
---------------------------------------------------------

Executa:

    wilcox.test(LogLoss, Null_LogLoss)

Comparando:
- desempenho real
- distribuição nula


5. Friedman Test
---------------------------------------------------------

Avalia diferenças globais entre modelos.

Executa Friedman para:
- Accuracy
- Macro_F1
- LogLoss
- Brier


6. Ranking por posição média
---------------------------------------------------------

Cria ranking considerando simultaneamente:
- Accuracy
- F1
- LogLoss
- Brier

Mais robusto do que analisar apenas uma métrica.


7. Escolha do melhor modelo
---------------------------------------------------------

Atualmente:

    MultinomialLR_Union


8. Tabela final do melhor modelo
---------------------------------------------------------

Exporta:
- métricas individuais
- significância estatística
- ranking final


SAÍDAS GERADAS
---------------------------------------------------------

Diretório:

    results/Test/Prediction_Tests/resultado_modelos_novo/


Arquivos:
---------------------------------------------------------

1. resultados_individuais.csv
---------------------------------------------------------

Resultados completos por:
- voluntário
- modelo

Inclui:
- Accuracy
- F1
- LogLoss
- Brier
- p-value


2. ranking_modelos.csv
---------------------------------------------------------

Resumo médio global dos modelos.


3. wilcoxon_global.csv
---------------------------------------------------------

Resultados globais do Wilcoxon.


4. ranking_friedman.csv
---------------------------------------------------------

Ranking médio baseado no Friedman.


5. melhor_modelo_<modelo>.csv
---------------------------------------------------------

Resultados completos do melhor modelo escolhido.


O QUE ESTE SCRIPT NÃO FAZ
---------------------------------------------------------

Não:
- treina modelos,
- gera probabilidades,
- processa EEG bruto.

Ele apenas:
- consome predicoes_modelos.csv
- executa validação estatística.


DEPENDÊNCIAS NECESSÁRIAS
=========================================================

Pacotes R:

- tidyverse
- yardstick
- furrr
- ggpubr
- rstatix
- knitr
- kableExtra


MODOS DE EXECUÇÃO
=========================================================

Ambos possuem:

    SCRIPT_TEST_MODE <- TRUE


TRUE
---------------------------------------------------------

Modo rápido:
- poucas permutações
- útil para debug


FALSE
---------------------------------------------------------

Modo completo:
- mais rigor estatístico
- mais lento
- recomendado para artigo/dissertação


INTERPRETAÇÃO ESTATÍSTICA GERAL
=========================================================

Accuracy / F1 maiores
---------------------------------------------------------

Melhor capacidade discriminativa.


LogLoss menor
---------------------------------------------------------

Melhor calibração probabilística.


Brier menor
---------------------------------------------------------

Melhor qualidade probabilística global.


p-value pequeno
---------------------------------------------------------

Modelo significativamente melhor que o acaso.


PIPELINE GERAL
=========================================================

EEG + comportamento
        ↓
Pipeline Python
        ↓
predicoes_modelos.csv
        ↓
Scripts R
        ↓
Testes estatísticos
        ↓
Rankings + gráficos + p-values


FINALIDADE CIENTÍFICA
=========================================================

Esses scripts implementam:
- validação estatística rigorosa,
- comparação probabilística,
- análise multiclasse,
- avaliação contra distribuição nula,
- benchmarking entre modelos.

São adequados para:
- IC/FAPESP,
- artigos científicos,
- validação experimental,
- comparação de modelos probabilísticos em EEG.
