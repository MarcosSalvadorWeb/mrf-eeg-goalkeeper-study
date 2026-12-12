# Relatório Técnico: Testes Estatísticos, Métricas e Validações

Projeto: EEG, MRF, modelos preditivos e validação estatística.  
Escopo analisado: `src/`, `README.md`, `docs/`, `data/README.md`, `results/README.md` e artefatos de saída usados para confirmar nomes de colunas.  
Observação: arquivos `src/core/prediction/pvalue_gk_ch.R` e `src/core/reporting/ANALISE_ESTABILIDADE.Rmd` estavam modificados localmente antes desta revisão; este relatório apenas documenta o estado encontrado.

## Visão Geral

O projeto contém testes formais e procedimentos inferenciais em três blocos principais:

- Predição probabilística: compara modelos por diferenças ponto a ponto de LogLoss, usando Wilcoxon, teste t unilateral e permutação de sinais.
- Validação de suficiência/estabilidade MRF: compara modelo com todos os eletrodos contra modelo reduzido aos vizinhos Markovianos, usando Wilcoxon empírico com bootstrap em blocos, likelihood ratio bootstrap, Diebold-Mariano HAC, FBST aproximado, permutação de otimalidade, McNemar e TOST.
- Séries temporais/ACF: usa ADF, KPSS e CUSUM para estacionariedade/quebras, além de intervalos de confiança móveis.

Não foram encontradas implementações de `chisq.test`, `fisher.test`, `glm(...)`, `anova(...)`, `dm.test` de pacote R, nem medida de Jaccard. A regressão logística é usada como modelo preditivo, não como teste de hipótese por coeficientes via `glm`.

# Teste de Wilcoxon Pareado sobre Delta LogLoss

## Objetivo

Avaliar se um modelo proposto reduz o custo probabilístico por observação em relação a um modelo de referência. O problema estatístico é pareado: para cada instante do EEG/teste existe um LogLoss do baseline e um LogLoss do modelo.

## Localização

- Arquivo: `src/core/prediction/statistical_tests.py`
- Funções: `paired_gain_tests`, `paired_logloss_comparison_stats`
- Linhas aproximadas: 392-492 e 533-599
- Chamadas no pipeline: `src/core/prediction/pipeline.py`, funções `build_multiclass_temporal_gain_test_row`, `build_multiclass_model_comparison_row`, `process_volunteer`, linhas 488-575, 578-685 e 2290-2321

## Trecho de Código

```python
ref_losses = per_observation_logloss_for_probs(y_true, reference_probs, config.prob_clip_eps)
model_losses = per_observation_logloss_for_probs(y_true, model_probs, config.prob_clip_eps)
valid = np.isfinite(ref_losses) & np.isfinite(model_losses)
deltas = ref_losses[valid] - model_losses[valid]

wilcoxon_result = wilcoxon(deltas, alternative="greater", zero_method="wilcox")
wilcoxon_stat = float(wilcoxon_result.statistic)
wilcoxon_p = float(wilcoxon_result.pvalue)
```

## Explicação Linha a Linha

- `ref_losses`: LogLoss por observação do modelo de referência.
- `model_losses`: LogLoss por observação do modelo proposto.
- `valid`: remove observações com valores não finitos.
- `deltas = ref_losses - model_losses`: ganho positivo indica que o modelo proposto teve LogLoss menor.
- `wilcoxon(..., alternative="greater")`: testa se a distribuição pareada dos ganhos tem deslocamento positivo.
- `zero_method="wilcox"`: descarta diferenças exatamente zero, como é usual no signed-rank test.
- `statistic` e `pvalue`: estatística W e valor-p unilateral.

## Hipóteses Testadas

Seja \(d_i = \ell_{ref,i} - \ell_{model,i}\), onde \(\ell\) é o LogLoss no instante \(i\).

- \(H_0\): a mediana dos ganhos \(d_i\) não é positiva, isto é, \(\mathrm{mediana}(d) \le 0\).
- \(H_1\): a mediana dos ganhos é positiva, isto é, \(\mathrm{mediana}(d) > 0\).

## Estatística do Teste

Wilcoxon signed-rank: ranqueia \(|d_i|\), atribui sinais conforme \(d_i\), e usa a soma dos postos positivos como estatística W.

## Valor-p

Obtido pela implementação `scipy.stats.wilcoxon`, unilateral à direita. Valores pequenos indicam evidência de que o modelo reduz LogLoss em relação à referência.

## Interpretação na Pesquisa

No contexto do projeto, o teste responde se adicionar EEG e/ou vizinhanças MRF melhora a predição probabilística de decisões/estados (`bin_left`, `bin_center`, `bin_right`, `gk_ch`) além de um baseline temporal ou outro modelo concorrente. Em `multiclass_temporal_gain_tests.csv`, por exemplo, ele sustenta a conclusão textual "Ganho espacial significativo" quando o sinal EEG espacial melhora a predição multiclasse em LogLoss.

## Variáveis Utilizadas

- `y_true`
- `reference_probs`
- `model_probs`
- `config.prob_clip_eps`
- `deltas`
- Métrica base: LogLoss por observação

## Resultado Produzido

- `results/Prediction_Tests/testes_pareados_ganho.csv`
- `results/Prediction_Tests/multiclass_temporal_gain_tests.csv`
- `results/Prediction_Tests/comparacoes_multiclasse.csv`
- Colunas: `WilcoxonStatistic`, `Wilcoxon_p`, `MeanDeltaLogLoss`, `MedianDeltaLogLoss`, `PropObsBetter`, `Conclusion`

# Teste t Pareado/Uma Amostra sobre Delta LogLoss

## Objetivo

Testar parametricamente se a média dos ganhos de LogLoss é maior que zero. É um complemento ao Wilcoxon, mais sensível quando as diferenças são aproximadamente simétricas/normais.

## Localização

- Arquivo: `src/core/prediction/statistical_tests.py`
- Funções: `paired_gain_tests`, `paired_logloss_comparison_stats`
- Linhas aproximadas: 474-491 e 580-599

## Trecho de Código

```python
ttest_result = ttest_1samp(deltas, 0.0, alternative="greater")
t_stat = float(ttest_result.statistic)
t_p = float(ttest_result.pvalue)
```

## Explicação Linha a Linha

- `deltas`: ganhos pareados em LogLoss.
- `0.0`: valor nulo da média.
- `alternative="greater"`: hipótese alternativa de ganho médio positivo.
- `statistic`: estatística t.
- `pvalue`: valor-p unilateral.

## Hipóteses Testadas

\[
H_0: \mathbb{E}[d_i] \le 0
\]
\[
H_1: \mathbb{E}[d_i] > 0
\]

## Estatística do Teste

\[
t = \frac{\bar d - 0}{s_d/\sqrt{n}}
\]

## Valor-p

Calculado por `scipy.stats.ttest_1samp` com cauda superior.

## Interpretação na Pesquisa

Usado como evidência paramétrica adicional de ganho informacional. Se Wilcoxon e t-test concordam, a defesa pode argumentar que a melhoria não depende apenas de uma formulação não paramétrica. Se discordam, o Wilcoxon é mais robusto a caudas pesadas nos resíduos temporais do EEG.

## Variáveis Utilizadas

- `deltas`
- `mean_delta_logloss`
- `n_obs`

## Resultado Produzido

- `testes_pareados_ganho.csv`
- `multiclass_temporal_gain_tests.csv`
- `comparacoes_multiclasse.csv`
- Colunas: `TtestStatistic`, `Ttest_p` ou `Ttest_p` agregado

# Teste de Permutação de Sinais sobre Delta LogLoss

## Objetivo

Avaliar se a média do ganho pareado poderia surgir apenas por simetria aleatória dos sinais das diferenças. É uma alternativa não paramétrica ao teste t.

## Localização

- Arquivo: `src/core/prediction/statistical_tests.py`
- Funções: `sign_permutation_pvalue`, `paired_gain_tests`
- Linhas aproximadas: 348-390 e 463-472

## Trecho de Código

```python
observed = float(np.mean(deltas))
signs = rng.choice([-1.0, 1.0], size=(batch_size, len(deltas)))
permuted_means = np.mean(signs * deltas, axis=1)
exceed += int(np.sum(permuted_means >= observed))
return float((exceed + 1) / (total + 1))
```

## Explicação Linha a Linha

- `observed`: ganho médio observado.
- `signs`: gera sinais aleatórios \(-1\) ou \(+1\) para cada diferença.
- `signs * deltas`: simula a distribuição nula de diferenças simétricas em torno de zero.
- `permuted_means`: médias simuladas.
- `exceed`: conta permutações tão ou mais favoráveis que a observada.
- `(exceed + 1)/(total + 1)`: valor-p empírico com correção de Monte Carlo.

## Hipóteses Testadas

- \(H_0\): os sinais dos ganhos são permutáveis; não há direção sistemática de melhora.
- \(H_1\): os ganhos tendem a ser positivos.

## Estatística do Teste

Média dos deltas de LogLoss, \(\bar d\).

## Valor-p

Proporção de médias permutadas maiores ou iguais à média observada, com suavização \(+1\).

## Interpretação na Pesquisa

Mostra se a melhora dos modelos com EEG/MRF é robusta sem assumir normalidade. O procedimento é particularmente útil porque as perdas por instante no EEG podem ter outliers e dependência local.

## Variáveis Utilizadas

- `deltas`
- `config.n_permutations`
- `PERMUTATION_BATCH_SIZE`
- `rng`

## Resultado Produzido

- `testes_pareados_ganho.csv`
- Coluna `Permutation_p`

# Teste de Permutação em Blocos de Y para LogLoss

## Objetivo

Testar se as probabilidades previstas estão alinhadas ao alvo real melhor do que seria esperado se o alvo fosse embaralhado em blocos temporais. O foco é significância preditiva absoluta por LogLoss.

## Localização

- Arquivo: `src/core/prediction/statistical_tests.py`
- Função: `permutation_pvalues_binary`
- Linhas aproximadas: 197-266
- Chamadas: `src/core/prediction/pipeline.py`, linhas 2373-2395

## Trecho de Código

```python
observed_logloss = binary_logloss_from_probs(y_true, probs, prob_clip_eps)
for idx_batch in iter_block_permutation_index_batches(
    n=len(y_true),
    block_size=block_size,
    n_permutations=n_permutations,
    rng=rng,
    batch_size=PERMUTATION_BATCH_SIZE,
):
    batch_y = y_true[idx_batch]
    null_logloss[cursor:cursor + batch_size] = batch_binary_logloss_from_log_probs(
        batch_y,
        log_probs_1,
        log_probs_0,
    )
p_value = float((np.sum(null_logloss <= observed_logloss) + 1) / (len(null_logloss) + 1))
```

## Explicação Linha a Linha

- `observed_logloss`: LogLoss real do modelo.
- `iter_block_permutation_index_batches`: gera permutações do alvo preservando blocos contíguos.
- `batch_y = y_true[idx_batch]`: aplica cada permutação ao vetor resposta.
- `batch_binary_logloss_from_log_probs`: calcula LogLoss para cada permutação.
- `null_logloss <= observed_logloss`: conta cenários nulos com LogLoss tão bom quanto o real.

## Hipóteses Testadas

- \(H_0\): o alinhamento entre \(Y_t\) e as probabilidades previstas não importa; o LogLoss observado é compatível com Y permutado em blocos.
- \(H_1\): o LogLoss observado é menor que o esperado sob a permutação em blocos.

## Estatística do Teste

LogLoss médio observado.

## Valor-p

Valor-p empírico:
\[
p = \frac{\#\{\mathrm{LL}_{null} \le \mathrm{LL}_{obs}\}+1}{B+1}
\]

## Interpretação na Pesquisa

Preservar blocos evita destruir completamente a autocorrelação do EEG/alvo. Assim, quando o valor-p é pequeno, o modelo tem capacidade preditiva além da estrutura temporal local esperada por acaso.

## Variáveis Utilizadas

- `y_true`
- `probs`
- `n_permutations`
- `block_size`
- `prob_clip_eps`
- `null_logloss`

## Resultado Produzido

- `results/Prediction_Tests/testes_hipotese.csv`
- Colunas: `TestType = YPermutation_LogLoss`, `StatisticName = LogLoss`, `StatisticValue`, `p_value`, `Conclusion`

# Teste de Permutação em Blocos para Delta LogLoss

## Objetivo

Comparar um modelo com um baseline e testar se o ganho em LogLoss é maior que o ganho esperado quando o alvo é permutado em blocos.

## Localização

- Arquivo: `src/core/prediction/statistical_tests.py`
- Função: `delta_logloss_permutation_test`
- Linhas aproximadas: 269-345
- Chamadas: `src/core/prediction/pipeline.py`, linhas 2351-2371 e 2425-2445

## Trecho de Código

```python
ll_model = binary_logloss_from_probs(y_true, p_model, prob_clip_eps)
ll_reference = binary_logloss_from_probs(y_true, p_reference, prob_clip_eps)
delta_observed = ll_reference - ll_model

y_perm = y_true[idx_batch]
ll_model_perm = batch_binary_logloss_from_log_probs(y_perm, model_log_1, model_log_0)
ll_reference_perm = batch_binary_logloss_from_log_probs(y_perm, ref_log_1, ref_log_0)
null_delta[cursor:cursor + batch_size] = ll_reference_perm - ll_model_perm

p_value = float((np.sum(null_delta >= delta_observed) + 1) / (len(null_delta) + 1))
```

## Explicação Linha a Linha

- `ll_model`: LogLoss do modelo proposto.
- `ll_reference`: LogLoss do baseline.
- `delta_observed`: ganho positivo indica melhora do modelo.
- `y_perm`: alvo permutado por blocos.
- `ll_model_perm` e `ll_reference_perm`: perdas sob a distribuição nula.
- `null_delta`: ganho nulo.
- `null_delta >= delta_observed`: cauda superior; testa se ganhos tão grandes ocorreriam ao acaso.

## Hipóteses Testadas

- \(H_0\): o ganho do modelo frente ao baseline é compatível com permutações temporais do alvo.
- \(H_1\): o ganho observado é maior que o esperado sob \(H_0\).

## Estatística do Teste

\[
\Delta LL = LL_{ref} - LL_{model}
\]

## Valor-p

Proporção de \(\Delta LL\) nulos maiores ou iguais ao observado, com correção \(+1\).

## Interpretação na Pesquisa

Usado para demonstrar que EEG/vizinhanças MRF acrescentam informação preditiva real sobre o baseline `Baseline_Mean` ou `Temporal_Ylag1`, e não apenas exploram composição de classes ou autocorrelação residual.

## Variáveis Utilizadas

- `p_model`
- `p_reference`
- `y_true`
- `config.n_permutations`
- `config.block_size`

## Resultado Produzido

- `testes_hipotese.csv`
- Colunas: `TestType = YPermutation_DeltaLogLoss`, `StatisticName = DeltaLogLoss`, `p_value`

# Teste de Permutação de X com Retreinamento

## Objetivo

Testar se a informação dos preditores EEG é essencial para o desempenho. O teste destrói o alinhamento temporal/espacial de X em blocos, retreina o modelo e compara o LogLoss observado contra a distribuição nula retreinada.

## Localização

- Arquivo: `src/core/prediction/statistical_tests.py`
- Função: `x_permutation_retrain_logloss_test`
- Linhas aproximadas: 689-825
- Chamadas: `src/core/prediction/pipeline.py`, linhas 2323-2345 e 2397-2419

## Trecho de Código

```python
observed_logloss = binary_logloss_from_probs(
    target_data.y_test[evaluation_mask],
    observed_probs[evaluation_mask],
    config.prob_clip_eps,
)

train_idx = permute_indices_from_groups(train_blocks, rng)
test_idx = permute_indices_from_groups(test_blocks, rng)
X_train_eeg_perm = target_data.X_train_eeg[train_idx]
X_test_eeg_perm = target_data.X_test_eeg[test_idx]

permuted_probs = predict_model_from_arrays(...)
null_logloss[i] = binary_logloss_from_probs(
    target_data.y_test[evaluation_mask],
    permuted_probs[evaluation_mask],
    config.prob_clip_eps,
)
p_value = float((np.sum(null_logloss <= observed_logloss) + 1) / (len(null_logloss) + 1))
```

## Explicação Linha a Linha

- `observed_logloss`: desempenho real do modelo.
- `train_idx` e `test_idx`: índices permutados em blocos para treino e teste.
- `X_train_eeg_perm`, `X_test_eeg_perm`: EEG desalinhado por blocos.
- `predict_model_from_arrays`: retreina/recalcula probabilidades sob X nulo.
- `null_logloss`: distribuição de LogLoss após destruição do sinal EEG.
- `null_logloss <= observed_logloss`: mede se o LogLoss real é excepcionalmente baixo.

## Hipóteses Testadas

- \(H_0\): os preditores EEG não carregam associação preditiva específica; o desempenho é compatível com X permutado.
- \(H_1\): o alinhamento real dos preditores EEG reduz LogLoss.

## Estatística do Teste

LogLoss observado após treino real.

## Valor-p

Valor-p empírico por retreinamento:
\[
p = \frac{\#\{\mathrm{LL}_{Xperm} \le \mathrm{LL}_{obs}\}+1}{B+1}
\]

## Interpretação na Pesquisa

É um teste forte para defender que o ganho não vem só do alvo temporal, mas do sinal EEG e da estrutura espacial. Para modelos temporais+EEG, o código mantém o lag do alvo fixo e permuta apenas a parte EEG, separando memória temporal de informação neurofisiológica.

## Variáveis Utilizadas

- `target_data.X_train_eeg`
- `target_data.X_test_eeg`
- `target_data.lag_train`, `target_data.lag_test`
- `model_name`
- `observed_probs`
- `config.block_size`
- `config.n_permutations`

## Resultado Produzido

- `testes_hipotese.csv`
- `tempos_execucao.csv`
- Colunas: `TestType = XPermutation_LogLoss`, `ReferenceModel = XPermutationNull` ou `XPermutationNull_YlagFixed`

# Wilcoxon Empírico com Moving Block Bootstrap

## Objetivo

Comparar probabilidades da classe verdadeira entre modelo reduzido aos vizinhos MRF e modelo full brain, corrigindo a dependência temporal por bootstrap em blocos.

## Localização

- Arquivo: `src/core/validation/stability.py`
- Funções: `signed_rank_statistic`, `empirical_wilcoxon_pvalue`, `run_single_target`
- Linhas aproximadas: 499-531 e 710-717

## Trecho de Código

```python
centered = diff - float(np.median(diff))
obs = signed_rank_statistic(diff)
nulls.append(
    signed_rank_statistic(centered[moving_block_bootstrap_indices(len(centered), block_size, rng)])
)
return obs, null_arr, float((np.sum(np.abs(null_arr) >= abs(obs)) + 1) / (len(null_arr) + 1))
```

## Explicação Linha a Linha

- `diff`: diferença ponto a ponto da probabilidade atribuída à classe real.
- `centered`: centraliza pela mediana para representar \(H_0\).
- `obs`: estatística signed-rank observada.
- `moving_block_bootstrap_indices`: reamostra blocos contíguos.
- `null_arr`: distribuição nula empírica da estatística.
- `abs(null_arr) >= abs(obs)`: teste bicaudal.

## Hipóteses Testadas

Seja \(d_i = p_{neighbors}(y_i) - p_{full}(y_i)\).

- \(H_0\): não há deslocamento sistemático entre as probabilidades da classe verdadeira.
- \(H_1\): há diferença sistemática entre modelo de vizinhos e modelo completo.

## Estatística do Teste

Signed-rank empírico:
\[
W_s = \sum_i \mathrm{sign}(d_i)\,\mathrm{rank}(|d_i|)
\]

## Valor-p

Proporção bicaudal da distribuição bootstrap em blocos com \(|W_s^\*| \ge |W_s|\).

## Interpretação na Pesquisa

Avalia se a vizinhança Markoviana preserva a probabilidade da classe verdadeira em relação ao full brain. Como EEG é autocorrelacionado, o uso de blocos reduz falso positivo por pseudo-replicação temporal.

## Variáveis Utilizadas

- `pointwise_true_class_prob(y_te, probs_n)`
- `pointwise_true_class_prob(y_te, probs_f)`
- `block_size`
- `N_WILCOXON_BOOTSTRAPS = 5000`

## Resultado Produzido

- `results/Stability_Tests/tables/resumo_geral.csv`
- `results/Stability_Tests/bootstrap/*__wilc_emp.csv`
- Colunas: `wilcoxon_prob_emp_stat`, `wilcoxon_prob_emp_pvalue`

# Wilcoxon Clássico na Suficiência de Vizinhança

## Objetivo

Testar diferenças de LogLoss ponto a ponto entre modelo full e modelo de vizinhos, após agregar em médias de blocos temporais.

## Localização

- Arquivo: `src/core/validation/sufficiency.py`
- Função: `executar_experimento_suficiencia`
- Linhas aproximadas: 242-257

## Trecho de Código

```python
delta_pw = ll_viz_pw - ll_full_pw
num_blocos = max(1, len(delta_pw) // block_size)
blocos_delta = np.array_split(delta_pw, num_blocos)
medias_blocos = [np.mean(b) for b in blocos_delta]

if len(medias_blocos) >= MIN_AMOSTRAS_WILCOXON:
    stat, p_wilcoxon = wilcoxon(medias_blocos)
else:
    p_wilcoxon = np.nan
```

## Explicação Linha a Linha

- `delta_pw`: diferença de perda; positivo indica que vizinhos tiveram LogLoss maior que full.
- `num_blocos`: número de blocos com base no tamanho estimado.
- `medias_blocos`: reduz autocorrelação usando médias por bloco.
- `MIN_AMOSTRAS_WILCOXON = 10`: mínimo de blocos para rodar o teste.
- `wilcoxon(medias_blocos)`: teste bicaudal contra mediana zero.

## Hipóteses Testadas

- \(H_0: \mathrm{mediana}(\Delta LL_{bloco}) = 0\)
- \(H_1: \mathrm{mediana}(\Delta LL_{bloco}) \ne 0\)

## Estatística do Teste

W de Wilcoxon sobre médias de blocos.

## Valor-p

Calculado por `scipy.stats.wilcoxon`.

## Interpretação na Pesquisa

Verifica se reduzir o cérebro inteiro para os vizinhos MRF altera significativamente a perda preditiva. Se não significativo e a diferença for pequena, dá suporte à suficiência da vizinhança.

## Variáveis Utilizadas

- `ll_full_pw`
- `ll_viz_pw`
- `delta_pw`
- `block_size`
- `MIN_AMOSTRAS_WILCOXON = 10`

## Resultado Produzido

- `MODELO11-suf-*/resumo_resultados.csv`
- `MODELO11-suf-todos/resumo_resultados_todos.csv`
- Coluna: `wilcoxon_p`

# Wilcoxon Agregado no RMarkdown de Estabilidade

## Objetivo

Testar, no nível agregado por tarefa, se os deltas de métricas entre neighbors e full diferem de zero.

## Localização

- Arquivo: `src/core/reporting/ANALISE_ESTABILIDADE.Rmd`
- Trecho: "Analise de Equivalencia Preditiva"
- Linhas aproximadas: 180-194

## Trecho de Código

```r
wilcox_resumo <- dados_pred_eval %>%
  group_by(task_group) %>%
  summarise(
    delta_log_loss = wilcox.test(delta_log_loss, mu = 0)$p.value,
    delta_acc = wilcox.test(delta_acc, mu = 0)$p.value,
    delta_brier = wilcox.test(delta_brier, mu = 0)$p.value,
    .groups = "drop"
  )
```

## Explicação Linha a Linha

- `group_by(task_group)`: separa resultados binários e ternários.
- `wilcox.test(delta_log_loss, mu = 0)`: testa mediana do delta de LogLoss contra zero.
- `wilcox.test(delta_acc, mu = 0)`: testa mediana do delta de Accuracy contra zero.
- `wilcox.test(delta_brier, mu = 0)`: testa mediana do delta de Brier contra zero.

## Hipóteses Testadas

Para cada métrica \(m\):

- \(H_0: \mathrm{mediana}(\Delta m)=0\)
- \(H_1: \mathrm{mediana}(\Delta m)\ne 0\)

## Estatística do Teste

W de Wilcoxon signed-rank em R.

## Valor-p

Retornado por `wilcox.test(... )$p.value`.

## Interpretação na Pesquisa

Resume se, atravessando voluntários e alvos, a troca de full brain por vizinhos MRF muda as métricas centrais. É apropriado como leitura de relatório, mas menos granular do que os testes ponto a ponto/por voluntário.

## Variáveis Utilizadas

- `delta_log_loss = logloss_neighbors - logloss_full`
- `delta_acc = accuracy_neighbors - accuracy_full`
- `delta_brier = brier_neighbors - brier_full`
- `task_group`

## Resultado Produzido

- `results/Graphics/analise_estabilidade/<scope>/wilcox_resumo_deltas.csv`

# Wilcoxon Pareado em Scripts R de Permutação Multiclasse

## Objetivo

Comparar métricas reais por voluntário contra métricas sob permutação aleatória do alvo `gk_ch`.

## Localização

- Arquivo: `src/core/prediction/pvalue_gk_ch.R`
- Função/trecho: "TESTE GLOBAL (WILCOXON)"
- Linhas aproximadas: 193-215
- Arquivo: `src/core/prediction/pvalue_gk_ch2.R`
- Função/trecho: "Testes Estatísticos (Wilcoxon Pareado)"
- Linhas aproximadas: 103-113

## Trecho de Código

```r
wilcox.test(
  LogLoss,
  Null_LogLoss,
  paired = TRUE,
  alternative = "less"
)$p.value
```

```r
p_value = wilcox.test(
  Real,
  Acaso,
  paired = TRUE,
  alternative = if_else(unique(Metrica) %in% c("mn_log_loss", "brier_class"), "less", "greater")
)$p.value
```

## Explicação Linha a Linha

- `Real`: métrica no modelo real.
- `Acaso` ou `Null_LogLoss`: métrica média após permutar `y_true`.
- `paired = TRUE`: cada voluntário contribui com par real/acaso.
- `alternative = "less"` para LogLoss/Brier: menor é melhor.
- `alternative = "greater"` para AUC/F1/Balanced Accuracy: maior é melhor.

## Hipóteses Testadas

- Para LogLoss/Brier: \(H_0: Real \ge Acaso\), \(H_1: Real < Acaso\).
- Para AUC/F1/Balanced Accuracy: \(H_0: Real \le Acaso\), \(H_1: Real > Acaso\).

## Estatística do Teste

W de Wilcoxon pareado.

## Valor-p

Retornado por `wilcox.test`.

## Interpretação na Pesquisa

Mostra se os classificadores multiclasse de direção (`gk_ch`) superam o acaso por voluntário, usando a distribuição nula criada por permutação da classe verdadeira.

## Variáveis Utilizadas

- `ID`
- `Model`
- `Accuracy`, `Macro_F1`, `LogLoss`, `Brier`
- `bal_accuracy`, `roc_auc`, `f_meas`, `mn_log_loss`, `brier_class`
- `B_perm = 100/1000` em `pvalue_gk_ch.R`; `B_perm = 200/5000` em `pvalue_gk_ch2.R`

## Resultado Produzido

- `resultados_individuais.csv`
- `ranking_modelos.csv`
- `wilcoxon_global.csv`
- `res_COMPLETO_OvR_Logistic_Union.csv`

# Teste de Friedman

## Objetivo

Comparar múltiplos modelos avaliados nos mesmos voluntários, sem assumir normalidade. É uma alternativa não paramétrica à ANOVA de medidas repetidas.

## Localização

- Arquivo: `src/core/prediction/pvalue_gk_ch.R`
- Trecho: "TESTE DE FRIEDMAN"
- Linhas aproximadas: 218-240

## Trecho de Código

```r
fried_acc <- df_final %>%
  friedman_test(Accuracy ~ Model | ID)

fried_f1 <- df_final %>%
  friedman_test(Macro_F1 ~ Model | ID)

fried_ll <- df_final %>%
  friedman_test(LogLoss ~ Model | ID)

fried_br <- df_final %>%
  friedman_test(Brier ~ Model | ID)
```

## Explicação Linha a Linha

- `Accuracy ~ Model | ID`: compara modelos controlando o bloco/sujeito `ID`.
- `Macro_F1`, `LogLoss`, `Brier`: repete a comparação para cada métrica.
- `friedman_test`: função de `rstatix`.

## Hipóteses Testadas

- \(H_0\): todos os modelos têm a mesma distribuição de ranks para a métrica.
- \(H_1\): pelo menos um modelo difere nos ranks.

## Estatística do Teste

Estatística de Friedman, aproximada por \(\chi^2\) com \(k-1\) graus de liberdade.

## Valor-p

Calculado por `rstatix::friedman_test`.

## Interpretação na Pesquisa

Serve para justificar se há diferença global entre famílias de modelos multiclasse (`DirectionalLogistic`, `MultinomialLR_Union`, `OvO_Logistic_Union`, `EmpiricalMRF_Union`, `OvR_Logistic_Union`) em `gk_ch`, antes de escolher/rankear o melhor modelo.

## Variáveis Utilizadas

- `df_final`
- `ID`
- `Model`
- `Accuracy`, `Macro_F1`, `LogLoss`, `Brier`

## Resultado Produzido

- `ranking_friedman.csv`
- Impressão no console dos objetos `fried_acc`, `fried_f1`, `fried_ll`, `fried_br`

# Teste de McNemar

## Objetivo

Comparar acertos/erros pareados entre modelo full brain e modelo neighbors. O teste verifica se a proporção de discordâncias favorece um dos modelos.

## Localização

- Arquivo: `src/core/reporting/ANALISE_ESTABILIDADE.Rmd`
- Função: `rodar_mcnemar_seguro`
- Linhas aproximadas: 241-343

## Trecho de Código

```r
full_correct <- factor(df$pred_full == df$y_true, levels = c(FALSE, TRUE))
neighbors_correct <- factor(df$pred_neighbors == df$y_true, levels = c(FALSE, TRUE))
tab <- table(neighbors_correct, full_correct)

teste <- tryCatch(mcnemar.test(tab), error = function(e) NULL)

n_full_melhor <- unname(tab["FALSE", "TRUE"])
n_neighbors_melhor <- unname(tab["TRUE", "FALSE"])
```

## Explicação Linha a Linha

- `full_correct`: indica se o modelo full acertou cada observação.
- `neighbors_correct`: indica se o modelo de vizinhos acertou cada observação.
- `table(...)`: cria matriz 2x2 de acerto/erro pareado.
- `mcnemar.test(tab)`: testa assimetria nas discordâncias.
- `n_full_melhor`: casos em que full acertou e neighbors errou.
- `n_neighbors_melhor`: casos em que neighbors acertou e full errou.

## Hipóteses Testadas

- \(H_0: b = c\), onde \(b\) e \(c\) são as discordâncias dos dois sentidos.
- \(H_1: b \ne c\).

## Estatística do Teste

Estatística \(\chi^2\) de McNemar sobre pares discordantes.

## Valor-p

Retornado por `mcnemar.test`.

## Interpretação na Pesquisa

Complementa métricas probabilísticas com uma pergunta de classificação dura: a redução para vizinhos Markovianos muda a taxa de acerto em observações específicas? Para `gk_ch`, o código testa apenas acerto global, não separa qual classe foi confundida.

## Variáveis Utilizadas

- `y_true`
- `pred_full`
- `pred_neighbors`
- `target`
- `vol_id`

## Resultado Produzido

- `resultado_mcnemar.csv`
- `mcnemar_vencedor_resumo.csv`
- `mcnemar_significativo_resumo.csv`
- `mcnemar_delta_acc.png`

# Teste de Equivalência TOST

## Objetivo

Testar se as diferenças entre neighbors e full são pequenas o suficiente para serem consideradas equivalentes dentro de uma margem prática.

## Localização

- Arquivo: `src/core/reporting/ANALISE_ESTABILIDADE.Rmd`
- Função: `tost_por_grupo`
- Linhas aproximadas: 346-381

## Trecho de Código

```r
TOSTER::TOSTone.raw(
  m = mean(values, na.rm = TRUE),
  mu = 0,
  sd = sd(values, na.rm = TRUE),
  n = sum(!is.na(values)),
  low_eqbound = -0.02,
  high_eqbound = 0.02
)
```

## Explicação Linha a Linha

- `m`: média observada do delta.
- `mu = 0`: diferença nula central.
- `sd`: desvio padrão dos deltas.
- `n`: número de deltas válidos.
- `low_eqbound = -0.02`, `high_eqbound = 0.02`: margem de equivalência de ±0,02.

## Hipóteses Testadas

TOST combina dois testes unilaterais:

- \(H_{01}: \Delta \le -0.02\) contra \(H_{11}: \Delta > -0.02\)
- \(H_{02}: \Delta \ge 0.02\) contra \(H_{12}: \Delta < 0.02\)

Equivalência é aceita se ambos os valores-p forem menores que \(\alpha\).

## Estatística do Teste

Duas estatísticas t unilaterais.

## Valor-p

Retornado por `TOSTER::TOSTone.raw` em `TOST_p1` e `TOST_p2`; o relatório também salva `NHST_p.value`.

## Interpretação na Pesquisa

Importante para defender suficiência: não basta "não rejeitar diferença"; o TOST testa positivamente se neighbors e full são equivalentes em `delta_acc` e `delta_brier` dentro de margem prática.

## Variáveis Utilizadas

- `delta_acc`
- `delta_brier`
- `task_group`
- Margens: `[-0.02, 0.02]`

## Resultado Produzido

- `tost_resumo.csv`
- Colunas: `p_value_tost_low`, `p_value_tost_high`, `p_value_nhst`

# Likelihood Ratio Bootstrap MBB/CBB

## Objetivo

Comparar evidência log-verossímil entre modelo full e modelo neighbors usando uma estatística de razão de verossimilhanças, com distribuição nula obtida por bootstrap em blocos.

## Localização

- Arquivo: `src/core/validation/stability.py`
- Funções: `lr_bootstrap_test`, `run_single_target`
- Linhas aproximadas: 534-542 e 719-725

## Trecho de Código

```python
c = llr_t - float(np.mean(llr_t))
obs = float(2.0 * np.sum(-llr_t))
sampler = moving_block_bootstrap_indices if mode == "mbb" else circular_block_bootstrap_indices
nulls = [abs(float(2.0 * np.sum(-c[sampler(len(c), block_size, rng)]))) for _ in range(n_boot)]
return obs, null_arr, float((np.sum(null_arr >= abs(obs)) + 1) / (len(null_arr) + 1))
```

## Explicação Linha a Linha

- `llr_t = logp_neighbors - logp_full`: diferença de log-probabilidade no ponto.
- `c`: centraliza a série para formar nulo.
- `obs`: estatística LR assinada transformada.
- `sampler`: escolhe Moving Block Bootstrap (`mbb`) ou Circular Block Bootstrap (`cbb`).
- `nulls`: estatísticas reamostradas.
- `null_arr >= abs(obs)`: cauda empírica.

## Hipóteses Testadas

- \(H_0\): a razão de verossimilhanças média entre full e neighbors é compatível com zero.
- \(H_1\): há diferença log-verossímil sistemática.

## Estatística do Teste

\[
LR = 2\sum_i(\log p_{full,i} - \log p_{neighbors,i})
\]

## Valor-p

Proporção de estatísticas bootstrap maiores ou iguais à observada em módulo.

## Interpretação na Pesquisa

Mede se o modelo full possui vantagem log-verossímil significativa sobre a vizinhança MRF, respeitando dependência serial. MBB preserva blocos lineares; CBB permite blocos que circulam no fim da série.

## Variáveis Utilizadas

- `llr_t`
- `block_size`
- `N_LR_BOOTSTRAPS = 5000`
- `mode = "mbb"` ou `"cbb"`

## Resultado Produzido

- `resumo_geral.csv`
- Colunas: `lr_mbb_stat`, `lr_mbb_pvalue`, `lr_cbb_stat`, `lr_cbb_pvalue`

# Teste Diebold-Mariano com Variância HAC

## Objetivo

Testar se dois modelos têm a mesma capacidade preditiva média em termos de perda, corrigindo autocorrelação e heterocedasticidade da série de diferenças por variância HAC.

## Localização

- Arquivo: `src/core/validation/stability.py`
- Funções: `diebold_mariano_test`, `run_single_target`
- Linhas aproximadas: 545-559 e 727-729

## Trecho de Código

```python
d_bar = float(np.mean(d))
d_center = d - d_bar
gamma = lambda k: float(np.dot(d_center[k:], d_center[:t - k]) / t)

s_hat = gamma(0) + sum(2.0 * (1.0 - (k / (hac_lag + 1))) * gamma(k) for k in range(1, hac_lag + 1))
stat = d_bar / np.sqrt(s_hat / t)
return float(stat), float(2.0 * (1.0 - norm.cdf(abs(stat))))
```

## Explicação Linha a Linha

- `d`: série de diferença de perdas `loss_neighbors - loss_full`.
- `d_bar`: diferença média de perda.
- `gamma(k)`: autocovariância amostral no lag `k`.
- `s_hat`: variância HAC com pesos de Bartlett.
- `stat`: estatística DM padronizada.
- `norm.cdf`: p-valor bicaudal pela normal padrão.

## Hipóteses Testadas

- \(H_0: \mathbb{E}[d_t] = 0\), mesma acurácia preditiva média.
- \(H_1: \mathbb{E}[d_t] \ne 0\).

## Estatística do Teste

\[
DM = \frac{\bar d}{\sqrt{\hat S/T}}
\]

## Valor-p

Bicaudal:
\[
p = 2(1-\Phi(|DM|))
\]

## Interpretação na Pesquisa

Avalia se o modelo MRF reduzido e o full brain têm desempenho preditivo estatisticamente distinguível em séries EEG autocorrelacionadas. Se `dm_pvalue >= 0.05`, não há evidência de diferença média de perda; se também houver TOST favorável, a suficiência fica mais forte.

## Variáveis Utilizadas

- `loss_diff = loss_neighbors - loss_full`
- `hac_lag = min(block_size - 1, len(loss_diff) - 2)`
- `DM_MAX_LAG` existe como configuração, mas a chamada usa o mínimo derivado do bloco.

## Resultado Produzido

- `resumo_geral.csv`
- `dm_significancia_resumo.csv`
- Colunas: `dm_stat`, `dm_pvalue`, `dm_hac_lag`

# FBST Aproximado

## Objetivo

Avaliar evidência a favor da hipótese de que os coeficientes dos eletrodos excluídos pela vizinhança MRF são zero. É usado como teste bayesiano/aproximado de suficiência estrutural.

## Localização

- Arquivo: `src/core/validation/stability.py`
- Funções: `binary_fbst_evalue_favor_h0`, `multiclass_fbst_evalue_favor_h0`, `run_single_target`
- Linhas aproximadas: 603-643 e 731-733

## Trecho de Código

```python
extras = [n for n in full_feats if n not in set(neigh_feats)]
sc, mod = fit_logistic_model(x_tr_full, y_train)
x_std = sc.transform(x_tr_full)
x_des = design_with_intercept(x_std)
probs = clip_probabilities(mod.predict_proba(x_std))[:, 1]

fisher = x_des.T @ (x_des * (probs * (1.0 - probs))[:, None])
fisher[1:, 1:] += np.eye(fisher.shape[0] - 1) / LOGISTIC_C
cov = np.linalg.pinv(fisher)

mu, sigma = coef[ext_idx], cov[np.ix_(ext_idx, ext_idx)]
return float(1.0 - chi2.cdf(float(mu.T @ np.linalg.pinv(sigma) @ mu), df=len(ext_idx)))
```

## Explicação Linha a Linha

- `extras`: eletrodos presentes no full e ausentes nos vizinhos.
- `fit_logistic_model`: ajusta regressão logística full.
- `x_des`: matriz de desenho com intercepto.
- `fisher`: informação de Fisher aproximada.
- `cov`: covariância aproximada dos coeficientes.
- `mu`, `sigma`: média e covariância dos coeficientes extras.
- `chi2.cdf`: transforma a distância quadrática em e-value favorável a \(H_0\).

## Hipóteses Testadas

- \(H_0\): \(\beta_{extras}=0\), eletrodos excluídos não acrescentam informação.
- \(H_1\): pelo menos um coeficiente extra difere de zero.

## Estatística do Teste

Distância quadrática tipo Wald:
\[
Q = \mu^\top \Sigma^{-1}\mu
\]

## Valor-p

O código não salva `p_value`, mas um `e_value_favor_h0` aproximado:
\[
e = 1 - F_{\chi^2_{df}}(Q)
\]

## Interpretação na Pesquisa

Se o e-value favorável a \(H_0\) é alto, há suporte para dizer que os eletrodos fora da vizinhança MRF não são necessários no modelo logístico. Para `gk_ch`, o código aplica estratégia One-vs-Rest e agrega classes.

## Variáveis Utilizadas

- `x_tr_full`
- `y_train`
- `full_feats`
- `neigh_feats`
- `LOGISTIC_C = 1.0`

## Resultado Produzido

- `resumo_geral.csv`
- Coluna: `fbst_e_value_favor_h0`

# Teste de Permutação de Otimalidade da Vizinhança

## Objetivo

Testar se a vizinhança escolhida pelo MRF é melhor que subconjuntos aleatórios de eletrodos do mesmo tamanho.

## Localização

- Arquivo: `src/core/validation/stability.py`
- Funções: `test_neighborhood_optimality`, `run_single_target`
- Linhas aproximadas: 572-591 e 744-749

## Trecho de Código

```python
for rep in range(N_OPTIMALITY_PERMUTATIONS):
    cols = [eeg_cols[i] for i in np.sort(rng.choice(len(eeg_cols), size=k, replace=False))]
    feats = ([lag_col] if lag_col else []) + cols
    sc, mod = fit_logistic_model(treino[feats].to_numpy(dtype=float), y_train)
    probs = predict_probabilities(sc, mod, teste[feats].to_numpy(dtype=float))
    nulls[rep] = float(log_loss(y_test, probs))

return float((np.sum(nulls <= obs_logloss) + 1) / (len(nulls) + 1)), nulls, sampled
```

## Explicação Linha a Linha

- Sorteia `k` eletrodos aleatórios sem reposição.
- Ajusta regressão logística com esse subconjunto.
- Mede `log_loss` no teste.
- Compara a perda nula aleatória com o LogLoss da vizinhança observada.

## Hipóteses Testadas

- \(H_0\): uma vizinhança aleatória de mesmo tamanho pode ter LogLoss tão baixo quanto a vizinhança MRF.
- \(H_1\): a vizinhança MRF tem LogLoss menor que o esperado para subconjuntos aleatórios.

## Estatística do Teste

LogLoss observado da vizinhança MRF.

## Valor-p

\[
p = \frac{\#\{\mathrm{LL}_{random} \le \mathrm{LL}_{MRF}\}+1}{B+1}
\]

## Interpretação na Pesquisa

É um sanity check direto da seleção estrutural: a vizinhança Markoviana não deve apenas ser pequena, deve superar escolhas aleatórias de eletrodos.

## Variáveis Utilizadas

- `treino`, `teste`
- `eeg_cols`
- `k = len(neighbors)`
- `obs_logloss = met_n["logloss"]`
- `N_OPTIMALITY_PERMUTATIONS = 5000`

## Resultado Produzido

- `resumo_geral.csv`
- `bootstrap/*__opt_perm.csv`
- Colunas: `p_optimality_permutation`, `optimality_null_loss_mean`, `optimality_null_loss_std`

# Testes ADF, KPSS e CUSUM

## Objetivo

Avaliar estacionariedade e quebras estruturais nas séries temporais dos alvos binários e do EEG médio.

## Localização

- Arquivo: `src/core/validation/autocorrelation.py`
- Função: `testar_estacionariedade`
- Linhas aproximadas: 162-233
- ADF móvel: `calcular_adf_movel`, linhas 258-282

## Trecho de Código

```python
adf_stat, adf_pvalue, _, _, adf_crit, _ = adfuller(serie, autolag="AIC")
kpss_stat, kpss_pvalue, _, kpss_crit = kpss(serie, regression="c", nlags="auto")

x = add_constant(np.arange(len(serie), dtype=float))
ajuste = OLS(serie, x).fit()
cusum_stat, cusum_pvalue, crit_vals = breaks_cusumolsresid(ajuste.resid, ddof=ajuste.df_model)
```

## Explicação Linha a Linha

- `adfuller(..., autolag="AIC")`: aplica ADF escolhendo defasagem por AIC.
- `kpss(..., regression="c", nlags="auto")`: aplica KPSS com constante e lags automáticos.
- `OLS(serie, x).fit()`: ajusta tendência linear para obter resíduos.
- `breaks_cusumolsresid`: testa instabilidade/quebra nos resíduos.

## Hipóteses Testadas

ADF:
- \(H_0\): série tem raiz unitária.
- \(H_1\): série é estacionária.

KPSS:
- \(H_0\): série é estacionária em torno de constante.
- \(H_1\): série não é estacionária.

CUSUM:
- \(H_0\): parâmetros/resíduos são estáveis.
- \(H_1\): há quebra/instabilidade estrutural.

## Estatística do Teste

- ADF: estatística Dickey-Fuller aumentada.
- KPSS: estatística LM KPSS.
- CUSUM: estatística de supremo/acúmulo dos resíduos.

## Valor-p

Retornado por `statsmodels` em `adf_pvalue`, `kpss_pvalue`, `cusum_pvalue`.

## Interpretação na Pesquisa

Esses testes dizem se a estrutura temporal dos alvos e sinais exige cuidado especial. Evidência de autocorrelação/não estacionariedade justifica os splits temporais, blocos em permutação/bootstrap e leitura cautelosa de testes iid.

## Variáveis Utilizadas

- `serie`
- `janela_movel = 100`
- `max_lag = 40`
- Alvos binários do projeto e EEG médio

## Resultado Produzido

- `*_testes_estacionariedade.csv`
- `consolidado_testes_estacionariedade.csv`
- `rolling_adf_*.csv`
- `rolling_mean_adf_*.png`

# Regressão Logística como Modelo Preditivo

## Objetivo

Modelar probabilidades condicionais do alvo a partir dos sinais EEG, lags temporais ou vizinhos MRF. Não é usada aqui como teste `glm` de coeficientes; é estimador preditivo para gerar probabilidades submetidas aos testes acima.

## Localização

- Binária: `src/core/prediction/binary_models.py`, `fit_logistic_model`, linhas 315-359
- Multiclasse: `src/core/prediction/multiclass_models.py`, `fit_multiclass_logistic`, linhas 232-275
- OvO/OvR: `src/core/prediction/multiclass_models.py`, linhas 319-455
- Estabilidade: `src/core/validation/stability.py`, `fit_logistic_model`, linhas 311-317
- Suficiência: `src/core/validation/sufficiency.py`, `treinar_e_prever_logistica`, linhas 107-125

## Trecho de Código

```python
base_model = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
    ]
)
if can_use_calibration(y_train, config.calibration_cv, config.min_class_count_for_calibration):
    model = CalibratedClassifierCV(estimator=base_model, method="sigmoid", cv=config.calibration_cv)
else:
    model = base_model
model.fit(np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=int))
```

## Explicação Linha a Linha

- `StandardScaler`: padroniza EEG.
- `LogisticRegression(max_iter=1000)`: ajusta classificador linear probabilístico.
- `CalibratedClassifierCV(..., method="sigmoid", cv=3)`: calibração Platt quando há dados suficientes.
- `model.fit`: estima parâmetros no treino.

## Hipóteses Testadas

Não há teste de hipótese formal implementado para coeficientes. As hipóteses científicas são avaliadas indiretamente pelos testes de desempenho preditivo.

## Estatística do Teste

Não aplicável como teste formal no código.

## Valor-p

Não produzido pela regressão logística em si.

## Interpretação na Pesquisa

Fornece probabilidades para verificar se EEG full, vizinhos MRF, ou união temporal+espacial melhoram predição de decisões. Em multiclasse, o código testa `MultinomialLR`, `OvO_Logistic` e `OvR_Logistic`.

## Variáveis Utilizadas

- `X_train`, `X_test`
- `y_train`
- `calibration_cv = 3`
- `min_class_count_for_calibration = 10`
- `class_weight="balanced"` no ajuste multiclasse

## Resultado Produzido

- Probabilidades em `predicoes_modelos.csv`
- Métricas em `resultados_modelos.csv`
- Entradas para testes inferenciais

# Pseudo-Verossimilhança/Log-Verossimilhança Condicional do MRF

## Objetivo

Estimar e selecionar vizinhanças Markovianas por verossimilhança condicional penalizada. É critério de seleção estrutural, não teste de hipótese clássico.

## Localização

- Arquivo: `src/core/mrf_core.py`
- Funções: `ModeloMRF.log_verossimilhanca`, `SeletorModelos._log_verossimilhanca_condicional_estatica`, `SeletorModelos.selecionar_melhor_modelo_no_treino`
- Linhas aproximadas: 318-323, 386-408 e 549-586
- Chamadas: `src/core/structure_selection/estimate_neighborhoods.py`, linhas 199-226; `analyze_complexity.py`, linhas 325-415

## Trecho de Código

```python
n1 = np.bincount(configuracoes[y == 1], minlength=n_configs).astype(float)
n0 = np.bincount(configuracoes[y == 0], minlength=n_configs).astype(float)
p1 = (n1 + 1.0) / (n + 2.0)
return float(np.sum(n1 * np.log(p1 + EPS) + n0 * np.log(1.0 - p1 + EPS)))
```

```python
penalizacao = self._penalizacao(c0, k, len(treino))
ll = ModeloMRF.log_verossimilhanca(treino, alvo_idx, vizinhos)
score = ll - penalizacao
```

## Explicação Linha a Linha

- `n1`, `n0`: contagens do alvo por configuração binária dos vizinhos.
- `p1`: probabilidade suavizada por Laplace.
- `log(...)`: log-verossimilhança condicional do alvo dado vizinhos.
- `penalizacao`: custo estrutural dependente de `c0`, `2^k` e `log(n)`.
- `score`: critério final maximizado.

## Hipóteses Testadas

Não testa hipótese por valor-p. O método escolhe a estrutura que maximiza:
\[
Score = LL_{treino} - c_0 2^k \log(n_{treino})
\]

## Estatística do Teste

Log-verossimilhança condicional e score penalizado.

## Valor-p

Não produzido.

## Interpretação na Pesquisa

É o coração da seleção de vizinhanças Markovianas: identifica quais eletrodos vizinhos explicam melhor cada alvo comportamental, controlando complexidade para evitar vizinhanças grandes demais.

## Variáveis Utilizadas

- `treino`
- `teste`
- `alvo_idx`
- `vizinhos`
- `c0`
- `k`
- `ALPHA_LAPLACE`

## Resultado Produzido

- `modelos_escolhidos.csv`
- `metricas_finais_maxtrain.csv`
- `metricas_finais_cv_calibrado.csv`
- `screening_eletrodos.csv`

# AIC, BIC e Score Penalizado

## Objetivo

Quantificar trade-off entre ajuste e complexidade da vizinhança MRF.

## Localização

- Arquivo: `src/core/structure_selection/estimate_neighborhoods.py`
- Linhas aproximadas: 222-243
- Arquivo: `src/core/structure_selection/analyze_complexity.py`
- Linhas aproximadas: 238-298 e 380-415
- Arquivo: `src/core/mrf_core.py`
- Penalização: linhas 380-383

## Trecho de Código

```python
n_parametros = 2 ** len(viz_idx)
aic = -2.0 * ll_teste + 2.0 * n_parametros
bic = -2.0 * ll_teste + n_parametros * np.log(len(teste))
```

```python
return float(c0 * (2 ** k) * np.log(max(n_amostras, 2)))
```

## Explicação Linha a Linha

- `n_parametros = 2^k`: uma configuração probabilística por padrão dos vizinhos.
- `AIC`: penaliza por \(2p\).
- `BIC`: penaliza por \(p\log(n)\).
- Penalização MRF: usa `c0` como rigor de complexidade.

## Hipóteses Testadas

Não são testes de hipótese. São critérios de seleção/comparação.

## Estatística do Teste

- AIC
- BIC
- `Score_Penalizado`

## Valor-p

Não há.

## Interpretação na Pesquisa

Esses critérios mostram se aumentar `k` melhora desempenho ou apenas adiciona complexidade. Na defesa, sustentam a escolha de vizinhanças parcimoniosas em EEG.

## Variáveis Utilizadas

- `ll_teste`
- `n_parametros`
- `k`
- `c0`
- `n_treino`, `n_teste`

## Resultado Produzido

- `analise_complexidade_k_detalhada.csv`
- `analise_complexidade_k_resumo.csv`
- `nll_teste_vs_kmax.png`
- `auc_vs_kmax.png`
- `gap_generalizacao_vs_kmax.png`
- `k_escolhido_vs_kmax.png`

# Time Series Split e Validação Cruzada Temporal

## Objetivo

Validar modelos respeitando a ordem temporal dos sinais EEG, evitando vazamento de informação futura.

## Localização

- Arquivo: `src/core/structure_selection/analyze_complexity.py`
- Funções: `construir_splits_temporais`, `avaliar_vizinhanca_em_cv`
- Linhas aproximadas: 159-178 e 238-298
- Arquivo: `src/core/mrf_core.py`
- Funções: `precomputar_log_verossimilhanca_cv`, `avaliar_c0_validacao_cruzada`
- Linhas aproximadas: 458-520 e 588-666
- Pipeline preditivo: `src/core/prediction/pipeline.py`, `split_temporal`, linhas 330-338

## Trecho de Código

```python
splitter = TimeSeriesSplit(
    n_splits=n_splits,
    max_train_size=max_train_size,
    gap=gap,
)
```

```python
for idx_treino, idx_validacao in splitter.split(dados):
    treino_fold = dados[idx_treino]
    validacao_fold = dados[idx_validacao]
    ll_validacao = seletor_modelos._log_verossimilhanca_condicional_estatica(...)
```

## Explicação Linha a Linha

- `n_splits`: número de partições temporais.
- `max_train_size`: limita tamanho máximo do treino.
- `gap`: separa treino e validação para reduzir dependência próxima.
- `splitter.split`: produz folds preservando ordem temporal.
- `ll_validacao`: mede generalização em bloco futuro.

## Hipóteses Testadas

Não há hipótese com valor-p. É procedimento de validação.

## Estatística do Teste

Médias e desvios por fold:
- `LL_CV_MEAN`
- `Score_CV_MEAN`
- `AIC_CV_MEAN`
- `BIC_CV_MEAN`
- `NLL_CV_MEAN`

## Valor-p

Não produzido.

## Interpretação na Pesquisa

Garante que a seleção de estrutura MRF e análise de complexidade sejam avaliadas como tarefa temporal realista. O `gap_cv = 40` reduz contaminação por autocorrelação de curto prazo.

## Variáveis Utilizadas

- `n_splits_cv = 6`
- `max_treino_cv = 450`
- `gap_cv = 40`
- `dados`
- `c0_grid`
- `k_max_grid`

## Resultado Produzido

- `cv_resultados_maxtrain.csv`
- `analise_complexidade_k_detalhada.csv`
- `ll_cv_resumo_por_c0.csv`

# Bootstrap de Resumo e Intervalos de Confiança

## Objetivo

Estimar intervalos de confiança empíricos para a média/mediana da log-likelihood ratio em séries autocorrelacionadas.

## Localização

- Arquivo: `src/core/validation/stability.py`
- Funções: `summary_block_bootstrap`, `run_single_target`
- Linhas aproximadas: 562-569 e 735-739
- Intervalos móveis: `src/core/validation/autocorrelation.py`, `calcular_estatisticas_moveis`, linhas 236-255

## Trecho de Código

```python
boot_df = summary_block_bootstrap(llr_t, blk_sz, N_SUMMARY_BOOTSTRAPS, rng)
summary["llr_mean_ci_low"] = float(boot_df["llr_mean"].quantile(SIGNIFICANCE_LEVEL / 2))
summary["llr_mean_ci_high"] = float(boot_df["llr_mean"].quantile(1 - SIGNIFICANCE_LEVEL / 2))
```

```python
ci_low = rolling_mean - 1.96 * (rolling_std / np.sqrt(n_eff))
ci_high = rolling_mean + 1.96 * (rolling_std / np.sqrt(n_eff))
```

## Explicação Linha a Linha

- `summary_block_bootstrap`: reamostra `llr_t` em blocos.
- `quantile(0.025)` e `quantile(0.975)`: IC 95% empírico.
- `1.96 * SE`: IC normal aproximado para médias móveis.

## Hipóteses Testadas

Não é teste de hipótese direto. Intervalos ajudam a avaliar se zero está dentro da faixa plausível.

## Estatística do Teste

- Média bootstrap de `llr_t`
- Mediana bootstrap de `llr_t`
- IC 95%

## Valor-p

Não produzido no bootstrap de resumo.

## Interpretação na Pesquisa

Mostra a incerteza da diferença log-verossímil entre full e neighbors. Se o IC de `llr_mean` fica próximo de zero, a vizinhança MRF parece reter informação semelhante ao full.

## Variáveis Utilizadas

- `llr_t`
- `block_size`
- `N_SUMMARY_BOOTSTRAPS = 5000`
- `SIGNIFICANCE_LEVEL = 0.05`

## Resultado Produzido

- `resumo_geral.csv`
- Colunas: `llr_mean_ci_low`, `llr_mean_ci_high`, `llr_median_ci_low`, `llr_median_ci_high` quando presentes nos artefatos
- `rolling_stats_*.csv`

# Informação Mútua, Correlação e Similaridade

## Objetivo

Medir associação entre EEG e alvo sem impor modelo linear. Não é teste de hipótese no código, mas é método de comparação/informação.

## Localização

- Arquivo: `src/core/validation/stability.py`
- Função: `compute_information_metrics`
- Linhas aproximadas: 428-442
- Arquivo: `src/core/validation/sufficiency.py`
- Função: `calcular_mi_continuo`
- Linhas aproximadas: 89-100
- Arquivo: `src/core/mrf_core.py`
- Função: `SeletorEletrodos._correlacao_absoluta_coluna`
- Linhas aproximadas: 254-260

## Trecho de Código

```python
mi_n = float(np.sum(mutual_info_classif(x_tr_neigh, y_train, discrete_features=False, random_state=RANDOM_SEED)))
mi_f = float(np.sum(mutual_info_classif(x_tr_full, y_train, discrete_features=False, random_state=RANDOM_SEED)))
```

```python
corr = np.corrcoef(x, y)[0, 1]
return 0.0 if np.isnan(corr) else float(abs(corr))
```

## Explicação Linha a Linha

- `mutual_info_classif`: estima informação mútua entre features contínuas de EEG e alvo discreto.
- `mi_neigh_sum`, `mi_full_sum`: somas de MI dos vizinhos e do full.
- `np.corrcoef`: correlação usada para ranking inicial de eletrodos.
- `abs(corr)`: magnitude da associação marginal.

## Hipóteses Testadas

Não há teste formal nem valor-p.

## Estatística do Teste

- Soma de informação mútua
- Retenção percentual de MI
- Correlação absoluta

## Valor-p

Não produzido.

## Interpretação na Pesquisa

Ajuda a responder se a vizinhança MRF retém a informação relevante do EEG. A ausência de Jaccard significa que o projeto não mede similaridade de conjuntos de vizinhos por índice de interseção/união.

## Variáveis Utilizadas

- `x_tr_neigh`
- `x_tr_full`
- `y_train`
- `corr_abs`

## Resultado Produzido

- `resumo_geral.csv`
- `screening_eletrodos.csv`
- Colunas: `mi_neigh_sum`, `mi_full_sum`, `mi_retention_pct`, `corr_abs`

# Métricas Preditivas e de Calibração

## Objetivo

Quantificar desempenho dos modelos binários e multiclasse.

## Localização

- Arquivo: `src/core/prediction/metrics.py`
- Funções: `metricas_binarias`, `metricas_multiclasse`, `expected_calibration_error`, `multiclass_ece`, `compute_threshold_metrics`
- Linhas aproximadas: 97-152, 155-272, 476-547 e 550 em diante
- Arquivo: `src/core/prediction/pipeline.py`
- Funções: `build_metric_row`, `build_multiclass_metric_row`
- Linhas aproximadas: 765-936 e 939-1045

## Trecho de Código

```python
out["AUC"] = float(roc_auc_score(y_true, probs))
out["LogLoss"] = binary_logloss_from_probs(y_true, probs)
out["Brier"] = float(brier_score_loss(y_true, probs))
out["Accuracy"] = float(accuracy_score(y_true, preds))
out["F1"] = float(f1_score(y_true, preds, zero_division=0))
```

```python
out["Precision"] = float(precision_score(y_true, preds, average="macro", zero_division=0))
out["Recall"] = float(recall_score(y_true, preds, average="macro", zero_division=0))
```

## Explicação Linha a Linha

- `AUC`: discriminação probabilística.
- `LogLoss`: entropia cruzada; menor é melhor.
- `Brier`: erro quadrático probabilístico; menor é melhor.
- `Accuracy`: proporção de acertos.
- `F1`: média harmônica de precisão e recall.
- `Precision/Recall macro`: média entre classes no caso multiclasse.

## Hipóteses Testadas

Métricas não testam hipóteses sozinhas; entram como estatísticas descritivas ou variáveis dos testes.

## Estatística do Teste

Não aplicável como teste, mas as estatísticas confirmadas incluem:
- Accuracy
- Balanced Accuracy nos scripts R via `yardstick`
- Precision
- Recall
- F1/Macro-F1
- ROC AUC
- PR AUC/Average Precision
- LogLoss/Cross Entropy
- Brier Score
- ECE/MCE
- Youden's J

## Valor-p

Métricas só produzem valor-p quando usadas em Wilcoxon/permutação/Friedman.

## Interpretação na Pesquisa

As métricas traduzem o desempenho preditivo dos modelos EEG/MRF. LogLoss e Brier são centrais porque avaliam qualidade probabilística, coerente com modelos de incerteza em decisão/EEG; Accuracy/F1/AUC ajudam a comunicar desempenho classificatório em apresentações.

## Variáveis Utilizadas

- `y_true`
- `probs`
- `preds`
- `threshold`
- `n_bins = 10`

## Resultado Produzido

- `resultados_modelos.csv`
- `ranking_modelos_multiclasse.csv`
- `curvas_calibracao.csv`
- `auc_resumo.csv`
- `roc_resumo.csv`
- `roc_curvas_medias.csv`
- `auc_media_modelos.png`
- `roc_media_modelos.png`

## Tabela Resumo

| Teste/Método | Arquivo | Função | Objetivo | Resultado |
| ------------ | ------- | ------ | -------- | --------- |
| Wilcoxon pareado Delta LogLoss | `src/core/prediction/statistical_tests.py` | `paired_gain_tests`, `paired_logloss_comparison_stats` | Testar ganho pareado de LogLoss de modelo vs referência | `testes_pareados_ganho.csv`, `comparacoes_multiclasse.csv` |
| Teste t Delta LogLoss | `src/core/prediction/statistical_tests.py` | `paired_gain_tests`, `paired_logloss_comparison_stats` | Testar ganho médio positivo de LogLoss | `Ttest_p` nos CSVs de comparação |
| Permutação de sinais | `src/core/prediction/statistical_tests.py` | `sign_permutation_pvalue` | Testar ganho médio sem normalidade | `Permutation_p` |
| Permutação em blocos de Y | `src/core/prediction/statistical_tests.py` | `permutation_pvalues_binary` | Testar LogLoss contra alvo permutado em blocos | `testes_hipotese.csv` |
| Permutação em blocos Delta LogLoss | `src/core/prediction/statistical_tests.py` | `delta_logloss_permutation_test` | Testar ganho contra baseline sob permutação | `testes_hipotese.csv` |
| Permutação de X com retreinamento | `src/core/prediction/statistical_tests.py` | `x_permutation_retrain_logloss_test` | Testar contribuição dos preditores EEG | `testes_hipotese.csv` |
| Wilcoxon empírico em blocos | `src/core/validation/stability.py` | `empirical_wilcoxon_pvalue` | Comparar full vs neighbors com dependência temporal | `resumo_geral.csv`, `*__wilc_emp.csv` |
| Wilcoxon em médias de blocos | `src/core/validation/sufficiency.py` | `executar_experimento_suficiencia` | Testar diferença de LogLoss por blocos | `resumo_resultados*.csv` |
| Wilcoxon agregado R | `src/core/reporting/ANALISE_ESTABILIDADE.Rmd` | bloco `wilcox_resumo` | Testar deltas agregados de métricas | `wilcox_resumo_deltas.csv` |
| Wilcoxon R real vs acaso | `src/core/prediction/pvalue_gk_ch*.R` | blocos de teste estatístico | Comparar métricas reais com permutadas | `wilcoxon_global.csv`, `res_COMPLETO_*.csv` |
| Friedman | `src/core/prediction/pvalue_gk_ch.R` | `friedman_test` | Comparar múltiplos modelos por voluntário | `ranking_friedman.csv` |
| McNemar | `src/core/reporting/ANALISE_ESTABILIDADE.Rmd` | `rodar_mcnemar_seguro` | Comparar acerto/erro pareado full vs neighbors | `resultado_mcnemar.csv` |
| TOST | `src/core/reporting/ANALISE_ESTABILIDADE.Rmd` | `tost_por_grupo` | Testar equivalência prática de deltas | `tost_resumo.csv` |
| Likelihood Ratio Bootstrap | `src/core/validation/stability.py` | `lr_bootstrap_test` | Comparar log-verossimilhança full vs neighbors | `lr_mbb_pvalue`, `lr_cbb_pvalue` |
| Diebold-Mariano HAC | `src/core/validation/stability.py` | `diebold_mariano_test` | Testar igualdade de capacidade preditiva | `dm_stat`, `dm_pvalue` |
| FBST aproximado | `src/core/validation/stability.py` | `binary_fbst_evalue_favor_h0`, `multiclass_fbst_evalue_favor_h0` | Evidência para coeficientes extras iguais a zero | `fbst_e_value_favor_h0` |
| Permutação de otimalidade | `src/core/validation/stability.py` | `test_neighborhood_optimality` | Comparar vizinhança MRF com eletrodos aleatórios | `p_optimality_permutation`, `*__opt_perm.csv` |
| ADF | `src/core/validation/autocorrelation.py` | `testar_estacionariedade`, `calcular_adf_movel` | Testar raiz unitária/estacionariedade | `*_testes_estacionariedade.csv`, `rolling_adf_*.csv` |
| KPSS | `src/core/validation/autocorrelation.py` | `testar_estacionariedade` | Testar estacionariedade em torno de constante | `*_testes_estacionariedade.csv` |
| CUSUM | `src/core/validation/autocorrelation.py` | `testar_estacionariedade` | Testar quebras/instabilidade | `*_testes_estacionariedade.csv` |
| Regressão logística | `binary_models.py`, `multiclass_models.py`, `stability.py` | `fit_logistic_model`, `fit_multiclass_logistic` | Gerar probabilidades preditivas | `predicoes_modelos.csv`, métricas |
| Pseudo-verossimilhança MRF | `src/core/mrf_core.py` | `log_verossimilhanca`, `_log_verossimilhanca_condicional_estatica` | Selecionar vizinhos por ajuste condicional | `modelos_escolhidos.csv` |
| AIC/BIC/Score penalizado | `estimate_neighborhoods.py`, `analyze_complexity.py`, `mrf_core.py` | várias | Controlar complexidade estrutural | tabelas de estimativa/complexidade |
| TimeSeriesSplit | `analyze_complexity.py`, `mrf_core.py` | `construir_splits_temporais`, `avaliar_c0_validacao_cruzada` | Validação temporal sem vazamento | `cv_resultados_maxtrain.csv` |

## Testes Confirmados no Projeto

- Wilcoxon signed-rank pareado/uniamostral em Python e R.
- Teste t unilateral de uma amostra sobre diferenças pareadas.
- Permutação de sinais.
- Permutação em blocos do alvo Y.
- Permutação em blocos dos preditores X com retreinamento.
- Wilcoxon empírico com Moving Block Bootstrap.
- Wilcoxon em médias de blocos.
- Teste de Friedman.
- Teste de McNemar.
- TOST para equivalência.
- Likelihood Ratio Bootstrap com MBB e CBB.
- Diebold-Mariano com variância HAC.
- FBST aproximado.
- Teste de otimalidade da vizinhança por permutação.
- ADF.
- KPSS.
- CUSUM.

## Métodos Confirmados no Projeto

- Regressão logística binária.
- Regressão logística multiclasse/multinomial via `LogisticRegression`.
- Estratégias One-vs-One e One-vs-Rest.
- Calibração sigmoidal e isotônica via validação cruzada.
- Modelo empírico MRF com suavização de Laplace.
- Seleção de vizinhanças por log-verossimilhança condicional/pseudo-verossimilhança.
- Score penalizado \(LL - c_0 2^k \log(n)\).
- AIC e BIC.
- Time Series Split.
- Block permutation.
- Moving Block Bootstrap.
- Circular Block Bootstrap.
- Grid search de `c0` e `k_max`.
- Informação mútua contínua.
- Correlação absoluta para screening de eletrodos.
- Intervalos de confiança por bootstrap e IC móvel normal aproximado.

## Métricas Confirmadas no Projeto

- Accuracy.
- Balanced Accuracy.
- Precision.
- Recall.
- F1 e Macro-F1.
- ROC AUC.
- PR AUC/Average Precision.
- LogLoss/Cross Entropy.
- Brier Score binário e multiclasse.
- ECE.
- MCE.
- Youden's J.
- Predicted Positive Rate.
- Base Rate.
- LogLoss Skill.
- Brier Skill.
- Delta LogLoss, Delta Brier, Delta Accuracy, Delta AUC e Delta PR AUC.
- KL Divergence.
- Informação mútua.
- Retenção de log-verossimilhança.

## Conceitos que NÃO foram encontrados

- `chisq.test`.
- `fisher.test`.
- `glm(...)` em R.
- `anova(...)`.
- `dm.test` de pacote R.
- `multinom(...)` de R.
- Teste formal de razão de verossimilhanças paramétrico por diferença assintótica entre modelos aninhados; existe LR empírico via bootstrap.
- Jaccard.
- Similaridade explícita de grafos por índice formal.
- Frequência de arestas.
- Bootstrap consensus graph.
- Testes formais sobre coeficientes da regressão logística como Wald/score/LR via `glm`.
