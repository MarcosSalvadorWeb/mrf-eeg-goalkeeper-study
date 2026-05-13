# 🔬 statistical_tests.py

Módulo responsável por **inferência estatística e validação científica**.

Este é o componente que responde:

👉 *“o modelo realmente aprendeu algo?”*

---

## 🎯 Objetivo

Validar modelos através de:

* testes de permutação
* testes pareados
* análise de ganho informacional

---

## 🧠 Filosofia

Este módulo não mede apenas desempenho.

Ele mede:

👉 **significância estatística**

---

# 📦 Componentes

---

# 🔹 Controle de Aleatoriedade

---

## `stable_seed`

Gera seeds determinísticas baseadas em:

* voluntário
* modelo
* target

✔ evita colisão
✔ garante reprodutibilidade

---

# 🔹 Permutação em Bloco

---

## `build_block_index_groups`

Divide série temporal em blocos

---

## `permute_indices_from_groups`

Permuta blocos preservando estrutura interna

---

## 🧠 Por que isso importa?

EEG tem autocorrelação.

Permutar ponto-a-ponto quebra isso.

👉 blocos preservam dependência temporal

---

# 🔹 Teste de Permutação (Y)

---

## `permutation_pvalues_binary`

Hipótese:

```text
H0: modelo não tem poder preditivo
```

Estratégia:

* embaralhar y
* recalcular LogLoss
* comparar com observado

---

# 🔹 Teste de Ganho (Delta LogLoss)

---

## `delta_logloss_permutation_test`

Avalia:

```math
\Delta = LL_{baseline} - LL_{modelo}
```

---

## Interpretação

* Δ > 0 → modelo melhor
* p-value → significância

---

# 🔹 Testes Pareados

---

## `paired_gain_tests`

Executa:

* Wilcoxon (não-paramétrico)
* T-test (paramétrico)
* Sign permutation (robusto)

---

## 🧠 Insight

Cada observação contribui:

```math
\Delta_i = loss_{ref} - loss_{model}
```

---

# 🔹 Teste Principal (INOVAÇÃO)

---

## `x_permutation_retrain_logloss_test`

### 🔬 Ideia central

Testar:

👉 se as features EEG realmente carregam informação

---

### Estratégia

1. Permutar EEG
2. Re-treinar modelo
3. Medir LogLoss

---

### Interpretação

* Se desempenho cai → EEG contém sinal
* Se não muda → modelo depende só de lag

---

## ⚙️ Variações

* EEG puro
* EEG + temporal
* Naive Bayes / Logistic / Empirical

---

# 🔹 Comparações Multiclasse

---

## `paired_logloss_comparison_stats`

Versão multiclasse dos testes pareados

---

# 🔹 Conclusões Interpretáveis

---

## `conclusion_from_pvalue`

Classificação:

* Fortemente significativo
* Significativo
* Não significativo

---

## `temporal_gain_conclusion`

Interpreta ganho espacial

---

## `multiclass_comparison_conclusion`

Comparação entre modelos

---

# 🔁 Fluxo

```text
Predições → LogLoss → Permutações → p-values → Conclusão
```

---

# ⚙️ Design Decisions

* uso de LogLoss como métrica base
* preservação temporal via blocos
* integração com métricas por observação
* testes robustos a outliers

---

# 📊 Interpretação

| Situação | Significado         |
| -------- | ------------------- |
| p < 0.05 | evidência contra H0 |
| Δ > 0    | modelo melhor       |
| Δ < 0    | modelo pior         |

---

# 🧪 Importância Científica

Este módulo garante:

👉 validade estatística
👉 rigor experimental
👉 interpretabilidade

---

# 🚀 Extensão

Possíveis melhorias:

* bootstrap intervalos
* Bayesian comparison
* correção múltipla (Bonferroni)

---

# 🧠 Insight final

Este módulo transforma o pipeline em:

👉 **experimento científico formal**

---

# 📌 Conclusão

Sem este módulo:

→ ML comum

Com ele:

→ **inferência estatística aplicada à neurociência**

