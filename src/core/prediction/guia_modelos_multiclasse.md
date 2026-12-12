# 🧠 multiclass_models.py

Módulo responsável pela **modelagem probabilística multiclasse** do pipeline EEG.

Focado na variável:

```math
gk\_ch \in \{0, 1, 2\}
```

representando decisões direcionais (ex: esquerda, centro, direita).

---

## 🎯 Objetivo

Estimar:

```math
P(Y_t = k \mid X_t, Y_{t-1})
```

onde:

* (X_t): sinais EEG (estrutura espacial)
* (Y_{t-1}): dependência temporal

---

## 🧠 Filosofia

Este módulo combina três pilares:

### 1. Modelagem temporal

→ Cadeias de Markov

### 2. Modelagem espacial

→ vizinhança EEG

### 3. Modelagem probabilística

→ distribuições condicionais

👉 aproximando-se de um:

> **Campo Aleatório de Markov Temporal**

---

## 📦 Componentes

---

# 🔹 Utilities

---

### `clip_probs_multiclass`

* garante estabilidade numérica
* normaliza probabilidades
* evita violação da soma = 1

---

### `align_multiclass_prob_columns`

Corrige:

* ausência de classes no treino
* desalinhamento de output

👉 crítico para robustez

---

# 🔹 Modelos Fundamentais

---

## 🟩 EmpiricalMulticlassModel

Modelo não-paramétrico:

```math
P(Y \mid X) \approx \text{frequência empírica}
```

Características:

* hashing de estados
* Laplace smoothing
* captura interações complexas

👉 equivalente a um **MRF discreto**

---

## 🟦 TemporalMulticlassModel

Modelo de Markov:

```math
P(Y_t \mid Y_{t-1})
```

* baseline forte
* referência estatística

---

# 🔹 Modelos Paramétricos

---

## Multinomial Logistic Regression

* escalonamento (StandardScaler)
* class_weight balanceado
* calibração isotônica

---

# 🔹 Estratégias Multiclasse

---

## 🔸 One-vs-One (OvO)

Divide em 3 problemas:

* (0 vs 1)
* (0 vs 2)
* (1 vs 2)

Combinação:

```math
P(k) \approx produto de decisões locais
```

👉 bom para fronteiras complexas

---

## 🔸 One-vs-Rest (OvR)

Para cada classe:

```math
P(Y = k \mid Y \neq k)
```

* robusto globalmente
* menos sensível a ruído local

---

# 🔹 Modelos Direcionais (INOVAÇÃO)

---

## `predict_directional_gk_probs`

Ideia central:

* cada direção tem seus próprios vizinhos EEG
* cada modelo vota localmente
* probabilidades são combinadas

---

### 🧠 Interpretação

Cada classe é prevista por um:

👉 **especialista local**

```math
P(Y = k) \leftarrow modelo\_k(X_{vizinhos\_k})
```

---

### 🔬 Significado científico

Isso aproxima:

* fatoração de um MRF
* dependência espacial estruturada

---

### ⚙️ Variações

* Logistic
* Naive Bayes
* Empirical

Com ou sem:

* componente temporal

---

# 🔁 Fluxo

```text
Features → Modelos locais → Probabilidades → Normalização
```

---

# ⚙️ Design Decisions

* reutilização de modelos binários
* composição modular
* separação completa do pipeline

---

# 📊 Métrica principal

👉 LogLoss Multiclasse

---

# 🧪 Robustez

* Laplace smoothing
* clipping
* fallback para classes ausentes

---

# 🚀 Extensão

Para adicionar novo modelo:

1. Implementar função de predição
2. Integrar no fluxo
3. (opcional) adicionar no config

---

# 🧠 Insight principal

Este módulo implementa, na prática:

> Uma aproximação computacional eficiente de um
> **Campo Aleatório de Markov Espacial-Temporal**

---

# 📌 Conclusão

Este módulo é o coração científico do projeto.

Ele transforma:

👉 sinais EEG
em
👉 inferência probabilística estruturada

