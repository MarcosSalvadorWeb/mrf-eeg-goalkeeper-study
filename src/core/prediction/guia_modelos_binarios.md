# 🤖 binary_models.py

Módulo responsável por **modelagem preditiva binária** no pipeline EEG.

Contém:

* Modelos probabilísticos
* Wrappers de treinamento/predição
* Funções auxiliares de estabilidade numérica
* Dispatcher central de modelos

---

## 🎯 Objetivo

Fornecer uma interface unificada para estimar:

```math
P(Y_t = 1 \mid X_t, Y_{t-1})
```

onde:

* ( X_t ) → features EEG
* ( Y_{t-1} ) → dependência temporal

---

## 🧠 Filosofia

Este módulo combina:

* Modelos paramétricos
* Modelos não-paramétricos
* Estrutura temporal

👉 aproximando-se de um **campo aleatório condicional simplificado**

---

## 📦 Componentes

---

### 🔹 Utilities

#### `clip_probs`

Garante estabilidade numérica:

* evita `log(0)`
* mantém probabilidades válidas

---

#### `row_hash_view`

Transforma cada linha em um hash binário eficiente:

* O(N)
* sem loops Python
* base do modelo empírico

---

#### `encode_rows`

Alternativa baseada em tuplas (menos eficiente, mais genérica)

---

#### `can_use_calibration`

Decide se há suporte estatístico para calibração

---

### 🔹 Modelos

---

#### 🟦 `TemporalBinaryModel`

Modelo de Markov de ordem 1:

```math
P(Y_t \mid Y_{t-1})
```

✔ baseline forte
✔ captura autocorrelação

---

#### 🟩 `EmpiricalBinaryModel`

Modelo não-paramétrico baseado em estados observados:

```math
P(Y \mid X) \approx \text{frequência empírica}
```

Características:

* hashing de estados
* Laplace smoothing
* backoff logístico opcional

👉 aproxima um **Random Field discreto**

---

### 🔹 Modelos Paramétricos

---

#### Logistic Regression

* escalonamento (StandardScaler)
* calibração (Platt)

---

#### Naive Bayes (Bernoulli)

* modelo gerador
* versão otimizada vetorizada

---

### 🔹 Otimização crítica

#### `fast_bernoulli_nb_positive_proba`

Implementação manual:

* evita overhead sklearn
* permite milhares de permutações
* usa log-likelihood vetorizado

👉 essencial para performance do pipeline

---

### 🔹 Wrappers

---

#### `predict_logistic_probs`

Pipeline completo:

* fit
* calibração (se possível)
* predição

---

#### `predict_naive_bayes_probs`

Decide automaticamente:

* modelo calibrado
* ou versão vetorizada rápida

---

#### `fit_empirical_model`

Constrói modelo empírico com parâmetros do config

---

### 🔹 Dispatcher Central

---

#### `predict_model_from_arrays`

Função mais importante do módulo.

Responsável por:

* escolher modelo
* selecionar features corretas
* executar predição

---

## 🔁 Fluxo interno

```id="flow02"
Input arrays → Dispatcher → Modelo → Probabilidades → clip_probs
```

---

## ⚙️ Design Decisions

* Interface única para todos os modelos
* Separação completa do pipeline
* Zero dependência de I/O
* Foco em probabilidades (não classes)

---

## 📊 Métrica alvo

Projetado para otimizar:

👉 **LogLoss**

---

## 🧪 Robustez

Inclui:

* Laplace smoothing
* clipping numérico
* fallback para calibração

---

## 🚀 Extensão

Para adicionar um modelo novo:

1. Implementar função predict
2. Registrar no dispatcher

---

## 🧠 Insight importante

Este módulo efetivamente implementa:

> Uma aproximação prática de modelos gráficos probabilísticos
> com dependência temporal e espacial

---

## 📌 Conclusão

Este não é apenas um módulo de ML.

É um:

👉 **framework probabilístico especializado para EEG**

