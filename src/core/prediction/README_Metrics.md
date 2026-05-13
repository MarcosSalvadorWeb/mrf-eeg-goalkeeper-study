# 📊 metrics.py

Módulo responsável por **avaliação probabilística, calibração e análise estatística**.

Este é o componente que transforma predições em:

👉 evidência quantitativa

---

## 🎯 Objetivo

Avaliar modelos com foco em:

* qualidade probabilística
* calibração
* robustez estatística

---

## 🧠 Filosofia

Diferente de pipelines tradicionais, este módulo prioriza:

👉 **probabilidade > classificação**

---

## 📦 Componentes

---

# 🔹 Métrica Principal

## LogLoss (Cross-Entropy)

```math id="logloss01"
\mathcal{L} = - \mathbb{E}[y \log(p) + (1-y)\log(1-p)]
```

✔ proper scoring rule
✔ sensível à calibração
✔ base para testes estatísticos

---

# 🔹 Métricas Binárias

---

## `metricas_binarias`

Calcula:

* AUC
* LogLoss
* Brier Score
* Accuracy
* F1

---

## `binary_logloss_from_probs`

Implementação manual estável de LogLoss

---

## `batch_binary_logloss_from_log_probs`

⚡ versão vetorizada para permutações

👉 crítico para performance

---

# 🔹 Métricas Multiclasse

---

## `metricas_multiclasse`

Inclui:

* LogLoss multiclasse
* Brier generalizado
* AUC OvR
* F1 macro
* Precision/Recall macro

---

# 🔹 Calibração

---

## `expected_calibration_error` (binário)

Produz:

* ECE
* MCE
* curva de confiabilidade

---

## `multiclass_ece`

Extensão multiclasse baseada em:

👉 confiança Top-1

---

# 🔹 Threshold Analysis

---

## Binário → `compute_threshold_metrics`

* melhor F1
* melhor Youden J
* análise ROC/PR

---

## Multiclasse → `compute_multiclass_threshold_metrics`

* busca de limiar ótimo
* permite abstenção

---

## `predict_multiclass_with_confidence_threshold`

Implementa:

👉 classificação com rejeição

---

# 🔹 Métricas por Observação (CRÍTICO)

---

## `per_observation_logloss`

## `per_observation_multiclass_logloss`

Calculam:

```math id="obs01"
-\log P(Y = y_i \mid X_i)
```

---

## 🧠 Por que isso importa?

Permite:

* testes pareados
* Wilcoxon
* análise de ganho

👉 base da inferência estatística do projeto

---

## 🔹 Wrapper Universal

---

## `per_observation_logloss_for_probs`

Seleciona automaticamente:

* binário
* multiclasse

---

# 🔁 Fluxo

```text id="flow03"
Probabilidades → Métricas → Estatísticas → Conclusões
```

---

# ⚙️ Design Decisions

* foco em LogLoss
* suporte completo a calibração
* compatível com testes estatísticos
* robusto a edge cases

---

# 📊 Interpretação

### LogLoss ↓ melhor

### ECE ↓ melhor

### AUC ↑ melhor

---

# 🧪 Uso científico

Este módulo permite:

* comparar modelos corretamente
* validar hipóteses
* medir ganho de informação

---

# 🚀 Extensão

Adicionar nova métrica:

1. Implementar função
2. integrar no dicionário
3. (opcional) adicionar ao pipeline

---

# 🧠 Insight final

Este módulo garante que:

👉 o pipeline não apenas prediz
👉 mas **mede qualidade probabilística real**

---

# 📌 Conclusão

Sem este módulo, o projeto seria apenas ML.

Com ele, vira:

👉 **inferência estatística aplicada**

