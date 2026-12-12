# ⚙️ config.py

Módulo central responsável por **todas as definições estruturais do pipeline**.

Este arquivo não contém lógica computacional — apenas:

* Constantes
* Configurações
* Estruturas de dados

---

## 🎯 Objetivo

* Evitar valores hardcoded
* Centralizar configuração experimental
* Garantir consistência entre módulos
* Facilitar reprodutibilidade

---

## 📦 Componentes

---

### 🔹 Constantes Globais

#### Targets

* `BINARY_TARGETS`
* `MULTICLASS_TARGETS`
* `ALL_TARGETS`

#### Mapeamentos

* `TARGET_TO_GK`
* `GK_NEIGHBOR_FEATURE_SETS`
* `PT_TARGET_ALIAS`

#### Modelos

* `EMPIRICAL_MODELS`
* `NAIVE_BAYES_MODELS`
* `LOGISTIC_MODELS`
* `TEMPORAL_EEG_MODELS`

#### Multiclasse

* `MULTICLASS_TEMPORAL_*`
* `DIRECTIONAL_MULTICLASS_MODELS`

---

### 🔹 Configuração de Execução

#### `PipelineConfig`

Controla todo o comportamento do pipeline:

* I/O
* hiperparâmetros
* número de permutações
* paralelismo
* flags de execução

---

### 🔹 Estruturas de Dados

#### `TargetData`

Dados prontos para modelagem binária

#### `MulticlassFeatureSetData`

Subconjunto de features para cada vizinhança

#### `MulticlassTargetData`

Agregação completa para modelagem multiclasse

#### `VolunteerResult`

Saída consolidada por voluntário

---

### 🔹 Defaults

* `DEFAULT_CONFIG`: experimento completo
* `TEST_MODE_DEFAULTS`: execução rápida

---

## 🧠 Princípios

* Sem lógica
* Sem efeitos colaterais
* Totalmente tipado
* Importável em qualquer lugar

---

## ⚡ Paralelismo

Evita conflitos com BLAS:

```python id="cfgcpu01"
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
```

---

## 🔁 Reprodutibilidade

Controlada via:

```python id="cfgseed01"
random_state
```

---

## 📌 Observação

Este módulo é o **contrato central do sistema**.

Qualquer mudança aqui impacta todo o pipeline.

