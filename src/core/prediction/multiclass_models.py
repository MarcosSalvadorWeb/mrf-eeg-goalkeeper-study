"""
Módulo de modelagem preditiva multiclasse.
Implementa abordagens generativas e discriminativas para variáveis alvo
com mais de dois estados (ex: transições de goleiro - gk_ch).
Inclui lógicas One-vs-One (OvO), One-vs-Rest (OvR), Regressão Multinomial
e modelos baseados em transições direcionais espacial-temporais.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    EPS,
    GK_NEIGHBOR_FEATURE_SETS,
    TARGET_TO_GK,
    MulticlassTargetData,
    PipelineConfig,
)
from binary_models import (
    can_use_calibration,
    clip_probs,
    fit_empirical_model,
    predict_logistic_probs,
    predict_naive_bayes_probs,
    row_hash_view,
)


def clip_probs_multiclass(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Restringe as probabilidades preditas de uma matriz multiclasse e garante que a
    soma das probabilidades em cada linha seja estritamente igual a 1.0.
    A renormalização evita instabilidades numéricas e violações de axiomas de
    probabilidade ao computar métricas como o LogLoss Multiclasse (Entropia Cruzada).

    Parameters
    ----------
    probs : np.ndarray
        Matriz de probabilidades preditas de dimensão (n_samples, n_classes).
    eps : float, default=1e-6
        Valor mínimo imposto para saturação probabilística.

    Returns
    -------
    np.ndarray
        Matriz probabilística restrita e normalizada.

    Notes
    -----
    Aplica correção defensiva: se uma linha após a restrição (clip) somar <= 0
    (caso extremo de overflow/underflow), a soma da linha é substituída por 1.0
    para garantir divisão segura.
    """
    probs = np.asarray(probs, dtype=float)
    probs = np.clip(probs, eps, 1.0 - eps)
    row_sums = probs.sum(axis=1, keepdims=True)
    row_sums[row_sums <= 0.0] = 1.0
    return probs / row_sums


def align_multiclass_prob_columns(
        probs: np.ndarray,
        classes_model: Sequence[int],
        classes_target: Sequence[int],
        eps: float,
) -> np.ndarray:
    """
    Alinha dinamicamente as colunas de predição do modelo com as classes alvo globais.
    Evita falhas silenciosas quando o classificador não converge para todas as
    classes possíveis devido à falta de amostras no conjunto de treino.

    Parameters
    ----------
    probs : np.ndarray
        Matriz de probabilidades bruta gerada pelo modelo.
    classes_model : Sequence[int]
        Vetor indicando quais classes o modelo efetivamente treinou (ex: classes_ do sklearn).
    classes_target : Sequence[int]
        O conjunto universo das classes esperadas pelo pipeline (ex: [0, 1, 2]).
    eps : float
        Valor base usado para preencher as probabilidades de classes ausentes.

    Returns
    -------
    np.ndarray
        Matriz com dimensionalidade corrigida e alinhada às `classes_target`.

    Notes
    -----
    Colunas associadas a classes que não apareceram no treino receberão valor `eps`
    e o conjunto será renormalizado.
    """
    probs = np.asarray(probs, dtype=float)
    aligned = np.full((len(probs), len(classes_target)), eps, dtype=float)
    class_to_index = {int(cls): idx for idx, cls in enumerate(classes_model)}
    for target_index, target_class in enumerate(classes_target):
        source_index = class_to_index.get(int(target_class))
        if source_index is not None:
            aligned[:, target_index] = probs[:, source_index]
    return clip_probs_multiclass(aligned, eps)


class EmpiricalMulticlassModel:
    """
    Modelo Multiclasse de Tabela Empírica (Markov Random Field simplificado).
    Estima a probabilidade a posteriori mapeando configurações do sinal espacial
    (estado das covariáveis) diretamente para a distribuição condicional das
    múltiplas classes usando frequências observadas com estabilização de Laplace.

    Parameters
    ----------
    classes : Sequence[int]
        Vetor contendo o domínio das classes mapeáveis.
    alpha : float, default=1.0
        Tamanho da pseudocontagem (Laplace) para evitar probabilidade zero
        em transições ou configurações espaciais raras.

    Returns
    -------
    Instância da classe ajustada pronta para receber a matriz de teste.

    Notes
    -----
    A Tabela de Hash empírica é excelente para capturar interações complexas
    e não lineares (ordens superiores) entre eletrodos EEG, atuando como a
    referência de um Campo Aleatório de Markov puro.
    """

    def __init__(self, classes: Sequence[int], alpha: float = 1.0):
        self.classes = np.asarray(classes, dtype=int)
        self.alpha = float(alpha)
        self.row_keys = np.array([], dtype=np.dtype("V1"))
        self.row_probabilities = np.empty((0, len(self.classes)), dtype=float)
        self.base_probabilities = np.full(len(self.classes), 1.0 / len(self.classes), dtype=float)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "EmpiricalMulticlassModel":
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train, dtype=int)
        row_keys = row_hash_view(X_train)
        unique_keys, inverse = np.unique(row_keys, return_inverse=True)

        count_matrix = np.zeros((len(unique_keys), len(self.classes)), dtype=float)
        class_to_pos = {int(cls): idx for idx, cls in enumerate(self.classes)}
        for row_index, cls in zip(inverse, y_train):
            class_pos = class_to_pos.get(int(cls))
            if class_pos is not None:
                count_matrix[row_index, class_pos] += 1.0

        self.row_keys = unique_keys
        row_totals = count_matrix.sum(axis=1, keepdims=True)
        self.row_probabilities = (count_matrix + self.alpha) / (
                row_totals + (len(self.classes) * self.alpha)
        )

        base_counts = np.array([np.sum(y_train == cls) for cls in self.classes], dtype=float)
        self.base_probabilities = (base_counts + self.alpha) / (
                np.sum(base_counts) + (len(self.classes) * self.alpha)
        )
        return self

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        X_test = np.asarray(X_test)
        keys = row_hash_view(X_test)
        probabilities = np.tile(self.base_probabilities, (len(keys), 1))
        if len(self.row_keys) == 0 or len(keys) == 0:
            return clip_probs_multiclass(probabilities)

        positions = np.searchsorted(self.row_keys, keys)
        valid = positions < len(self.row_keys)
        matched = np.zeros(len(keys), dtype=bool)
        matched[valid] = self.row_keys[positions[valid]] == keys[valid]
        probabilities[matched] = self.row_probabilities[positions[matched]]
        return clip_probs_multiclass(probabilities)


class TemporalMulticlassModel:
    """
    Modelo Estocástico Temporal de Transição de Estados Markoviano (Cadeia de 1ª ordem).
    Calcula a matriz de transição probabilística multiclasse empírica
    baseada nas frequências do conjunto Y_{t-1} para Y_t.

    Parameters
    ----------
    classes : Sequence[int]
        Domínio dos estados possíveis do modelo.
    alpha : float, default=1.0
        Constante de regularização para permitir transições raras no teste
        mas nunca observadas no treino.

    Returns
    -------
    Instância da classe ajustada do modelo baseline.

    Notes
    -----
    Serve como a referência nula "Gold Standard" em testes estatísticos de ganho de
    informação temporal para ambientes multiclasse.
    """

    def __init__(self, classes: Sequence[int], alpha: float = 1.0):
        self.classes = np.asarray(classes, dtype=int)
        self.alpha = float(alpha)
        self.transition_probs = np.full((len(self.classes), len(self.classes)), 1.0 / len(self.classes), dtype=float)

    def fit(self, y_lag: np.ndarray, y_true: np.ndarray) -> "TemporalMulticlassModel":
        y_lag = np.asarray(y_lag, dtype=int)
        y_true = np.asarray(y_true, dtype=int)
        cls_to_pos = {int(cls): idx for idx, cls in enumerate(self.classes)}
        counts = np.zeros_like(self.transition_probs)
        for prev_y, current_y in zip(y_lag, y_true):
            prev_pos = cls_to_pos.get(int(prev_y))
            current_pos = cls_to_pos.get(int(current_y))
            if prev_pos is not None and current_pos is not None:
                counts[prev_pos, current_pos] += 1.0
        counts += self.alpha
        self.transition_probs = counts / counts.sum(axis=1, keepdims=True)
        return self

    def predict_proba(self, y_lag: np.ndarray) -> np.ndarray:
        y_lag = np.asarray(y_lag, dtype=int)
        cls_to_pos = {int(cls): idx for idx, cls in enumerate(self.classes)}
        positions = np.array([cls_to_pos.get(int(value), 0) for value in y_lag], dtype=int)
        return clip_probs_multiclass(self.transition_probs[positions], EPS)


def fit_multiclass_logistic(
        X_train: np.ndarray,
        y_train: np.ndarray,
        config: PipelineConfig,
        random_state: int,
):
    """
    Constrói e ajusta a Regressão Logística Multinomial com pesos de classe balanceados.
    Se a heurística de suficiência de dados for atendida, envolve o estimador final
    em calibração probabilística Isotônica.

    Parameters
    ----------
    X_train : np.ndarray
        Array com as preditoras.
    y_train : np.ndarray
        Classes alvo categorizadas em inteiros.
    config : PipelineConfig
        Constantes e diretrizes de Cross-Validation.
    random_state : int
        Semente de inicialização do otimizador interno.

    Returns
    -------
    Estimator
        Classificador paramétrico linear ajustado e (opcionalmente) calibrado.

    Notes
    -----
    O balanceamento de pesos de classes (`class_weight="balanced"`) é mandatário aqui
    devido à natureza desbalanceada em escolhas de direções no EEG.
    """
    base_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state, class_weight="balanced")),
        ]
    )
    if can_use_calibration(y_train, config.calibration_cv, config.min_class_count_for_calibration):
        model = CalibratedClassifierCV(estimator=base_model, method="isotonic", cv=config.calibration_cv)
    else:
        model = base_model
    model.fit(np.asarray(X_train, dtype=float), np.asarray(y_train, dtype=int))
    return model


def predict_multiclass_logistic_probs(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_eval: np.ndarray,
        config: PipelineConfig,
        random_state: int,
        classes: Sequence[int],
) -> np.ndarray:
    """
    Orquestra o treinamento e inferência probabilística da Regressão Logística Multinomial.
    Garante também o alinhamento da dimensão do output em casos de separação degenerada
    onde o modelo subjacente "esqueceu" uma das classes.

    Parameters
    ----------
    X_train, y_train : np.ndarray
        Dados preditores e variável resposta.
    X_eval : np.ndarray
        Dados a serem inferidos probabilisticamente.
    config : PipelineConfig
        Especificações gerais da modelagem.
    random_state : int
        Chave de entropia da regressão.
    classes : Sequence[int]
        Obrigatoriamente a lista de todas as classes esperadas para o alinhamento.

    Returns
    -------
    np.ndarray
        Matriz restrita da probabilidade de pertencimento a cada classe em `classes`.

    Notes
    -----
    Simplifica grandemente a invocação da multinomial pelas funções orquestradoras superiores.
    """
    model = fit_multiclass_logistic(X_train, y_train, config=config, random_state=random_state)
    probs = np.asarray(model.predict_proba(np.asarray(X_eval, dtype=float)), dtype=float)
    model_classes = np.asarray(getattr(model, "classes_", classes), dtype=int)
    return align_multiclass_prob_columns(probs, model_classes, classes, config.prob_clip_eps)


def train_ovo_pair_probs(
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_eval: np.ndarray,
        pair: Tuple[int, int],
        random_state: int,
) -> np.ndarray:
    """
    Treina o discriminador base de um subproblema One-vs-One (OvO).
    Filtra os dados estritamente para o par binário competitivo fornecido e treina
    uma regressão logística regular para estimar P(Class=a | Class in {a, b}).

    Parameters
    ----------
    x_tr : np.ndarray
        Matriz total de covariáveis de treino.
    y_tr : np.ndarray
        Vetor resposta total.
    x_eval : np.ndarray
        Dados para testagem/inferência.
    pair : Tuple[int, int]
        Par ordenado de classes inteiras a serem discriminadas localmente.
    random_state : int
        Semente para reprodutibilidade no par.

    Returns
    -------
    np.ndarray
        Vetor 1D de probabilidades para a primeira classe do par `pair[0]`.

    Notes
    -----
    As abordagens em pareamento OvO frequentemente convergem melhor para fronteiras
    de decisão complexas localmente no espaço geométrico do sinal EEG.
    """
    a, b = pair
    mask = (y_tr == a) | (y_tr == b)
    x_pair = np.asarray(x_tr[mask], dtype=float)
    y_pair = (np.asarray(y_tr[mask], dtype=int) == a).astype(int)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=700, random_state=random_state)),
        ]
    )
    model.fit(x_pair, y_pair)
    probs_eval = np.asarray(model.predict_proba(np.asarray(x_eval, dtype=float)), dtype=float)[:, 1]
    return clip_probs(probs_eval, EPS)


def build_ovo_multiclass_probs(
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_eval: np.ndarray,
        random_state: int,
) -> np.ndarray:
    """
    Constrói a previsão probabilística multiclasse combinando três classificadores
    binários no esquema One-vs-One (Esquerda x Centro, Esquerda x Direita, Centro x Direita).

    A combinação utiliza um acoplamento multiplicativo direto para derivar a
    probabilidade final de cada classe, estabilizada via limitação `clip_probs_multiclass`.

    Parameters
    ----------
    x_tr, y_tr : np.ndarray
        Base de treino multiclasse.
    x_eval : np.ndarray
        Base de teste para a qual as predições conjuntas são solicitadas.
    random_state : int
        Semente para inicializar as 3 regressões subjacentes (com offsets aditivos).

    Returns
    -------
    np.ndarray
        Matriz de probabilidades consolidadas para as 3 direções.

    Notes
    -----
    Assume-se neste projeto, a fim computacional, uma aproximação algébrica mais leve
    do acoplamento logístico (baseada no pressuposto das decisões marginais independentes).
    """
    p_lc = train_ovo_pair_probs(x_tr, y_tr, x_eval, pair=(0, 1), random_state=random_state)
    p_lr = train_ovo_pair_probs(x_tr, y_tr, x_eval, pair=(0, 2), random_state=random_state + 1)
    p_cr = train_ovo_pair_probs(x_tr, y_tr, x_eval, pair=(1, 2), random_state=random_state + 2)

    left = p_lc * p_lr
    center = (1.0 - p_lc) * p_cr
    right = (1.0 - p_lr) * (1.0 - p_cr)
    probs = np.column_stack([left, center, right])
    return clip_probs_multiclass(probs, EPS)


def build_ovr_logistic_probs(
        x_tr: np.ndarray,
        y_tr: np.ndarray,
        x_eval: np.ndarray,
        config: PipelineConfig,
        random_state: int,
) -> np.ndarray:
    """
    Implementação da abordagem distributiva One-vs-Rest (OvR) usando 3 modelos.
    Treina um classificador autônomo (Regressão Logística Calibrada) para identificar
    P(Y=k) versus P(Y!=k) para cada uma das classes do goleiro.

    Parameters
    ----------
    x_tr, y_tr : np.ndarray
        Variáveis e alvos multiclasses.
    x_eval : np.ndarray
        Alvos a serem validados.
    config : PipelineConfig
        Define o comportamento da calibração cruzada de Platt.
    random_state : int
        Estado determinístico base.

    Returns
    -------
    np.ndarray
        Matriz empilhada verticalmente contendo as probabilidades marginais independentes
        renormalizadas pela Softmax relaxada do sistema.

    Notes
    -----
    Diferente de abordagens Multinomial puras, no modelo OvR o sinal é tratado globalmente
    em relação ao não-sinal, favorecendo robustez a características latentes exclusivas.
    """
    prob_columns = []
    for offset, cls in enumerate([0, 1, 2]):
        y_bin = (np.asarray(y_tr, dtype=int) == cls).astype(int)
        probs_cls = predict_logistic_probs(
            X_train=np.asarray(x_tr, dtype=float),
            y_train=y_bin,
            X_test=np.asarray(x_eval, dtype=float),
            config=config,
            random_state=random_state + offset,
        )
        prob_columns.append(probs_cls)
    probs = np.column_stack(prob_columns)
    return clip_probs_multiclass(probs, config.prob_clip_eps)


def predict_directional_gk_probs(
        target_data: MulticlassTargetData,
        config: PipelineConfig,
        family: str,
        temporal: bool,
        random_state: int,
) -> Optional[np.ndarray]:
    """
    Constrói a previsão probabilística multiclasse treinando iterativamente modelos
    binários sobre os conjuntos específicos de 'features vizinhas' direcionais daquele target.

    A intuição estatística modela as dinâmicas espaciais onde "LeftNeighbors" votam apenas
    se foi Esquerda ou Não-Esquerda, montando-se um painel de jurados especialistas.

    Parameters
    ----------
    target_data : MulticlassTargetData
        Agrupamento de arrays e dicionários que separam as features direcionalmente.
    config : PipelineConfig
        Constantes sistêmicas.
    family : str
        Identifica a função base de decisão a ser instanciada ("logistic", "naive_bayes", "empirical").
    temporal : bool
        Flag determinando se a covariável do Lag(t-1) deve ser apensada aos jurados direcionais.
    random_state : int
        Semente inicial do ensemble.

    Returns
    -------
    Optional[np.ndarray]
        Matriz consolidada de predição multiclasse se todos os conjuntos de vizinhos
        existirem. Retorna None caso faltem subconjuntos para o voluntário.

    Notes
    -----
    Essa função cruza fronteiras e reaproveita todo o módulo `binary_models`, instanciando
    classificadores puros e integrando de volta ao problema de 3 vias por uma pilha
    em bloco (column_stack).
    """
    prob_columns: List[np.ndarray] = []
    for offset, (_, feature_key, binary_target) in enumerate(GK_NEIGHBOR_FEATURE_SETS):
        data = target_data.feature_sets.get(feature_key)
        if data is None:
            return None

        cls = TARGET_TO_GK[binary_target]
        y_binary = (target_data.y_train == cls).astype(int)
        lag_train_binary = (target_data.lag_train.ravel() == cls).astype(int).reshape(-1, 1)
        lag_test_binary = (target_data.lag_test.ravel() == cls).astype(int).reshape(-1, 1)

        if family == "logistic":
            X_train = data.X_train
            X_test = data.X_test
            if temporal:
                X_train = np.hstack([lag_train_binary.astype(float), X_train])
                X_test = np.hstack([lag_test_binary.astype(float), X_test])
            probs = predict_logistic_probs(
                X_train=X_train,
                y_train=y_binary,
                X_test=X_test,
                config=config,
                random_state=random_state + offset,
            )
        elif family == "naive_bayes":
            X_train = data.X_train_bin
            X_test = data.X_test_bin
            if temporal:
                X_train = np.hstack([lag_train_binary, X_train])
                X_test = np.hstack([lag_test_binary, X_test])
            probs = predict_naive_bayes_probs(
                X_train=X_train,
                y_train=y_binary,
                X_test=X_test,
                config=config,
            )
        elif family == "empirical":
            X_train = data.X_train_bin
            X_test = data.X_test_bin
            if temporal:
                X_train = np.hstack([lag_train_binary, X_train])
                X_test = np.hstack([lag_test_binary, X_test])
            probs = fit_empirical_model(
                X_train=X_train,
                y_train=y_binary,
                config=config,
                random_state=random_state + offset,
            ).predict_proba(X_test)
        else:
            raise ValueError(f"Família direcional não suportada: {family}")

        prob_columns.append(probs)

    return clip_probs_multiclass(np.column_stack(prob_columns), config.prob_clip_eps)