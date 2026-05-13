"""
Módulo de modelagem preditiva binária.
Contém as implementações e funções envoltórias (wrappers) para modelos de base,
tabelas de contingência empíricas, Naive Bayes e Regressão Logística, com
foco em calibração probabilística de sinais EEG com dependência temporal.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import PipelineConfig


def clip_probs(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Restringe probabilidades preditas a um intervalo estritamente aberto (eps, 1-eps).
    Matematicamente, garante estabilidade numérica ao calcular funções de custo
    baseadas em logaritmo (como LogLoss e Brier Score), evitando valores de log(0).

    Parameters
    ----------
    probs : np.ndarray
        Array de probabilidades brutas previstas pelos modelos.
    eps : float, default=1e-6
        Valor mínimo (epsilon) de restrição. O limite superior será 1.0 - eps.

    Returns
    -------
    np.ndarray
        Array com os valores restritos, de mesmo formato do input.

    Notes
    -----
    A aplicação dessa restrição é padrão na avaliação empírica de classificadores
    probabilísticos em amostras ruidosas como o EEG.
    """
    return np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)


def row_hash_view(X: np.ndarray) -> np.ndarray:
    """
    Cria uma visualização em hash de um array 2D para busca de padrões únicos.
    A função explora propriedades da memória do NumPy, convertendo cada linha do
    array de dados (features) em uma estrutura unidimensional ('void') do tamanho
    dos bytes da linha. Isso permite busca e correspondência super rápidas (O(N)).

    Parameters
    ----------
    X : np.ndarray
        Array de covariáveis de dimensão (n_samples, n_features).

    Returns
    -------
    np.ndarray
        Array 1D representando os hashes exclusivos de cada linha.

    Notes
    -----
    Essa técnica é o núcleo do `EmpiricalBinaryModel`, permitindo consultas
    de tabelas de contingência multidimensionais de forma determinística e veloz.
    """
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    X = np.ascontiguousarray(X)
    row_width = X.dtype.itemsize * X.shape[1]
    return X.view(np.dtype((np.void, row_width))).reshape(-1)


def encode_rows(X: np.ndarray) -> List[Tuple]:
    """
    Converte as linhas de um array multidimensional em listas de tuplas nativas.
    Útil para indexação de dicionários baseados nos estados dos padrões vizinhos.

    Parameters
    ----------
    X : np.ndarray
        Array de covariáveis (n_samples, n_features).

    Returns
    -------
    List[Tuple]
        Lista de tuplas que representam o estado do array por linha.

    Notes
    -----
    Utilizado como alternativa computacional para estruturas que não
    suportam np.void (gerado via row_hash_view).
    """
    return [tuple(np.asarray(row).tolist()) for row in np.asarray(X)]


def can_use_calibration(y_train: np.ndarray, cv: int, min_count: int) -> bool:
    """
    Verifica a viabilidade estatística de se aplicar calibração de probabilidade.
    Assegura que existam amostras suficientes da classe minoritária para realizar
    a validação cruzada exigida pelo método de calibração de Platt (Sigmoid) ou
    Regressão Isotônica.

    Parameters
    ----------
    y_train : np.ndarray
        Vetor com os rótulos de treinamento (classes verdadeiras).
    cv : int
        Número de folds da validação cruzada planejada.
    min_count : int
        Número mínimo absoluto de amostras por classe requerido.

    Returns
    -------
    bool
        True se os critérios para calibração de probabilidade forem cumpridos.

    Notes
    -----
    Se este critério falhar, o pipeline reverte para as predições não calibradas
    para evitar o sobreajuste e erros de separação perfeita.
    """
    unique, counts = np.unique(y_train, return_counts=True)
    if len(unique) < 2:
        return False
    return int(np.min(counts)) >= max(cv, min_count)


def extract_positive_proba(model, X: np.ndarray) -> np.ndarray:
    """
    Extrai confiantemente as probabilidades preditas para a classe positiva (1).
    Avalia a estrutura do modelo do scikit-learn e o mapeamento de classes para
    retornar o vetor probabilístico correto da classe alvo, mitigando inversões de
    classes (label inversion).

    Parameters
    ----------
    model : Estimator
        Um classificador do scikit-learn já ajustado (fit) que expõe `predict_proba`.
    X : np.ndarray
        Matriz de teste (n_samples, n_features).

    Returns
    -------
    np.ndarray
        Vetor 1D com a probabilidade (entre 0 e 1 restrito) de ser da classe 1.

    Notes
    -----
    Se a classe 1 estiver ausente no treinamento, assume o índice da última
    coluna retornada por predict_proba.
    """
    probs = np.asarray(model.predict_proba(X), dtype=float)
    if probs.ndim == 1:
        return clip_probs(probs)

    classes = np.asarray(getattr(model, "classes_", [0, 1]))
    if 1 in classes:
        class_index = int(np.where(classes == 1)[0][0])
    else:
        class_index = probs.shape[1] - 1
    return clip_probs(probs[:, class_index])


class TemporalBinaryModel:
    """
    Modelo Base Preditivo temporal de Cadeia de Markov Estacionária.
    Modela as probabilidades de transição de primeira ordem P(Y_t | Y_{t-1}).

    A estimação é empírica usando contagem de frequências, estabilizada
    por uma constante de aditividade de Laplace (alpha) para contornar transições
    não observadas no conjunto de treino.

    Parameters
    ----------
    alpha : float, default=1.0
        Parâmetro de regularização de suavização de Laplace para as transições.

    Returns
    -------
    Instância instanciada e configurada do classificador temporal.

    Notes
    -----
    Funciona como um classificador trivial/baseline muito competitivo em séries
    temporais que exibem forte autocorrelação.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.transition_probs = np.ones((2, 2), dtype=float) / 2.0

    def fit(self, y_lag: np.ndarray, y_true: np.ndarray) -> "TemporalBinaryModel":
        counts = np.zeros((2, 2), dtype=float)
        for prev_y, current_y in zip(np.asarray(y_lag, dtype=int), np.asarray(y_true, dtype=int)):
            if prev_y in (0, 1) and current_y in (0, 1):
                counts[prev_y, current_y] += 1.0
        counts += self.alpha
        self.transition_probs = counts / counts.sum(axis=1, keepdims=True)
        return self

    def predict_proba(self, y_lag: np.ndarray) -> np.ndarray:
        y_lag = np.clip(np.asarray(y_lag, dtype=int), 0, 1)
        return self.transition_probs[y_lag, 1]


class EmpiricalBinaryModel:
    """
    Modelo de Tabela Empírica Estendida.
    Mapeia todos os estados observados de $X_t$ (utilizando hash binário)
    diretamente para a esperança marginal P(Y=1 | X_t) no conjunto de treino,
    combinada com regularização de Laplace.

    Para padrões nunca vistos no treinamento, pode utilizar um modelo de 'backoff'
    baseado em regressão logística para preencher o gap, mantendo a robustez das
    estimativas probabilísticas em cenários de alta dimensionalidade de features.

    Parameters
    ----------
    alpha : float, default=1.0
        Parâmetro da regularização de Laplace por estado observado.
    use_backoff : bool, default=False
        Ativa o uso do modelo paramétrico de Regressão Logística para estados ausentes.
    backoff_C : float, default=0.5
        Inverso do peso de regularização para o classificador logístico de backoff.
    random_state : int, default=42
        Semente para reprodutibilidade no treinamento do classificador logístico.
    prob_clip_eps : float, default=1e-6
        Limitação para as probabilidades marginais extremas.

    Returns
    -------
    Instância da classe ajustada do classificador empírico.

    Notes
    -----
    Essa implementação busca aproximar a verdadeira distribuição conjunta quando
    as features são categóricas/discretas, atuando como um Random Field de ordem zero.
    """

    def __init__(
            self,
            alpha: float = 1.0,
            use_backoff: bool = False,
            backoff_C: float = 0.5,
            random_state: int = 42,
            prob_clip_eps: float = 1e-6,
    ):
        self.alpha = alpha
        self.use_backoff = use_backoff
        self.backoff_C = backoff_C
        self.random_state = random_state
        self.prob_clip_eps = prob_clip_eps
        self.row_keys = np.array([], dtype=np.dtype("V1"))
        self.row_probabilities = np.array([], dtype=float)
        self.base_probability = 0.5
        self.backoff_model: Optional[Pipeline] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "EmpiricalBinaryModel":
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train, dtype=int)
        row_keys = row_hash_view(X_train)
        unique_keys, inverse = np.unique(row_keys, return_inverse=True)
        total_counts = np.bincount(inverse, minlength=len(unique_keys)).astype(float)
        positive_counts = np.bincount(inverse, weights=y_train, minlength=len(unique_keys)).astype(float)
        self.row_keys = unique_keys
        self.row_probabilities = (positive_counts + self.alpha) / (total_counts + 2.0 * self.alpha)

        self.base_probability = float((np.sum(y_train == 1) + self.alpha) / (len(y_train) + 2.0 * self.alpha))

        if self.use_backoff and len(np.unique(y_train)) == 2:
            self.backoff_model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000,
                            C=self.backoff_C,
                            random_state=self.random_state,
                        ),
                    ),
                ]
            )
            self.backoff_model.fit(np.asarray(X_train, dtype=float), y_train)

        return self

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        X_test = np.asarray(X_test)
        keys = row_hash_view(X_test)
        probabilities = np.full(len(keys), self.base_probability, dtype=float)

        if len(self.row_keys) > 0 and len(keys) > 0:
            positions = np.searchsorted(self.row_keys, keys)
            valid = positions < len(self.row_keys)
            matched = np.zeros(len(keys), dtype=bool)
            matched[valid] = self.row_keys[positions[valid]] == keys[valid]
            probabilities[matched] = self.row_probabilities[positions[matched]]
        else:
            matched = np.zeros(len(keys), dtype=bool)

        if self.backoff_model is not None:
            unseen_mask = ~matched
            if np.any(unseen_mask):
                backoff_probs = self.backoff_model.predict_proba(np.asarray(X_test, dtype=float))[:, 1]
                probabilities[unseen_mask] = backoff_probs[unseen_mask]

        return clip_probs(probabilities, self.prob_clip_eps)


def fit_logistic_model(
        X_train: np.ndarray,
        y_train: np.ndarray,
        config: PipelineConfig,
        random_state: int,
):
    """
    Ajusta um modelo de regressão logística com padronização de features
    e calibração opcional.
    Se existir robustez amostral das classes, aplica calibração probabilística
    sigmoidal visando minimizar o Brier Score e LogLoss.

    Parameters
    ----------
    X_train : np.ndarray
        Covariáveis de treinamento.
    y_train : np.ndarray
        Classes verdadeiras alvo binárias.
    config : PipelineConfig
        Instância contendo a especificação para a calibração de modelos.
    random_state : int
        Semente para consistência probabilística de quebra de empates.

    Returns
    -------
    Estimator
        Um pipeline ajustado compatível com o ecossistema Scikit-Learn.

    Notes
    -----
    A calibração do Platt (metódo 'sigmoid') atua como uma transformação logística
    nas pontuações de margem brutas, melhorando acurácia para predição estrita.
    """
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
    return model


def predict_logistic_probs(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        config: PipelineConfig,
        random_state: int,
) -> np.ndarray:
    """
    Pipeline de ponta-a-ponta que ajusta e computa a probabilidade via regressão logística.
    Encapsula o escalonamento Z-score, treinamento e se encarrega
    de decidir autonomamente (via critério empírico) se aplicará a validação cruzada
    para calibração de probabilidade.

    Parameters
    ----------
    X_train : np.ndarray
        Sinais preditivos de treinamento.
    y_train : np.ndarray
        Classe verdadeira alvo binária para os sinais.
    X_test : np.ndarray
        Sinais preditivos não rotulados de teste.
    config : PipelineConfig
        Hiperparâmetros base da arquitetura.
    random_state : int
        Chave semente para assegurar replicabilidade dos pesos convergidos.

    Returns
    -------
    np.ndarray
        Vetor limitando contendo as probabilidades marginais geradas.

    Notes
    -----
    Esse wrapper encurta e padroniza a geração condicional do fluxo da família
    paramétrica linear exigido pelo comparador principal (pipeline.py).
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train, dtype=int)

    if can_use_calibration(y_train, config.calibration_cv, config.min_class_count_for_calibration):
        model = fit_logistic_model(X_train, y_train, config=config, random_state=random_state)
        return extract_positive_proba(model, X_test)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    clf = LogisticRegression(max_iter=1000, random_state=random_state)
    clf.fit(X_train_scaled, y_train)
    return extract_positive_proba(clf, X_test_scaled)


def fit_naive_bayes_model(
        X_train: np.ndarray,
        y_train: np.ndarray,
        config: PipelineConfig,
):
    """
    Treina o classificador estatístico gerador de Bernoulli Naive Bayes.
    Assume independência condicional estrita dado o alvo temporal. Incorpora
    a calibração isotônica ou sigmoide no pipeline dependendo do volume amostral.

    Parameters
    ----------
    X_train : np.ndarray
        Covariáveis categorizadas/discretizadas temporalmente.
    y_train : np.ndarray
        Variável resposta correspondente aos estados discretos.
    config : PipelineConfig
        Configuração dos limites de calibração cruzada.

    Returns
    -------
    Estimator
        O classificador Bayesiano ajustado (Calibrado ou Tradicional).

    Notes
    -----
    O NB de Bernoulli modela explícita a ausência da *feature* (diferente do NB
    Multinomial). Isso é particularmente relevante na presença/ausência de padrões EEG.
    """
    base_model = BernoulliNB(alpha=1.0, binarize=None)
    if can_use_calibration(y_train, config.calibration_cv, config.min_class_count_for_calibration):
        model = CalibratedClassifierCV(estimator=base_model, method="sigmoid", cv=config.calibration_cv)
    else:
        model = base_model
    model.fit(np.asarray(X_train, dtype=int), np.asarray(y_train, dtype=int))
    return model


def fast_bernoulli_nb_positive_proba(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        alpha: float = 1.0,
        prob_clip_eps: float = 1e-6,
) -> np.ndarray:
    """
    Calcula de forma determinística e vetorizada as probabilidades posteriores
    do Bernoulli Naive Bayes usando Álgebra Linear sem overhead do framework.
    Permite rodar as permutações aos milhares em segundos, aproveitando-se
    de matrizes em C contíguo e Log-Likelihood Conjunto.

    Parameters
    ----------
    X_train : np.ndarray
        Sinais discretos de treinamento (indicadoras binárias).
    y_train : np.ndarray
        Classe temporal alvo.
    X_test : np.ndarray
        Matriz avaliada para predição.
    alpha : float, default=1.0
        Parâmetro de suavização Dirichlet para distribuições geradoras.
    prob_clip_eps : float, default=1e-6
        Limiar epsilon de flutuação e saturação para a Softmax.

    Returns
    -------
    np.ndarray
        Distribuição probabilística para P(Y=1 | X).

    Notes
    -----
    A implementação manual e direta é crucial aqui devido ao tamanho dos loops do
    testes de permutação de bloco, contornando gargalos de instanciação em OOP.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train, dtype=int)

    class_counts = np.bincount(y_train, minlength=2).astype(float)
    if class_counts.sum() == 0:
        return clip_probs(np.full(len(X_test), 0.5, dtype=float), prob_clip_eps)

    feature_count = np.vstack(
        [
            X_train[y_train == 0].sum(axis=0) if np.any(y_train == 0) else np.zeros(X_train.shape[1], dtype=float),
            X_train[y_train == 1].sum(axis=0) if np.any(y_train == 1) else np.zeros(X_train.shape[1], dtype=float),
        ]
    )
    smoothed_prob = (feature_count + alpha) / (class_counts[:, None] + 2.0 * alpha)
    smoothed_prob = clip_probs(smoothed_prob, prob_clip_eps)

    log_prob = np.log(smoothed_prob)
    log_inv_prob = np.log(1.0 - smoothed_prob)
    class_prior = clip_probs(class_counts / class_counts.sum(), prob_clip_eps)
    class_log_prior = np.log(class_prior)

    jll = X_test @ (log_prob - log_inv_prob).T
    jll += class_log_prior + np.sum(log_inv_prob, axis=1)
    jll -= np.max(jll, axis=1, keepdims=True)
    posterior = np.exp(jll)
    posterior /= posterior.sum(axis=1, keepdims=True)
    return clip_probs(posterior[:, 1], prob_clip_eps)


def predict_naive_bayes_probs(
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        config: PipelineConfig,
) -> np.ndarray:
    """
    Roteador de treinamento e predição unificada para o Classificador de Bayes.
    Determina se utilizará a classe instanciada calibrada por validação cruzada
    ou o atalho algébrico vetorizado dependendo das configurações da pipeline.

    Parameters
    ----------
    X_train : np.ndarray
        Dados preditivos observados.
    y_train : np.ndarray
        Vetor alvo das observações.
    X_test : np.ndarray
        Cenários probabilísticos para estimação do classificador.
    config : PipelineConfig
        Configurações ditando o volume amostral para justificar a calibração.

    Returns
    -------
    np.ndarray
        Vetor unidimensional das probabilidades a posteriori.

    Notes
    -----
    Essa função protege a estabilidade de avaliação da métrica ECE (Expected
    Calibration Error) prevenindo Overconfidence gerada pelo NB simples.
    """
    X_train = np.asarray(X_train, dtype=int)
    X_test = np.asarray(X_test, dtype=int)
    y_train = np.asarray(y_train, dtype=int)

    if can_use_calibration(y_train, config.calibration_cv, config.min_class_count_for_calibration):
        model = fit_naive_bayes_model(X_train, y_train, config=config)
        return extract_positive_proba(model, X_test)

    return fast_bernoulli_nb_positive_proba(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        alpha=1.0,
        prob_clip_eps=config.prob_clip_eps,
    )


def fit_empirical_model(
        X_train: np.ndarray,
        y_train: np.ndarray,
        config: PipelineConfig,
        random_state: int,
) -> EmpiricalBinaryModel:
    """
    Função de construção rápida da instância do classificador da tabela de Hash Empírico.
    Gera a instância configurando parâmetros de Laplace e ativa a arquitetura de
    Regressão Cume/Logística (Backoff).

    Parameters
    ----------
    X_train : np.ndarray
        As observações com dimensionalidade fixada do campo Aleatório EEG.
    y_train : np.ndarray
        Labels associados à transição do espaço temporal.
    config : PipelineConfig
        Define comportamento dos hyperparâmetros do modelo não-paramétrico.
    random_state : int
        Semente repassada para eventuais rotinas estocásticas sob a camada logística.

    Returns
    -------
    EmpiricalBinaryModel
        Retorna o modelo de dicionário adaptativo fitado para ser consultado.

    Notes
    -----
    Simplifica a sintaxe da invocação no orquestrador unificado, mantendo interfaces em comum.
    """
    model = EmpiricalBinaryModel(
        alpha=config.alpha_laplace,
        use_backoff=config.use_empirical_backoff,
        backoff_C=config.empirical_backoff_C,
        random_state=random_state,
        prob_clip_eps=config.prob_clip_eps,
    )
    return model.fit(X_train, y_train)


def predict_model_from_arrays(
        model_name: str,
        y_train: np.ndarray,
        y_test_len: int,
        lag_train: np.ndarray,
        lag_test: np.ndarray,
        X_train_eeg: np.ndarray,
        X_test_eeg: np.ndarray,
        X_train_eeg_nb: np.ndarray,
        X_test_eeg_nb: np.ndarray,
        X_train_temporal_eeg: np.ndarray,
        X_test_temporal_eeg: np.ndarray,
        X_train_temporal_eeg_nb: np.ndarray,
        X_test_temporal_eeg_nb: np.ndarray,
        config: PipelineConfig,
        random_state: int,
) -> np.ndarray:
    """
    Orquestrador final que distribui o processamento dependendo do tipo da arquitetura testada.
    Com base na *String* nominando o modelo, despacha os recortes apropriados da matriz de
    design temporal (Espacial puro, Temporal puro, Binarizada por Bayes ou Empírica mista)
    para o respectivo classificador treinado.

    Parameters
    ----------
    model_name : str
        ID explícito do modelo (ex: 'Temporal_Ylag1' ou 'Logistic_TemporalEEG_Calibrated').
    y_train : np.ndarray
        Labels para fit.
    y_test_len : int
        Tamanho de amostras demandado pela janela de teste para dimensionar baseline mean.
    lag_train, lag_test : np.ndarray
        Vetor com atraso autorregressivo temporal.
    X_train_eeg, X_test_eeg : np.ndarray
        Padrões contínuos imputados do EEG.
    X_train_eeg_nb, X_test_eeg_nb : np.ndarray
        Sinais convertidos em ativações discretas/booleanas.
    X_train_temporal_eeg, X_test_temporal_eeg : np.ndarray
        Sinais EEG unificados com defasagem de Lag1 ($Y_{t-1}$).
    X_train_temporal_eeg_nb, X_test_temporal_eeg_nb : np.ndarray
        O mesmo do anterior só que focado em features booleanas.
    config : PipelineConfig
        Todas as diretrizes de penalidade e modelagem globais.
    random_state : int
        Chaveamento determinístico para o modelo local treinado.

    Returns
    -------
    np.ndarray
        A resposta probabilística $P(Y=1 | \text{Feature Space})$ de tamanho (y_test_len, ).

    Notes
    -----
    Centraliza a complexidade da troca (Switch Case) de features permitindo a generalização
    sem interferência na extração ou processamento em massa do loop principal (pipeline.py).
    """
    if model_name == "Baseline_Mean":
        p_train = float(np.mean(y_train))
        return clip_probs(np.full(y_test_len, p_train), config.prob_clip_eps)

    if model_name == "Temporal_Ylag1":
        model = TemporalBinaryModel(alpha=config.alpha_laplace).fit(lag_train.ravel(), y_train)
        return clip_probs(model.predict_proba(lag_test.ravel()), config.prob_clip_eps)

    if model_name == "EmpiricalTable_EEG":
        return fit_empirical_model(X_train_eeg, y_train, config=config, random_state=random_state).predict_proba(
            X_test_eeg)

    if model_name == "NaiveBayes_EEG_Calibrated":
        return predict_naive_bayes_probs(X_train_eeg_nb, y_train, X_test_eeg_nb, config=config)

    if model_name == "Logistic_EEG_Calibrated":
        return predict_logistic_probs(X_train_eeg, y_train, X_test_eeg, config=config, random_state=random_state)

    if model_name == "EmpiricalTable_TemporalEEG":
        return fit_empirical_model(
            X_train_temporal_eeg,
            y_train,
            config=config,
            random_state=random_state,
        ).predict_proba(X_test_temporal_eeg)

    if model_name == "NaiveBayes_TempmuloralEEG_Calibrated":
        return predict_naive_bayes_probs(
            X_train_temporal_eeg_nb,
            y_train,
            X_test_temporal_eeg_nb,
            config=config,
        )

    if model_name == "Logistic_TemporalEEG_Calibrated":
        return predict_logistic_probs(
            X_train_temporal_eeg,
            y_train,
            X_test_temporal_eeg,
            config=config,
            random_state=random_state,
        )

    raise ValueError(f"Modelo não suportado: {model_name}")