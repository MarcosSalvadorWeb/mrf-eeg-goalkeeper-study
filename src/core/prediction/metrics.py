"""
Módulo de métricas de avaliação preditiva e calibração.
Centraliza as funções de cálculo de erro, LogLoss individual e em lote,
Brier score, Expected Calibration Error (ECE) e análise de limiares (thresholds),
para contextos binários e multiclasses.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import EPS
from binary_models import clip_probs
from multiclass_models import clip_probs_multiclass


def binary_logloss_from_probs(
        y_true: np.ndarray,
        probs: np.ndarray,
        prob_clip_eps: float = 1e-6,
) -> float:
    """
    Calcula o LogLoss (Entropia Cruzada Binária) médio do conjunto.
    Avalia a aderência das probabilidades preditas aos eventos reais,
    penalizando severamente predições confiantes e erradas.

    Parameters
    ----------
    y_true : np.ndarray
        Vetor com os rótulos reais binários.
    probs : np.ndarray
        Vetor com as probabilidades preditas para a classe positiva.
    prob_clip_eps : float, default=1e-6
        Limiar de epsilon para evitar log(0) numérico.

    Returns
    -------
    float
        O valor médio da entropia cruzada para as observações.

    Notes
    -----
    A métrica LogLoss é o principal parâmetro de avaliação de incerteza
    no pipeline preditivo probabilístico.
    """
    y_true = np.asarray(y_true, dtype=float)
    probs = clip_probs(probs, prob_clip_eps)
    return float(-np.mean(y_true * np.log(probs) + (1.0 - y_true) * np.log(1.0 - probs)))


def batch_binary_logloss_from_log_probs(
        y_true_batch: np.ndarray,
        log_probs_1: np.ndarray,
        log_probs_0: np.ndarray,
) -> np.ndarray:
    """
    Calcula vetorialmente o LogLoss para blocos de permutações do alvo (Y).
    Projetada para testes estatísticos intensivos, recebe diretamente as
    matrizes de log-probabilidade pré-computadas, mitigando o recálculo do log().

    Parameters
    ----------
    y_true_batch : np.ndarray
        Matriz bidimensional de permutações de rótulos (n_permutations, n_samples).
    log_probs_1 : np.ndarray
        Vetor log-probabilístico base da classe 1.
    log_probs_0 : np.ndarray
        Vetor log-probabilístico base da classe 0.

    Returns
    -------
    np.ndarray
        Vetor contendo o LogLoss médio resultante para cada permutação do lote.

    Notes
    -----
    Essa função é o motor de alta performance que viabiliza o teste exato
    de Wilcoxon/Permutações no módulo de inferência estatística.
    """
    y_true_batch = np.asarray(y_true_batch, dtype=float)
    return -np.mean(y_true_batch * log_probs_1 + (1.0 - y_true_batch) * log_probs_0, axis=1)


def metricas_binarias(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """
    Agrega as principais métricas de desempenho baseadas em ponto de corte e probabilidade.
    Computa curva ROC, Brier score, LogLoss, e pontuações estritas (Acc, F1) usando
    um threshold de corte de 0.5 fixo.

    Parameters
    ----------
    y_true : np.ndarray
        Rótulos verdadeiros das observações.
    probs : np.ndarray
        Probabilidades inferidas (variando de 0 a 1).

    Returns
    -------
    Dict[str, float]
        Dicionário unificado contendo AUC, LogLoss, Brier, Accuracy e F1.

    Notes
    -----
    Em caso de falha de variância (ex: apenas uma classe no conjunto avaliado),
    métricas condicionais como a AUC recebem representação interna via `np.nan`.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = clip_probs(probs)
    preds = (probs >= 0.5).astype(int)

    out = {
        "AUC": np.nan,
        "LogLoss": np.nan,
        "Brier": np.nan,
        "Accuracy": np.nan,
        "F1": np.nan,
    }

    if len(y_true) == 0:
        return out

    try:
        out["AUC"] = float(roc_auc_score(y_true, probs))
    except Exception:
        out["AUC"] = np.nan

    try:
        out["LogLoss"] = binary_logloss_from_probs(y_true, probs)
    except Exception:
        out["LogLoss"] = np.nan

    try:
        out["Brier"] = float(brier_score_loss(y_true, probs))
    except Exception:
        out["Brier"] = np.nan

    out["Accuracy"] = float(accuracy_score(y_true, preds))
    out["F1"] = float(f1_score(y_true, preds, zero_division=0))
    return out


def multiclass_ece(
        y_true: np.ndarray,
        probs: np.ndarray,
        n_bins: int = 10,
) -> Dict[str, float]:
    """
    Calcula o Expected Calibration Error (ECE) e Maximum Calibration Error (MCE) multiclasse.
    Mede a distância ponderada e máxima entre a proporção real de acertos e a
    confiança média reportada pelo modelo para as classes previstas.

    Parameters
    ----------
    y_true : np.ndarray
        Vetor com os inteiros designando as classes reais.
    probs : np.ndarray
        Matriz NxK de probabilidades multiclasse de saída.
    n_bins : int, default=10
        Número de compartimentos equiprováveis para a discretização.

    Returns
    -------
    Dict[str, float]
        Dicionário com o erro esperado (ECE) e máximo (MCE).

    Notes
    -----
    O cálculo multiclasse é reduzido à predição Top-1 de confiança, verificando
    se a predição vencedora do classificador de fato tem acurácia compatível.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = clip_probs_multiclass(probs, EPS)
    if len(y_true) == 0:
        return {"ECE": np.nan, "MCE": np.nan}

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correctness = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    for idx in range(n_bins):
        left = bin_edges[idx]
        right = bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences >= left) & (confidences < right)
        if not np.any(mask):
            continue
        mean_conf = float(np.mean(confidences[mask]))
        mean_acc = float(np.mean(correctness[mask]))
        error = abs(mean_conf - mean_acc)
        ece += (np.sum(mask) / len(y_true)) * error
        mce = max(mce, error)
    return {"ECE": float(ece), "MCE": float(mce)}


def metricas_multiclasse(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """
    Agrega funções de avaliação de matrizes probabilísticas NxC (Multiclasse).
    Calcula LogLoss usando cross-entropy estendida, e métricas macro-averaging
    (Precision, Recall, F1) e One-vs-Rest AUC.

    Parameters
    ----------
    y_true : np.ndarray
        Rótulos multiclasse categóricos inteiros.
    probs : np.ndarray
        Matriz de probabilidades estritamente normalizadas (soma 1).

    Returns
    -------
    Dict[str, float]
        Dicionário contendo as representações escalares das 7 métricas principais.

    Notes
    -----
    Para o Brier Score Multiclasse generalizado, o cálculo mede a distância
    quadrática entre o vetor probabilístico real codificado One-Hot e a inferência.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = clip_probs_multiclass(probs, EPS)
    preds = np.argmax(probs, axis=1)
    out = {
        "AUC": np.nan,
        "LogLoss": np.nan,
        "Brier": np.nan,
        "Accuracy": np.nan,
        "F1": np.nan,
        "Precision": np.nan,
        "Recall": np.nan,
    }
    if len(y_true) == 0:
        return out

    classes = np.array([0, 1, 2], dtype=int)
    try:
        out["LogLoss"] = float(log_loss(y_true, probs, labels=classes.tolist()))
    except Exception:
        out["LogLoss"] = np.nan

    try:
        one_hot = np.eye(len(classes), dtype=float)[y_true]
        out["Brier"] = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    except Exception:
        out["Brier"] = np.nan

    try:
        out["AUC"] = float(roc_auc_score(y_true, probs, labels=classes.tolist(), average="macro", multi_class="ovr"))
    except Exception:
        out["AUC"] = np.nan

    out["Accuracy"] = float(accuracy_score(y_true, preds))
    out["F1"] = float(f1_score(y_true, preds, average="macro", zero_division=0))
    out["Precision"] = float(precision_score(y_true, preds, average="macro", zero_division=0))
    out["Recall"] = float(recall_score(y_true, preds, average="macro", zero_division=0))
    return out


def predict_multiclass_with_confidence_threshold(probs: np.ndarray, threshold: float) -> np.ndarray:
    """
    Simula uma heurística de predição multiclasse conservadora com abstenção.
    Atribui a classe de maior probabilidade apenas se a confiança da referida classe
    ultrapassar o `threshold`. Caso contrário, mapeia para -1 (classe indefinida).

    Parameters
    ----------
    probs : np.ndarray
        Matriz das probabilidades empíricas multiclasse.
    threshold : float
        Limiar base de aceitação confessional da classe dominante.

    Returns
    -------
    np.ndarray
        Vetor de predições discretas, onde a classe de menor certeza vira abstenção (-1).

    Notes
    -----
    Essa utilidade ajuda a identificar a troca de desempenho real em aplicações críticas
    onde a incerteza probabilística deve sugerir abstenção do sistema.
    """
    probs = clip_probs_multiclass(probs, EPS)
    preds = np.argmax(probs, axis=1).astype(int)
    confidences = np.max(probs, axis=1)
    preds[confidences < threshold] = -1
    return preds


def compute_multiclass_threshold_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """
    Otimiza e calcula as variações do F1-score macro dada uma busca linear no limiar de confiança.
    Avalia como a abstenção (-1) via `predict_multiclass_with_confidence_threshold` altera
    o tradeoff estatístico multiclasse.

    Parameters
    ----------
    y_true : np.ndarray
        Alvos verdadeiros da classificação.
    probs : np.ndarray
        Predição de matriz probabilística do modelo.

    Returns
    -------
    Dict[str, float]
        Propriedades maximizadas de limiar (Threshold) reportando o F1 atingido.

    Notes
    -----
    A implementação baseia-se em uma busca exaustiva restrita a todos os valores
    reais expressos na saída do próprio modelo como candidatas ao limiar de corte ótimo.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = clip_probs_multiclass(probs, EPS)
    classes = np.array([0, 1, 2], dtype=int)
    out = {
        "best_threshold_f1": np.nan,
        "best_f1": np.nan,
        "best_threshold_youden": np.nan,
        "best_youden_j": np.nan,
        "F1_at_0.5": np.nan,
        "F1_at_best_threshold": np.nan,
    }
    if len(y_true) == 0:
        return out

    try:
        preds_default = predict_multiclass_with_confidence_threshold(probs, 0.5)
        out["F1_at_0.5"] = float(
            f1_score(y_true, preds_default, labels=classes.tolist(), average="macro", zero_division=0)
        )

        confidences = np.max(probs, axis=1)
        thresholds = np.unique(np.concatenate(([0.5, 1.0], confidences)))
        best_threshold = np.nan
        best_f1 = -np.inf
        for threshold in thresholds:
            preds = predict_multiclass_with_confidence_threshold(probs, float(threshold))
            macro_f1 = float(f1_score(y_true, preds, labels=classes.tolist(), average="macro", zero_division=0))
            if macro_f1 > best_f1 + EPS:
                best_f1 = macro_f1
                best_threshold = float(threshold)

        if np.isfinite(best_f1):
            out["best_threshold_f1"] = best_threshold
            out["best_f1"] = best_f1
            out["F1_at_best_threshold"] = best_f1
    except Exception:
        pass
    return out


def per_observation_logloss(y_true: np.ndarray, probs: np.ndarray, prob_clip_eps: float = 1e-6) -> np.ndarray:
    """
    Calcula o resíduo/custo LogLoss de forma granular para cada observação pontual.
    Mapeamento 1-para-1 ideal para conduzir testes de hipótese pareados como
    o de Wilcoxon ou T-test sobre o diferencial de distribuições.

    Parameters
    ----------
    y_true : np.ndarray
        Identidade binária observada.
    probs : np.ndarray
        Grau probabilístico emitido para Y=1.
    prob_clip_eps : float, default=1e-6
        Limitação do contorno numérico do Logaritmo natural.

    Returns
    -------
    np.ndarray
        Vetor com a penalização por Entropia Cruzada alinhado amostra a amostra.

    Notes
    -----
    Essa função foca na decomposição estrita observação-a-observação para capturar
    heterocedasticidade e variações no ganho da série temporal (sinal EEG).
    """
    y_true = np.asarray(y_true, dtype=float)
    probs = clip_probs(probs, prob_clip_eps)
    return -(y_true * np.log(probs) + (1.0 - y_true) * np.log(1.0 - probs))


def per_observation_multiclass_logloss(
        y_true: np.ndarray,
        probs: np.ndarray,
        prob_clip_eps: float = 1e-6,
        classes: Sequence[int] = (0, 1, 2),
) -> np.ndarray:
    """
    Deriva os custos unitários de predição multiclasse para testes estatísticos locais.
    Isola e extrai da matriz unicamente a probabilidade inferida para a verdadeira
    classe Y observada em um dado instante `t`.

    Parameters
    ----------
    y_true : np.ndarray
        Posição escalar real das classes.
    probs : np.ndarray
        Saídas matriciais das classes concorrentes.
    prob_clip_eps : float, default=1e-6
        Saturação do valor probabilístico.
    classes : Sequence[int], default=(0, 1, 2)
        Universo base em análise (Ex: Esquerda, Meio, Direita).

    Returns
    -------
    np.ndarray
        Penalidade individual contendo `-log( P(y=true|X) )`.

    Notes
    -----
    Atribui explicitamente NaN às observações ruidosas com correspondência
    estranha (não mapeadas pelo conjunto).
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = clip_probs_multiclass(probs, prob_clip_eps)
    class_to_pos = {int(cls): idx for idx, cls in enumerate(classes)}
    class_positions = np.array([class_to_pos.get(int(value), -1) for value in y_true], dtype=int)
    losses = np.full(len(y_true), np.nan, dtype=float)
    valid = class_positions >= 0
    if np.any(valid):
        losses[valid] = -np.log(probs[np.arange(len(y_true))[valid], class_positions[valid]])
    return losses


def per_observation_logloss_for_probs(
        y_true: np.ndarray,
        probs: np.ndarray,
        prob_clip_eps: float = 1e-6,
) -> np.ndarray:
    """
    Roteador automático de avaliação de granularidade individual.
    Identifica dinamicamente pelo shape do tensor predito se deve acionar
    a análise univariada (Binária) ou matricial (Multiclasse).

    Parameters
    ----------
    y_true : np.ndarray
        Vetor com observações rotuladas.
    probs : np.ndarray
        Variável contendo distribuição 1D ou 2D preditiva.
    prob_clip_eps : float, default=1e-6
        Regulador da penalidade extrema Logaritímica.

    Returns
    -------
    np.ndarray
        Penalidade em LogLoss alinhada por índice a cada amostra.

    Notes
    -----
    Simplifica grandemente o fluxo orquestrador dos testes de comparação
    pareada contidos na função de estatística inferencial do projeto.
    """
    probs = np.asarray(probs, dtype=float)
    if probs.ndim == 2:
        return per_observation_multiclass_logloss(y_true, probs, prob_clip_eps=prob_clip_eps)
    return per_observation_logloss(y_true, probs, prob_clip_eps=prob_clip_eps)


def expected_calibration_error(
        y_true: np.ndarray,
        probs: np.ndarray,
        n_bins: int = 10,
) -> Dict[str, object]:
    """
    Analisa empiricamente a calibração do modelo Binário extraindo a curva de confiabilidade.
    Mapeia os vieses nas sub-bandas discretas gerando artefatos que expõem
    o super ou sub-ajuste (over/underconfidence) do classificador em relação ao
    cenário empírico base.

    Parameters
    ----------
    y_true : np.ndarray
        Rótulos originais da amostra.
    probs : np.ndarray
        Predição em margem bruta probabilística 1D.
    n_bins : int, default=10
        Faixas simétricas percentuais divididas [0.0, 1.0].

    Returns
    -------
    Dict[str, object]
        Dicionário com o escalar ponderado global 'ECE', máximo erro 'MCE'
        e dicionário contendo as listas da curva segmentada 'curve_rows'.

    Notes
    -----
    O campo 'curve_rows' encapsula os metadados necessários para plotar diretamente
    um gráfico de Diagrama de Confiabilidade (Reliability Curve) gerado por script.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = clip_probs(probs)
    if len(y_true) == 0:
        return {"ECE": np.nan, "MCE": np.nan, "curve_rows": []}

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    curve_rows: List[Dict[str, object]] = []

    for idx in range(n_bins):
        left = bin_edges[idx]
        right = bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (probs >= left) & (probs <= right)
        else:
            mask = (probs >= left) & (probs < right)

        if not np.any(mask):
            continue

        y_bin = y_true[mask]
        p_bin = probs[mask]
        frac_pos = float(np.mean(y_bin))
        mean_prob = float(np.mean(p_bin))
        bin_error = abs(frac_pos - mean_prob)
        weight = float(len(y_bin) / len(y_true))
        ece += weight * bin_error
        mce = max(mce, bin_error)
        curve_rows.append(
            {
                "BinLower": float(left),
                "BinUpper": float(right),
                "BinCount": int(len(y_bin)),
                "MeanPredicted": mean_prob,
                "ObservedRate": frac_pos,
                "AbsCalibrationGap": float(bin_error),
            }
        )

    return {"ECE": float(ece), "MCE": float(mce), "curve_rows": curve_rows}


def compute_threshold_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """
    Procura exaustivamente o Limiar de Separação (Decision Threshold) empírico ótimo
    guiando-se pela otimização geométrica nas curvas Precision-Recall (P-R) e ROC.

    Identifica as estatísticas derivadas como a pontuação Youden's J máxima
    e F1-Score com base na curva avaliada, mapeando robustamente assimetrias nos
    custos de Falso Positivo e Negativo.

    Parameters
    ----------
    y_true : np.ndarray
        Matriz das características reais (Golden label).
    probs : np.ndarray
        O classificador operando fora da zona estrita de threshold 0.5.

    Returns
    -------
    Dict[str, float]
        Propriedades maximizadas de precisão, threshold Youden e F1 alternativo ótimo.

    Notes
    -----
    Essa rotina ignora exceções numéricas internas para garantir que não interromperá
    o fluxo geral do pipeline. Em caso de singularidade matricial as métricas
    tornam-se `np.nan`.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = clip_probs(probs)
    preds_default = (probs >= 0.5).astype(int)
    out = {
        "best_threshold_f1": np.nan,
        "best_f1": np.nan,
        "best_threshold_youden": np.nan,
        "best_youden_j": np.nan,
        "F1_at_0.5": float(f1_score(y_true, preds_default, zero_division=0)) if len(y_true) > 0 else np.nan,
        "F1_at_best_threshold": np.nan,
    }
    if len(y_true) == 0:
        return out

    try:
        precision, recall, thresholds = precision_recall_curve(y_true, probs)
        if thresholds.size > 0:
            f1_scores = 2.0 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], EPS)
            best_idx = int(np.nanargmax(f1_scores))
            out["best_threshold_f1"] = float(thresholds[best_idx])
            out["best_f1"] = float(f1_scores[best_idx])
            out["F1_at_best_threshold"] = float(f1_scores[best_idx])
    except Exception:
        pass

    try:
        fpr, tpr, roc_thresholds = roc_curve(y_true, probs)
        if roc_thresholds.size > 0:
            youden = tpr - fpr
            best_idx = int(np.nanargmax(youden))
            out["best_threshold_youden"] = float(roc_thresholds[best_idx])
            out["best_youden_j"] = float(youden[best_idx])
    except Exception:
        pass
    return out