"""
Orquestrador central do Pipeline de Predição Probabilística de EEG.
Carrega os dados, gerencia vizinhanças espaciais, particiona séries temporais,
despacha as predições para os submódulos adequados e executa testes estatísticos
em paralelo. Ao fim, compila os resultados em tabelas consolidadas e gráficos.
"""
from __future__ import annotations

import argparse
import ast
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple
from sklearn.metrics import precision_score, recall_score, average_precision_score, f1_score, accuracy_score

import numpy as np
import pandas as pd

from config import (
    ALL_MULTICLASS_MODELS,
    ALL_TARGETS,
    BINARY_TARGETS,
    DATA_DIR,
    DEFAULT_BINARY_MODELS,
    DEFAULT_CONFIG,
    DEFAULT_MULTICLASS_MODELS,
    EPS,
    GK_NEIGHBOR_FEATURE_SETS,
    MULTICLASS_EMPIRICAL_TEMPORAL_MODEL,
    MULTICLASS_LAG1_REFERENCE_MODEL,
    MULTICLASS_OVO_TEMPORAL_UNION_MODEL,
    MULTICLASS_OVR_TEMPORAL_UNION_MODEL,
    MULTICLASS_TARGETS,
    MULTICLASS_TEMPORAL_BASE_MODEL,
    MULTICLASS_TEMPORAL_FULL_MODEL,
    PT_TARGET_ALIAS,
    SCRIPT_TEST_MODE,
    TARGET_TO_GK,
    TEST_DATA_DIR,
    TEST_MODE_DEFAULTS,
    MulticlassFeatureSetData,
    MulticlassTargetData,
    PipelineConfig,
    TargetData,
    VolunteerResult,
)
from binary_models import (
    clip_probs,
    predict_model_from_arrays,
)
from metrics import (
    compute_multiclass_threshold_metrics,
    compute_threshold_metrics,
    expected_calibration_error,
    metricas_binarias,
    metricas_multiclasse,
    multiclass_ece,
)
from multiclass_models import (
    EmpiricalMulticlassModel,
    TemporalMulticlassModel,
    build_ovo_multiclass_probs,
    build_ovr_logistic_probs,
    clip_probs_multiclass,
    predict_directional_gk_probs,
    predict_multiclass_logistic_probs,
)
from statistical_tests import (
    conclusion_from_pvalue,
    delta_logloss_permutation_test,
    extract_paired_gain_pvalues,
    multiclass_comparison_conclusion,
    paired_gain_tests,
    paired_logloss_comparison_stats,
    per_observation_multiclass_logloss,
    permutation_pvalues_binary,
    stable_seed,
    temporal_gain_conclusion,
    x_permutation_retrain_logloss_test,
)


def _parse_list(value) -> List[str]:
    """
    Decodifica com segurança representações literais de listas no pandas DataFrame.
    Garante resiliência ao interpretar as colunas do CSV de vizinhanças que podem
    ser lidas como strings.
    """
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        except Exception:
            return []
    return []


def canonical_target_name(name: str) -> Optional[str]:
    """
    Normaliza nomes de variáveis alvo, convertendo aliases de entrada para o padrão canônico.
    Assegura que o pipeline entenda traduções como 'bin_esquerda' como 'bin_left'.
    """
    if name is None:
        return None
    lowered = str(name).strip().lower()
    if lowered in ALL_TARGETS:
        return lowered
    return PT_TARGET_ALIAS.get(lowered)


def resolve_neighbors_csv(path: Optional[Path]) -> Path:
    """
    Localiza ativamente a tabela de vizinhos calibra se o caminho explícito falhar.
    """
    if path is not None and path.exists():
        return path

    preferred_candidates = [
        TEST_DATA_DIR / "metricas_finais_cv_calibrado.csv",
        DATA_DIR / "metrics" / "Estimação" / "metricas_finais_cv_calibrado.csv",
    ]
    for candidate in preferred_candidates:
        if candidate.exists():
            return candidate

    searched_paths = "\n".join(f"- {candidate}" for candidate in preferred_candidates)
    raise FileNotFoundError(
        "CSV de vizinhanças não encontrado. Verifique um destes caminhos:\n"
        f"{searched_paths}"
    )


def normalize_targets(requested_targets: Optional[Sequence[str]]) -> List[str]:
    """
    Valida e normaliza uma lista de targets fornecida pelo usuário.
    """
    if requested_targets is None:
        return list(DEFAULT_CONFIG.targets or [])

    normalized: List[str] = []
    for target in requested_targets:
        canon = canonical_target_name(target)
        if canon is None:
            raise ValueError(f"Target não suportado: {target}")
        if canon not in normalized:
            normalized.append(canon)
    return normalized


def normalize_model_names(
        requested: Optional[Sequence[str]],
        allowed: Sequence[str],
        *,
        label: str,
) -> List[str]:
    """
    Filtra as nomenclaturas dos modelos requisitados mantendo compatibilidade
    estrita contra o conjunto de instâncias disponíveis.
    """
    allowed_set = set(allowed)
    if requested is None:
        return list(allowed)

    normalized: List[str] = []
    for model_name in requested:
        model = str(model_name).strip()
        if model not in allowed_set:
            raise ValueError(f"{label} não suportado: {model}")
        if model not in normalized:
            normalized.append(model)
    return normalized


def load_neighbors_table(csv_path: Path) -> pd.DataFrame:
    """
    Ingere a matriz de vizinhanças mapeadas e a converte para o formato interno.
    """
    df = pd.read_csv(csv_path)
    required = {"ID", "Variavel", "vizinhos"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes no CSV de vizinhanças: {sorted(missing)}")

    out = df.copy()
    out["ID"] = out["ID"].astype(str)
    out["target_canonico"] = out["Variavel"].map(canonical_target_name)
    out["vizinhos_lista"] = out["vizinhos"].map(_parse_list)
    out = out[out["vizinhos_lista"].map(len) > 0].copy()
    return out.reset_index(drop=True)


def build_neighbors_lookup(df_neighbors: pd.DataFrame) -> Dict[str, Dict[str, List[str]]]:
    """
    Constrói a tabela de consulta hash para os vizinhos por paciente (ID) e por Alvo.
    """
    lookup: Dict[str, Dict[str, List[str]]] = {}
    for _, row in df_neighbors.iterrows():
        volunteer_id = str(row["ID"])
        target = row["target_canonico"]
        neighbors = list(row["vizinhos_lista"])
        lookup.setdefault(volunteer_id, {})
        if "_generic" not in lookup[volunteer_id]:
            lookup[volunteer_id]["_generic"] = neighbors
        if target in BINARY_TARGETS and target not in lookup[volunteer_id]:
            lookup[volunteer_id][target] = neighbors
    return lookup


def select_neighbors_for_target(
        volunteer_lookup: Dict[str, List[str]],
        target: str,
        eeg_columns: Sequence[str],
) -> List[str]:
    """
    Filtra ativamente os vizinhos daquele alvo descartando colunas inválidas
    que não estejam efetivamente no dado de EEG do sujeito.
    """
    neighbors = volunteer_lookup.get(target)
    if not neighbors:
        neighbors = volunteer_lookup.get("_generic", [])
    return [col for col in neighbors if col in eeg_columns]


def select_union_neighbors_for_gk(
        volunteer_lookup: Dict[str, List[str]],
        eeg_columns: Sequence[str],
) -> List[str]:
    """
    Combina (Merge em União) todos os conjuntos de vizinhos binários identificados
    para formar o super-conjunto de preditores do classificador global Goleiro (gk_ch).
    """
    neighbors_union = []
    seen = set()
    for target in BINARY_TARGETS:
        for col in volunteer_lookup.get(target, []):
            if col in eeg_columns and col not in seen:
                neighbors_union.append(col)
                seen.add(col)
    return neighbors_union


def select_neighbor_sets_for_gk(
        volunteer_lookup: Dict[str, List[str]],
        eeg_columns: Sequence[str],
) -> Dict[str, List[str]]:
    """
    Acumula em um Dicionário todos os sub-recortes direcionais e a união
    para abastecer as variantes de Modelos Multiclasse (OvR, OvO, Multinomial).
    """
    neighbor_sets: Dict[str, List[str]] = {}
    for _, feature_key, target in GK_NEIGHBOR_FEATURE_SETS:
        neighbors = [
            col
            for col in volunteer_lookup.get(target, [])
            if col in eeg_columns
        ]
        if neighbors:
            neighbor_sets[feature_key] = neighbors

    union_neighbors = select_union_neighbors_for_gk(volunteer_lookup, eeg_columns)
    if union_neighbors:
        neighbor_sets["union_neighbors"] = union_neighbors
    return neighbor_sets


def load_subject_data(config: PipelineConfig, volunteer_id: str) -> Dict[str, pd.DataFrame]:
    """
    Acessa o disco do projeto resgatando dados do sinal Graph e Comportamento pareados.
    """
    eeg_default_path = config.data_dir / f"{volunteer_id}graph_input.csv"
    behavior_path = config.data_dir / f"{volunteer_id}behavior.csv"

    eeg_path = eeg_default_path
    if not eeg_path.exists():
        raise FileNotFoundError(f"EEG não encontrado para {volunteer_id}: {eeg_path}")
    if not behavior_path.exists():
        raise FileNotFoundError(f"Comportamento não encontrado para {volunteer_id}: {behavior_path}")

    eeg = pd.read_csv(eeg_path)
    behavior = pd.read_csv(behavior_path)
    return {"eeg": eeg, "comportamento": behavior, "id": volunteer_id}


def prepare_base_dataframe(subject_data: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, List[str]]:
    """
    Mescla e pré-processa as instâncias de Comportamento e de EEG numa grade comum de tempo.
    Implementa computação de Lag temporal ($t-1$) e quebra a variável nominal do
    goleiro em indicadoras binárias (bin_left, bin_center, bin_right).
    """
    eeg = subject_data["eeg"].copy()
    behavior = subject_data["comportamento"].copy()
    n = min(len(eeg), len(behavior))
    if n == 0:
        return pd.DataFrame(), []

    eeg = eeg.iloc[:n].reset_index(drop=True)
    behavior = behavior.iloc[:n].reset_index(drop=True)
    eeg_columns = list(eeg.columns)

    df = pd.DataFrame({"time_idx": np.arange(n, dtype=int)})
    for column in eeg_columns:
        df[column] = pd.to_numeric(eeg[column], errors="coerce")

    if "gk_ch" not in behavior.columns:
        raise ValueError("A coluna 'gk_ch' é obrigatória no arquivo de comportamento.")

    df["gk_ch"] = pd.to_numeric(behavior["gk_ch"], errors="coerce")
    df = df[df["gk_ch"].isin([0, 1, 2])].copy().reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(), eeg_columns

    df["gk_ch"] = df["gk_ch"].astype(int)
    df["gk_ch_lag1"] = df["gk_ch"].shift(1)
    for target, cls in TARGET_TO_GK.items():
        df[target] = (df["gk_ch"] == cls).astype(int)
        df[f"{target}_lag1"] = df[target].shift(1)

    df = df.dropna(subset=["gk_ch_lag1"] + [f"{target}_lag1" for target in BINARY_TARGETS]).reset_index(drop=True)
    df["gk_ch_lag1"] = df["gk_ch_lag1"].astype(int)
    for target in BINARY_TARGETS:
        df[f"{target}_lag1"] = df[f"{target}_lag1"].astype(int)
    return df, eeg_columns


def split_temporal(df: pd.DataFrame, train_fraction: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Realiza o particionamento temporal para validação sem quebra do eixo do tempo.
    """
    cut = int(len(df) * train_fraction)
    train_df = df.iloc[:cut].copy().reset_index(drop=True)
    test_df = df.iloc[cut:].copy().reset_index(drop=True)
    return train_df, test_df


def impute_with_train_median(
        X_train: np.ndarray,
        X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Saneamento de covariantes incompletas aplicando Imputação baseada na Mediana de Treino.
    Garante que vazamentos de informações (data leakage) não ocorram para as amostras
    do conjunto futuro.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)

    medians = np.nanmedian(X_train, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)

    X_train_imp = np.where(np.isnan(X_train), medians, X_train)
    X_test_imp = np.where(np.isnan(X_test), medians, X_test)
    return X_train_imp, X_test_imp


def prepare_bernoulli_features(X: np.ndarray) -> np.ndarray:
    """
    Converte variáveis físicas contínuas em indicadores Boleanos ativacionais.
    Mapeia os dados flutuantes em espaços categóricos [0, 1] compatibilizando
    com Naive Bayes e Tabelas Empíricas baseadas em Hash.
    """
    X = np.asarray(X, dtype=float)
    finite = X[np.isfinite(X)]
    if finite.size == 0:
        return np.zeros_like(X, dtype=int)

    rounded = np.round(finite, 8)
    if np.all(np.isin(np.unique(rounded), [0.0, 1.0])):
        return np.rint(X).astype(int)

    return (X != 0).astype(int)


def prepare_target_data(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target: str,
        neighbors: Sequence[str],
) -> TargetData:
    """
    Agrupa as partições e constrói as representações da matriz binária de design X.
    Processa todos os cruzamentos possíveis demandados pelo pipeline (Lag acoplado,
    Binarização NB, Variáveis contínuas puras).
    """
    lag_col = f"{target}_lag1"

    y_train = train_df[target].to_numpy(dtype=int)
    y_test = test_df[target].to_numpy(dtype=int)
    test_idx = test_df["time_idx"].to_numpy(dtype=int)

    X_train_eeg_raw = train_df[list(neighbors)].to_numpy(dtype=float)
    X_test_eeg_raw = test_df[list(neighbors)].to_numpy(dtype=float)
    X_train_eeg, X_test_eeg = impute_with_train_median(X_train_eeg_raw, X_test_eeg_raw)

    lag_train = train_df[lag_col].to_numpy(dtype=int).reshape(-1, 1)
    lag_test = test_df[lag_col].to_numpy(dtype=int).reshape(-1, 1)

    X_train_temporal_eeg = np.hstack([lag_train.astype(float), X_train_eeg])
    X_test_temporal_eeg = np.hstack([lag_test.astype(float), X_test_eeg])

    X_train_eeg_nb = prepare_bernoulli_features(X_train_eeg)
    X_test_eeg_nb = prepare_bernoulli_features(X_test_eeg)
    X_train_temporal_eeg_nb = np.hstack([lag_train, X_train_eeg_nb])
    X_test_temporal_eeg_nb = np.hstack([lag_test, X_test_eeg_nb])

    return TargetData(
        y_train=y_train,
        y_test=y_test,
        test_idx=test_idx,
        lag_train=lag_train,
        lag_test=lag_test,
        X_train_eeg=X_train_eeg,
        X_test_eeg=X_test_eeg,
        X_train_eeg_nb=X_train_eeg_nb,
        X_test_eeg_nb=X_test_eeg_nb,
        X_train_temporal_eeg=X_train_temporal_eeg,
        X_test_temporal_eeg=X_test_temporal_eeg,
        X_train_temporal_eeg_nb=X_train_temporal_eeg_nb,
        X_test_temporal_eeg_nb=X_test_temporal_eeg_nb,
    )


def prepare_multiclass_target_data(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        neighbor_sets: Dict[str, Sequence[str]],
) -> MulticlassTargetData:
    """
    Constrói a estrutura aglutinadora X Multiclasse processando cruzamentos paralelos
    de direções unidas e sub-bases direcionais simultaneamente.
    """
    y_train = train_df["gk_ch"].to_numpy(dtype=int)
    y_test = test_df["gk_ch"].to_numpy(dtype=int)
    test_idx = test_df["time_idx"].to_numpy(dtype=int)

    lag_train = train_df["gk_ch_lag1"].to_numpy(dtype=int).reshape(-1, 1)
    lag_test = test_df["gk_ch_lag1"].to_numpy(dtype=int).reshape(-1, 1)
    feature_data: Dict[str, MulticlassFeatureSetData] = {}

    for feature_key, neighbors in neighbor_sets.items():
        feature_neighbors = list(neighbors)
        X_train_raw = train_df[feature_neighbors].to_numpy(dtype=float)
        X_test_raw = test_df[feature_neighbors].to_numpy(dtype=float)
        X_train, X_test = impute_with_train_median(X_train_raw, X_test_raw)
        X_train_bin = prepare_bernoulli_features(X_train)
        X_test_bin = prepare_bernoulli_features(X_test)

        feature_data[feature_key] = MulticlassFeatureSetData(
            feature_set=feature_key,
            neighbors=feature_neighbors,
            X_train=X_train,
            X_test=X_test,
            X_train_temporal=np.hstack([lag_train.astype(float), X_train]),
            X_test_temporal=np.hstack([lag_test.astype(float), X_test]),
            X_train_bin=X_train_bin,
            X_test_bin=X_test_bin,
            X_train_temporal_bin=np.hstack([lag_train, X_train_bin]),
            X_test_temporal_bin=np.hstack([lag_test, X_test_bin]),
        )

    if "union_neighbors" not in feature_data:
        raise ValueError("Feature set union_neighbors ausente para gk_ch.")

    union_data = feature_data["union_neighbors"]

    return MulticlassTargetData(
        y_train=y_train,
        y_test=y_test,
        test_idx=test_idx,
        lag_train=lag_train,
        lag_test=lag_test,
        X_train_union=union_data.X_train,
        X_test_union=union_data.X_test,
        X_train_temporal_union=union_data.X_train_temporal,
        X_test_temporal_union=union_data.X_test_temporal,
        X_train_union_bin=union_data.X_train_bin,
        X_test_union_bin=union_data.X_test_bin,
        X_train_temporal_union_bin=union_data.X_train_temporal_bin,
        X_test_temporal_union_bin=union_data.X_test_temporal_bin,
        feature_sets=feature_data,
    )


def build_multiclass_temporal_gain_test_row(
        volunteer_id: str,
        target: str,
        y_true: np.ndarray,
        base_probs: np.ndarray,
        full_probs: np.ndarray,
        config: PipelineConfig,
        rng: np.random.Generator,
        base_model: str = MULTICLASS_TEMPORAL_BASE_MODEL,
        full_model: str = MULTICLASS_TEMPORAL_FULL_MODEL,
) -> Dict[str, object]:
    """
    Agrega inferências probabilísticas formatando a linha da tabela que opõe a
    previsão Temporal Nula contra a previsão Integrada (Sinal EEG + Temporal).
    """
    base_metrics = metricas_multiclasse(y_true, base_probs)
    full_metrics = metricas_multiclasse(y_true, full_probs)
    base_calibration = multiclass_ece(y_true, base_probs, n_bins=config.calibration_bins)
    full_calibration = multiclass_ece(y_true, full_probs, n_bins=config.calibration_bins)
    paired_rows = paired_gain_tests(
        y_true=y_true,
        reference_probs=base_probs,
        model_probs=full_probs,
        config=config,
        rng=rng,
    )
    pvalues = extract_paired_gain_pvalues(paired_rows)
    base_losses = per_observation_multiclass_logloss(y_true, base_probs, config.prob_clip_eps)
    full_losses = per_observation_multiclass_logloss(y_true, full_probs, config.prob_clip_eps)
    valid = np.isfinite(base_losses) & np.isfinite(full_losses)
    deltas = base_losses[valid] - full_losses[valid]

    base_logloss = base_metrics["LogLoss"]
    full_logloss = full_metrics["LogLoss"]
    skill_score = np.nan
    if np.isfinite(base_logloss) and base_logloss != 0 and np.isfinite(full_logloss):
        skill_score = float(1.0 - (full_logloss / base_logloss))

    mean_delta = float(np.mean(deltas)) if len(deltas) > 0 else np.nan
    median_delta = float(np.median(deltas)) if len(deltas) > 0 else np.nan
    delta_accuracy = (
        float(full_metrics["Accuracy"] - base_metrics["Accuracy"])
        if np.isfinite(full_metrics["Accuracy"]) and np.isfinite(base_metrics["Accuracy"])
        else np.nan
    )
    delta_f1 = (
        float(full_metrics["F1"] - base_metrics["F1"])
        if np.isfinite(full_metrics["F1"]) and np.isfinite(base_metrics["F1"])
        else np.nan
    )

    return {
        "ID": volunteer_id,
        "Target": target,
        "BaseModel": base_model,
        "FullModel": full_model,
        "N": int(len(deltas)),
        "BaseLogLoss": base_logloss,
        "FullLogLoss": full_logloss,
        "MeanDeltaLogLoss": mean_delta,
        "MedianDeltaLogLoss": median_delta,
        "SkillScore": skill_score,
        "BaseAccuracy": base_metrics["Accuracy"],
        "FullAccuracy": full_metrics["Accuracy"],
        "DeltaAccuracy": delta_accuracy,
        "BaseF1": base_metrics["F1"],
        "FullF1": full_metrics["F1"],
        "DeltaF1": delta_f1,
        "BaseBrier": base_metrics["Brier"],
        "FullBrier": full_metrics["Brier"],
        "DeltaBrier": (
            float(base_metrics["Brier"] - full_metrics["Brier"])
            if np.isfinite(base_metrics["Brier"]) and np.isfinite(full_metrics["Brier"])
            else np.nan
        ),
        "BaseECE": base_calibration["ECE"],
        "FullECE": full_calibration["ECE"],
        "DeltaECE": (
            float(base_calibration["ECE"] - full_calibration["ECE"])
            if np.isfinite(base_calibration["ECE"]) and np.isfinite(full_calibration["ECE"])
            else np.nan
        ),
        "PropObsBetter": float(np.mean(deltas > 0)) if len(deltas) > 0 else np.nan,
        "Wilcoxon_p": pvalues["Wilcoxon_p"],
        "Permutation_p": pvalues["Permutation_p"],
        "Ttest_p": pvalues["Ttest_p"],
        "Conclusion": temporal_gain_conclusion(mean_delta, pvalues["Wilcoxon_p"]),
    }


def build_multiclass_model_comparison_row(
        volunteer_id: str,
        target: str,
        comparison_type: str,
        reference_model: str,
        reference_feature_set: str,
        reference_probs: np.ndarray,
        model_name: str,
        model_feature_set: str,
        model_probs: np.ndarray,
        y_true: np.ndarray,
        config: PipelineConfig,
) -> Dict[str, object]:
    """
    Constrói dinamicamente a linha emparelhada contendo todas as descrições paramétricas
    de comparação entre dois modelos multiclasse concorrentes genéricos.
    """
    reference_metrics = metricas_multiclasse(y_true, reference_probs)
    model_metrics = metricas_multiclasse(y_true, model_probs)
    reference_calibration = multiclass_ece(y_true, reference_probs, n_bins=config.calibration_bins)
    model_calibration = multiclass_ece(y_true, model_probs, n_bins=config.calibration_bins)
    paired_stats = paired_logloss_comparison_stats(
        y_true=y_true,
        reference_probs=reference_probs,
        model_probs=model_probs,
        prob_clip_eps=config.prob_clip_eps,
    )

    reference_logloss = reference_metrics["LogLoss"]
    model_logloss = model_metrics["LogLoss"]
    logloss_skill = np.nan
    if np.isfinite(reference_logloss) and reference_logloss != 0 and np.isfinite(model_logloss):
        logloss_skill = float(1.0 - (model_logloss / reference_logloss))

    winner_model = np.nan
    if np.isfinite(reference_logloss) and np.isfinite(model_logloss):
        if model_logloss < reference_logloss:
            winner_model = model_name
        elif model_logloss > reference_logloss:
            winner_model = reference_model
        else:
            winner_model = "tie"

    return {
        "ID": volunteer_id,
        "Target": target,
        "ComparisonType": comparison_type,
        "ReferenceModel": reference_model,
        "ReferenceFeatureSet": reference_feature_set,
        "Model": model_name,
        "FeatureSet": model_feature_set,
        "N": paired_stats["N"],
        "ReferenceLogLoss": reference_logloss,
        "ModelLogLoss": model_logloss,
        "DeltaLogLoss": (
            float(reference_logloss - model_logloss)
            if np.isfinite(reference_logloss) and np.isfinite(model_logloss)
            else np.nan
        ),
        "LogLossSkill": logloss_skill,
        "MeanDeltaLogLoss": paired_stats["MeanDeltaLogLoss"],
        "MedianDeltaLogLoss": paired_stats["MedianDeltaLogLoss"],
        "PropObsBetter": paired_stats["PropObsBetter"],
        "ReferenceBrier": reference_metrics["Brier"],
        "ModelBrier": model_metrics["Brier"],
        "DeltaBrier": (
            float(reference_metrics["Brier"] - model_metrics["Brier"])
            if np.isfinite(reference_metrics["Brier"]) and np.isfinite(model_metrics["Brier"])
            else np.nan
        ),
        "ReferenceAccuracy": reference_metrics["Accuracy"],
        "ModelAccuracy": model_metrics["Accuracy"],
        "DeltaAccuracy": (
            float(model_metrics["Accuracy"] - reference_metrics["Accuracy"])
            if np.isfinite(model_metrics["Accuracy"]) and np.isfinite(reference_metrics["Accuracy"])
            else np.nan
        ),
        "ReferenceF1": reference_metrics["F1"],
        "ModelF1": model_metrics["F1"],
        "DeltaF1": (
            float(model_metrics["F1"] - reference_metrics["F1"])
            if np.isfinite(model_metrics["F1"]) and np.isfinite(reference_metrics["F1"])
            else np.nan
        ),
        "ReferenceAUC": reference_metrics["AUC"],
        "ModelAUC": model_metrics["AUC"],
        "DeltaAUC": (
            float(model_metrics["AUC"] - reference_metrics["AUC"])
            if np.isfinite(model_metrics["AUC"]) and np.isfinite(reference_metrics["AUC"])
            else np.nan
        ),
        "ReferenceECE": reference_calibration["ECE"],
        "ModelECE": model_calibration["ECE"],
        "DeltaECE": (
            float(reference_calibration["ECE"] - model_calibration["ECE"])
            if np.isfinite(reference_calibration["ECE"]) and np.isfinite(model_calibration["ECE"])
            else np.nan
        ),
        "WinnerModel": winner_model,
        "WilcoxonStatistic": paired_stats["WilcoxonStatistic"],
        "Wilcoxon_p": paired_stats["Wilcoxon_p"],
        "TtestStatistic": paired_stats["TtestStatistic"],
        "Ttest_p": paired_stats["Ttest_p"],
        "Conclusion": multiclass_comparison_conclusion(
            paired_stats["MeanDeltaLogLoss"],
            paired_stats["Wilcoxon_p"],
        ),
    }


def build_multiclass_model_comparison_rows(
        volunteer_id: str,
        target: str,
        y_true: np.ndarray,
        predictions: Dict[str, Tuple[str, np.ndarray]],
        config: PipelineConfig,
) -> List[Dict[str, object]]:
    """
    Controlador iterativo que invoca o `build_multiclass_model_comparison_row` para
    criar todas as cruzas OvO entre o Painel de Predições.
    """
    if not config.run_multiclass_model_comparisons or len(predictions) < 2:
        return []

    rows: List[Dict[str, object]] = []
    reference_entry = predictions.get(MULTICLASS_LAG1_REFERENCE_MODEL)
    if reference_entry is not None:
        reference_feature_set, reference_probs = reference_entry
        for model_name, (feature_set, probs) in predictions.items():
            if model_name == MULTICLASS_LAG1_REFERENCE_MODEL:
                continue
            rows.append(
                build_multiclass_model_comparison_row(
                    volunteer_id=volunteer_id,
                    target=target,
                    comparison_type="vs_lag1",
                    reference_model=MULTICLASS_LAG1_REFERENCE_MODEL,
                    reference_feature_set=reference_feature_set,
                    reference_probs=reference_probs,
                    model_name=model_name,
                    model_feature_set=feature_set,
                    model_probs=probs,
                    y_true=y_true,
                    config=config,
                )
            )

    pairwise_models = [
        model_name
        for model_name in predictions
        if model_name != MULTICLASS_LAG1_REFERENCE_MODEL
    ]
    metric_cache = {
        model_name: metricas_multiclasse(y_true, predictions[model_name][1])
        for model_name in pairwise_models
    }
    for idx, model_a in enumerate(pairwise_models):
        for model_b in pairwise_models[idx + 1:]:
            logloss_a = metric_cache[model_a]["LogLoss"]
            logloss_b = metric_cache[model_b]["LogLoss"]
            if np.isfinite(logloss_a) and np.isfinite(logloss_b) and logloss_a <= logloss_b:
                model_name = model_a
                reference_model = model_b
            else:
                model_name = model_b
                reference_model = model_a

            model_feature_set, model_probs = predictions[model_name]
            reference_feature_set, reference_probs = predictions[reference_model]
            rows.append(
                build_multiclass_model_comparison_row(
                    volunteer_id=volunteer_id,
                    target=target,
                    comparison_type="pairwise_best_vs_other",
                    reference_model=reference_model,
                    reference_feature_set=reference_feature_set,
                    reference_probs=reference_probs,
                    model_name=model_name,
                    model_feature_set=model_feature_set,
                    model_probs=model_probs,
                    y_true=y_true,
                    config=config,
                )
            )
    return rows


def build_metric_row(
        volunteer_id: str,
        target: str,
        model_name: str,
        feature_set: str,
        y_true: np.ndarray,
        probs: np.ndarray,
        config: PipelineConfig,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    y_true = np.asarray(y_true, dtype=int)
    n_obs = int(len(y_true))

    # =========================
    # EDGE CASE
    # =========================
    if len(np.unique(y_true)) < 2:
        return {
            "ID": volunteer_id,
            "Target": target,
            "Model": model_name,
            "FeatureSet": feature_set,
            "Partition": "test",
            "N": n_obs,
            "NPositive": int(np.sum(y_true == 1)),
            "NNegative": int(np.sum(y_true == 0)),
            "AUC": np.nan,
            "LogLoss": np.nan,
            "Brier": np.nan,
            "Accuracy": np.nan,
            "F1": np.nan,
            "Precision": np.nan,
            "Recall": np.nan,
            "PredictedPositiveRate": np.nan,
            "BaseRate": np.nan,
            "PR_AUC": np.nan,
            "AveragePrecision": np.nan,
            "ECE": np.nan,
            "MCE": np.nan,
            "best_threshold_f1": np.nan,
            "best_f1": np.nan,
            "best_threshold_youden": np.nan,
            "best_youden_j": np.nan,
            "F1_at_0.5": np.nan,
            "F1_at_best_threshold": np.nan,
            "LogLossSkill_vs_Temporal": np.nan,
            "BrierSkill_vs_Temporal": np.nan,
            "DeltaLogLoss_vs_Temporal": np.nan,
            "DeltaBrier_vs_Temporal": np.nan,
            "DeltaAUC_vs_Temporal": np.nan,
            "DeltaPR_AUC_vs_Temporal": np.nan,
            "Precision_0.5": np.nan,
            "Recall_0.5": np.nan,
            "Precision_best": np.nan,
            "Recall_best": np.nan,
            "Threshold_used": 0.5,
        }, []

    probs = clip_probs(probs, config.prob_clip_eps)

    # =========================
    # BASE METRICS
    # =========================
    metrics = metricas_binarias(y_true, probs)

    preds_05 = (probs >= 0.5).astype(int)

    # =========================
    # THRESHOLD
    # =========================
    if config.run_threshold_analysis and hasattr(config, "train_probs_cache"):
        train_probs = config.train_probs_cache.get((volunteer_id, target, model_name))

        if train_probs is not None:
            train_y = config.train_labels_cache[(volunteer_id, target)]
            threshold_metrics = compute_threshold_metrics(train_y, train_probs)
            best_threshold = float(threshold_metrics.get("best_threshold_f1", 0.5))
        else:
            best_threshold = 0.5
    else:
        best_threshold = 0.5

    preds_best = (probs >= best_threshold).astype(int)

    # =========================
    # CALIBRATION
    # =========================
    calibration = (
        expected_calibration_error(y_true, probs, n_bins=config.calibration_bins)
        if config.run_calibration_tests
        else {"ECE": np.nan, "MCE": np.nan, "curve_rows": []}
    )

    # =========================
    # PR AUC FIX
    # =========================
    try:
        pr_auc = float(average_precision_score(y_true, probs))
    except Exception:
        pr_auc = np.nan

    # =========================
    # PRECISION / RECALL
    # =========================
    precision_05 = float(precision_score(y_true, preds_05, zero_division=0))
    recall_05 = float(recall_score(y_true, preds_05, zero_division=0))

    precision_best = float(precision_score(y_true, preds_best, zero_division=0))
    recall_best = float(recall_score(y_true, preds_best, zero_division=0))

    f1_best = float(f1_score(y_true, preds_best, zero_division=0))
    acc_best = float(accuracy_score(y_true, preds_best))

    out = {
        "ID": volunteer_id,
        "Target": target,
        "Model": model_name,
        "FeatureSet": feature_set,
        "Partition": "test",

        "N": n_obs,
        "NPositive": int(np.sum(y_true == 1)),
        "NNegative": int(np.sum(y_true == 0)),

        # probabilísticas
        "AUC": float(metrics.get("AUC", np.nan)),
        "LogLoss": float(metrics.get("LogLoss", np.nan)),
        "Brier": float(metrics.get("Brier", np.nan)),

        # classificação (compatível)
        "Accuracy": acc_best,
        "F1": f1_best,
        "Precision": precision_best,
        "Recall": recall_best,

        # taxas
        "PredictedPositiveRate": float(np.mean(preds_best)),
        "BaseRate": float(np.mean(y_true)),

        # corrigido
        "PR_AUC": pr_auc,
        "AveragePrecision": pr_auc,

        # calibração
        "ECE": float(calibration.get("ECE", np.nan)),
        "MCE": float(calibration.get("MCE", np.nan)),

        # thresholds
        "best_threshold_f1": best_threshold,
        "best_f1": float(threshold_metrics.get("best_f1", np.nan)),

        "best_threshold_youden": float(threshold_metrics.get("best_threshold_youden", np.nan)),
        "best_youden_j": float(threshold_metrics.get("best_youden_j", np.nan)),

        "F1_at_0.5": float(threshold_metrics.get("F1_at_0.5", np.nan)),
        "F1_at_best_threshold": float(threshold_metrics.get("F1_at_best_threshold", np.nan)),

        "LogLossSkill_vs_Temporal": np.nan,
        "BrierSkill_vs_Temporal": np.nan,
        "DeltaLogLoss_vs_Temporal": np.nan,
        "DeltaBrier_vs_Temporal": np.nan,
        "DeltaAUC_vs_Temporal": np.nan,
        "DeltaPR_AUC_vs_Temporal": np.nan,

        # extras
        "Precision_0.5": precision_05,
        "Recall_0.5": recall_05,
        "Precision_best": precision_best,
        "Recall_best": recall_best,
        "Threshold_used": best_threshold,
    }

    return out, calibration.get("curve_rows", [])


def build_multiclass_metric_row(
        volunteer_id: str,
        target: str,
        model_name: str,
        feature_set: str,
        y_true: np.ndarray,
        probs: np.ndarray,
        config: PipelineConfig,
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    if len(np.unique(y_true)) < 2:
        return {
            "ID": volunteer_id,
            "Target": target,
            "Model": model_name,
            "FeatureSet": feature_set,
            "Partition": "test",
            "N": int(len(y_true)),
            "NPositive": np.nan,
            "NNegative": np.nan,
            "AUC": np.nan,
            "LogLoss": np.nan,
            "Brier": np.nan,
            "Accuracy": np.nan,
            "F1": np.nan,
            "Precision": np.nan,
            "Recall": np.nan,
            "PredictedPositiveRate": np.nan,
            "BaseRate": np.nan,
            "PR_AUC": np.nan,
            "AveragePrecision": np.nan,
            "ECE": np.nan,
            "MCE": np.nan,
            "best_threshold_f1": np.nan,
            "best_f1": np.nan,
            "best_threshold_youden": np.nan,
            "best_youden_j": np.nan,
            "F1_at_0.5": np.nan,
            "F1_at_best_threshold": np.nan,
            "LogLossSkill_vs_Temporal": np.nan,
            "BrierSkill_vs_Temporal": np.nan,
            "DeltaLogLoss_vs_Temporal": np.nan,
            "DeltaBrier_vs_Temporal": np.nan,
            "DeltaAUC_vs_Temporal": np.nan,
            "DeltaPR_AUC_vs_Temporal": np.nan,
            "Precision_0.5": np.nan,
            "Recall_0.5": np.nan,
            "Precision_best": np.nan,
            "Recall_best": np.nan,
            "Threshold_used": np.nan,
        }, []

    probs = clip_probs_multiclass(probs, config.prob_clip_eps)
    row_sums = np.sum(probs, axis=1, keepdims=True)
    probs = np.divide(probs, row_sums, out=np.zeros_like(probs), where=row_sums != 0)

    metrics = metricas_multiclasse(y_true, probs)
    calibration = (
        multiclass_ece(y_true, probs, n_bins=config.calibration_bins)
        if config.run_calibration_tests
        else {"ECE": np.nan, "MCE": np.nan}
    )

    preds = np.argmax(probs, axis=1)
    precision_macro = float(precision_score(y_true, preds, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_true, preds, average="macro", zero_division=0))

    out = {
        "ID": volunteer_id,
        "Target": target,
        "Model": model_name,
        "FeatureSet": feature_set,
        "Partition": "test",
        "N": int(len(y_true)),
        "NPositive": np.nan,
        "NNegative": np.nan,
        "AUC": float(metrics.get("AUC", np.nan)),
        "LogLoss": float(metrics.get("LogLoss", np.nan)),
        "Brier": float(metrics.get("Brier", np.nan)),
        "Accuracy": float(metrics.get("Accuracy", np.nan)),
        "F1": float(metrics.get("F1", np.nan)),
        "Precision": precision_macro,
        "Recall": recall_macro,
        "PredictedPositiveRate": np.nan,
        "BaseRate": np.nan,
        "PR_AUC": np.nan,
        "AveragePrecision": np.nan,
        "ECE": float(calibration.get("ECE", np.nan)),
        "MCE": float(calibration.get("MCE", np.nan)),
        "best_threshold_f1": np.nan,
        "best_f1": np.nan,
        "best_threshold_youden": np.nan,
        "best_youden_j": np.nan,
        "F1_at_0.5": np.nan,
        "F1_at_best_threshold": np.nan,
        "LogLossSkill_vs_Temporal": np.nan,
        "BrierSkill_vs_Temporal": np.nan,
        "DeltaLogLoss_vs_Temporal": np.nan,
        "DeltaBrier_vs_Temporal": np.nan,
        "DeltaAUC_vs_Temporal": np.nan,
        "DeltaPR_AUC_vs_Temporal": np.nan,
        "Precision_0.5": np.nan,
        "Recall_0.5": np.nan,
        "Precision_best": np.nan,
        "Recall_best": np.nan,
        "Threshold_used": np.nan,
    }

    return out, []


def apply_temporal_reference_deltas(
        metric_rows: List[Dict[str, object]],
        config: PipelineConfig,
) -> List[Dict[str, object]]:
    """
    Realiza o pós-processamento da tabela de performance, cruzando linhas para recalcular
    valores comparativos contra o `Temporal_Ylag1` e preenchendo as chaves pendentes
    'DeltaLogLoss_vs_Temporal', 'BrierSkill', etc.
    """
    reference_rows = {
        (row["ID"], row["Target"]): row
        for row in metric_rows
        if row["Model"] == "Temporal_Ylag1"
    }
    out: List[Dict[str, object]] = []
    for row in metric_rows:
        updated = dict(row)
        reference_row = reference_rows.get((row["ID"], row["Target"]))
        if reference_row is not None:
            ref_logloss = reference_row.get("LogLoss", np.nan)
            ref_brier = reference_row.get("Brier", np.nan)
            ref_auc = reference_row.get("AUC", np.nan)
            ref_pr_auc = reference_row.get("PR_AUC", np.nan)
            model_logloss = row.get("LogLoss", np.nan)
            model_brier = row.get("Brier", np.nan)
            model_auc = row.get("AUC", np.nan)
            model_pr_auc = row.get("PR_AUC", np.nan)
            if config.run_information_gain_tests and np.isfinite(ref_logloss) and ref_logloss != 0 and np.isfinite(
                    model_logloss):
                updated["LogLossSkill_vs_Temporal"] = float(1.0 - (model_logloss / ref_logloss))
                updated["DeltaLogLoss_vs_Temporal"] = float(ref_logloss - model_logloss)
            if config.run_brier_skill_tests and np.isfinite(ref_brier) and ref_brier != 0 and np.isfinite(model_brier):
                updated["BrierSkill_vs_Temporal"] = float(1.0 - (model_brier / ref_brier))
                updated["DeltaBrier_vs_Temporal"] = float(ref_brier - model_brier)
            if config.run_auc_pr_gain_analysis and np.isfinite(ref_auc) and np.isfinite(model_auc):
                updated["DeltaAUC_vs_Temporal"] = float(model_auc - ref_auc)
            if config.run_auc_pr_gain_analysis and np.isfinite(ref_pr_auc) and np.isfinite(model_pr_auc):
                updated["DeltaPR_AUC_vs_Temporal"] = float(model_pr_auc - ref_pr_auc)
        out.append(updated)
    return out


def append_prediction_rows(
        rows_predictions: List[Dict[str, object]],
        volunteer_id: str,
        target: str,
        model_name: str,
        feature_set: str,
        test_idx: np.ndarray,
        y_true: np.ndarray,
        probs: np.ndarray,
        threshold: float = 0.5
) -> None:
    """
    Realiza o Log Granular pontual do arquivo `predicoes_modelos.csv` para targets Binários.
    Copia cada valor de incerteza da distribuição prevista (prob_0 e prob_1).
    """
    for idx_value, y_value, prob_value in zip(
            test_idx,
            y_true,
            probs,
    ):
        rows_predictions.append(
            {
                "ID": volunteer_id,
                "Target": target,
                "Model": model_name,
                "FeatureSet": feature_set,
                "Partition": "test",
                "idx": int(idx_value),
                "y_true": int(y_value),
                "y_pred": int(prob_value >= threshold),
                "prob_0": float(1.0 - prob_value),
                "prob_1": float(prob_value),
                "prob_2": np.nan,
            }
        )


def append_multiclass_prediction_rows(
        rows_predictions: List[Dict[str, object]],
        volunteer_id: str,
        target: str,
        model_name: str,
        feature_set: str,
        test_idx: np.ndarray,
        y_true: np.ndarray,
        probs: np.ndarray,
) -> None:
    """
    Alinha e expande o Log Granular do painel Multiclasse (Goleiro/gk_ch) destrinchando
    o preenchimento das variáveis simultâneas independentes (prob_0, prob_1, prob_2).
    """
    probs = clip_probs_multiclass(probs, EPS)
    preds = np.argmax(probs, axis=1)
    for idx_value, y_value, pred_value, prob_row in zip(test_idx, y_true, preds, probs):
        rows_predictions.append(
            {
                "ID": volunteer_id,
                "Target": target,
                "Model": model_name,
                "FeatureSet": feature_set,
                "Partition": "test",
                "idx": int(idx_value),
                "y_true": int(y_value),
                "y_pred": int(pred_value),
                "prob_0": float(prob_row[0]),
                "prob_1": float(prob_row[1]),
                "prob_2": float(prob_row[2]),
            }
        )


def append_calibration_curve_rows(
        rows_curves: List[Dict[str, object]],
        volunteer_id: str,
        target: str,
        model_name: str,
        feature_set: str,
        curve_rows: Sequence[Dict[str, object]],
) -> None:
    """
    Apensa na memória os bins de distribuição do Expectation Calibration para
    análise de over/underconfidence (tabela `curvas_calibracao.csv`).
    """
    for row in curve_rows:
        rows_curves.append(
            {
                "ID": volunteer_id,
                "Target": target,
                "Model": model_name,
                "FeatureSet": feature_set,
                **row,
            }
        )


def append_hypothesis_result(
        rows_tests: List[Dict[str, object]],
        volunteer_id: str,
        target: str,
        test_type: str,
        model_name: str,
        reference_model: str,
        statistic_name: str,
        statistic_value: float,
        p_value: float,
        extra_fields: Optional[Dict[str, object]] = None,
) -> None:
    """
    Empacota num DIC padrão o resultado de qualquer Teste de Permutação ou Hipótese rodado
    adicionando a interpretação estrita humana por via da `conclusion_from_pvalue`.
    """
    row = {
        "ID": volunteer_id,
        "Target": target,
        "TestType": test_type,
        "Model": model_name,
        "ReferenceModel": reference_model,
        "StatisticName": statistic_name,
        "StatisticValue": float(statistic_value) if statistic_value is not None and np.isfinite(
            statistic_value) else np.nan,
        "p_value": float(p_value) if p_value is not None and np.isfinite(p_value) else np.nan,
        "Conclusion": conclusion_from_pvalue(float(p_value)) if p_value is not None and np.isfinite(
            p_value) else "Não avaliado",
    }
    if extra_fields:
        row.update(extra_fields)
    rows_tests.append(row)


def append_timing_result(
        rows_timing: List[Dict[str, object]],
        volunteer_id: str,
        target: Optional[str],
        stage: str,
        seconds: float,
        details: str = "",
) -> None:
    """
    Inscreve tempos transcorridos (profiling) da execução do núcleo por paciente
    e por sub-tarefa temporal para o CSV analítico.
    """
    rows_timing.append(
        {
            "ID": volunteer_id,
            "Target": target or "",
            "Stage": stage,
            "Seconds": float(seconds),
            "Details": details,
        }
    )


def fit_and_predict_model(
        model_name: str,
        target_data: TargetData,
        config: PipelineConfig,
        volunteer_id: str,
        target: str,
        seed_suffix: str = "observed",
) -> np.ndarray:
    """
    Conecta e centraliza a execução determinística da árvore abstrata do
    módulo Binário por meio de preenchimento completo.
    """
    return predict_model_from_arrays(
        model_name=model_name,
        y_train=target_data.y_train,
        y_test_len=len(target_data.y_test),
        lag_train=target_data.lag_train,
        lag_test=target_data.lag_test,
        X_train_eeg=target_data.X_train_eeg,
        X_test_eeg=target_data.X_test_eeg,
        X_train_eeg_nb=target_data.X_train_eeg_nb,
        X_test_eeg_nb=target_data.X_test_eeg_nb,
        X_train_temporal_eeg=target_data.X_train_temporal_eeg,
        X_test_temporal_eeg=target_data.X_test_temporal_eeg,
        X_train_temporal_eeg_nb=target_data.X_train_temporal_eeg_nb,
        X_test_temporal_eeg_nb=target_data.X_test_temporal_eeg_nb,
        config=config,
        random_state=stable_seed(config.random_state, volunteer_id, target, model_name, seed_suffix),
    )


def build_predictions_for_target(
        target_data: TargetData,
        config: PipelineConfig,
        volunteer_id: str,
        target: str,
) -> Dict[str, Tuple[str, np.ndarray]]:
    """
    Despachante iterativo em massa que varre o inventário Binário, invoca cada
    classificador, restringe pelo input CLI do usuário, constrói e salva as predições.
    """
    model_feature_sets = {
        "Baseline_Mean": "baseline",
        "Temporal_Ylag1": "temporal",
        "EmpiricalTable_EEG": "eeg",
        "NaiveBayes_EEG_Calibrated": "eeg",
        "Logistic_EEG_Calibrated": "eeg",
        "EmpiricalTable_TemporalEEG": "temporal_eeg",
        "NaiveBayes_TemporalEEG_Calibrated": "temporal_eeg",
        "Logistic_TemporalEEG_Calibrated": "temporal_eeg",
    }
    predictions: Dict[str, Tuple[str, np.ndarray]] = {}
    for model_name, feature_set in model_feature_sets.items():
        if config.binary_models is not None and model_name not in config.binary_models:
            continue
    test_probs = fit_and_predict_model(
        model_name=model_name,
        target_data=target_data,
        config=config,
        volunteer_id=volunteer_id,
        target=target,
        seed_suffix="observed",
    )

    # 🔥 NOVO: gerar probs de treino
    train_probs = fit_and_predict_model(
        model_name=model_name,
        target_data=target_data,
        config=config,
        volunteer_id=volunteer_id,
        target=target,
        seed_suffix="train",
    )

    # 🔥 salvar cache
    if not hasattr(config, "train_probs_cache"):
        config.train_probs_cache = {}
        config.train_labels_cache = {}

    config.train_probs_cache[(volunteer_id, target, model_name)] = train_probs
    config.train_labels_cache[(volunteer_id, target)] = target_data.y_train

    predictions[model_name] = (feature_set, test_probs)
    return predictions


def build_multiclass_predictions_for_target(
        target_data: MulticlassTargetData,
        config: PipelineConfig,
        volunteer_id: str,
        target: str,
) -> Dict[str, Tuple[str, np.ndarray]]:
    """
    Construtor logístico equivalente de despachante para modelos de multiclasse.
    Mapeia os atalhos determinísticos (`random_state`) e instancia individualmente
    com customização pré-configuradas os Modelos OvR, OvO e Directional.
    """
    predictions: Dict[str, Tuple[str, np.ndarray]] = {}
    enabled_models = set(config.multiclass_models or [])
    if config.run_multiclass_model_comparisons:
        enabled_models.add(MULTICLASS_LAG1_REFERENCE_MODEL)
    seed_base = stable_seed(config.random_state, volunteer_id, target, "multiclass")

    if config.run_temporal_gain_multiclass or MULTICLASS_TEMPORAL_BASE_MODEL in enabled_models:
        predictions[MULTICLASS_TEMPORAL_BASE_MODEL] = (
            "temporal",
            predict_multiclass_logistic_probs(
                X_train=target_data.lag_train.astype(float),
                y_train=target_data.y_train,
                X_eval=target_data.lag_test.astype(float),
                config=config,
                random_state=seed_base + 303,
                classes=[0, 1, 2],
            ),
        )

    union_data = target_data.feature_sets.get("union_neighbors")
    if union_data is None:
        return predictions

    if config.run_temporal_gain_multiclass or MULTICLASS_TEMPORAL_FULL_MODEL in enabled_models:
        predictions[MULTICLASS_TEMPORAL_FULL_MODEL] = (
            "temporal_union_neighbors",
            predict_multiclass_logistic_probs(
                X_train=union_data.X_train_temporal,
                y_train=target_data.y_train,
                X_eval=union_data.X_test_temporal,
                config=config,
                random_state=seed_base + 404,
                classes=[0, 1, 2],
            ),
        )

    if "MultinomialLR_Union" in enabled_models:
        predictions["MultinomialLR_Union"] = (
            "union_neighbors",
            predict_multiclass_logistic_probs(
                X_train=union_data.X_train,
                y_train=target_data.y_train,
                X_eval=union_data.X_test,
                config=config,
                random_state=seed_base,
                classes=[0, 1, 2],
            ),
        )

    if "OvO_Logistic_Union" in enabled_models:
        predictions["OvO_Logistic_Union"] = (
            "union_neighbors",
            build_ovo_multiclass_probs(
                x_tr=union_data.X_train,
                y_tr=target_data.y_train,
                x_eval=union_data.X_test,
                random_state=seed_base + 101,
            ),
        )

    if "OvR_Logistic_Union" in enabled_models:
        predictions["OvR_Logistic_Union"] = (
            "union_neighbors",
            build_ovr_logistic_probs(
                x_tr=union_data.X_train,
                y_tr=target_data.y_train,
                x_eval=union_data.X_test,
                config=config,
                random_state=seed_base + 202,
            ),
        )

    if MULTICLASS_OVO_TEMPORAL_UNION_MODEL in enabled_models:
        predictions[MULTICLASS_OVO_TEMPORAL_UNION_MODEL] = (
            "temporal_union_neighbors",
            build_ovo_multiclass_probs(
                x_tr=union_data.X_train_temporal,
                y_tr=target_data.y_train,
                x_eval=union_data.X_test_temporal,
                random_state=seed_base + 505,
            ),
        )

    if MULTICLASS_OVR_TEMPORAL_UNION_MODEL in enabled_models:
        predictions[MULTICLASS_OVR_TEMPORAL_UNION_MODEL] = (
            "temporal_union_neighbors",
            build_ovr_logistic_probs(
                x_tr=union_data.X_train_temporal,
                y_tr=target_data.y_train,
                x_eval=union_data.X_test_temporal,
                config=config,
                random_state=seed_base + 606,
            ),
        )

    if "EmpiricalMRF_Union" in enabled_models:
        model = EmpiricalMulticlassModel(classes=[0, 1, 2], alpha=config.alpha_laplace)
        model.fit(union_data.X_train_bin, target_data.y_train)
        predictions["EmpiricalMRF_Union"] = (
            "union_neighbors",
            model.predict_proba(union_data.X_test_bin),
        )

    if MULTICLASS_EMPIRICAL_TEMPORAL_MODEL in enabled_models:
        model = EmpiricalMulticlassModel(classes=[0, 1, 2], alpha=config.alpha_laplace)
        model.fit(union_data.X_train_temporal_bin, target_data.y_train)
        predictions[MULTICLASS_EMPIRICAL_TEMPORAL_MODEL] = (
            "temporal_union_neighbors",
            model.predict_proba(union_data.X_test_temporal_bin),
        )

    directional_specs = [
        ("DirectionalLogistic", "directional_neighbors", "logistic", False),
        ("DirectionalLogistic_Temporal", "directional_temporal_neighbors", "logistic", True),
        ("DirectionalNaiveBayes", "directional_neighbors", "naive_bayes", False),
        ("DirectionalNaiveBayes_Temporal", "directional_temporal_neighbors", "naive_bayes", True),
        ("DirectionalEmpirical", "directional_neighbors", "empirical", False),
        ("DirectionalEmpirical_Temporal", "directional_temporal_neighbors", "empirical", True),
    ]
    for model_name, feature_set, family, use_temporal in directional_specs:
        if model_name not in enabled_models:
            continue
        probs = predict_directional_gk_probs(
            target_data=target_data,
            config=config,
            family=family,
            temporal=use_temporal,
            random_state=stable_seed(seed_base, model_name),
        )
        if probs is not None:
            predictions[model_name] = (feature_set, probs)

    if MULTICLASS_LAG1_REFERENCE_MODEL in enabled_models:
        temporal = TemporalMulticlassModel(classes=[0, 1, 2], alpha=config.alpha_laplace)
        temporal.fit(target_data.lag_train.ravel(), target_data.y_train)
        predictions[MULTICLASS_LAG1_REFERENCE_MODEL] = (
            "temporal",
            temporal.predict_proba(target_data.lag_test.ravel()),
        )

    return predictions


def _load_pyplot():
    """
    Roteamento estático interno e flexível para Matplotlib.
    Injeta o backend de Headless renderização de buffers visuais ('Agg') mitigando o
    overhead visual indevido ao rodar o pipeline em servidores remotos.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_auc_plot(output_dir: Path, df_models: pd.DataFrame) -> None:
    """
    Construtor e renderizador da Arte Visual contendo comparativo da métrica ROC-AUC base média.
    Dramatiza por agrupamento de FeatureSets com barra de erros.
    """
    if df_models.empty or "AUC" not in df_models.columns:
        return

    plot_df = df_models[df_models["Partition"] == "test"].dropna(subset=["AUC"]).copy()
    if plot_df.empty:
        return

    summary = (
        plot_df.groupby(["Model", "FeatureSet"], as_index=False)
        .agg(
            AUC_mean=("AUC", "mean"),
            AUC_std=("AUC", "std"),
            N=("AUC", "size"),
        )
        .sort_values("AUC_mean", ascending=True)
        .reset_index(drop=True)
    )
    summary["AUC_std"] = summary["AUC_std"].fillna(0.0)
    summary["Label"] = summary["Model"] + " [" + summary["FeatureSet"] + "]"

    graphics_dir = output_dir / "graficos"
    graphics_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(graphics_dir / "auc_resumo.csv", index=False)

    plt = _load_pyplot()
    palette = {
        "baseline": "#8E9AAF",
        "temporal": "#F4A261",
        "eeg": "#2A9D8F",
        "temporal_eeg": "#264653",
    }
    colors = [palette.get(feature_set, "#3D5A80") for feature_set in summary["FeatureSet"]]

    fig, ax = plt.subplots(figsize=(13, 7))
    bars = ax.barh(
        summary["Label"],
        summary["AUC_mean"],
        xerr=summary["AUC_std"],
        color=colors,
        edgecolor="#102A43",
        linewidth=1.0,
        alpha=0.95,
        error_kw={"ecolor": "#52606D", "capsize": 4, "elinewidth": 1.4},
    )

    for bar, mean_value, count in zip(bars, summary["AUC_mean"], summary["N"]):
        ax.text(
            min(mean_value + 0.015, 0.985),
            bar.get_y() + bar.get_height() / 2.0,
            f"{mean_value:.3f} | n={int(count)}",
            va="center",
            ha="left",
            fontsize=10,
            color="#102A43",
        )

    ax.axvline(0.5, color="#D64550", linestyle="--", linewidth=1.5, alpha=0.8)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("AUC media no teste")
    ax.set_ylabel("Modelo")
    ax.set_title("Desempenho AUC medio por modelo", fontsize=16, fontweight="bold")
    ax.set_facecolor("#F8FAFC")
    fig.patch.set_facecolor("#EAF4F4")
    ax.grid(axis="x", linestyle=":", linewidth=0.8, color="#BCCCDC", alpha=0.9)
    fig.tight_layout()
    fig.savefig(graphics_dir / "auc_media_modelos.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_roc_artifacts(df_predictions: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Interpolador de Grid FPR da Curva ROC e extrator base analítico ROC para visualização conjunta.
    """
    from sklearn.metrics import roc_curve, roc_auc_score

    if df_predictions.empty:
        return pd.DataFrame(), pd.DataFrame()

    test_predictions = df_predictions[
        (df_predictions["Partition"] == "test") & (df_predictions["Target"].isin(BINARY_TARGETS))
        ].copy()
    if test_predictions.empty:
        return pd.DataFrame(), pd.DataFrame()

    fpr_grid = np.linspace(0.0, 1.0, 201)
    curve_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for model_name, model_df in test_predictions.groupby("Model"):
        curves: List[np.ndarray] = []
        auc_values: List[float] = []

        for (_, _), group_df in model_df.groupby(["ID", "Target"]):
            y_true = group_df["y_true"].to_numpy(dtype=int)
            if len(np.unique(y_true)) < 2:
                continue
            probs = group_df["prob_1"].to_numpy(dtype=float)
            fpr, tpr, _ = roc_curve(y_true, probs)
            interp_tpr = np.interp(fpr_grid, fpr, tpr)
            interp_tpr[0] = 0.0
            interp_tpr[-1] = 1.0
            curves.append(interp_tpr)
            auc_values.append(float(roc_auc_score(y_true, probs)))

        if not curves:
            continue

        curve_matrix = np.vstack(curves)
        mean_tpr = np.mean(curve_matrix, axis=0)
        std_tpr = np.std(curve_matrix, axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean_tpr)
        mean_auc = float(np.mean(auc_values))
        std_auc = float(np.std(auc_values, ddof=1)) if len(auc_values) > 1 else 0.0

        for fpr_value, tpr_mean, tpr_std in zip(fpr_grid, mean_tpr, std_tpr):
            curve_rows.append(
                {
                    "Model": model_name,
                    "FPR": float(fpr_value),
                    "TPR_mean": float(tpr_mean),
                    "TPR_std": float(tpr_std),
                    "AUC_mean": mean_auc,
                    "AUC_std": std_auc,
                    "Curves": int(len(curves)),
                }
            )

        summary_rows.append(
            {
                "Model": model_name,
                "AUC_mean": mean_auc,
                "AUC_std": std_auc,
                "Curves": int(len(curves)),
            }
        )

    curves_df = pd.DataFrame(curve_rows)
    summary_df = pd.DataFrame(summary_rows).sort_values("AUC_mean", ascending=False).reset_index(drop=True)
    return curves_df, summary_df


def save_roc_plot(output_dir: Path, df_predictions: pd.DataFrame) -> None:
    """
    Roteiro renderizador da curva ROC-AUC consolidada global. Invoca a lógica geradora do
    artefato interpolador `build_roc_artifacts` e salva o gráfico representativo total
    repleto de sombras de variância (fill_between) do std.
    """
    curves_df, summary_df = build_roc_artifacts(df_predictions)
    if curves_df.empty or summary_df.empty:
        return

    graphics_dir = output_dir / "graficos"
    graphics_dir.mkdir(parents=True, exist_ok=True)
    curves_df.to_csv(graphics_dir / "roc_curvas_medias.csv", index=False)
    summary_df.to_csv(graphics_dir / "roc_resumo.csv", index=False)

    plt = _load_pyplot()
    colors = [
        "#264653",
        "#2A9D8F",
        "#E9C46A",
        "#F4A261",
        "#E76F51",
        "#3D5A80",
        "#98C1D9",
        "#BC4749",
    ]

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    for color, (_, summary_row) in zip(colors, summary_df.iterrows()):
        model_name = summary_row["Model"]
        model_curve = curves_df[curves_df["Model"] == model_name].sort_values("FPR")
        lower = np.clip(model_curve["TPR_mean"] - model_curve["TPR_std"], 0.0, 1.0)
        upper = np.clip(model_curve["TPR_mean"] + model_curve["TPR_std"], 0.0, 1.0)

        ax.plot(
            model_curve["FPR"],
            model_curve["TPR_mean"],
            color=color,
            linewidth=2.4,
            label=f"{model_name} (AUC={summary_row['AUC_mean']:.3f})",
        )
        ax.fill_between(
            model_curve["FPR"],
            lower,
            upper,
            color=color,
            alpha=0.12,
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#7B8794", linewidth=1.5, label="Acaso")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Curvas ROC medias por modelo", fontsize=16, fontweight="bold")
    ax.set_facecolor("#F8FAFC")
    fig.patch.set_facecolor("#F1FAEE")
    ax.grid(linestyle=":", linewidth=0.8, color="#BCCCDC", alpha=0.9)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=9)
    fig.tight_layout()
    fig.savefig(graphics_dir / "roc_media_modelos.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_global_gain_summary(df_metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Sumariza quantias analíticas do Global Information Gain agrupadas em uma base de
    médias estatísticas para a validação temporal isolada dos features eeg em relação à linha Lag.
    """
    if df_metrics.empty:
        return pd.DataFrame()

    summary_columns = [
        "DeltaLogLoss_vs_Temporal",
        "DeltaBrier_vs_Temporal",
        "DeltaAUC_vs_Temporal",
        "DeltaPR_AUC_vs_Temporal",
        "LogLossSkill_vs_Temporal",
        "BrierSkill_vs_Temporal",
        "ECE",
        "PR_AUC",
        "F1_at_0.5",
        "F1_at_best_threshold",
    ]
    available_columns = [column for column in summary_columns if column in df_metrics.columns]
    if not available_columns:
        return pd.DataFrame()

    return (
        df_metrics.groupby(["Model", "Target"], as_index=False)[available_columns]
        .mean(numeric_only=True)
        .sort_values(["Model", "Target"])
        .reset_index(drop=True)
    )


def build_multiclass_model_ranking(df_metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Processa e constrói a tabela analítica do campeonato Multiclasse (rankeamento).
    Prioriza primariamente o LogLoss_mean para classificar com o menor custo de desvio.
    """
    if df_metrics.empty or "Target" not in df_metrics.columns:
        return pd.DataFrame()

    metric_columns = ["LogLoss", "Brier", "Accuracy", "F1", "Precision", "Recall", "AUC", "ECE", "MCE"]
    available_columns = [column for column in metric_columns if column in df_metrics.columns]
    if not available_columns:
        return pd.DataFrame()

    multiclass_df = df_metrics[df_metrics["Target"].isin(MULTICLASS_TARGETS)].copy()
    if multiclass_df.empty:
        return pd.DataFrame()

    summary = (
        multiclass_df.groupby(["Target", "Model", "FeatureSet"], as_index=False)[available_columns]
        .agg(["mean", "std"])
    )
    summary.columns = [
        "_".join(part for part in column if part)
        if isinstance(column, tuple)
        else str(column)
        for column in summary.columns
    ]
    summary = summary.reset_index(drop=True)
    if "LogLoss_mean" in summary.columns:
        summary = summary.sort_values(["Target", "LogLoss_mean", "Brier_mean"], na_position="last").reset_index(
            drop=True
        )
        summary["Rank_LogLoss"] = summary.groupby("Target")["LogLoss_mean"].rank(method="dense", ascending=True)
    if "Brier_mean" in summary.columns:
        summary["Rank_Brier"] = summary.groupby("Target")["Brier_mean"].rank(method="dense", ascending=True)
    if "Accuracy_mean" in summary.columns:
        summary["Rank_Accuracy"] = summary.groupby("Target")["Accuracy_mean"].rank(method="dense", ascending=False)
    if "F1_mean" in summary.columns:
        summary["Rank_F1"] = summary.groupby("Target")["F1_mean"].rank(method="dense", ascending=False)
    return summary


def build_multiclass_comparison_summary(df_comparisons: pd.DataFrame) -> pd.DataFrame:
    """
    Encurta massivamente a escala comparativa pontual para prover médias da superioridade do
    Modelo Concorrente na competição Multiclasse (vs_lag1 ou pairwise).
    """
    if df_comparisons.empty:
        return pd.DataFrame()

    numeric_columns = [
        "DeltaLogLoss",
        "LogLossSkill",
        "MeanDeltaLogLoss",
        "MedianDeltaLogLoss",
        "PropObsBetter",
        "DeltaBrier",
        "DeltaAccuracy",
        "DeltaF1",
        "DeltaAUC",
        "DeltaECE",
        "Wilcoxon_p",
        "Ttest_p",
    ]
    available_columns = [column for column in numeric_columns if column in df_comparisons.columns]
    summary = (
        df_comparisons.groupby(
            ["Target", "ComparisonType", "ReferenceModel", "ReferenceFeatureSet", "Model", "FeatureSet"],
            as_index=False,
        )[available_columns]
        .mean(numeric_only=True)
        .reset_index(drop=True)
    )
    comparison_source = df_comparisons.copy()
    comparison_source["ModelWins"] = comparison_source["WinnerModel"] == comparison_source["Model"]
    counts = (
        comparison_source.groupby(
            ["Target", "ComparisonType", "ReferenceModel", "ReferenceFeatureSet", "Model", "FeatureSet"],
            as_index=False,
        )
        .agg(
            NVolunteers=("ID", "nunique"),
            PropModelWins=("ModelWins", "mean"),
        )
    )
    summary = summary.merge(
        counts,
        on=["Target", "ComparisonType", "ReferenceModel", "ReferenceFeatureSet", "Model", "FeatureSet"],
        how="left",
    )
    if "DeltaLogLoss" in summary.columns:
        summary = summary.sort_values(["ComparisonType", "DeltaLogLoss"], ascending=[True, False]).reset_index(
            drop=True)
    return summary


def save_results(
        config: PipelineConfig,
        output_dir: Path,
        rows_models: List[Dict[str, object]],
        rows_predictions: List[Dict[str, object]],
        rows_tests: List[Dict[str, object]],
        rows_paired_tests: List[Dict[str, object]],
        rows_multiclass_temporal_gain_tests: List[Dict[str, object]],
        rows_multiclass_model_comparisons: List[Dict[str, object]],
        rows_calibration_curves: List[Dict[str, object]],
        rows_timing: List[Dict[str, object]],
) -> None:
    """
    Roteador Final Cego de Escrita e Reestruturação (Exportação de Dados).
    Instancia todas as massas de listas em tensores de DataFrame validando colunagens
    para escrita coerente e finaliza os salvamentos em .csv.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    df_models = pd.DataFrame(rows_models)
    df_predictions = pd.DataFrame(rows_predictions)
    df_tests = pd.DataFrame(rows_tests)
    df_paired_tests = pd.DataFrame(rows_paired_tests)
    df_multiclass_temporal_gain_tests = pd.DataFrame(rows_multiclass_temporal_gain_tests)
    df_multiclass_model_comparisons = pd.DataFrame(rows_multiclass_model_comparisons)
    df_calibration_curves = pd.DataFrame(rows_calibration_curves)
    df_timing = pd.DataFrame(rows_timing)

    model_columns = [
        "ID",
        "Target",
        "Model",
        "FeatureSet",
        "Partition",
        "N",
        "NPositive",
        "NNegative",
        "AUC",
        "LogLoss",
        "Brier",
        "Accuracy",
        "F1",
        "Precision",
        "Recall",
        "PredictedPositiveRate",
        "BaseRate",
        "PR_AUC",
        "ECE",
        "MCE",
        "best_threshold_f1",
        "best_f1",
        "best_threshold_youden",
        "best_youden_j",
        "F1_at_0.5",
        "F1_at_best_threshold",
        "LogLossSkill_vs_Temporal",
        "BrierSkill_vs_Temporal",
        "DeltaLogLoss_vs_Temporal",
        "DeltaBrier_vs_Temporal",
        "DeltaAUC_vs_Temporal",
        "DeltaPR_AUC_vs_Temporal",
        "Precision_0.5",
        "Recall_0.5",
        "Precision_best",
        "Recall_best",
        "Threshold_used",
    ]
    pred_columns = [
        "ID",
        "Target",
        "Model",
        "FeatureSet",
        "Partition",
        "idx",
        "y_true",
        "y_pred",
        "prob_0",
        "prob_1",
        "prob_2",
    ]
    test_columns = [
        "ID",
        "Target",
        "TestType",
        "Model",
        "ReferenceModel",
        "StatisticName",
        "StatisticValue",
        "p_value",
        "n_obs",
        "Warning",
        "Conclusion",
    ]
    paired_test_columns = [
        "ID",
        "Target",
        "Model",
        "ReferenceModel",
        "TestType",
        "StatisticName",
        "StatisticValue",
        "p_value",
        "n_obs",
        "mean_delta_logloss",
        "median_delta_logloss",
        "prop_obs_better",
        "Conclusion",
    ]
    multiclass_temporal_gain_columns = [
        "ID",
        "Target",
        "BaseModel",
        "FullModel",
        "N",
        "BaseLogLoss",
        "FullLogLoss",
        "MeanDeltaLogLoss",
        "MedianDeltaLogLoss",
        "SkillScore",
        "BaseAccuracy",
        "FullAccuracy",
        "DeltaAccuracy",
        "BaseF1",
        "FullF1",
        "DeltaF1",
        "BaseBrier",
        "FullBrier",
        "DeltaBrier",
        "BaseECE",
        "FullECE",
        "DeltaECE",
        "PropObsBetter",
        "Wilcoxon_p",
        "Permutation_p",
        "Ttest_p",
        "Conclusion",
    ]
    multiclass_comparison_columns = [
        "ID",
        "Target",
        "ComparisonType",
        "ReferenceModel",
        "ReferenceFeatureSet",
        "Model",
        "FeatureSet",
        "N",
        "ReferenceLogLoss",
        "ModelLogLoss",
        "DeltaLogLoss",
        "LogLossSkill",
        "MeanDeltaLogLoss",
        "MedianDeltaLogLoss",
        "PropObsBetter",
        "ReferenceBrier",
        "ModelBrier",
        "DeltaBrier",
        "ReferenceAccuracy",
        "ModelAccuracy",
        "DeltaAccuracy",
        "ReferenceF1",
        "ModelF1",
        "DeltaF1",
        "ReferenceAUC",
        "ModelAUC",
        "DeltaAUC",
        "ReferenceECE",
        "ModelECE",
        "DeltaECE",
        "WinnerModel",
        "WilcoxonStatistic",
        "Wilcoxon_p",
        "TtestStatistic",
        "Ttest_p",
        "Conclusion",
    ]
    calibration_curve_columns = [
        "ID",
        "Target",
        "Model",
        "FeatureSet",
        "BinLower",
        "BinUpper",
        "BinCount",
        "MeanPredicted",
        "ObservedRate",
        "AbsCalibrationGap",
    ]
    timing_columns = [
        "ID",
        "Target",
        "Stage",
        "Seconds",
        "Details",
    ]

    df_models = df_models.reindex(columns=model_columns)
    df_predictions = df_predictions.reindex(columns=pred_columns)
    df_tests = df_tests.reindex(columns=test_columns)
    df_paired_tests = df_paired_tests.reindex(columns=paired_test_columns)
    df_multiclass_temporal_gain_tests = df_multiclass_temporal_gain_tests.reindex(
        columns=multiclass_temporal_gain_columns
    )
    df_multiclass_model_comparisons = df_multiclass_model_comparisons.reindex(
        columns=multiclass_comparison_columns
    )
    df_calibration_curves = df_calibration_curves.reindex(columns=calibration_curve_columns)
    df_timing = df_timing.reindex(columns=timing_columns)

    if not df_models.empty:
        df_models = df_models.sort_values(["ID", "Target", "Model"]).reset_index(drop=True)
    if not df_predictions.empty:
        df_predictions = df_predictions.sort_values(["ID", "Target", "Model", "idx"]).reset_index(drop=True)
    if not df_tests.empty:
        df_tests = df_tests.sort_values(["ID", "Target", "Model", "TestType"]).reset_index(drop=True)
    if not df_paired_tests.empty:
        df_paired_tests = df_paired_tests.sort_values(["ID", "Target", "Model", "TestType"]).reset_index(drop=True)
    if not df_multiclass_temporal_gain_tests.empty:
        df_multiclass_temporal_gain_tests = df_multiclass_temporal_gain_tests.sort_values(
            ["ID", "Target", "BaseModel", "FullModel"]
        ).reset_index(drop=True)
    if not df_multiclass_model_comparisons.empty:
        df_multiclass_model_comparisons = df_multiclass_model_comparisons.sort_values(
            ["ID", "Target", "ComparisonType", "ReferenceModel", "Model"]
        ).reset_index(drop=True)
    if not df_calibration_curves.empty:
        df_calibration_curves = df_calibration_curves.sort_values(["ID", "Target", "Model", "BinLower"]).reset_index(
            drop=True
        )
    if not df_timing.empty:
        df_timing = df_timing.sort_values(["ID", "Target", "Stage"]).reset_index(drop=True)

    df_models.to_csv(output_dir / "resultados_modelos.csv", index=False)
    df_predictions.to_csv(output_dir / "predicoes_modelos.csv", index=False)
    df_tests.to_csv(output_dir / "testes_hipotese.csv", index=False)
    df_paired_tests.to_csv(output_dir / "testes_pareados_ganho.csv", index=False)
    df_multiclass_temporal_gain_tests.to_csv(output_dir / "multiclass_temporal_gain_tests.csv", index=False)
    df_multiclass_model_comparisons.to_csv(output_dir / "comparacoes_multiclasse.csv", index=False)
    build_multiclass_comparison_summary(df_multiclass_model_comparisons).to_csv(
        output_dir / "resumo_comparacoes_multiclasse.csv",
        index=False,
    )
    build_multiclass_model_ranking(df_models).to_csv(output_dir / "ranking_modelos_multiclasse.csv", index=False)
    df_calibration_curves.to_csv(output_dir / "curvas_calibracao.csv", index=False)
    build_global_gain_summary(df_models).to_csv(output_dir / "resumo_ganho_global.csv", index=False)
    df_timing.to_csv(output_dir / "tempos_execucao.csv", index=False)

    try:
        save_auc_plot(output_dir, df_models)
        save_roc_plot(output_dir, df_predictions)
    except Exception as exc:
        print(f"Aviso: falha ao gerar graficos: {exc}")


def process_volunteer(
        volunteer_id: str,
        volunteer_lookup: Dict[str, List[str]],
        config: PipelineConfig,
) -> VolunteerResult:
    """
    Núcleo de Trabalho Subordinado para a extração do fluxo por Voluntário individual.
    Engloba e roteia todas as predições de alvo para alvo, rodando avaliações binárias, testes nulos
    de X e Y e processamento multivariado, mantendo seus logs rastreáveis em memórias isoladas para ThreadPool.
    """
    volunteer_start = perf_counter()
    rows_models: List[Dict[str, object]] = []
    rows_predictions: List[Dict[str, object]] = []
    rows_tests: List[Dict[str, object]] = []
    rows_paired_tests: List[Dict[str, object]] = []
    rows_multiclass_temporal_gain_tests: List[Dict[str, object]] = []
    rows_multiclass_model_comparisons: List[Dict[str, object]] = []
    rows_calibration_curves: List[Dict[str, object]] = []
    rows_timing: List[Dict[str, object]] = []
    logs = [f"\nVoluntário: {volunteer_id}"]

    load_start = perf_counter()
    try:
        subject_data = load_subject_data(config, volunteer_id)
        base_df, eeg_columns = prepare_base_dataframe(subject_data)
        append_timing_result(
            rows_timing,
            volunteer_id=volunteer_id,
            target=None,
            stage="load_subject_data",
            seconds=perf_counter() - load_start,
        )
    except Exception as exc:
        logs.append(f"  Aviso: falha ao carregar dados: {exc}")
        append_timing_result(
            rows_timing,
            volunteer_id=volunteer_id,
            target=None,
            stage="volunteer_total",
            seconds=perf_counter() - volunteer_start,
            details="falha_no_carregamento",
        )
        return VolunteerResult(
            volunteer_id,
            rows_models,
            rows_predictions,
            rows_tests,
            rows_paired_tests,
            rows_multiclass_temporal_gain_tests,
            rows_multiclass_model_comparisons,
            rows_calibration_curves,
            rows_timing,
            logs,
        )

    if base_df.empty:
        logs.append("  Aviso: base vazia.")
        append_timing_result(
            rows_timing,
            volunteer_id=volunteer_id,
            target=None,
            stage="volunteer_total",
            seconds=perf_counter() - volunteer_start,
            details="base_vazia",
        )
        return VolunteerResult(
            volunteer_id,
            rows_models,
            rows_predictions,
            rows_tests,
            rows_paired_tests,
            rows_multiclass_temporal_gain_tests,
            rows_multiclass_model_comparisons,
            rows_calibration_curves,
            rows_timing,
            logs,
        )

    requested_targets = config.targets or list(BINARY_TARGETS)
    for target in requested_targets:
        target_start = perf_counter()
        if target in BINARY_TARGETS:
            neighbors = select_neighbors_for_target(volunteer_lookup, target, eeg_columns)
            if not neighbors:
                logs.append(f"  Aviso: sem vizinhos válidos para {target}.")
                continue

            prep_start = perf_counter()
            lag_col = f"{target}_lag1"
            required_columns = [target, lag_col] + neighbors
            df_model = base_df.dropna(subset=required_columns).copy().reset_index(drop=True)

            train_df, test_df = split_temporal(df_model, train_fraction=config.train_fraction)
            if len(train_df) < config.min_train_size or len(test_df) < config.min_test_size:
                logs.append(
                    f"  Aviso: split insuficiente para {target} "
                    f"(train={len(train_df)}, test={len(test_df)})."
                )
                continue

            y_train = train_df[target].to_numpy(dtype=int)
            y_test = test_df[target].to_numpy(dtype=int)
            if len(np.unique(y_train)) < 2:
                logs.append(f"  Aviso: treino sem duas classes para {target}.")
                continue
            if len(np.unique(y_test)) < 2:
                logs.append(f"  Aviso: teste sem duas classes para {target}.")
                continue

            target_data = prepare_target_data(
                train_df=train_df,
                test_df=test_df,
                target=target,
                neighbors=neighbors,
            )
            append_timing_result(
                rows_timing,
                volunteer_id=volunteer_id,
                target=target,
                stage="prepare_target_data",
                seconds=perf_counter() - prep_start,
                details=f"neighbors={len(neighbors)}",
            )

            predict_start = perf_counter()
            predictions = build_predictions_for_target(
                target_data=target_data,
                config=config,
                volunteer_id=volunteer_id,
                target=target,
            )
            if not predictions:
                logs.append(f"  Aviso: nenhum modelo binário habilitado para {target}.")
                continue
            append_timing_result(
                rows_timing,
                volunteer_id=volunteer_id,
                target=target,
                stage="fit_predict_models",
                seconds=perf_counter() - predict_start,
                details=f"models={len(predictions)}",
            )

            local_metric_rows: List[Dict[str, object]] = []
            for model_name, (feature_set, probs_full) in predictions.items():
                metric_row, calibration_curve = build_metric_row(
                    volunteer_id=volunteer_id,
                    target=target,
                    model_name=model_name,
                    feature_set=feature_set,
                    y_true=target_data.y_test,
                    probs=probs_full,
                    config=config,
                )
                threshold = float(metric_row.get("Threshold_used", 0.5))
                local_metric_rows.append(metric_row)
                append_prediction_rows(
                    rows_predictions=rows_predictions,
                    volunteer_id=volunteer_id,
                    target=target,
                    model_name=model_name,
                    feature_set=feature_set,
                    test_idx=target_data.test_idx,
                    y_true=target_data.y_test,
                    probs=probs_full,
                    threshold=threshold
                )
                if config.run_calibration_tests:
                    append_calibration_curve_rows(
                        rows_curves=rows_calibration_curves,
                        volunteer_id=volunteer_id,
                        target=target,
                        model_name=model_name,
                        feature_set=feature_set,
                        curve_rows=calibration_curve,
                    )
            rows_models.extend(apply_temporal_reference_deltas(local_metric_rows, config))

            perm_start = perf_counter()
            eeg_models = [
                model_name
                for model_name in [
                    "EmpiricalTable_EEG",
                    "NaiveBayes_EEG_Calibrated",
                    "Logistic_EEG_Calibrated",
                ]
                if model_name in predictions
            ]
            temporal_eeg_models = [
                model_name
                for model_name in [
                    "EmpiricalTable_TemporalEEG",
                    "NaiveBayes_TemporalEEG_Calibrated",
                    "Logistic_TemporalEEG_Calibrated",
                ]
                if model_name in predictions
            ]

            baseline_entry = predictions.get("Baseline_Mean")
            temporal_entry = predictions.get("Temporal_Ylag1")
            baseline_probs = baseline_entry[1] if baseline_entry is not None else None
            temporal_probs = temporal_entry[1] if temporal_entry is not None else None
            n_obs = len(target_data.y_test)
            if config.run_paired_gain_tests and temporal_probs is not None:
                for model_name in temporal_eeg_models:
                    rng_gain = np.random.default_rng(
                        stable_seed(config.random_state, volunteer_id, target, model_name, "PairedGain")
                    )
                    paired_rows = paired_gain_tests(
                        y_true=target_data.y_test,
                        reference_probs=temporal_probs,
                        model_probs=predictions[model_name][1],
                        config=config,
                        rng=rng_gain,
                    )
                    for paired_row in paired_rows:
                        rows_paired_tests.append(
                            {
                                "ID": volunteer_id,
                                "Target": target,
                                "Model": model_name,
                                "ReferenceModel": "Temporal_Ylag1",
                                "TestType": paired_row["TestType"],
                                "StatisticName": paired_row["StatisticName"],
                                "StatisticValue": paired_row["StatisticValue"],
                                "p_value": paired_row["p_value"],
                                "n_obs": paired_row["n_obs"],
                                "mean_delta_logloss": paired_row["mean_delta_logloss"],
                                "median_delta_logloss": paired_row["median_delta_logloss"],
                                "prop_obs_better": paired_row["prop_obs_better"],
                                "Conclusion": conclusion_from_pvalue(float(paired_row["p_value"]))
                                if np.isfinite(paired_row["p_value"])
                                else "Não avaliado",
                            }
                        )

            for model_name in eeg_models:
                model_probs = predictions[model_name][1]
                x_perm_result = x_permutation_retrain_logloss_test(
                    model_name=model_name,
                    observed_probs=model_probs,
                    target_data=target_data,
                    config=config,
                    volunteer_id=volunteer_id,
                    target=target,
                    reference_model="XPermutationNull",
                )
                append_hypothesis_result(
                    rows_tests=rows_tests,
                    volunteer_id=volunteer_id,
                    target=target,
                    test_type=x_perm_result["test_type"],
                    model_name=model_name,
                    reference_model=x_perm_result["reference_model"],
                    statistic_name=x_perm_result["statistic_name"],
                    statistic_value=x_perm_result["statistic_value"],
                    p_value=x_perm_result["p_value"],
                    extra_fields={"n_obs": n_obs},
                )

                if config.include_secondary_y_permutation_tests and baseline_probs is not None:
                    rng_baseline = np.random.default_rng(
                        stable_seed(config.random_state, volunteer_id, target, model_name, "YPermutation_DeltaLogLoss")
                    )
                    delta_baseline = delta_logloss_permutation_test(
                        y_true=target_data.y_test,
                        p_model=model_probs,
                        p_reference=baseline_probs,
                        n_permutations=config.n_permutations,
                        block_size=config.block_size,
                        rng=rng_baseline,
                        prob_clip_eps=config.prob_clip_eps,
                    )
                    append_hypothesis_result(
                        rows_tests=rows_tests,
                        volunteer_id=volunteer_id,
                        target=target,
                        test_type="YPermutation_DeltaLogLoss",
                        model_name=model_name,
                        reference_model="Baseline_Mean",
                        statistic_name="DeltaLogLoss",
                        statistic_value=delta_baseline["delta_obs"],
                        p_value=delta_baseline["p_value"],
                        extra_fields={"n_obs": n_obs},
                    )

                    rng_perm = np.random.default_rng(
                        stable_seed(config.random_state, volunteer_id, target, model_name, "YPermutation_LogLoss")
                    )
                    perm_result = permutation_pvalues_binary(
                        y_true=target_data.y_test,
                        probs=model_probs,
                        n_permutations=config.n_permutations,
                        block_size=config.block_size,
                        rng=rng_perm,
                        prob_clip_eps=config.prob_clip_eps,
                    )
                    append_hypothesis_result(
                        rows_tests=rows_tests,
                        volunteer_id=volunteer_id,
                        target=target,
                        test_type="YPermutation_LogLoss",
                        model_name=model_name,
                        reference_model="PermutationNull",
                        statistic_name="LogLoss",
                        statistic_value=perm_result["obs_ll"],
                        p_value=perm_result["p_value"],
                        extra_fields={"n_obs": n_obs},
                    )

            for model_name in temporal_eeg_models:
                model_probs = predictions[model_name][1]
                x_perm_result = x_permutation_retrain_logloss_test(
                    model_name=model_name,
                    observed_probs=model_probs,
                    target_data=target_data,
                    config=config,
                    volunteer_id=volunteer_id,
                    target=target,
                    reference_model="XPermutationNull_YlagFixed",
                )
                append_hypothesis_result(
                    rows_tests=rows_tests,
                    volunteer_id=volunteer_id,
                    target=target,
                    test_type=x_perm_result["test_type"],
                    model_name=model_name,
                    reference_model=x_perm_result["reference_model"],
                    statistic_name=x_perm_result["statistic_name"],
                    statistic_value=x_perm_result["statistic_value"],
                    p_value=x_perm_result["p_value"],
                    extra_fields={"n_obs": n_obs},
                )

                if config.include_secondary_y_permutation_tests and temporal_probs is not None:
                    rng_temporal = np.random.default_rng(
                        stable_seed(config.random_state, volunteer_id, target, model_name, "YPermutation_DeltaLogLoss")
                    )
                    delta_temporal = delta_logloss_permutation_test(
                        y_true=target_data.y_test,
                        p_model=model_probs,
                        p_reference=temporal_probs,
                        n_permutations=config.n_permutations,
                        block_size=config.block_size,
                        rng=rng_temporal,
                        prob_clip_eps=config.prob_clip_eps,
                    )
                    append_hypothesis_result(
                        rows_tests=rows_tests,
                        volunteer_id=volunteer_id,
                        target=target,
                        test_type="YPermutation_DeltaLogLoss",
                        model_name=model_name,
                        reference_model="Temporal_Ylag1",
                        statistic_name="DeltaLogLoss",
                        statistic_value=delta_temporal["delta_obs"],
                        p_value=delta_temporal["p_value"],
                        extra_fields={"n_obs": n_obs},
                    )

            append_timing_result(
                rows_timing,
                volunteer_id=volunteer_id,
                target=target,
                stage="permutation_tests",
                seconds=perf_counter() - perm_start,
                details=f"n_permutations={config.n_permutations}",
            )
            append_timing_result(
                rows_timing,
                volunteer_id=volunteer_id,
                target=target,
                stage="target_total",
                seconds=perf_counter() - target_start,
                details=f"neighbors={len(neighbors)}",
            )
            logs.append(
                f"  Target: {target} | vizinhos={len(neighbors)} | "
                f"block_size={config.block_size} | tempo={perf_counter() - target_start:.2f}s"
            )
            continue

        if target == "gk_ch":
            if not config.multiclass_models and not config.run_temporal_gain_multiclass:
                logs.append("  Aviso: modelos multiclasses desabilitados para gk_ch.")
                continue

            if config.gk_neighbor_mode != "union":
                logs.append(f"  Aviso: modo de vizinhança gk não suportado: {config.gk_neighbor_mode}.")
                continue

            neighbor_sets = select_neighbor_sets_for_gk(volunteer_lookup, eeg_columns)
            neighbors = neighbor_sets.get("union_neighbors", [])
            if not neighbors:
                logs.append("  Aviso: união de vizinhos vazia para gk_ch.")
                continue

            prep_start = perf_counter()
            required_columns = ["gk_ch", "gk_ch_lag1"] + neighbors
            df_model = base_df.dropna(subset=required_columns).copy().reset_index(drop=True)

            train_df, test_df = split_temporal(df_model, train_fraction=config.train_fraction)
            if len(train_df) < config.min_train_size or len(test_df) < config.min_test_size:
                logs.append(
                    f"  Aviso: split insuficiente para {target} "
                    f"(train={len(train_df)}, test={len(test_df)})."
                )
                continue

            if len(np.unique(train_df["gk_ch"])) < 3:
                logs.append("  Aviso: treino sem as três classes para gk_ch.")
                continue
            if len(np.unique(test_df["gk_ch"])) < 2:
                logs.append("  Aviso: teste sem variabilidade suficiente para gk_ch.")
                continue

            target_data = prepare_multiclass_target_data(
                train_df=train_df,
                test_df=test_df,
                neighbor_sets=neighbor_sets,
            )
            append_timing_result(
                rows_timing,
                volunteer_id=volunteer_id,
                target=target,
                stage="prepare_target_data",
                seconds=perf_counter() - prep_start,
                details=f"union_neighbors={len(neighbors)}",
            )

            predict_start = perf_counter()
            predictions = build_multiclass_predictions_for_target(
                target_data=target_data,
                config=config,
                volunteer_id=volunteer_id,
                target=target,
            )
            if not predictions:
                logs.append("  Aviso: nenhum modelo multiclasse habilitado para gk_ch.")
                continue
            append_timing_result(
                rows_timing,
                volunteer_id=volunteer_id,
                target=target,
                stage="fit_predict_models",
                seconds=perf_counter() - predict_start,
                details=f"models={len(predictions)}",
            )

            local_metric_rows: List[Dict[str, object]] = []
            for model_name, (feature_set, probs_full) in predictions.items():
                metric_row, _ = build_multiclass_metric_row(
                    volunteer_id=volunteer_id,
                    target=target,
                    model_name=model_name,
                    feature_set=feature_set,
                    y_true=target_data.y_test,
                    probs=probs_full,
                    config=config,
                )
                local_metric_rows.append(metric_row)
                append_multiclass_prediction_rows(
                    rows_predictions=rows_predictions,
                    volunteer_id=volunteer_id,
                    target=target,
                    model_name=model_name,
                    feature_set=feature_set,
                    test_idx=target_data.test_idx,
                    y_true=target_data.y_test,
                    probs=probs_full,
                )
            rows_models.extend(local_metric_rows)
            rows_multiclass_model_comparisons.extend(
                build_multiclass_model_comparison_rows(
                    volunteer_id=volunteer_id,
                    target=target,
                    y_true=target_data.y_test,
                    predictions=predictions,
                    config=config,
                )
            )
            if config.run_temporal_gain_multiclass:
                base_entry = predictions.get(MULTICLASS_TEMPORAL_BASE_MODEL)
                full_entry = predictions.get(MULTICLASS_TEMPORAL_FULL_MODEL)
                if base_entry is not None and full_entry is not None:
                    rng_gain = np.random.default_rng(
                        stable_seed(
                            config.random_state,
                            volunteer_id,
                            target,
                            MULTICLASS_TEMPORAL_FULL_MODEL,
                            "MulticlassTemporalGain",
                        )
                    )
                    rows_multiclass_temporal_gain_tests.append(
                        build_multiclass_temporal_gain_test_row(
                            volunteer_id=volunteer_id,
                            target=target,
                            y_true=target_data.y_test,
                            base_probs=base_entry[1],
                            full_probs=full_entry[1],
                            config=config,
                            rng=rng_gain,
                        )
                    )

            append_timing_result(
                rows_timing,
                volunteer_id=volunteer_id,
                target=target,
                stage="target_total",
                seconds=perf_counter() - target_start,
                details=f"union_neighbors={len(neighbors)}",
            )
            logs.append(
                f"  Target: {target} | union_neighbors={len(neighbors)} | "
                f"feature_sets={len(target_data.feature_sets)} | modelos={len(predictions)} | "
                f"tempo={perf_counter() - target_start:.2f}s"
            )
            continue

        logs.append(f"  Aviso: target não suportado no pipeline: {target}.")

    append_timing_result(
        rows_timing,
        volunteer_id=volunteer_id,
        target=None,
        stage="volunteer_total",
        seconds=perf_counter() - volunteer_start,
    )
    return VolunteerResult(
        volunteer_id,
        rows_models,
        rows_predictions,
        rows_tests,
        rows_paired_tests,
        rows_multiclass_temporal_gain_tests,
        rows_multiclass_model_comparisons,
        rows_calibration_curves,
        rows_timing,
        logs,
    )


def run_pipeline(config: PipelineConfig) -> None:
    """
    Função principal que detona o processamento global. Assina a carga paralela em cima
    do dicionário global e extrai as instâncias filhas de `process_volunteer`.
    """
    pipeline_start = perf_counter()
    neighbors_path = resolve_neighbors_csv(config.neighbors_csv)
    neighbors_table = load_neighbors_table(neighbors_path)
    neighbors_lookup = build_neighbors_lookup(neighbors_table)
    volunteer_ids = config.volunteers or sorted(neighbors_lookup.keys())
    if config.mode == "test" and not config.volunteers:
        volunteer_ids = volunteer_ids[:1]

    if not volunteer_ids:
        raise ValueError("Nenhum voluntário disponível para execução.")

    rows_models: List[Dict[str, object]] = []
    rows_predictions: List[Dict[str, object]] = []
    rows_tests: List[Dict[str, object]] = []
    rows_paired_tests: List[Dict[str, object]] = []
    rows_multiclass_temporal_gain_tests: List[Dict[str, object]] = []
    rows_multiclass_model_comparisons: List[Dict[str, object]] = []
    rows_calibration_curves: List[Dict[str, object]] = []
    rows_timing: List[Dict[str, object]] = []
    max_workers = max(1, min(int(config.n_jobs), len(volunteer_ids) if volunteer_ids else 1))

    print(
        f"Modo={config.mode} | voluntarios={len(volunteer_ids)} | "
        f"targets={config.targets} | permutações={config.n_permutations} | processos={max_workers}"
    )

    if max_workers == 1 or len(volunteer_ids) <= 1:
        for volunteer_id in volunteer_ids:
            result = process_volunteer(volunteer_id, neighbors_lookup.get(volunteer_id, {}), config)
            for message in result.logs:
                print(message)
            rows_models.extend(result.rows_models)
            rows_predictions.extend(result.rows_predictions)
            rows_tests.extend(result.rows_tests)
            rows_paired_tests.extend(result.rows_paired_tests)
            rows_multiclass_temporal_gain_tests.extend(result.rows_multiclass_temporal_gain_tests)
            rows_multiclass_model_comparisons.extend(result.rows_multiclass_model_comparisons)
            rows_calibration_curves.extend(result.rows_calibration_curves)
            rows_timing.extend(result.rows_timing)
    else:
        print(f"Executando em paralelo com {max_workers} processos...")
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_map = {
                executor.submit(
                    process_volunteer,
                    volunteer_id,
                    neighbors_lookup.get(volunteer_id, {}),
                    config,
                ): volunteer_id
                for volunteer_id in volunteer_ids
            }
            for future in as_completed(future_map):
                volunteer_id = future_map[future]
                try:
                    result = future.result()
                except Exception as exc:
                    print(f"\nVoluntário: {volunteer_id}")
                    print(f"  Aviso: falha no processamento paralelo: {exc}")
                    continue

                for message in result.logs:
                    print(message)
                rows_models.extend(result.rows_models)
                rows_predictions.extend(result.rows_predictions)
                rows_tests.extend(result.rows_tests)
                rows_paired_tests.extend(result.rows_paired_tests)
                rows_multiclass_temporal_gain_tests.extend(result.rows_multiclass_temporal_gain_tests)
                rows_multiclass_model_comparisons.extend(result.rows_multiclass_model_comparisons)
                rows_calibration_curves.extend(result.rows_calibration_curves)
                rows_timing.extend(result.rows_timing)

    append_timing_result(
        rows_timing,
        volunteer_id="__pipeline__",
        target=None,
        stage="pipeline_total",
        seconds=perf_counter() - pipeline_start,
        details=f"n_jobs={max_workers}",
    )

    save_results(
        config=config,
        output_dir=config.output_dir,
        rows_models=rows_models,
        rows_predictions=rows_predictions,
        rows_tests=rows_tests,
        rows_paired_tests=rows_paired_tests,
        rows_multiclass_temporal_gain_tests=rows_multiclass_temporal_gain_tests,
        rows_multiclass_model_comparisons=rows_multiclass_model_comparisons,
        rows_calibration_curves=rows_calibration_curves,
        rows_timing=rows_timing,
    )
    print(f"\nArquivos salvos em: {config.output_dir.resolve()}")
    print(f"Tempo total do pipeline: {perf_counter() - pipeline_start:.2f}s")


def apply_execution_mode_defaults(args: argparse.Namespace) -> PipelineConfig:
    """
    Constrói a instância de configuração cruzando overrides de CLI e Defaults Constantes.
    """
    mode = args.mode
    defaults = {
        "output_dir": DEFAULT_CONFIG.output_dir,
        "n_permutations": DEFAULT_CONFIG.n_permutations,
        "n_jobs": DEFAULT_CONFIG.n_jobs,
        "include_secondary_y_permutation_tests": DEFAULT_CONFIG.include_secondary_y_permutation_tests,
    }
    if mode == "test":
        defaults.update(TEST_MODE_DEFAULTS)

    output_dir = args.output_dir if args.output_dir is not None else defaults["output_dir"]
    n_permutations = args.n_permutations if args.n_permutations is not None else defaults["n_permutations"]
    n_jobs = args.n_jobs if args.n_jobs is not None else defaults["n_jobs"]
    include_secondary = defaults["include_secondary_y_permutation_tests"]
    if args.skip_secondary_y_permutation_tests:
        include_secondary = False

    return PipelineConfig(
        mode=mode,
        data_dir=args.data_dir,
        neighbors_csv=args.neighbors_csv,
        output_dir=output_dir,
        train_fraction=args.train_fraction,
        min_train_size=args.min_train_size,
        min_test_size=args.min_test_size,
        n_permutations=max(1, n_permutations),
        block_size=args.block_size,
        alpha_laplace=args.alpha_laplace,
        prob_clip_eps=args.prob_clip_eps,
        calibration_cv=args.calibration_cv,
        min_class_count_for_calibration=args.min_class_count_for_calibration,
        random_state=args.random_state,
        use_empirical_backoff=args.use_empirical_backoff,
        empirical_backoff_C=args.empirical_backoff_c,
        include_secondary_y_permutation_tests=include_secondary,
        volunteers=args.volunteers,
        targets=normalize_targets(args.targets),
        binary_models=normalize_model_names(args.binary_models, DEFAULT_BINARY_MODELS, label="Modelo binário"),
        multiclass_models=normalize_model_names(
            args.multiclass_models,
            ALL_MULTICLASS_MODELS,
            label="Modelo multiclasse",
        ),
        gk_neighbor_mode=args.gk_neighbor_mode,
        n_jobs=max(1, n_jobs),
        run_paired_gain_tests=args.run_paired_gain_tests,
        run_information_gain_tests=args.run_information_gain_tests,
        run_calibration_tests=args.run_calibration_tests,
        run_threshold_analysis=args.run_threshold_analysis,
        run_brier_skill_tests=args.run_brier_skill_tests,
        run_auc_pr_gain_analysis=args.run_auc_pr_gain_analysis,
        run_temporal_gain_multiclass=args.run_temporal_gain_multiclass,
        run_multiclass_model_comparisons=args.run_multiclass_model_comparisons,
        calibration_bins=max(2, args.calibration_bins),
    )


def parse_args() -> PipelineConfig:
    """
    Roteador de linha de comando base.
    """
    default_mode = "test" if SCRIPT_TEST_MODE else DEFAULT_CONFIG.mode
    parser = argparse.ArgumentParser(
        description="Avaliação preditiva probabilística binária e multiclasse de EEG em série temporal."
    )
    parser.add_argument("--mode", choices=["test", "complete"], default=default_mode)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CONFIG.data_dir)
    parser.add_argument("--neighbors-csv", type=Path, default=DEFAULT_CONFIG.neighbors_csv)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--targets",
        nargs="*",
        default=DEFAULT_CONFIG.targets,
        help="Targets a rodar: bin_left bin_center bin_right gk_ch ou aliases em PT.",
    )
    parser.add_argument(
        "--binary-models",
        nargs="*",
        default=DEFAULT_CONFIG.binary_models,
        help="Subconjunto dos modelos binários.",
    )
    parser.add_argument(
        "--multiclass-models",
        nargs="*",
        default=DEFAULT_CONFIG.multiclass_models,
        help="Subconjunto dos modelos multiclasses para gk_ch.",
    )
    parser.add_argument(
        "--gk-neighbor-mode",
        choices=["union"],
        default=DEFAULT_CONFIG.gk_neighbor_mode,
        help="Como montar as features de gk_ch a partir das vizinhanças binárias.",
    )
    parser.add_argument("--train-fraction", type=float, default=DEFAULT_CONFIG.train_fraction)
    parser.add_argument("--min-train-size", type=int, default=DEFAULT_CONFIG.min_train_size)
    parser.add_argument("--min-test-size", type=int, default=DEFAULT_CONFIG.min_test_size)
    parser.add_argument("--n-permutations", type=int, default=None)
    parser.add_argument("--block-size", type=int, default=DEFAULT_CONFIG.block_size)
    parser.add_argument("--alpha-laplace", type=float, default=DEFAULT_CONFIG.alpha_laplace)
    parser.add_argument("--prob-clip-eps", type=float, default=DEFAULT_CONFIG.prob_clip_eps)
    parser.add_argument("--calibration-cv", type=int, default=DEFAULT_CONFIG.calibration_cv)
    parser.add_argument(
        "--min-class-count-for-calibration",
        type=int,
        default=DEFAULT_CONFIG.min_class_count_for_calibration,
    )
    parser.add_argument("--random-state", type=int, default=DEFAULT_CONFIG.random_state)
    parser.add_argument("--use-empirical-backoff", action="store_true")
    parser.add_argument("--empirical-backoff-c", type=float, default=DEFAULT_CONFIG.empirical_backoff_C)
    parser.add_argument("--skip-secondary-y-permutation-tests", action="store_true")
    parser.add_argument("--volunteers", nargs="*", default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument(
        "--run-paired-gain-tests",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CONFIG.run_paired_gain_tests,
    )
    parser.add_argument(
        "--run-information-gain-tests",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CONFIG.run_information_gain_tests,
    )
    parser.add_argument(
        "--run-calibration-tests",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CONFIG.run_calibration_tests,
    )
    parser.add_argument(
        "--run-threshold-analysis",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CONFIG.run_threshold_analysis,
    )
    parser.add_argument(
        "--run-brier-skill-tests",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CONFIG.run_brier_skill_tests,
    )
    parser.add_argument(
        "--run-auc-pr-gain-analysis",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CONFIG.run_auc_pr_gain_analysis,
    )
    parser.add_argument(
        "--run-temporal-gain-multiclass",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CONFIG.run_temporal_gain_multiclass,
    )
    parser.add_argument(
        "--run-multiclass-model-comparisons",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_CONFIG.run_multiclass_model_comparisons,
        help="Gera comparacoes_multiclasse.csv com modelos pareados entre si e contra lag1.",
    )
    parser.add_argument("--calibration-bins", type=int, default=DEFAULT_CONFIG.calibration_bins)
    args = parser.parse_args()

    return apply_execution_mode_defaults(args)


if __name__ == "__main__":
    run_pipeline(parse_args())
