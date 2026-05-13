"""
Configurações globais e estruturas de dados para o pipeline de predição.
Centraliza constantes de variáveis alvo (targets), configurações de modelos de
Séries Temporais/Campos Aleatórios de Markov (MRF) e DataClasses que trafegam
pelo pipeline.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Evita oversubscription entre BLAS/OpenMP e o paralelismo por processo do pipeline.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# Constantes Matemáticas e Escopo
EPS = 1e-12
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
RAW_PROCESSED_DATA_DIR = DATA_DIR / "raw" / "processed_data"
TEST_DATA_DIR = DATA_DIR / "Test"
RESULTS_DIR = PROJECT_ROOT / "results"
PREDICTION_TESTS_DIR = RESULTS_DIR / "Prediction_Tests"
TEST_PREDICTION_DIR = RESULTS_DIR / "Test" / "Prediction_Tests"

# Mapeamento de Targets e Vizinhanças
BINARY_TARGETS = ["bin_left", "bin_center", "bin_right"]
MULTICLASS_TARGETS = ["gk_ch"]
ALL_TARGETS = BINARY_TARGETS + MULTICLASS_TARGETS
TARGET_TO_GK = {"bin_left": 0, "bin_center": 1, "bin_right": 2}

GK_NEIGHBOR_FEATURE_SETS = [
    ("LeftNeighbors", "left_neighbors", "bin_left"),
    ("CenterNeighbors", "center_neighbors", "bin_center"),
    ("RightNeighbors", "right_neighbors", "bin_right"),
]

PT_TARGET_ALIAS = {
    "bin_esquerda": "bin_left",
    "bin_meio": "bin_center",
    "bin_direita": "bin_right",
    "gk_ch": "gk_ch",
}

# Constantes de Modelos Binários
EMPIRICAL_MODELS = {"EmpiricalTable_EEG", "EmpiricalTable_TemporalEEG"}
NAIVE_BAYES_MODELS = {"NaiveBayes_EEG_Calibrated", "NaiveBayes_TemporalEEG_Calibrated"}
LOGISTIC_MODELS = {"Logistic_EEG_Calibrated", "Logistic_TemporalEEG_Calibrated"}
TEMPORAL_EEG_MODELS = {
    "EmpiricalTable_TemporalEEG",
    "NaiveBayes_TemporalEEG_Calibrated",
    "Logistic_TemporalEEG_Calibrated",
}

# Constantes de Modelos Multiclasse
MULTICLASS_TEMPORAL_BASE_MODEL = "MultinomialLR_TemporalLag1"
MULTICLASS_TEMPORAL_FULL_MODEL = "MultinomialLR_TemporalUnion"
MULTICLASS_EMPIRICAL_TEMPORAL_MODEL = "EmpiricalMRF_TemporalUnion"
MULTICLASS_OVO_TEMPORAL_UNION_MODEL = "OvO_Logistic_TemporalUnion"
MULTICLASS_OVR_TEMPORAL_UNION_MODEL = "OvR_Logistic_TemporalUnion"
MULTICLASS_LAG1_REFERENCE_MODEL = "Temporal_gk_lag1"

DIRECTIONAL_MULTICLASS_MODELS = [
    "DirectionalLogistic",
    "DirectionalLogistic_Temporal",
    "DirectionalNaiveBayes",
    "DirectionalNaiveBayes_Temporal",
    "DirectionalEmpirical",
    "DirectionalEmpirical_Temporal",
]

# Configurações de Permutação
PERMUTATION_BATCH_SIZE = 256

DEFAULT_BINARY_MODELS = [
    "Baseline_Mean",
    "Temporal_Ylag1",
    "EmpiricalTable_EEG",
    "NaiveBayes_EEG_Calibrated",
    "Logistic_EEG_Calibrated",
    "EmpiricalTable_TemporalEEG",
    "NaiveBayes_TemporalEEG_Calibrated",
    "Logistic_TemporalEEG_Calibrated",
]

DEFAULT_MULTICLASS_MODELS = [
    "MultinomialLR_Union",
    "OvO_Logistic_Union",
    "OvR_Logistic_Union",
    "EmpiricalMRF_Union",
    MULTICLASS_TEMPORAL_FULL_MODEL,
    MULTICLASS_OVO_TEMPORAL_UNION_MODEL,
    MULTICLASS_OVR_TEMPORAL_UNION_MODEL,
    MULTICLASS_EMPIRICAL_TEMPORAL_MODEL,
    *DIRECTIONAL_MULTICLASS_MODELS,
    MULTICLASS_TEMPORAL_BASE_MODEL,
    MULTICLASS_LAG1_REFERENCE_MODEL,
]

ALL_MULTICLASS_MODELS = list(dict.fromkeys(DEFAULT_MULTICLASS_MODELS))

# Booleano principal para alternar o modo padrão do pipeline.
# Verifique este ponto quando quiser ligar/desligar a execução rápida.
# False -> modo completo, saindo em results/Prediction_Tests
# True  -> modo teste, saindo em results/Test/Prediction_Tests
SCRIPT_TEST_MODE = False

@dataclass
class PipelineConfig:
    """
    Configurações principais de execução do pipeline.
    Contém parâmetros de I/O, métricas, hiperparâmetros de inferência
    e flags de controle de execução.
    """
    mode: str = "test"
    data_dir: Path = RAW_PROCESSED_DATA_DIR
    neighbors_csv: Optional[Path] = None
    output_dir: Path = Path(".")
    train_fraction: float = 0.70
    min_train_size: int = 30
    min_test_size: int = 10
    n_permutations: int = 200
    block_size: int = 9
    alpha_laplace: float = 1.0
    prob_clip_eps: float = 1e-6
    calibration_cv: int = 3
    min_class_count_for_calibration: int = 10
    random_state: int = 42
    use_empirical_backoff: bool = False
    empirical_backoff_C: float = 0.5
    include_secondary_y_permutation_tests: bool = True
    volunteers: Optional[List[str]] = None
    targets: Optional[List[str]] = None
    binary_models: Optional[List[str]] = None
    multiclass_models: Optional[List[str]] = None
    gk_neighbor_mode: str = "union"
    n_jobs: int = 4
    # Flags que ligam/desligam os blocos de testes e análises do pipeline.
    # Se quiser revisar "onde está o booleano que liga os testes", comece por estas opções.
    run_paired_gain_tests: bool = True
    run_information_gain_tests: bool = True
    run_calibration_tests: bool = True
    run_threshold_analysis: bool = True
    run_brier_skill_tests: bool = True
    run_auc_pr_gain_analysis: bool = True
    run_temporal_gain_multiclass: bool = True
    run_multiclass_model_comparisons: bool = True
    calibration_bins: int = 10

DEFAULT_CONFIG = PipelineConfig(
    mode="complete",
    volunteers=None,  # Roda todos os voluntários da tabela
    targets=list(MULTICLASS_TARGETS),
    binary_models=list(DEFAULT_BINARY_MODELS),
    multiclass_models=list(DEFAULT_MULTICLASS_MODELS),
    n_permutations=5000,  # Modo completo padrão ainda rigoroso, mas viável
    block_size=9,  # Preserva a autocorrelação do EEG
    output_dir=PREDICTION_TESTS_DIR,

    # Mantém a análise global completa.
    run_paired_gain_tests=True,
    run_information_gain_tests=True,
    run_calibration_tests=True,
    run_threshold_analysis=True,
    run_auc_pr_gain_analysis=True,
    run_temporal_gain_multiclass=True,
    run_multiclass_model_comparisons=True,

    n_jobs=4,
)

TEST_MODE_DEFAULTS = {
    "output_dir": TEST_PREDICTION_DIR,
    "n_permutations": 20,
    "n_jobs": 1,
    "include_secondary_y_permutation_tests": False,
}

@dataclass
class TargetData:
    """
    Estrutura de dados contendo matrizes de design e vetores alvo isolados
    para um alvo (target) binário específico.
    """
    y_train: np.ndarray
    y_test: np.ndarray
    test_idx: np.ndarray
    lag_train: np.ndarray
    lag_test: np.ndarray
    X_train_eeg: np.ndarray
    X_test_eeg: np.ndarray
    X_train_eeg_nb: np.ndarray
    X_test_eeg_nb: np.ndarray
    X_train_temporal_eeg: np.ndarray
    X_test_temporal_eeg: np.ndarray
    X_train_temporal_eeg_nb: np.ndarray
    X_test_temporal_eeg_nb: np.ndarray

@dataclass
class MulticlassFeatureSetData:
    """
    Estrutura de dados para um subconjunto de features usado em modelagem multiclasse.
    """
    feature_set: str
    neighbors: List[str]
    X_train: np.ndarray
    X_test: np.ndarray
    X_train_temporal: np.ndarray
    X_test_temporal: np.ndarray
    X_train_bin: np.ndarray
    X_test_bin: np.ndarray
    X_train_temporal_bin: np.ndarray
    X_test_temporal_bin: np.ndarray

@dataclass
class MulticlassTargetData:
    """
    Estrutura de dados agregando rótulos, lags temporais e múltiplos conjuntos de
    features organizados para modelagem multiclasse.
    """
    y_train: np.ndarray
    y_test: np.ndarray
    test_idx: np.ndarray
    lag_train: np.ndarray
    lag_test: np.ndarray
    X_train_union: np.ndarray
    X_test_union: np.ndarray
    X_train_temporal_union: np.ndarray
    X_test_temporal_union: np.ndarray
    X_train_union_bin: np.ndarray
    X_test_union_bin: np.ndarray
    X_train_temporal_union_bin: np.ndarray
    X_test_temporal_union_bin: np.ndarray
    feature_sets: Dict[str, MulticlassFeatureSetData]

@dataclass
class VolunteerResult:
    """
    Agregação de resultados computados ao longo do pipeline para um único voluntário.
    """
    volunteer_id: str
    rows_models: List[Dict[str, object]]
    rows_predictions: List[Dict[str, object]]
    rows_tests: List[Dict[str, object]]
    rows_paired_tests: List[Dict[str, object]]
    rows_multiclass_temporal_gain_tests: List[Dict[str, object]]
    rows_multiclass_model_comparisons: List[Dict[str, object]]
    rows_calibration_curves: List[Dict[str, object]]
    rows_timing: List[Dict[str, object]]
    logs: List[str]
