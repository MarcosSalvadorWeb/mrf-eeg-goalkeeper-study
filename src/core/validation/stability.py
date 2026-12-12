"""
Validação de Estabilidade Preditiva (Full Brain vs. MRF Neighbors).

Este script avalia estatisticamente se a perda de capacidade preditiva ao trocar
o modelo completo (todos os eletrodos de EEG) pelo modelo reduzido
(apenas vizinhos pre-estimados pelo MRF) é aceitável ou significativa.

RESTRIÇÕES DE ESCOPO:
- Alvos estritamente limitados a: 'bin_esquerda', 'bin_meio', 'bin_direita' e 'gk_ch'.

TÉCNICAS ESTATÍSTICAS INTEGRADAS:
- Validação Empírica (Block Bootstrap e Permutação).
- Teste de Diebold-Mariano (HAC).
- Informação Mútua Contínua.
- Aproximação Bayesiana (FBST).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Optional, Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, rankdata, wilcoxon
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

# Dependências do projeto
if __package__:
    from ..mrf_core import Configuracao as ConfiguracaoCore
    from ..mrf_core import CarregadorDados, autocorrelacao
else:
    from core.mrf_core import Configuracao as ConfiguracaoCore
    from core.mrf_core import CarregadorDados, autocorrelacao

# ============================================================================
# [ CONFIGURAÇÕES GLOBAIS ]
# ============================================================================

MODEL_ROOT = Path("../../../data/Test/")
OUT_ROOT = Path("../../../results/Test/")
NEIGHBOR_TABLE = MODEL_ROOT / "tabelas" / "metricas_finais_cv_calibrado.csv"
OUTPUT_ROOT = OUT_ROOT / "Stability_Tests"

VOLUNTEERS_TO_RUN: Optional[List[str]] = None
TARGETS_TO_RUN: Optional[List[str]] = None

ALLOW_GK_CH_COMPOSITE_NEIGHBORS = True
INCLUDE_GK_CH_WHEN_TARGETS_NONE = True
INCLUDE_TARGET_LAG = False

TEST_SIZE = 0.30
RANDOM_SEED = 42
SIGNIFICANCE_LEVEL = 0.05

LOGISTIC_MAX_ITER = 1000
LOGISTIC_C = 1.0
PROB_EPS = 1e-8
KL_NEAR_ZERO_THRESHOLD = 1e-3

RESIDUAL_CORR_METHOD = "spearman"
RESIDUAL_CORR_SIGNAL = "llr_t"

ACF_MAX_LAG = 10
ACF_SIGNIFICANCE_Z = 1.96
EEG_LAG_QUANTILE = 0.75
BLOCK_MULTIPLIER = 1.0
MIN_BLOCK_SIZE = 3
MAX_BLOCK_FRACTION = 0.1

USE_FIXED_BLOCK_SIZE = True
FIXED_BLOCK_SIZE = 9

N_WILCOXON_BOOTSTRAPS = 5000
N_LR_BOOTSTRAPS = 5000
N_SUMMARY_BOOTSTRAPS = 5000
N_OPTIMALITY_PERMUTATIONS = 5000

DM_MAX_LAG: Optional[int] = None

# [ FLAGS DE EXECUÇÃO DE TESTES ]
RUN_CLASSIC_WILCOXON_PROB = False
RUN_EMPIRICAL_WILCOXON_PROB = True
RUN_CLASSIC_WILCOXON_LLR = False
RUN_LR_BOOTSTRAP_MBB = True
RUN_LR_BOOTSTRAP_CBB = True
RUN_DIEBOLD_MARIANO = True
RUN_FBST = True
RUN_SUMMARY_BOOTSTRAP = True
RUN_MUTUAL_INFO = True
RUN_NEIGHBOR_OPTIMALITY_PERMUTATION = True

SAVE_BOOTSTRAP_DRAWS = True
SAVE_POINTWISE_TABLES = True
SAVE_CONFIG_SNAPSHOT = True
SAVE_README = True

# ============================================================================
# [ MAPAS DE ALVOS (ESCOPO RESTRITO) ]
# ============================================================================

TARGET_ALIASES = {
    "bin_left": "bin_esquerda",
    "bin_center": "bin_meio",
    "bin_right": "bin_direita",
    "bin_esquerda": "bin_esquerda",
    "bin_meio": "bin_meio",
    "bin_direita": "bin_direita",
    "gk_ch": "gk_ch",
}

BINARY_TARGETS = {"bin_esquerda", "bin_meio", "bin_direita"}
MULTICLASS_TARGETS = {"gk_ch"}


# ============================================================================
# [ HELPERS E UTILITÁRIOS ]
# ============================================================================

def normalize_target_name(name: str) -> str:
    """
    Padroniza o nome da variável alvo rejeitando qualquer alvo fora do escopo.
    """
    key = str(name).strip().lower()
    if key not in TARGET_ALIASES:
        raise KeyError(f"Target não suportado neste escopo: {name}. "
                       f"Permitidos: {list(TARGET_ALIASES.keys())}")
    return TARGET_ALIASES[key]


def config_snapshot() -> Dict[str, Any]:
    """
    Gera um dicionário com os hiperparâmetros atuais para reprodutibilidade.
    """
    return {k: v for k, v in globals().items() if k.isupper() and not k.startswith("_")}


def split_temporal_local(df: pd.DataFrame, test_size: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Realiza o split da base de dados mantendo a ordem temporal intacta.
    """
    n = len(df)
    cut = int(n * (1.0 - test_size))
    treino = df.iloc[:cut].copy().reset_index(drop=True)
    teste = df.iloc[cut:].copy().reset_index(drop=True)
    return treino, teste


# ============================================================================
# [ CARGA E PREPARAÇÃO DA BASE ]
# ============================================================================

def load_neighbor_table_strict(path: Path) -> pd.DataFrame:
    """
    Carrega a tabela de vizinhos do MRF, filtrando apenas targets do escopo.
    Gera erro se faltar coluna ou houver linhas sem vizinhos.
    """
    if not path.exists():
        raise FileNotFoundError(f"Tabela de vizinhos não encontrada: {path}")

    df = pd.read_csv(path)
    required = {"ID", "Variavel", "vizinhos"}
    if required - set(df.columns):
        raise ValueError("Colunas ausentes na tabela de vizinhos.")

    df = df[["ID", "Variavel", "vizinhos"]].copy()
    df["ID"] = df["ID"].astype(str)

    df = df[df["Variavel"].str.lower().isin(TARGET_ALIASES.keys())].copy()
    df["Variavel"] = df["Variavel"].map(normalize_target_name)
    df["vizinhos_lista"] = df["vizinhos"].apply(parse_neighbor_list)

    if (df["vizinhos_lista"].map(len) == 0).any():
        raise ValueError("Linhas com vizinhos vazios encontradas.")
    if df.duplicated(subset=["ID", "Variavel"], keep=False).any():
        raise ValueError("Duplicidade de voluntário/variável na tabela.")

    return df.reset_index(drop=True)


def parse_neighbor_list(raw: Any) -> List[str]:
    """
    Converte a string literal de lista do CSV para uma lista real de Python.
    """
    if not isinstance(raw, str): raise TypeError(f"Lista inválida: {raw}")
    parsed = ast.literal_eval(raw)
    if not isinstance(parsed, list): raise ValueError(f"Não é lista: {raw}")
    return [str(item) for item in parsed]


def build_neighbor_lookup(df: pd.DataFrame) -> Dict[str, Dict[str, List[str]]]:
    """
    Constrói um dicionário O(1) para acesso aos vizinhos: dict[vol][target].
    """
    lookup: Dict[str, Dict[str, List[str]]] = {}
    for _, row in df.iterrows():
        lookup.setdefault(row["ID"], {})[row["Variavel"]] = list(row["vizinhos_lista"])
    return lookup


def prepare_base_dataframe_strict(dados_vol: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, List[str]]:
    """
    Funde os dataframes de EEG e Comportamento. Cria lags das decisões e mapeia gk_ch.
    """
    eeg = dados_vol["eeg"].copy()
    comp = dados_vol["comportamento"].copy()

    n = min(len(eeg), len(comp))
    eeg = eeg.iloc[:n].reset_index(drop=True)
    comp = comp.iloc[:n].reset_index(drop=True)

    if "gk_ch" not in comp.columns:
        raise ValueError("Coluna 'gk_ch' não encontrada no comportamento.")

    eeg_cols = list(eeg.columns)
    df = pd.DataFrame(index=np.arange(n))
    for col in eeg_cols:
        df[col] = pd.to_numeric(eeg[col], errors="coerce")

    df["orig_idx"] = np.arange(n, dtype=int)
    df["gk_ch"] = pd.to_numeric(comp["gk_ch"], errors="coerce")
    df = df[df["gk_ch"].isin([0, 1, 2])].copy().reset_index(drop=True)
    if df.empty:
        raise ValueError("Base vazia após filtrar gk_ch válido.")

    df["gk_ch"] = df["gk_ch"].astype(int)
    df["gk_ch_lag1"] = df["gk_ch"].shift(1)

    for value, name in [(0, "bin_esquerda"), (1, "bin_meio"), (2, "bin_direita")]:
        df[name] = (df["gk_ch"] == value).astype(int)
        df[f"{name}_lag1"] = df[name].shift(1)

    lag_cols = ["gk_ch_lag1", "bin_esquerda_lag1", "bin_meio_lag1", "bin_direita_lag1"]
    df = df.dropna(subset=lag_cols).reset_index(drop=True)

    df["gk_ch_lag1"] = df["gk_ch_lag1"].astype(int)
    for col in ["bin_esquerda_lag1", "bin_meio_lag1", "bin_direita_lag1"]:
        df[col] = df[col].astype(int)

    return df, eeg_cols


def resolve_volunteers(lookup: Dict[str, Dict[str, List[str]]]) -> List[str]:
    """Retorna a lista de voluntários a serem avaliados baseada na configuração."""
    available = sorted(lookup.keys())
    if VOLUNTEERS_TO_RUN is None:
        return available
    requested = [str(v) for v in VOLUNTEERS_TO_RUN]
    missing = sorted(set(requested) - set(available))
    if missing:
        raise KeyError(f"Voluntários sem vizinhança: {missing}")
    return requested


def resolve_targets(df_neighbors: pd.DataFrame) -> List[str]:
    """Retorna os alvos a serem validados."""
    available = sorted(df_neighbors["Variavel"].unique().tolist())
    if TARGETS_TO_RUN is None:
        targets = list(available)
        if INCLUDE_GK_CH_WHEN_TARGETS_NONE and ALLOW_GK_CH_COMPOSITE_NEIGHBORS and "gk_ch" not in targets:
            targets.append("gk_ch")
        return targets
    return [normalize_target_name(t) for t in TARGETS_TO_RUN]


def build_target_series(loader: CarregadorDados, dados_vol: Dict[str, pd.DataFrame], df_base: pd.DataFrame,
                        target: str) -> np.ndarray:
    """Gera o array numpy alvo baseado na matriz de comportamento."""
    if target == "gk_ch":
        return df_base["gk_ch"].astype(int).to_numpy()
    return np.asarray(loader._construir_alvo(dados_vol["comportamento"], target, df_base["orig_idx"].to_numpy()),
                      dtype=int)


def build_model_dataframe(loader: CarregadorDados, dados_vol: Dict[str, pd.DataFrame], df_base: pd.DataFrame,
                          target: str) -> Tuple[pd.DataFrame, str | None]:
    """Adiciona o vetor do Target e do Lag-1 (se configurado) à base de dados."""
    df_model = df_base.copy()
    df_model[target] = build_target_series(loader, dados_vol, df_base, target)

    lag_col = None
    if INCLUDE_TARGET_LAG:
        lag_col = "gk_ch_lag1" if target == "gk_ch" else f"{target}_lag1"
        df_model[lag_col] = df_model[target].shift(1)
        df_model = df_model.dropna(subset=[lag_col]).reset_index(drop=True)
        df_model[lag_col] = df_model[lag_col].astype(int)

    return df_model, lag_col


def resolve_neighbors_for_target(lookup_vol: Dict[str, List[str]], target: str, eeg_cols: Sequence[str]) -> List[str]:
    """Recupera a lista exata de features da vizinhança para um alvo específico."""
    if target == "gk_ch":
        if not ALLOW_GK_CH_COMPOSITE_NEIGHBORS:
            raise KeyError("gk_ch solicitado, mas composições desativadas.")
        neigh = sorted({col for name in BINARY_TARGETS for col in lookup_vol.get(name, [])})
    else:
        neigh = list(lookup_vol.get(target, []))

    invalid = [col for col in neigh if col not in eeg_cols]
    if invalid or not neigh:
        raise ValueError(f"Vizinhos inválidos ou vazios para {target}: {invalid}")
    return neigh


# ============================================================================
# [ MODELAGEM ]
# ============================================================================

def fit_logistic_model(x_train: np.ndarray, y_train: np.ndarray) -> Tuple[StandardScaler, LogisticRegression]:
    """Ajusta uma regressão logística padronizada por Z-score."""
    scaler = StandardScaler()
    x_train_std = scaler.fit_transform(x_train)
    model = LogisticRegression(C=LOGISTIC_C, max_iter=LOGISTIC_MAX_ITER, random_state=RANDOM_SEED)
    model.fit(x_train_std, y_train)
    return scaler, model


def predict_probabilities(scaler: StandardScaler, model: LogisticRegression, x_eval: np.ndarray) -> np.ndarray:
    """Extrai probabilidades preditas no conjunto de avaliação e aplica clipping numérico."""
    probs = model.predict_proba(scaler.transform(x_eval))
    return clip_probabilities(probs)


def clip_probabilities(probs: np.ndarray) -> np.ndarray:
    """Impede que probabilidades atinjam 0 ou 1, evitando explosão de logaritmos."""
    probs = np.asarray(probs, dtype=float)
    probs = np.clip(probs, PROB_EPS, 1.0 - PROB_EPS)
    if probs.ndim == 2:
        row_sums = probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        probs = probs / row_sums
    return probs


def build_feature_matrices(treino: pd.DataFrame, teste: pd.DataFrame, eeg_cols: List[str], neighbors: List[str],
                           lag_col: str | None) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], List[str]]:
    """Gera as matrizes X (features) para o modelo Completo e o modelo Vizinho."""
    full_cols = ([lag_col] if lag_col else []) + list(eeg_cols)
    neigh_cols = ([lag_col] if lag_col else []) + list(neighbors)

    return (treino[full_cols].to_numpy(dtype=float), teste[full_cols].to_numpy(dtype=float),
            treino[neigh_cols].to_numpy(dtype=float), teste[neigh_cols].to_numpy(dtype=float),
            full_cols, neigh_cols)


# ============================================================================
# [ MÉTRICAS BASE ]
# ============================================================================

def pointwise_true_class_prob(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Extrai a probabilidade predita estritamente para a classe que de fato ocorreu."""
    if probs.ndim == 1: probs = np.column_stack([1.0 - probs, probs])
    return probs[np.arange(len(y_true)), y_true.astype(int)]


def pointwise_log_prob(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Calcula o log da probabilidade da classe correta (Log-Likelihood pontual)."""
    return np.log(pointwise_true_class_prob(y_true, probs))


def pointwise_loss(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Calcula o Log-Loss pontual (negativo do Log-Likelihood)."""
    return -pointwise_log_prob(y_true, probs)


def pointwise_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> np.ndarray:
    """Calcula a métrica Brier Score pontual (erro quadrático da predição probabilística)."""
    if n_classes == 2: return (probs[:, 1] - y_true) ** 2
    one_hot = np.eye(n_classes, dtype=float)[y_true.astype(int)]
    return np.mean((probs - one_hot) ** 2, axis=1)


def pointwise_kl_divergence(probs_full: np.ndarray, probs_neigh: np.ndarray) -> np.ndarray:
    """
    Calcula a Divergência de Kullback-Leibler pontual entre as
    distribuições de probabilidade do modelo Full vs. Vizinhos.
    """
    pf, pn = clip_probabilities(probs_full), clip_probabilities(probs_neigh)
    if pf.ndim == 1: pf = np.column_stack([1.0 - pf, pf])
    if pn.ndim == 1: pn = np.column_stack([1.0 - pn, pn])
    return np.sum(pf * (np.log(pf) - np.log(pn)), axis=1)


def safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Correlação de Pearson segura contra divisão por zero."""
    if len(x) < 2 or np.std(x) <= PROB_EPS or np.std(y) <= PROB_EPS: return np.nan
    corr = np.corrcoef(x, y)[0, 1]
    return float(corr) if np.isfinite(corr) else np.nan


def summarize_residual_dependence(teste: pd.DataFrame, eeg_cols: Sequence[str], neighbors: Sequence[str],
                                  signal: np.ndarray) -> Dict[str, object]:
    """Avalia se eletrodos fora da vizinhança têm correlação com o erro residual do modelo."""
    outside = [c for c in eeg_cols if c not in set(neighbors)]
    if not outside:
        return {"residual_corr_mean_abs": np.nan, "residual_corr_max_abs": np.nan, "residual_corr_top_feature": "",
                "residual_corr_n_features": 0}

    sig_eval = rankdata(signal, method="average") if RESIDUAL_CORR_METHOD == "spearman" else signal
    corrs = [(col, safe_pearson_corr(
        rankdata(teste[col], method="average") if RESIDUAL_CORR_METHOD == "spearman" else teste[col], sig_eval)) for col
             in outside]
    corrs = [c for c in corrs if np.isfinite(c[1])]

    if not corrs:
        return {"residual_corr_mean_abs": np.nan, "residual_corr_max_abs": np.nan, "residual_corr_top_feature": "",
                "residual_corr_n_features": 0}

    top = max(corrs, key=lambda i: abs(i[1]))
    return {"residual_corr_mean_abs": float(np.mean([abs(c[1]) for c in corrs])),
            "residual_corr_max_abs": float(abs(top[1])), "residual_corr_top_feature": top[0],
            "residual_corr_n_features": len(corrs)}


def compute_task_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Agrega Accuracy, Log-Loss e Brier Score de toda a tarefa."""
    n_classes = probs.shape[1]
    metrics = {"accuracy": float(accuracy_score(y_true, np.argmax(probs, axis=1))),
               "logloss": float(log_loss(y_true, probs))}
    metrics["brier"] = float(brier_score_loss(y_true, probs[:, 1])) if n_classes == 2 else float(
        np.mean(np.sum((probs - np.eye(n_classes)[y_true.astype(int)]) ** 2, axis=1)))
    return metrics


def compute_information_metrics(y_train: np.ndarray, x_tr_neigh: np.ndarray, x_tr_full: np.ndarray, logp_n: np.ndarray,
                                logp_f: np.ndarray) -> Dict[str, float]:
    """
    Calcula a retenção percentual do Log-Likelihood e a Informação Mútua contínua (MI).
    """
    retention = 100.0 * (np.sum(logp_f) / np.sum(logp_n)) if np.sum(logp_n) != 0 else np.nan
    res = {"info_retention_loglik_pct": retention, "mi_neigh_sum": np.nan, "mi_full_sum": np.nan,
           "mi_retention_pct": np.nan}
    if RUN_MUTUAL_INFO:
        mi_n = float(
            np.sum(mutual_info_classif(x_tr_neigh, y_train, discrete_features=False, random_state=RANDOM_SEED)))
        mi_f = float(np.sum(mutual_info_classif(x_tr_full, y_train, discrete_features=False, random_state=RANDOM_SEED)))
        res.update({"mi_neigh_sum": mi_n, "mi_full_sum": mi_f,
                    "mi_retention_pct": 100.0 * (mi_n / mi_f) if mi_f > 0 else np.nan})
    return res


# ============================================================================
# [ CÁLCULO DE BLOCK SIZE ]
# ============================================================================

def acf_significant_lag(series: np.ndarray, max_lag: int) -> int:
    """Descobre o Lag máximo que ainda possui Autocorrelação significativa."""
    n = len(series)
    if n < 3: return 1
    acf = autocorrelacao(series, max_lag=min(max_lag, n - 1))
    sig = np.where(np.abs(acf[1:]) > (ACF_SIGNIFICANCE_Z / np.sqrt(n)))[0]
    return int(sig[-1] + 1) if len(sig) > 0 else 1


def estimate_block_size(y_train: np.ndarray, x_train_full: np.ndarray) -> Dict[str, float]:
    """
    Define o tamanho da janela de dependência.
    Retorna FIXED_BLOCK_SIZE caso configurado como True.
    """
    if USE_FIXED_BLOCK_SIZE:
        return {"target_acf_lag": np.nan, "eeg_acf_lag_quantile": np.nan, "block_size": float(FIXED_BLOCK_SIZE),
                "block_source": "fixed"}

    tgt = acf_significant_lag(y_train, ACF_MAX_LAG)
    eeg = [acf_significant_lag(x_train_full[:, j], ACF_MAX_LAG) for j in range(x_train_full.shape[1])]
    eeg_q = int(np.ceil(np.quantile(eeg, EEG_LAG_QUANTILE))) if eeg else 1

    blk = max(MIN_BLOCK_SIZE, int(np.ceil(BLOCK_MULTIPLIER * max(tgt, eeg_q))))
    blk = max(6, min(int(np.ceil(blk / 3) * 3), 15))
    return {"target_acf_lag": float(tgt), "eeg_acf_lag_quantile": float(eeg_q), "block_size": float(blk),
            "block_source": "estimated"}


# ============================================================================
# [ TESTES NÃO-PARAMÉTRICOS E BOOTSTRAP ]
# ============================================================================

def moving_block_bootstrap_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Extrai índices usando Moving Block Bootstrap (MBB) para preservar dependência serial."""
    idx = []
    while sum(len(b) for b in idx) < n:
        s = int(rng.integers(0, n - block_size + 1))
        idx.append(np.arange(s, s + block_size))
    return np.concatenate(idx)[:n]


def circular_block_bootstrap_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Extrai índices usando Circular Block Bootstrap (CBB)."""
    idx = []
    while sum(len(b) for b in idx) < n:
        s = int(rng.integers(0, n))
        idx.append((s + np.arange(block_size)) % n)
    return np.concatenate(idx)[:n]


def signed_rank_statistic(diff: np.ndarray) -> float:
    """Calcula o valor puro da estatística do Wilcoxon Signed-Rank."""
    diff = diff[~np.isclose(diff, 0.0)]
    if diff.size == 0: raise ValueError("Zero variance.")
    return float(np.sum(np.sign(diff) * rankdata(np.abs(diff), method="average")))


def classic_wilcoxon(diff: np.ndarray) -> Tuple[float, float]:
    """Test de Wilcoxon tradicional (assume dados I.I.D, inadequado para EEG puro)."""
    diff = diff[~np.isclose(diff, 0.0)]
    if diff.size == 0: raise ValueError("Zero variance.")
    res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided", method="auto")
    return float(res.statistic), float(res.pvalue)


def empirical_wilcoxon_pvalue(diff: np.ndarray, block_size: int, n_boot: int, rng: np.random.Generator) -> Tuple[
    float, np.ndarray, float]:
    """
    Wilcoxon com correção empírica. Extrai a distribuição nula utilizando MBB,
    sendo seguro contra erros do tipo I causados pela autocorrelação temporal.
    """
    centered = diff - float(np.median(diff))
    obs = signed_rank_statistic(diff)
    nulls = []
    for _ in range(n_boot):
        try:
            nulls.append(
                signed_rank_statistic(centered[moving_block_bootstrap_indices(len(centered), block_size, rng)]))
        except ValueError:
            continue

    null_arr = np.asarray(nulls, dtype=float)
    return obs, null_arr, float((np.sum(np.abs(null_arr) >= abs(obs)) + 1) / (len(null_arr) + 1))


def lr_bootstrap_test(llr_t: np.ndarray, block_size: int, n_boot: int, rng: np.random.Generator, mode: str) -> Tuple[
    float, np.ndarray, float]:
    """Likelihood Ratio Test empírico (via MBB ou CBB)."""
    c = llr_t - float(np.mean(llr_t))
    obs = float(2.0 * np.sum(-llr_t))
    sampler = moving_block_bootstrap_indices if mode == "mbb" else circular_block_bootstrap_indices
    nulls = [abs(float(2.0 * np.sum(-c[sampler(len(c), block_size, rng)]))) for _ in range(n_boot)]
    null_arr = np.asarray(nulls, dtype=float)
    return obs, null_arr, float((np.sum(null_arr >= abs(obs)) + 1) / (len(null_arr) + 1))


def diebold_mariano_test(loss_diff: np.ndarray, hac_lag: int) -> Tuple[float, float]:
    """
    Teste Diebold-Mariano (DM) de capacidade preditiva.
    Usa HAC (Heteroskedasticity and Autocorrelation Consistent variance) para a série de log-loss.
    """
    d, t = np.asarray(loss_diff, dtype=float), len(loss_diff)
    if t < 5: raise ValueError("Série curta para DM.")
    d_bar = float(np.mean(d))
    d_center = d - d_bar
    gamma = lambda k: float(np.dot(d_center[k:], d_center[:t - k]) / t)

    s_hat = gamma(0) + sum(2.0 * (1.0 - (k / (hac_lag + 1))) * gamma(k) for k in range(1, hac_lag + 1))
    if s_hat <= 0: raise ValueError("Variância HAC <= 0.")
    stat = d_bar / np.sqrt(s_hat / t)
    return float(stat), float(2.0 * (1.0 - norm.cdf(abs(stat))))


def summary_block_bootstrap(llr_t: np.ndarray, block_size: int, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    """Extrai limites de confiança para a Log-Likelihood Ratio média/mediana."""
    return pd.DataFrame([{
        "replicate": r,
        "llr_mean": float(np.mean(s)),
        "llr_median": float(np.median(s)),
        "lr_signed": float(2.0 * np.sum(-s))
    } for r in range(n_boot) for s in [llr_t[moving_block_bootstrap_indices(len(llr_t), block_size, rng)]]])


def test_neighborhood_optimality(treino: pd.DataFrame, teste: pd.DataFrame, y_train: np.ndarray, y_test: np.ndarray,
                                 eeg_cols: Sequence[str], k: int, seed: int, obs_logloss: float,
                                 lag_col: str | None = None) -> Tuple[float, np.ndarray, List[List[str]]]:
    """
    Teste de Permutação (Sanity Check). Responde se a vizinhança eleita
    pelo MRF é superior a uma escolha aleatória de N eletrodos.
    """
    rng, eeg_cols = np.random.default_rng(seed), list(eeg_cols)
    nulls, sampled = np.empty(N_OPTIMALITY_PERMUTATIONS, dtype=float), []

    for rep in range(N_OPTIMALITY_PERMUTATIONS):
        cols = [eeg_cols[i] for i in np.sort(rng.choice(len(eeg_cols), size=k, replace=False))]
        sampled.append(cols)
        feats = ([lag_col] if lag_col else []) + cols

        sc, mod = fit_logistic_model(treino[feats].to_numpy(dtype=float), y_train)
        probs = predict_probabilities(sc, mod, teste[feats].to_numpy(dtype=float))
        nulls[rep] = float(log_loss(y_test, probs))

    return float((np.sum(nulls <= obs_logloss) + 1) / (len(nulls) + 1)), nulls, sampled


# ============================================================================
# [ FBST APROXIMADO ]
# ============================================================================

def design_with_intercept(x_std: np.ndarray) -> np.ndarray:
    """Adiciona coluna de 1s para o intercepto na matriz de design."""
    return np.column_stack([np.ones(len(x_std), dtype=float), x_std])


def binary_fbst_evalue_favor_h0(x_tr_full: np.ndarray, y_train: np.ndarray, full_feats: List[str],
                                neigh_feats: List[str]) -> float:
    """
    Full Bayesian Significance Test (aproximado). Avalia a evidência a favor
    de H0 (os coeficientes dos eletrodos abandonados pelo MRF são zero).
    """
    extras = [n for n in full_feats if n not in set(neigh_feats)]
    if not extras: return 1.0

    sc, mod = fit_logistic_model(x_tr_full, y_train)
    x_std = sc.transform(x_tr_full)
    x_des = design_with_intercept(x_std)
    probs = clip_probabilities(mod.predict_proba(x_std))[:, 1]

    fisher = x_des.T @ (x_des * (probs * (1.0 - probs))[:, None])
    fisher[1:, 1:] += np.eye(fisher.shape[0] - 1) / LOGISTIC_C
    cov = np.linalg.pinv(fisher)

    coef = np.concatenate([mod.intercept_.ravel(), mod.coef_.ravel()])
    ext_idx = [1 + full_feats.index(n) for n in extras]

    mu, sigma = coef[ext_idx], cov[np.ix_(ext_idx, ext_idx)]
    return float(1.0 - chi2.cdf(float(mu.T @ np.linalg.pinv(sigma) @ mu), df=len(ext_idx)))


def multiclass_fbst_evalue_favor_h0(x_tr_full: np.ndarray, y_train: np.ndarray, full_feats: List[str],
                                    neigh_feats: List[str]) -> float:
    """Aplica o FBST em One-Vs-Rest para alvos multiclasse (ex: gk_ch)."""
    extras = [n for n in full_feats if n not in set(neigh_feats)]
    if not extras: return 1.0

    deltas, dfs = [], 0
    for cls in sorted(np.unique(y_train)):
        y_bin = (y_train == cls).astype(int)
        ev = binary_fbst_evalue_favor_h0(x_tr_full, y_bin, full_feats, neigh_feats)
        delta_cls = float(chi2.ppf(max(0.0, min(1.0, 1.0 - ev)), df=len(extras)))
        if np.isfinite(delta_cls):
            deltas.append(delta_cls)
            dfs += len(extras)

    return float(1.0 - chi2.cdf(np.sum(deltas), df=dfs)) if deltas else np.nan


# ============================================================================
# [ I/O E DIRETÓRIOS ]
# ============================================================================

def ensure_output_dirs(root: Path) -> Dict[str, Path]:
    """Cria a árvore de diretórios para salvar tabelas, bootstraps e pointwise."""
    dirs = {"root": root, "tables": root / "tables", "pointwise": root / "pointwise", "bootstrap": root / "bootstrap"}
    for path in dirs.values(): path.mkdir(parents=True, exist_ok=True)
    return dirs


def write_readme(path: Path) -> None:
    """Escreve um LEIA_ME genérico do output para auditoria rápida na pasta."""
    path.write_text(
        "Resultados gerados pelo ESTABILIDADE_BASE.\nConsulte README_ESTABILIDADE.md no repositório para detalhes estatísticos.",
        encoding="utf-8")


# ============================================================================
# [ PIPELINE PRINCIPAL (RUNNER) ]
# ============================================================================

def run_single_target(vol_id: str, target: str, dados_vol: Dict[str, pd.DataFrame], lookup_vol: Dict[str, List[str]],
                      loader: CarregadorDados, dirs: Dict[str, Path]) -> Dict[str, object]:
    """Orquestra o experimento cruzado completo para um único par Voluntário/Alvo."""

    df_base, eeg_cols = prepare_base_dataframe_strict(dados_vol)
    neighbors = resolve_neighbors_for_target(lookup_vol, target, eeg_cols)
    df_model, lag_col = build_model_dataframe(loader, dados_vol, df_base, target)

    req_cols = ([lag_col] if lag_col else []) + [target] + neighbors + eeg_cols
    df_model = df_model.dropna(subset=req_cols).reset_index(drop=True)

    treino, teste = split_temporal_local(df_model, test_size=TEST_SIZE)
    y_tr, y_te = treino[target].to_numpy(dtype=int), teste[target].to_numpy(dtype=int)

    x_tr_f, x_te_f, x_tr_n, x_te_n, f_cols, n_cols = build_feature_matrices(treino, teste, eeg_cols, neighbors, lag_col)

    sc_f, mod_f = fit_logistic_model(x_tr_f, y_tr)
    sc_n, mod_n = fit_logistic_model(x_tr_n, y_tr)
    probs_f, probs_n = predict_probabilities(sc_f, mod_f, x_te_f), predict_probabilities(sc_n, mod_n, x_te_n)

    met_f, met_n = compute_task_metrics(y_te, probs_f), compute_task_metrics(y_te, probs_n)
    logp_f, logp_n = pointwise_log_prob(y_te, probs_f), pointwise_log_prob(y_te, probs_n)
    llr_t, kl_t = logp_n - logp_f, pointwise_kl_divergence(probs_f, probs_n)

    loss_f, loss_n = pointwise_loss(y_te, probs_f), pointwise_loss(y_te, probs_n)
    loss_diff = loss_n - loss_f

    blk_sz = int(estimate_block_size(y_tr, x_tr_f)["block_size"])
    rng = np.random.default_rng(RANDOM_SEED + abs(hash((vol_id, target))) % 1_000_000)

    # Dicionário de Agregação de Resultados
    summary: Dict[str, Any] = {
        "vol_id": vol_id, "target": target,
        "n_train": len(treino), "n_test": len(teste),
        "k_neighbors_eeg_only": len(neighbors),
        "block_size": blk_sz,
        "logloss_full": met_f["logloss"], "logloss_neighbors": met_n["logloss"],
        "accuracy_full": met_f["accuracy"], "accuracy_neighbors": met_n["accuracy"],
        "kl_mean": float(np.mean(kl_t)),
        "lr_signed": float(2.0 * np.sum(logp_f - logp_n))
    }

    # Ativação das Flags (TRUE) de Teste
    if RUN_EMPIRICAL_WILCOXON_PROB:
        obs, nulls, p_emp = empirical_wilcoxon_pvalue(
            (pointwise_true_class_prob(y_te, probs_n) - pointwise_true_class_prob(y_te, probs_f)), blk_sz,
            N_WILCOXON_BOOTSTRAPS, rng)
        summary["wilcoxon_prob_emp_stat"], summary["wilcoxon_prob_emp_pvalue"] = obs, p_emp
        if SAVE_BOOTSTRAP_DRAWS: pd.DataFrame({"replicate": np.arange(len(nulls)), "stat": nulls}).to_csv(
            dirs["bootstrap"] / f"{vol_id}__{target}__wilc_emp.csv", index=False)

    if RUN_LR_BOOTSTRAP_MBB:
        obs_mbb, null_mbb, p_mbb = lr_bootstrap_test(llr_t, blk_sz, N_LR_BOOTSTRAPS, rng, "mbb")
        summary["lr_mbb_stat"], summary["lr_mbb_pvalue"] = obs_mbb, p_mbb

    if RUN_LR_BOOTSTRAP_CBB:
        obs_cbb, null_cbb, p_cbb = lr_bootstrap_test(llr_t, blk_sz, N_LR_BOOTSTRAPS, rng, "cbb")
        summary["lr_cbb_stat"], summary["lr_cbb_pvalue"] = obs_cbb, p_cbb

    if RUN_DIEBOLD_MARIANO:
        stat, pval = diebold_mariano_test(loss_diff, hac_lag=min(blk_sz - 1, len(loss_diff) - 2))
        summary["dm_stat"], summary["dm_pvalue"] = stat, pval

    if RUN_FBST:
        fbst_func = multiclass_fbst_evalue_favor_h0 if target in MULTICLASS_TARGETS else binary_fbst_evalue_favor_h0
        summary["fbst_e_value_favor_h0"] = fbst_func(x_tr_f, y_tr, f_cols, n_cols)

    if RUN_SUMMARY_BOOTSTRAP:
        boot_df = summary_block_bootstrap(llr_t, blk_sz, N_SUMMARY_BOOTSTRAPS, rng)
        summary["llr_mean_ci_low"], summary["llr_mean_ci_high"] = float(
            boot_df["llr_mean"].quantile(SIGNIFICANCE_LEVEL / 2)), float(
            boot_df["llr_mean"].quantile(1 - SIGNIFICANCE_LEVEL / 2))

    if RUN_MUTUAL_INFO:
        summary.update(compute_information_metrics(y_tr, x_tr_n, x_tr_f, logp_n, logp_f))

    if RUN_NEIGHBOR_OPTIMALITY_PERMUTATION:
        p_opt, nulls_opt, _ = test_neighborhood_optimality(treino, teste, y_tr, y_te, eeg_cols, len(neighbors),
                                                           RANDOM_SEED, met_n["logloss"], lag_col)
        summary["p_optimality_permutation"] = p_opt
        if SAVE_BOOTSTRAP_DRAWS: pd.DataFrame({"replicate": np.arange(len(nulls_opt)), "null_loss": nulls_opt}).to_csv(
            dirs["bootstrap"] / f"{vol_id}__{target}__opt_perm.csv", index=False)

    if SAVE_POINTWISE_TABLES:
        pd.DataFrame(
            {"y_true": y_te, "loss_full": loss_f, "loss_neighbors": loss_n, "loss_diff": loss_diff, "kl_t": kl_t,
             "llr_t": llr_t}).to_csv(dirs["pointwise"] / f"{vol_id}__{target}.csv", index=False)

    return summary


def main() -> None:
    """Ponto de entrada do script."""
    df_neighbors = load_neighbor_table_strict(NEIGHBOR_TABLE)
    lookup = build_neighbor_lookup(df_neighbors)

    volunteers = VOLUNTEERS_TO_RUN or sorted(lookup.keys())
    available_targets = sorted(df_neighbors["Variavel"].unique().tolist())
    targets = TARGETS_TO_RUN or [t for t in available_targets if t in TARGET_ALIASES]
    if INCLUDE_GK_CH_WHEN_TARGETS_NONE and ALLOW_GK_CH_COMPOSITE_NEIGHBORS and "gk_ch" not in targets:
        targets.append("gk_ch")

    dirs = ensure_output_dirs(OUTPUT_ROOT)
    if SAVE_CONFIG_SNAPSHOT:
        (dirs["root"] / "config_snapshot.json").write_text(
            json.dumps(config_snapshot(), indent=2, default=str),
            encoding="utf-8"
        )
    if SAVE_README: write_readme(dirs["root"] / "LEIA_ME.txt")

    loader = CarregadorDados(ConfiguracaoCore())
    summary_rows = []

    for vol_id in volunteers:
        if vol_id not in lookup: continue
        dados_vol = loader.carregar_voluntario(vol_id)
        for target in targets:
            try:
                summary_rows.append(run_single_target(vol_id, target, dados_vol, lookup[vol_id], loader, dirs))
                print(f"[OK] {vol_id} | {target}")
            except Exception as e:
                print(f"[ERRO] {vol_id}/{target}: {e}")

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(dirs["tables"] / "resumo_geral.csv", index=False)
        print(f"\n[SUCESSO] Pipeline finalizado. -> {dirs['tables'] / 'resumo_geral.csv'}")


if __name__ == "__main__":
    main()
