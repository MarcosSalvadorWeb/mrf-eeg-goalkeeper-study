"""Core do projeto para dados EEG, MRF binario e selecao por validacao cruzada.

Este modulo foi reduzido para funcionar como biblioteca compartilhada pelos
demais scripts do projeto. Ele mantem apenas:

- configuracao comum
- carregamento e integracao EEG + comportamento
- autocorrelacao
- screening de eletrodos
- modelo MRF binario
- selecao estrutural por validacao cruzada classica
- utilitarios de analise e graficos ROC / LL por c0

Escopo desta versao:
- apenas alvos binarios direcionais: bin_esquerda, bin_meio e bin_direita
- apenas validacao cruzada classica
- sem modos alternativos de selecao
- sem runners embutidos no modulo
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import seaborn as sns
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.model_selection import TimeSeriesSplit

EPS = 1e-12
ALVOS_BINARIOS = ("bin_esquerda", "bin_meio", "bin_direita")
VOLUNTARIOS_EXPERIMENTO: List[str] = []
GRADE_C0_BASE = np.array([0.3], dtype=float)
GAP_VALIDACAO_CRUZADA = 40


def gerar_grade_c0(fator: float = 1.0) -> List[float]:
    """Gera a grade padrao de c0 a partir do fator de rigor informado."""
    return [float(f"{valor * fator:.10f}") for valor in GRADE_C0_BASE]


@dataclass
class Configuracao:
    """Armazena a configuracao compartilhada do core."""

    CAMINHO_DADOS: str = str(
        Path(__file__).resolve().parents[2] / "data" / "raw" / "processed_data"
    )
    CAMINHO_SAIDA: str = "./data/Test"

    RT_MINIMO: float = 0.2
    RT_MAXIMO: float = 3.0
    PCT_TREINO: float = 0.7

    FATOR_RIGOR_GRID: float = 1.0
    N_SPLITS_CV: int = 6
    MAX_TREINO_CV: int = 450

    GRADE_C0: Optional[List[float]] = None
    K_MIN_VIZINHOS: int = 1
    K_MAX_VIZINHOS: int = 3
    K_FIXO_MAIN: Optional[int] = None

    VARS_BRUTAS: Optional[List[str]] = None
    VARS_FILTRADAS: Optional[List[str]] = None

    ALPHA_LAPLACE: float = 1.0
    N_JOBS: int = 1
    N_JOBS_COMBINACOES: int = 2
    USAR_CACHE_DISCO: bool = True
    CAMINHO_CACHE: str = "./MODELOXcache"
    N_ELETRODOS_CORTE: Optional[int] = None

    def __post_init__(self) -> None:
        """Inicializa campos derivados e valores padrao dependentes."""
        if self.GRADE_C0 is None:
            self.GRADE_C0 = gerar_grade_c0(self.FATOR_RIGOR_GRID)

        if self.VARS_BRUTAS is None:
            self.VARS_BRUTAS = list(ALVOS_BINARIOS)

        if self.VARS_FILTRADAS is None:
            self.VARS_FILTRADAS = []

        self.diretorios = {
            "raiz": Path(self.CAMINHO_SAIDA),
            "tabelas": Path(self.CAMINHO_SAIDA) / "tabelas",
            "graficos": Path(self.CAMINHO_SAIDA) / "graficos",
            "roc": Path(self.CAMINHO_SAIDA) / "graficos" / "roc",
            "cache": Path(self.CAMINHO_CACHE),
        }

    @property
    def dirs(self) -> Dict[str, Path]:
        """Mantem compatibilidade com scripts que ainda usam o nome antigo."""
        return self.diretorios

    def criar_diretorios(self) -> None:
        """Cria a estrutura padrao de diretorios de saida e cache."""
        for caminho in self.diretorios.values():
            os.makedirs(caminho, exist_ok=True)


class GerenciadorCache:
    """Gerencia o cache em disco das combinacoes de eletrodos."""

    def __init__(self, config: Configuracao):
        """Configura os caminhos internos do cache a partir da configuracao."""
        self.habilitado = config.USAR_CACHE_DISCO
        self.raiz = Path(config.CAMINHO_CACHE)
        self.dir_combinacoes = self.raiz / "combinacoes"
        if self.habilitado:
            self.dir_combinacoes.mkdir(parents=True, exist_ok=True)

    def _carregar_cache(self, caminho: Path) -> Optional[List[Tuple[int, ...]]]:
        """Carrega combinacoes serializadas em JSON sem executar dados do cache."""
        if not self.habilitado or not caminho.exists():
            return None
        try:
            with caminho.open("r", encoding="utf-8") as arquivo:
                dados = json.load(arquivo)
            if not isinstance(dados, list) or any(
                not isinstance(combinacao, list)
                or any(type(indice) is not int for indice in combinacao)
                for combinacao in dados
            ):
                return None
            return [tuple(combinacao) for combinacao in dados]
        except Exception:
            return None

    def _salvar_cache(self, caminho: Path, combinacoes: List[Tuple[int, ...]]) -> None:
        """Persiste combinacoes em JSON usando escrita atomica simples."""
        if not self.habilitado:
            return
        caminho_tmp = caminho.with_suffix(".tmp")
        try:
            with caminho_tmp.open("w", encoding="utf-8") as arquivo:
                json.dump(combinacoes, arquivo, separators=(",", ":"))
            os.replace(caminho_tmp, caminho)
        except Exception:
            try:
                if caminho_tmp.exists():
                    caminho_tmp.unlink()
            except Exception:
                pass

    def obter_ou_criar_combinacoes(self, eletrodos: List[int], k: int) -> List[Tuple[int, ...]]:
        """Retorna as combinacoes de tamanho `k`, usando cache quando possivel."""
        chave = hashlib.blake2b(
            f"k={k}|eletrodos={tuple(eletrodos)}".encode("utf-8"),
            digest_size=16,
        ).hexdigest()
        caminho = self.dir_combinacoes / f"comb_{chave}.json"
        combinacoes = self._carregar_cache(caminho)
        if combinacoes is not None:
            return combinacoes
        combinacoes = list(combinations(eletrodos, k))
        self._salvar_cache(caminho, combinacoes)
        return combinacoes


class CarregadorDados:
    """Carrega os dados do voluntario e monta a matriz EEG + alvo."""

    def __init__(self, config: Configuracao):
        """Armazena a configuracao usada na carga dos dados."""
        self.config = config

    def carregar_voluntario(self, vol_id: str) -> Dict[str, pd.DataFrame]:
        """Carrega EEG e comportamento de um voluntario pelo identificador."""
        base = Path(self.config.CAMINHO_DADOS)
        eeg_filtrado = Path("CORR_PROCESSED_DATA") / f"{vol_id}_corr_filtered.csv"
        eeg_path = eeg_filtrado if eeg_filtrado.exists() else (base / f"{vol_id}graph_input.csv")
        comportamento_path = base / f"{vol_id}behavior.csv"

        eeg = pd.read_csv(eeg_path)
        comportamento = pd.read_csv(comportamento_path)
        return {"eeg": eeg, "comportamento": comportamento, "id": vol_id}

    @staticmethod
    def _coluna_binaria_por_lado(comp: pd.DataFrame, lado: str) -> np.ndarray:
        """Constroi um alvo binario para o lado desejado a partir de `gk_ch`."""
        if "gk_ch" not in comp.columns:
            raise ValueError("Coluna 'gk_ch' nao encontrada no comportamento.")
        mapa = {"esquerda": 0, "meio": 1, "direita": 2}
        return (comp["gk_ch"].to_numpy() == mapa[lado]).astype(int)

    def _construir_alvo(self, comp: pd.DataFrame, var_alvo: str, indices: np.ndarray) -> np.ndarray:
        """Gera o vetor alvo binario do problema a partir do comportamento."""
        if var_alvo not in ALVOS_BINARIOS:
            raise ValueError(
                f"Target '{var_alvo}' nao suportado pelo core. "
                f"Targets ativos: {', '.join(ALVOS_BINARIOS)}."
            )

        lado = var_alvo.split("_")[1]
        alvo = self._coluna_binaria_por_lado(comp, lado)
        return alvo[indices].astype(int)

    def integrar_eeg_comportamento(
        self,
        dados_vol: Dict[str, pd.DataFrame],
        var_alvo: str,
    ) -> Tuple[np.ndarray, List[str]]:
        """Combina EEG e alvo em uma matriz numerica unica para modelagem."""
        eeg = dados_vol["eeg"]
        comp = dados_vol["comportamento"]

        n_amostras = min(len(eeg), len(comp))
        if n_amostras == 0:
            return np.empty((0, eeg.shape[1] + 1), dtype=int), list(eeg.columns)

        indices = np.arange(n_amostras)
        alvo = self._construir_alvo(comp, var_alvo, indices).reshape(-1, 1)
        matriz_eeg = eeg.to_numpy(dtype=int)[indices]
        matriz = np.hstack([matriz_eeg, alvo])
        nomes_eeg = list(eeg.columns)
        return matriz, nomes_eeg


class SeletorEletrodos:
    """Faz o screening inicial de eletrodos por correlacao absoluta."""

    def __init__(self, config: Configuracao):
        """Armazena a configuracao usada no screening."""
        self.config = config

    @staticmethod
    def _correlacao_absoluta_coluna(x: np.ndarray, y: np.ndarray) -> float:
        """Calcula a correlacao absoluta entre uma coluna de EEG e o alvo."""
        if np.std(x) < EPS or np.std(y) < EPS:
            return 0.0
        corr = np.corrcoef(x, y)[0, 1]
        return 0.0 if np.isnan(corr) else float(abs(corr))

    def selecionar_candidatos(
        self,
        treino: np.ndarray,
        nomes_eeg: List[str],
        alvo_idx: int,
        var_alvo: str,
        vol_id: str,
    ) -> Tuple[List[int], pd.DataFrame, Dict]:
        """Ordena os eletrodos por relevancia marginal para o alvo."""
        del var_alvo, vol_id
        x = treino[:, : len(nomes_eeg)]
        y = treino[:, alvo_idx].astype(int)
        n_features = x.shape[1]
        corr_abs = np.array(
            [self._correlacao_absoluta_coluna(x[:, j], y) for j in range(n_features)],
            dtype=float,
        )

        ordem = np.argsort(-corr_abs, kind="mergesort")
        selecionados = ordem.tolist()
        df_rank = pd.DataFrame(
            {
                "indice": np.arange(n_features),
                "eletrodo": nomes_eeg,
                "corr_abs": corr_abs,
            }
        )
        return selecionados, df_rank, {}


class ModeloMRF:
    """Implementa o MRF empirico binario com suavizacao de Laplace."""

    @staticmethod
    def _configuracoes(dados: np.ndarray, vizinhos: List[int]) -> np.ndarray:
        """Codifica a configuracao binaria dos vizinhos em um inteiro por linha."""
        if not vizinhos:
            return np.zeros(len(dados), dtype=int)
        pesos = 2 ** np.arange(len(vizinhos))
        return (dados[:, vizinhos] @ pesos).astype(int)

    @staticmethod
    def _contagens_binarias_por_configuracao(
        dados: np.ndarray,
        alvo_idx: int,
        vizinhos: List[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Conta eventos de classe 0 e 1 para cada configuracao dos vizinhos."""
        configuracoes = ModeloMRF._configuracoes(dados, vizinhos).astype(np.int64, copy=False)
        y = dados[:, alvo_idx].astype(np.int8, copy=False)
        n_configs = int(2 ** len(vizinhos)) if vizinhos else 1
        n1 = np.bincount(configuracoes[y == 1], minlength=n_configs).astype(float)
        n0 = np.bincount(configuracoes[y == 0], minlength=n_configs).astype(float)
        return n0, n1

    @staticmethod
    def log_verossimilhanca(dados: np.ndarray, alvo_idx: int, vizinhos: List[int]) -> float:
        """Calcula a log-verossimilhanca do MRF para um conjunto de dados."""
        n0, n1 = ModeloMRF._contagens_binarias_por_configuracao(dados, alvo_idx, vizinhos)
        n = n0 + n1
        p1 = (n1 + 1.0) / (n + 2.0)
        return float(np.sum(n1 * np.log(p1 + EPS) + n0 * np.log(1.0 - p1 + EPS)))

    @staticmethod
    def prever_probabilidades(
        treino: np.ndarray,
        teste: np.ndarray,
        alvo_idx: int,
        vizinhos: List[int],
        alpha: float = 1.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prediz probabilidades e classes no teste usando um MRF ajustado no treino."""
        y_treino = treino[:, alvo_idx]
        cfg_treino = ModeloMRF._configuracoes(treino, vizinhos)
        cfg_teste = ModeloMRF._configuracoes(teste, vizinhos)

        mapa_probabilidades: Dict[int, float] = {}
        for valor_config in np.unique(cfg_treino):
            mask = cfg_treino == valor_config
            mapa_probabilidades[int(valor_config)] = (
                np.sum(y_treino[mask] == 1) + alpha
            ) / (np.sum(mask) + 2 * alpha)

        p_base = (np.sum(y_treino == 1) + alpha) / (len(y_treino) + 2 * alpha)
        probs_treino = np.array([mapa_probabilidades.get(int(c), p_base) for c in cfg_treino], dtype=float)
        probs_teste = np.array([mapa_probabilidades.get(int(c), p_base) for c in cfg_teste], dtype=float)

        precision, recall, thresholds = precision_recall_curve(y_treino, probs_treino)
        if len(thresholds) > 0:
            escores_f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], EPS)
            melhor_idx = int(np.argmax(escores_f1))
            threshold = float(thresholds[melhor_idx])
        else:
            threshold = 0.5

        preds_teste = (probs_teste >= threshold).astype(int)
        return probs_teste, preds_teste


def _avaliar_log_verossimilhanca_condicional_combinacao(
    treino: np.ndarray,
    validacao: np.ndarray,
    alvo_idx: int,
    comb: Tuple[int, ...],
) -> Tuple[float, Tuple[int, ...]]:
    """Avalia uma combinacao de vizinhos em uma particao de validacao."""
    ll = SeletorModelos._log_verossimilhanca_condicional_estatica(treino, validacao, alvo_idx, list(comb))
    return ll, comb


class SeletorModelos:
    """Executa a selecao estrutural por validacao cruzada classica."""

    def __init__(self, config: Configuracao):
        """Inicializa o seletor com configuracao e cache compartilhados."""
        self.config = config
        self.cache = GerenciadorCache(config)

    @staticmethod
    def _penalizacao(c0: float, k: int, n_amostras: int) -> float:
        """Calcula a penalizacao estrutural usada na comparacao dos modelos."""
        return float(c0 * (2 ** k) * np.log(max(n_amostras, 2)))

    @staticmethod
    def _log_verossimilhanca_condicional_estatica(
        treino: np.ndarray,
        teste: np.ndarray,
        alvo_idx: int,
        vizinhos: List[int],
    ) -> float:
        """Calcula a log-verossimilhanca condicional no teste usando o treino."""
        if len(teste) == 0:
            return np.nan

        cfg_treino = ModeloMRF._configuracoes(treino, vizinhos).astype(np.int64, copy=False)
        cfg_teste = ModeloMRF._configuracoes(teste, vizinhos).astype(np.int64, copy=False)
        y_treino = treino[:, alvo_idx].astype(np.int8, copy=False)
        y_teste = teste[:, alvo_idx].astype(np.int8, copy=False)

        n_configs = int(2 ** len(vizinhos)) if vizinhos else 1
        n1_treino = np.bincount(cfg_treino[y_treino == 1], minlength=n_configs).astype(float)
        n0_treino = np.bincount(cfg_treino[y_treino == 0], minlength=n_configs).astype(float)
        p1 = (n1_treino + 1.0) / (n0_treino + n1_treino + 2.0)

        n1_teste = np.bincount(cfg_teste[y_teste == 1], minlength=n_configs).astype(float)
        n0_teste = np.bincount(cfg_teste[y_teste == 0], minlength=n_configs).astype(float)
        return float(np.sum(n1_teste * np.log(p1 + EPS) + n0_teste * np.log(1.0 - p1 + EPS)))

    def _log_verossimilhanca_condicional(
        self,
        treino: np.ndarray,
        teste: np.ndarray,
        alvo_idx: int,
        vizinhos: List[int],
    ) -> float:
        """Encapsula a avaliacao condicional para uso orientado a objeto."""
        return self._log_verossimilhanca_condicional_estatica(treino, teste, alvo_idx, vizinhos)

    def _obter_combinacoes(
        self,
        eletrodos: List[int],
        k: int,
        cache_combinacoes: Optional[Dict[int, List[Tuple[int, ...]]]] = None,
    ) -> List[Tuple[int, ...]]:
        """Recupera as combinacoes de vizinhos de um tamanho especifico."""
        combinacoes = cache_combinacoes.get(k) if cache_combinacoes is not None else None
        if combinacoes is not None:
            return combinacoes
        combinacoes = self.cache.obter_ou_criar_combinacoes(eletrodos, k)
        if cache_combinacoes is not None:
            cache_combinacoes[k] = combinacoes
        return combinacoes

    def _avaliar_combinacoes_em_validacao(
        self,
        treino: np.ndarray,
        validacao: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        k: int,
        cache_combinacoes: Optional[Dict[int, List[Tuple[int, ...]]]] = None,
    ) -> List[Tuple[float, Tuple[int, ...]]]:
        """Avalia todas as combinacoes de tamanho `k` em uma particao temporal."""
        combinacoes = self._obter_combinacoes(eletrodos, k, cache_combinacoes)
        if not combinacoes:
            return []
        if self.config.N_JOBS_COMBINACOES == 1 or len(combinacoes) <= 1:
            return [
                _avaliar_log_verossimilhanca_condicional_combinacao(treino, validacao, alvo_idx, comb)
                for comb in combinacoes
            ]
        return Parallel(n_jobs=self.config.N_JOBS_COMBINACOES, prefer="processes")(
            delayed(_avaliar_log_verossimilhanca_condicional_combinacao)(treino, validacao, alvo_idx, comb)
            for comb in combinacoes
        )

    def precomputar_log_verossimilhanca_cv(
        self,
        dados: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        k_min: int,
        k_max: int,
        c0_grid: List[float],
    ) -> List[Dict[str, object]]:
        """Precomputa escores e LLs por combinacao para todas as particoes de CV."""
        if not c0_grid:
            return []

        splitter = TimeSeriesSplit(
            n_splits=self.config.N_SPLITS_CV,
            max_train_size=self.config.MAX_TREINO_CV,
            gap=GAP_VALIDACAO_CRUZADA,
        )
        cache_combinacoes: Dict[int, List[Tuple[int, ...]]] = {}
        resultados: List[Dict[str, object]] = []

        for k in range(k_min, k_max + 1):
            if k > len(eletrodos):
                continue

            score_por_comb_c0: Dict[Tuple[Tuple[int, ...], float], List[float]] = {}
            ll_por_comb: Dict[Tuple[int, ...], List[float]] = {}

            for idx_treino, idx_validacao in splitter.split(dados):
                treino = dados[idx_treino]
                validacao = dados[idx_validacao]
                resultados_combs = self._avaliar_combinacoes_em_validacao(
                    treino=treino,
                    validacao=validacao,
                    alvo_idx=alvo_idx,
                    eletrodos=eletrodos,
                    k=k,
                    cache_combinacoes=cache_combinacoes,
                )
                for ll_val, comb in resultados_combs:
                    chave_comb = tuple(comb)
                    ll_por_comb.setdefault(chave_comb, []).append(float(ll_val))
                    for c0 in c0_grid:
                        score = ll_val - self._penalizacao(c0, k, len(treino))
                        chave = (chave_comb, float(c0))
                        score_por_comb_c0.setdefault(chave, []).append(float(score))

            for (comb, c0), scores in score_por_comb_c0.items():
                lls_folds = ll_por_comb.get(comb, [])
                resultados.append(
                    {
                        "comb": list(comb),
                        "k": int(k),
                        "c0": float(c0),
                        "score_mean": float(np.mean(scores)),
                        "score_std": float(np.std(scores)),
                        "ll_mean": float(np.mean(lls_folds)) if lls_folds else np.nan,
                        "ll_std": float(np.std(lls_folds)) if lls_folds else np.nan,
                        "scores_folds": [float(x) for x in scores],
                    }
                )

        return resultados

    def selecionar_modelo_validacao_cruzada(
        self,
        resultados_precomputados: List[Dict[str, object]],
    ) -> Tuple[Optional[Dict[str, object]], List[Dict[str, object]]]:
        """Escolhe o melhor modelo a partir da media do score na validacao cruzada."""
        if not resultados_precomputados:
            return None, []

        linhas_cv: List[Dict[str, object]] = []
        for row in resultados_precomputados:
            linhas_cv.append(
                {
                    "c0": float(row["c0"]),
                    "k": int(row["k"]),
                    "vizinhos": list(row["comb"]),
                    "Score_CV_Mean": float(row["score_mean"]),
                    "Score_CV_Std": float(row["score_std"]),
                    "LL_CV_MEAN": float(row.get("ll_mean", np.nan)),
                    "LL_CV_STD": float(row.get("ll_std", np.nan)),
                    "AIC_CV": np.nan,
                    "BIC_CV": np.nan,
                }
            )

        melhor = max(linhas_cv, key=lambda row: row["Score_CV_Mean"])
        return melhor, linhas_cv

    def selecionar_melhor_modelo_no_treino(
        self,
        treino: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        c0: float,
        k_min: int,
        k_max: int,
        cache_combinacoes: Optional[Dict[int, List[Tuple[int, ...]]]] = None,
    ) -> Dict[str, object]:
        """Escolhe o melhor modelo usando o score calculado no treino completo."""
        melhor_modelo = None

        for k in range(k_min, k_max + 1):
            if k > len(eletrodos):
                continue

            combinacoes = self._obter_combinacoes(eletrodos, k, cache_combinacoes)
            if not combinacoes:
                continue

            penalizacao = self._penalizacao(c0, k, len(treino))
            for comb in combinacoes:
                vizinhos = list(comb)
                ll = ModeloMRF.log_verossimilhanca(treino, alvo_idx, vizinhos)
                score = ll - penalizacao
                if melhor_modelo is None or score > melhor_modelo["score_penalizado"]:
                    melhor_modelo = {
                        "vizinhos": vizinhos,
                        "k": int(k),
                        "ll_treino": float(ll),
                        "score_penalizado": float(score),
                        "penalizacao": float(penalizacao),
                    }

        if melhor_modelo is None:
            raise ValueError("Nenhum modelo valido encontrado.")
        return melhor_modelo

    def avaliar_c0_validacao_cruzada(
        self,
        dados: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        c0_grid: List[float],
        k_min: int,
        k_max: int,
    ) -> Tuple[float, List[Dict[str, float]]]:
        """Seleciona o melhor c0 a partir da media de LL nas particoes temporais."""
        splitter = TimeSeriesSplit(
            n_splits=self.config.N_SPLITS_CV,
            max_train_size=self.config.MAX_TREINO_CV,
            gap=GAP_VALIDACAO_CRUZADA,
        )
        resultados: List[Dict[str, float]] = []
        cache_combinacoes: Dict[int, List[Tuple[int, ...]]] = {}

        for c0 in c0_grid:
            scores_folds: List[float] = []
            lls_folds: List[float] = []
            aics_folds: List[float] = []
            bics_folds: List[float] = []

            for idx_treino, idx_validacao in splitter.split(dados):
                treino = dados[idx_treino]
                validacao = dados[idx_validacao]

                melhor_score = -np.inf
                melhor_ll = None
                melhor_k = None

                for k in range(k_min, k_max + 1):
                    if k > len(eletrodos):
                        continue
                    resultados_combs = self._avaliar_combinacoes_em_validacao(
                        treino=treino,
                        validacao=validacao,
                        alvo_idx=alvo_idx,
                        eletrodos=eletrodos,
                        k=k,
                        cache_combinacoes=cache_combinacoes,
                    )
                    if not resultados_combs:
                        continue

                    penalizacao = self._penalizacao(c0, k, len(treino))
                    for ll_val, _ in resultados_combs:
                        score = ll_val - penalizacao
                        if score > melhor_score:
                            melhor_score = float(score)
                            melhor_ll = float(ll_val)
                            melhor_k = int(k)

                if melhor_ll is not None and melhor_k is not None:
                    scores_folds.append(melhor_score)
                    lls_folds.append(melhor_ll)
                    n_params = 2 ** melhor_k
                    aics_folds.append(-2.0 * melhor_ll + 2.0 * n_params)
                    bics_folds.append(-2.0 * melhor_ll + n_params * np.log(len(validacao)))

            if scores_folds:
                resultados.append(
                    {
                        "c0": float(c0),
                        "SCORE_CV_MEAN": float(np.mean(scores_folds)),
                        "SCORE_CV_STD": float(np.std(scores_folds)),
                        "LL_CV_MEAN": float(np.mean(lls_folds)),
                        "LL_CV_STD": float(np.std(lls_folds)),
                        "AIC_CV_MEAN": float(np.mean(aics_folds)),
                        "BIC_CV_MEAN": float(np.mean(bics_folds)),
                    }
                )

        if not resultados:
            return float("nan"), []

        melhor = max(resultados, key=lambda row: row["LL_CV_MEAN"])
        return float(melhor["c0"]), resultados

    def encontrar_melhor_c0_na_grade(
        self,
        treino: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        c0_grid: List[float],
        k_min: int,
        k_max: int,
    ) -> Tuple[float, List[Dict[str, float]]]:
        """Encaminha a busca do melhor c0 para a rotina de validacao cruzada."""
        return self.avaliar_c0_validacao_cruzada(
            dados=treino,
            alvo_idx=alvo_idx,
            eletrodos=eletrodos,
            c0_grid=c0_grid,
            k_min=k_min,
            k_max=k_max,
        )

    def escolher_melhor_modelo(
        self,
        treino: np.ndarray,
        alvo_idx: int,
        eletrodos: List[int],
        c0: float,
        k_min: int,
        k_max: int,
        cache_combinacoes: Optional[Dict[int, List[Tuple[int, ...]]]] = None,
    ) -> Dict[str, object]:
        """Encaminha a selecao final da estrutura para o treino completo."""
        return self.selecionar_melhor_modelo_no_treino(
            treino=treino,
            alvo_idx=alvo_idx,
            eletrodos=eletrodos,
            c0=c0,
            k_min=k_min,
            k_max=k_max,
            cache_combinacoes=cache_combinacoes,
        )


class Analisador:
    """Reune funcoes auxiliares de resumo tabular e visualizacao."""

    def __init__(self, config: Configuracao):
        """Armazena a configuracao usada nas saidas do analisador."""
        self.config = config

    @staticmethod
    def _normalizar_colunas_cv(df_cv: pd.DataFrame) -> pd.DataFrame:
        """Normaliza nomes de colunas de CV para um padrao unico."""
        df = df_cv.copy()
        mapa_renomeacao = {}
        if "LL_CV_Mean" in df.columns:
            mapa_renomeacao["LL_CV_Mean"] = "LL_CV_MEAN"
        if "LL_CV_Std" in df.columns:
            mapa_renomeacao["LL_CV_Std"] = "LL_CV_STD"
        if "Score_CV_Mean" in df.columns:
            mapa_renomeacao["Score_CV_Mean"] = "SCORE_CV_MEAN"
        if "Score_CV_Std" in df.columns:
            mapa_renomeacao["Score_CV_Std"] = "SCORE_CV_STD"
        return df.rename(columns=mapa_renomeacao)

    def construir_tabela_log_verossimilhanca_cv_por_c0(self, df_cv: pd.DataFrame) -> pd.DataFrame:
        """Agrega a LL de validacao cruzada por voluntario, variavel e c0."""
        if df_cv.empty:
            return pd.DataFrame()

        df = self._normalizar_colunas_cv(df_cv)
        if "LL_CV_MEAN" not in df.columns:
            return pd.DataFrame()

        colunas_base = ["ID", "Variavel", "c0", "LL_CV_MEAN", "LL_CV_STD"]
        colunas_opcionais = [col for col in ["k", "vizinhos", "SCORE_CV_MEAN", "SCORE_CV_STD"] if col in df.columns]
        df = df[colunas_base + colunas_opcionais].copy()
        df = df.dropna(subset=["LL_CV_MEAN"])
        if df.empty:
            return pd.DataFrame()

        agregacoes = {"LL_CV_MEAN": "mean", "LL_CV_STD": "mean"}
        for coluna in colunas_opcionais:
            agregacoes[coluna] = "first"

        resumo = (
            df.groupby(["ID", "Variavel", "c0"], as_index=False)
            .agg(agregacoes)
            .sort_values(["ID", "Variavel", "c0"], kind="mergesort")
        )
        resumo["c0"] = resumo["c0"].astype(float)
        resumo["LL_CV_MEAN"] = resumo["LL_CV_MEAN"].astype(float)
        resumo["LL_CV_STD"] = resumo["LL_CV_STD"].astype(float)
        return resumo

    def salvar_tabelas_log_verossimilhanca_cv_por_c0(self, resumo_df: pd.DataFrame) -> List[Path]:
        """Salva as tabelas agregadas de LL por c0 em CSV."""
        if resumo_df.empty:
            return []

        caminhos = []
        caminho_geral = self.config.diretorios["tabelas"] / "ll_cv_resumo_por_c0.csv"
        resumo_df.to_csv(caminho_geral, index=False)
        caminhos.append(caminho_geral)

        for vol_id, df_vol in resumo_df.groupby("ID", sort=True):
            caminho_vol = self.config.diretorios["tabelas"] / f"ll_cv_resumo_por_c0_{vol_id}.csv"
            df_vol.to_csv(caminho_vol, index=False)
            caminhos.append(caminho_vol)

        return caminhos

    def plotar_paineis_log_verossimilhanca_cv_por_c0(self, resumo_df: pd.DataFrame) -> List[Path]:
        """Gera paineis de LL media por c0 para cada voluntario."""
        if resumo_df.empty:
            return []

        sns.set_theme(style="whitegrid", context="talk")
        paleta = {
            "bin_esquerda": "#1b4965",
            "bin_meio": "#ca6702",
            "bin_direita": "#2a9d8f",
        }
        titulos = {
            "bin_esquerda": "Esquerda",
            "bin_meio": "Meio",
            "bin_direita": "Direita",
        }
        caminhos: List[Path] = []

        for vol_id, df_vol in resumo_df.groupby("ID", sort=True):
            variaveis_presentes = [var for var in self.config.VARS_BRUTAS if var in set(df_vol["Variavel"])]
            if not variaveis_presentes:
                continue

            fig, axes = plt.subplots(
                1,
                len(variaveis_presentes),
                figsize=(6.4 * len(variaveis_presentes), 5.8),
                sharey=True,
            )
            if len(variaveis_presentes) == 1:
                axes = [axes]

            for ax, var_alvo in zip(axes, variaveis_presentes):
                df_var = (
                    df_vol[df_vol["Variavel"] == var_alvo]
                    .sort_values("c0", kind="mergesort")
                    .reset_index(drop=True)
                )
                if df_var.empty:
                    ax.set_visible(False)
                    continue

                cor = paleta.get(var_alvo, "#355070")
                x = df_var["c0"].to_numpy(dtype=float)
                y = df_var["LL_CV_MEAN"].to_numpy(dtype=float)
                y_std = df_var["LL_CV_STD"].fillna(0.0).to_numpy(dtype=float)
                idx_best = int(np.nanargmax(y))

                ax.fill_between(x, y - y_std, y + y_std, color=cor, alpha=0.18, linewidth=0)
                ax.plot(x, y, color=cor, linewidth=2.8)
                ax.scatter(x, y, s=46, color=cor, edgecolors="white", linewidths=0.9, zorder=3)
                ax.axvline(x[idx_best], color=cor, linestyle="--", linewidth=1.2, alpha=0.75)
                ax.scatter(
                    [x[idx_best]],
                    [y[idx_best]],
                    s=120,
                    facecolors="white",
                    edgecolors=cor,
                    linewidths=2,
                    zorder=4,
                )
                ax.set_title(titulos.get(var_alvo, var_alvo), fontsize=15, pad=12, fontweight="semibold")
                ax.set_xlabel("c0", fontsize=13)
                ax.xaxis.set_major_locator(MultipleLocator(0.10))
                ax.xaxis.set_minor_locator(MultipleLocator(0.05))
                ax.tick_params(axis="x", rotation=45)
                ax.grid(axis="y", alpha=0.25)
                ax.grid(axis="x", which="minor", alpha=0.08)
                ax.set_xlim(float(np.min(x)) - 0.01, float(np.max(x)) + 0.01)
                ax.annotate(
                    f"max = {y[idx_best]:.2f}\nc0 = {x[idx_best]:.2f}",
                    xy=(x[idx_best], y[idx_best]),
                    xytext=(10, 12),
                    textcoords="offset points",
                    fontsize=10,
                    color=cor,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=cor, alpha=0.9),
                )

            axes[0].set_ylabel("Log-verossimilhanca media", fontsize=13)
            fig.suptitle(
                f"Validacao cruzada temporal da penalizacao c0 ({vol_id})",
                fontsize=18,
                fontweight="bold",
                y=0.98,
            )
            fig.text(
                0.5,
                0.02,
                "Linha: media entre folds | Faixa sombreada: ±1 desvio-padrao",
                ha="center",
                fontsize=11,
            )
            sns.despine(fig=fig, top=True, right=True)
            fig.tight_layout(rect=[0, 0.05, 1, 0.95])

            caminho_png = self.config.diretorios["graficos"] / f"ll_cv_painel_c0_{vol_id}.png"
            caminho_pdf = self.config.diretorios["graficos"] / f"ll_cv_painel_c0_{vol_id}.pdf"
            fig.savefig(caminho_png, dpi=350, bbox_inches="tight")
            fig.savefig(caminho_pdf, dpi=350, bbox_inches="tight")
            plt.close(fig)
            caminhos.extend([caminho_png, caminho_pdf])

        return caminhos

    @staticmethod
    def plotar_curva_roc(resultado: Dict[str, object], pasta_destino: Path) -> None:
        """Gera e salva a curva ROC de um resultado binario."""
        y_true = np.asarray(resultado["y_true"])
        y_prob = np.asarray(resultado["y_prob"])
        if len(np.unique(y_true)) < 2:
            return
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
        plt.plot([0, 1], [0, 1], "k--")
        plt.title(f"ROC - {resultado['ID']} ({resultado['Variavel']})")
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(pasta_destino / f"ROC_{resultado['ID']}_{resultado['Variavel']}.png", dpi=200)
        plt.close()


def autocorrelacao(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Calcula a autocorrelacao simples normalizada, com lag zero igual a um."""
    x = np.asarray(x, dtype=float)
    x = x - np.mean(x)
    denominador = float(np.dot(x, x))
    if denominador < EPS:
        return np.zeros(max_lag + 1, dtype=float)

    acf = np.empty(max_lag + 1, dtype=float)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        acf[lag] = float(np.dot(x[:-lag], x[lag:]) / denominador)
    return acf


__all__ = [
    "EPS",
    "ALVOS_BINARIOS",
    "VOLUNTARIOS_EXPERIMENTO",
    "Configuracao",
    "GerenciadorCache",
    "CarregadorDados",
    "SeletorEletrodos",
    "ModeloMRF",
    "SeletorModelos",
    "Analisador",
    "autocorrelacao",
    "gerar_grade_c0",
]
