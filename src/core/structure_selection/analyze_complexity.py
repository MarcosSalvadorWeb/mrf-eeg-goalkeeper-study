"""Analise de complexidade estrutural do MRF por limite `k_max`.

Este script avalia como o limite maximo de vizinhos (`k_max`) afeta a
complexidade e a generalizacao do modelo MRF binario. Para cada voluntario,
variavel alvo, valor de `c0` e valor de `k_max`, ele:

1. carrega os dados pelo `mrf_core.py`;
2. separa treino e teste mantendo a ordem temporal;
3. ranqueia eletrodos candidatos por correlacao absoluta no treino;
4. escolhe a vizinhanca final no treino completo pelo score penalizado;
5. calcula metricas de treino, teste e validacao cruzada temporal;
6. salva tabelas e graficos para comparar os limites de complexidade.

A selecao estrutural final usa sempre:

    score = LL_treino - c0 * 2^k * log(n_treino)

Logo, `Score_CV_MEAN` e `LL_CV_MEAN` sao diagnosticos de estabilidade e
generalizacao, nao criterio de escolha final do modelo.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

if __package__:
    from ..mrf_core import (
        ALVOS_BINARIOS,
        EPS,
        VOLUNTARIOS_EXPERIMENTO,
        CarregadorDados,
        Configuracao,
        ModeloMRF,
        SeletorEletrodos,
        SeletorModelos,
    )
else:
    from core.mrf_core import (
        ALVOS_BINARIOS,
        EPS,
        VOLUNTARIOS_EXPERIMENTO,
        CarregadorDados,
        Configuracao,
        ModeloMRF,
        SeletorEletrodos,
        SeletorModelos,
    )


METODO_SELECAO = "TREINO_COMPLETO_SCORE_PENALIZADO"


@dataclass
class ParametrosAnaliseComplexidade:
    """Agrupa todos os parametros da analise de complexidade por `k_max`."""

    voluntarios: List[str] = field(default_factory=lambda: list(VOLUNTARIOS_EXPERIMENTO))
    variaveis: List[str] = field(default_factory=lambda: list(ALVOS_BINARIOS))
    c0_grid: List[float] = field(default_factory=lambda: [0.1,0.2,0.3,0.4, 0.5])
    k_max_grid: List[int] = field(default_factory=lambda: list(range(1, 9)))
    k_min: int = 1
    pct_treino: float = 0.7
    n_splits_cv: int = 6
    max_treino_cv: int = 450
    gap_cv: int = 40
    alpha_laplace: float = 1.0
    n_jobs_combinacoes: int = 8
    caminho_dados: str = Configuracao.CAMINHO_DADOS
    caminho_cache: str = "./MODELOXcache"
    caminho_saida: str = "../../../results/Test/Stability_Tests"


def remover_duplicados_preservando_ordem(valores: Sequence) -> List:
    """Remove valores duplicados mantendo a primeira ocorrencia de cada item."""
    return list(dict.fromkeys(valores))


def validar_parametros(parametros: ParametrosAnaliseComplexidade) -> None:
    """Valida os parametros antes de iniciar a execucao da analise."""
    if not parametros.voluntarios:
        raise ValueError("Informe ao menos um voluntario.")
    if not parametros.variaveis:
        raise ValueError("Informe ao menos uma variavel alvo.")
    if not parametros.c0_grid:
        raise ValueError("A grade de c0 nao pode ficar vazia.")
    if not parametros.k_max_grid:
        raise ValueError("A grade de k_max nao pode ficar vazia.")
    if parametros.k_min < 0:
        raise ValueError("k_min deve ser maior ou igual a zero.")
    if min(parametros.k_max_grid) < parametros.k_min:
        raise ValueError("Todos os valores de k_max devem ser maiores ou iguais a k_min.")
    if not 0.0 < parametros.pct_treino < 1.0:
        raise ValueError("pct_treino deve estar entre 0 e 1.")
    if parametros.n_splits_cv < 2:
        raise ValueError("n_splits_cv deve ser maior ou igual a 2.")
    if parametros.max_treino_cv < 1:
        raise ValueError("max_treino_cv deve ser maior ou igual a 1.")
    if parametros.gap_cv < 0:
        raise ValueError("gap_cv deve ser maior ou igual a zero.")
    if parametros.alpha_laplace <= 0:
        raise ValueError("alpha_laplace deve ser maior que zero.")
    if parametros.n_jobs_combinacoes < 1:
        raise ValueError("n_jobs_combinacoes deve ser maior ou igual a 1.")
    if any(c0 < 0 for c0 in parametros.c0_grid):
        raise ValueError("Todos os valores de c0 devem ser maiores ou iguais a zero.")

    alvos_invalidos = [alvo for alvo in parametros.variaveis if alvo not in ALVOS_BINARIOS]
    if alvos_invalidos:
        raise ValueError(
            "Variaveis nao suportadas pelo core: "
            f"{alvos_invalidos}. Use apenas {list(ALVOS_BINARIOS)}."
        )


def detectar_voluntarios_disponiveis(caminho_dados: str) -> List[str]:
    """Detecta voluntarios com arquivo `behavior.csv` no diretorio de dados."""
    base = Path(caminho_dados)
    encontrados = sorted(
        caminho.name.replace("behavior.csv", "")
        for caminho in base.glob("*behavior.csv")
        if caminho.is_file()
    )
    return encontrados or list(VOLUNTARIOS_EXPERIMENTO)


def criar_configuracao_core(parametros: ParametrosAnaliseComplexidade) -> Configuracao:
    """Cria a configuracao usada pelos componentes compartilhados do `mrf_core.py`."""
    config = Configuracao(
        CAMINHO_DADOS=parametros.caminho_dados,
        CAMINHO_SAIDA=parametros.caminho_saida,
        CAMINHO_CACHE=parametros.caminho_cache,
        PCT_TREINO=parametros.pct_treino,
        N_SPLITS_CV=parametros.n_splits_cv,
        MAX_TREINO_CV=parametros.max_treino_cv,
        GRADE_C0=list(parametros.c0_grid),
        K_MIN_VIZINHOS=parametros.k_min,
        K_MAX_VIZINHOS=max(parametros.k_max_grid),
        VARS_BRUTAS=list(parametros.variaveis),
        VARS_FILTRADAS=[],
        ALPHA_LAPLACE=parametros.alpha_laplace,
        N_JOBS=1,
        N_JOBS_COMBINACOES=parametros.n_jobs_combinacoes,
        N_ELETRODOS_CORTE=None,
    )
    config.criar_diretorios()
    return config


def construir_splits_temporais(
    n_amostras: int,
    n_splits_alvo: int,
    max_train_size: Optional[int],
    gap: int,
) -> Tuple[Optional[TimeSeriesSplit], int]:
    """Constroi um `TimeSeriesSplit` valido para o tamanho da serie temporal."""
    max_splits = min(n_splits_alvo, max(n_amostras - gap - 1, 0))
    for n_splits in range(max_splits, 1, -1):
        splitter = TimeSeriesSplit(
            n_splits=n_splits,
            max_train_size=max_train_size,
            gap=gap,
        )
        try:
            next(splitter.split(np.arange(n_amostras)))
            return splitter, n_splits
        except ValueError:
            continue
    return None, 0


def separar_treino_teste(matriz: np.ndarray, pct_treino: float) -> Tuple[np.ndarray, np.ndarray]:
    """Divide a matriz em treino e teste preservando a ordem temporal."""
    corte = int(len(matriz) * pct_treino)
    treino = matriz[:corte]
    teste = matriz[corte:]

    if len(treino) < 20 or len(teste) == 0:
        raise ValueError("Dados insuficientes para split temporal treino/teste.")
    return treino, teste


def selecionar_eletrodos_candidatos(
    seletor_eletrodos: SeletorEletrodos,
    treino: np.ndarray,
    nomes_eeg: List[str],
    alvo_idx: int,
    var_alvo: str,
    vol_id: str,
) -> Tuple[List[int], pd.DataFrame]:
    """Executa o screening de eletrodos candidatos usando o seletor do core."""
    eletrodos, df_rank, _ = seletor_eletrodos.selecionar_candidatos(
        treino=treino,
        nomes_eeg=nomes_eeg,
        alvo_idx=alvo_idx,
        var_alvo=var_alvo,
        vol_id=vol_id,
    )
    return eletrodos, df_rank


def construir_linhas_screening(
    df_rank: pd.DataFrame,
    eletrodos_selecionados: List[int],
    vol_id: str,
    var_alvo: str,
) -> List[Dict[str, object]]:
    """Transforma o ranking de eletrodos em linhas para auditoria do screening."""
    df_local = df_rank.sort_values("corr_abs", ascending=False, kind="mergesort").reset_index(drop=True)
    df_local["rank"] = np.arange(1, len(df_local) + 1)
    selecionados = set(eletrodos_selecionados)

    linhas: List[Dict[str, object]] = []
    for _, row in df_local.iterrows():
        linhas.append(
            {
                "ID": vol_id,
                "Variavel": var_alvo,
                "indice": int(row["indice"]),
                "eletrodo": str(row["eletrodo"]),
                "corr_abs": float(row["corr_abs"]),
                "rank": int(row["rank"]),
                "selecionado_para_analise": int(row["indice"] in selecionados),
            }
        )
    return linhas


def avaliar_vizinhanca_em_cv(
    seletor_modelos: SeletorModelos,
    dados: np.ndarray,
    alvo_idx: int,
    vizinhos: List[int],
    c0: float,
    gap_cv: int,
) -> Dict[str, float]:
    """Avalia a vizinhanca escolhida em validacao cruzada temporal."""
    splitter, folds_usados = construir_splits_temporais(
        n_amostras=len(dados),
        n_splits_alvo=seletor_modelos.config.N_SPLITS_CV,
        max_train_size=seletor_modelos.config.MAX_TREINO_CV,
        gap=gap_cv,
    )
    if splitter is None:
        return {
            "LL_CV_MEAN": np.nan,
            "LL_CV_STD": np.nan,
            "Score_CV_MEAN": np.nan,
            "Score_CV_STD": np.nan,
            "AIC_CV_MEAN": np.nan,
            "BIC_CV_MEAN": np.nan,
            "NLL_CV_MEAN": np.nan,
            "N_FOLDS_CV_USADOS": 0,
        }

    lls: List[float] = []
    scores: List[float] = []
    aics: List[float] = []
    bics: List[float] = []
    nlls: List[float] = []
    k = len(vizinhos)
    n_parametros = 2**k if vizinhos else 1

    for idx_treino, idx_validacao in splitter.split(dados):
        treino_fold = dados[idx_treino]
        validacao_fold = dados[idx_validacao]
        ll_validacao = seletor_modelos._log_verossimilhanca_condicional_estatica(
            treino_fold,
            validacao_fold,
            alvo_idx,
            vizinhos,
        )
        penalizacao = seletor_modelos._penalizacao(c0, k, len(treino_fold))
        lls.append(float(ll_validacao))
        scores.append(float(ll_validacao - penalizacao))
        aics.append(float(-2.0 * ll_validacao + 2.0 * n_parametros))
        bics.append(float(-2.0 * ll_validacao + n_parametros * np.log(max(len(validacao_fold), 2))))
        nlls.append(float(-ll_validacao / max(len(validacao_fold), 1)))

    return {
        "LL_CV_MEAN": float(np.mean(lls)),
        "LL_CV_STD": float(np.std(lls)),
        "Score_CV_MEAN": float(np.mean(scores)),
        "Score_CV_STD": float(np.std(scores)),
        "AIC_CV_MEAN": float(np.mean(aics)),
        "BIC_CV_MEAN": float(np.mean(bics)),
        "NLL_CV_MEAN": float(np.mean(nlls)),
        "N_FOLDS_CV_USADOS": int(folds_usados),
    }


def calcular_auc_segura(y_true: np.ndarray, probabilidades: np.ndarray) -> float:
    """Calcula AUC e retorna NaN quando o teste tem uma unica classe."""
    try:
        return float(roc_auc_score(y_true, probabilidades))
    except ValueError:
        return float("nan")


def calcular_metricas_preditivas(
    y_true: np.ndarray,
    probabilidades: np.ndarray,
    predicoes: np.ndarray,
) -> Dict[str, float]:
    """Calcula metricas preditivas no conjunto de teste."""
    probabilidades_clip = np.clip(probabilidades.astype(float), EPS, 1.0 - EPS)
    return {
        "AUC": calcular_auc_segura(y_true, probabilidades_clip),
        "Accuracy": float(accuracy_score(y_true, predicoes)),
        "F1": float(f1_score(y_true, predicoes, zero_division=0)),
        "Brier": float(brier_score_loss(y_true, probabilidades_clip)),
        "LogLoss_Teste": float(log_loss(y_true, probabilidades_clip, labels=[0, 1])),
    }


def estimar_para_kmax(
    seletor_modelos: SeletorModelos,
    treino: np.ndarray,
    teste: np.ndarray,
    alvo_idx: int,
    nomes_eeg: List[str],
    eletrodos: List[int],
    vol_id: str,
    var_alvo: str,
    c0: float,
    k_min: int,
    k_max: int,
    alpha_laplace: float,
    gap_cv: int,
    cache_combinacoes: Optional[Dict[int, List[Tuple[int, ...]]]] = None,
) -> Dict[str, object]:
    """Estima e avalia o melhor modelo permitido por um valor especifico de `k_max`."""
    modelo = seletor_modelos.escolher_melhor_modelo(
        treino=treino,
        alvo_idx=alvo_idx,
        eletrodos=eletrodos,
        c0=c0,
        k_min=k_min,
        k_max=k_max,
        cache_combinacoes=cache_combinacoes,
    )
    vizinhos_idx = list(modelo["vizinhos"])
    k_escolhido = len(vizinhos_idx)
    n_treino = len(treino)
    n_teste = len(teste)
    n_parametros = 2**k_escolhido if vizinhos_idx else 1

    probabilidades, predicoes = ModeloMRF.prever_probabilidades(
        treino=treino,
        teste=teste,
        alvo_idx=alvo_idx,
        vizinhos=vizinhos_idx,
        alpha=alpha_laplace,
    )
    y_teste = teste[:, alvo_idx].astype(int)

    ll_treino = float(modelo.get("ll_treino", ModeloMRF.log_verossimilhanca(treino, alvo_idx, vizinhos_idx)))
    ll_teste = float(seletor_modelos._log_verossimilhanca_condicional(treino, teste, alvo_idx, vizinhos_idx))
    nll_treino = float(-ll_treino / max(n_treino, 1))
    nll_teste = float(-ll_teste / max(n_teste, 1))
    metricas_cv = avaliar_vizinhanca_em_cv(
        seletor_modelos=seletor_modelos,
        dados=treino,
        alvo_idx=alvo_idx,
        vizinhos=vizinhos_idx,
        c0=c0,
        gap_cv=gap_cv,
    )
    metricas_teste = calcular_metricas_preditivas(y_teste, probabilidades, predicoes)

    return {
        "ID": vol_id,
        "Variavel": var_alvo,
        "Metodo_Selecao": METODO_SELECAO,
        "c0": float(c0),
        "k_min": int(k_min),
        "k_max": int(k_max),
        "k_escolhido": int(k_escolhido),
        "vizinhos": [nomes_eeg[idx] for idx in vizinhos_idx],
        "vizinhos_idx": vizinhos_idx,
        "LL_Treino": ll_treino,
        "LL_Teste": ll_teste,
        "LL_CV_MEAN": metricas_cv["LL_CV_MEAN"],
        "LL_CV_STD": metricas_cv["LL_CV_STD"],
        "Score_CV_MEAN": metricas_cv["Score_CV_MEAN"],
        "Score_CV_STD": metricas_cv["Score_CV_STD"],
        "AIC": float(-2.0 * ll_teste + 2.0 * n_parametros),
        "BIC": float(-2.0 * ll_teste + n_parametros * np.log(max(n_teste, 2))),
        "AIC_CV_MEAN": metricas_cv["AIC_CV_MEAN"],
        "BIC_CV_MEAN": metricas_cv["BIC_CV_MEAN"],
        "NLL_Treino": nll_treino,
        "NLL_Teste": nll_teste,
        "NLL_CV_MEAN": metricas_cv["NLL_CV_MEAN"],
        "Gap_Generalizacao": float(nll_teste - nll_treino),
        "AUC": metricas_teste["AUC"],
        "Accuracy": metricas_teste["Accuracy"],
        "F1": metricas_teste["F1"],
        "Brier": metricas_teste["Brier"],
        "LogLoss_Teste": metricas_teste["LogLoss_Teste"],
        "N_Treino": int(n_treino),
        "N_Teste": int(n_teste),
        "N_FOLDS_CV_USADOS": int(metricas_cv["N_FOLDS_CV_USADOS"]),
        "N_Eletrodos_Candidatos": int(len(eletrodos)),
        "Score_Penalizado": float(modelo["score_penalizado"]),
        "Penalizacao": float(modelo["penalizacao"]),
    }


def analisar_voluntario(
    vol_id: str,
    parametros: ParametrosAnaliseComplexidade,
    carregador: CarregadorDados,
    seletor_modelos: SeletorModelos,
    seletor_eletrodos: SeletorEletrodos,
    config: Configuracao,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Executa a analise de complexidade para um voluntario em todas as variaveis."""
    resultados: List[Dict[str, object]] = []
    linhas_screening: List[Dict[str, object]] = []
    dados_voluntario = carregador.carregar_voluntario(vol_id)

    for var_alvo in parametros.variaveis:
        matriz, nomes_eeg = carregador.integrar_eeg_comportamento(dados_voluntario, var_alvo)
        alvo_idx = matriz.shape[1] - 1

        try:
            treino, teste = separar_treino_teste(matriz, config.PCT_TREINO)
        except ValueError as exc:
            print(f"[SKIP] {vol_id}/{var_alvo}: {exc}")
            continue

        eletrodos, df_rank = selecionar_eletrodos_candidatos(
            seletor_eletrodos=seletor_eletrodos,
            treino=treino,
            nomes_eeg=nomes_eeg,
            alvo_idx=alvo_idx,
            var_alvo=var_alvo,
            vol_id=vol_id,
        )
        if not eletrodos:
            print(f"[SKIP] {vol_id}/{var_alvo}: nenhum eletrodo candidato encontrado.")
            continue

        linhas_screening.extend(
            construir_linhas_screening(
                df_rank=df_rank,
                eletrodos_selecionados=eletrodos,
                vol_id=vol_id,
                var_alvo=var_alvo,
            )
        )

        cache_combinacoes: Dict[int, List[Tuple[int, ...]]] = {}
        for c0 in parametros.c0_grid:
            for k_max_solicitado in parametros.k_max_grid:
                k_max_efetivo = min(int(k_max_solicitado), len(eletrodos))
                if parametros.k_min > k_max_efetivo:
                    print(
                        f"[SKIP] {vol_id}/{var_alvo}: k_min={parametros.k_min} maior que "
                        f"k_max efetivo={k_max_efetivo}."
                    )
                    continue

                print(
                    f"[RUN] {vol_id} | {var_alvo} | c0={c0:.4f} | "
                    f"k_max={k_max_efetivo} | metodo={METODO_SELECAO}"
                )
                resultados.append(
                    estimar_para_kmax(
                        seletor_modelos=seletor_modelos,
                        treino=treino,
                        teste=teste,
                        alvo_idx=alvo_idx,
                        nomes_eeg=nomes_eeg,
                        eletrodos=eletrodos,
                        vol_id=vol_id,
                        var_alvo=var_alvo,
                        c0=float(c0),
                        k_min=parametros.k_min,
                        k_max=k_max_efetivo,
                        alpha_laplace=parametros.alpha_laplace,
                        gap_cv=parametros.gap_cv,
                        cache_combinacoes=cache_combinacoes,
                    )
                )

    return resultados, linhas_screening


def agregar_resultados(df_resultados: pd.DataFrame) -> pd.DataFrame:
    """Agrega os resultados detalhados por metodo, c0 e k_max."""
    if df_resultados.empty:
        return pd.DataFrame()

    resumo = (
        df_resultados.groupby(["Metodo_Selecao", "c0", "k_max"], as_index=False)
        .agg(
            n_resultados=("ID", "count"),
            LL_Teste_mean=("LL_Teste", "mean"),
            LL_Teste_std=("LL_Teste", "std"),
            LL_Teste_median=("LL_Teste", "median"),
            NLL_Teste_mean=("NLL_Teste", "mean"),
            NLL_Teste_std=("NLL_Teste", "std"),
            NLL_Teste_median=("NLL_Teste", "median"),
            Gap_Generalizacao_mean=("Gap_Generalizacao", "mean"),
            Gap_Generalizacao_std=("Gap_Generalizacao", "std"),
            Gap_Generalizacao_median=("Gap_Generalizacao", "median"),
            AUC_mean=("AUC", "mean"),
            AUC_std=("AUC", "std"),
            AUC_median=("AUC", "median"),
            Accuracy_mean=("Accuracy", "mean"),
            Accuracy_std=("Accuracy", "std"),
            Accuracy_median=("Accuracy", "median"),
            F1_mean=("F1", "mean"),
            F1_std=("F1", "std"),
            F1_median=("F1", "median"),
            k_escolhido_mean=("k_escolhido", "mean"),
            k_escolhido_std=("k_escolhido", "std"),
            k_escolhido_median=("k_escolhido", "median"),
        )
        .sort_values(["Metodo_Selecao", "c0", "k_max"], kind="mergesort")
        .reset_index(drop=True)
    )
    colunas_std = [col for col in resumo.columns if col.endswith("_std")]
    if colunas_std:
        resumo[colunas_std] = resumo[colunas_std].fillna(0.0)
    return resumo


def salvar_resultados(
    resultados: List[Dict[str, object]],
    linhas_screening: List[Dict[str, object]],
    caminho_saida: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Path, Path, Optional[Path]]:
    """Salva as tabelas detalhada, resumida e de screening em CSV."""
    tabelas_dir = Path(caminho_saida) / "tabelas"
    tabelas_dir.mkdir(parents=True, exist_ok=True)

    caminho_detalhado = tabelas_dir / "analise_complexidade_k_detalhada.csv"
    caminho_resumo = tabelas_dir / "analise_complexidade_k_resumo.csv"
    caminho_screening = tabelas_dir / "screening_eletrodos_complexidade_k.csv"

    df_detalhado = pd.DataFrame(resultados)
    df_resumo = agregar_resultados(df_detalhado)
    df_detalhado.to_csv(caminho_detalhado, index=False)
    df_resumo.to_csv(caminho_resumo, index=False)

    screening_path: Optional[Path] = None
    if linhas_screening:
        pd.DataFrame(linhas_screening).to_csv(caminho_screening, index=False)
        screening_path = caminho_screening

    return df_detalhado, df_resumo, caminho_detalhado, caminho_resumo, screening_path


def plotar_curva(
    df_resumo: pd.DataFrame,
    y_col: str,
    titulo: str,
    ylabel: str,
    caminho_saida: Path,
    referencia_identidade: bool = False,
) -> None:
    """Gera uma curva media por `k_max`, separando as series por valor de c0."""
    if df_resumo.empty or y_col not in df_resumo.columns:
        return

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(9, 6))

    for c0, df_c0 in df_resumo.groupby("c0", sort=True):
        df_c0 = df_c0.sort_values("k_max", kind="mergesort")
        ax.plot(
            df_c0["k_max"],
            df_c0[y_col],
            marker="o",
            linewidth=2.2,
            label=f"c0={c0:.2f}",
        )

    if referencia_identidade:
        xmin = int(df_resumo["k_max"].min())
        xmax = int(df_resumo["k_max"].max())
        xs = np.arange(xmin, xmax + 1)
        ax.plot(xs, xs, linestyle="--", color="black", alpha=0.45, label="k escolhido = k_max")

    ax.set_title(titulo)
    ax.set_xlabel("k_max")
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=250, bbox_inches="tight")
    plt.close(fig)


def gerar_graficos(caminho_saida: str, df_resumo: pd.DataFrame) -> List[Path]:
    """Gera os graficos principais da analise de complexidade por `k_max`."""
    if df_resumo.empty:
        return []

    graficos_dir = Path(caminho_saida) / "graficos"
    graficos_dir.mkdir(parents=True, exist_ok=True)
    caminhos = [
        graficos_dir / "auc_vs_kmax.png",
        graficos_dir / "nll_teste_vs_kmax.png",
        graficos_dir / "gap_generalizacao_vs_kmax.png",
        graficos_dir / "k_escolhido_vs_kmax.png",
    ]

    plotar_curva(
        df_resumo=df_resumo,
        y_col="AUC_mean",
        titulo="Desempenho medio no teste por k_max",
        ylabel="AUC media",
        caminho_saida=caminhos[0],
    )
    plotar_curva(
        df_resumo=df_resumo,
        y_col="NLL_Teste_mean",
        titulo="NLL media de teste por k_max",
        ylabel="NLL_Teste medio",
        caminho_saida=caminhos[1],
    )
    plotar_curva(
        df_resumo=df_resumo,
        y_col="Gap_Generalizacao_mean",
        titulo="Gap medio de generalizacao por k_max",
        ylabel="NLL_Teste - NLL_Treino",
        caminho_saida=caminhos[2],
    )
    plotar_curva(
        df_resumo=df_resumo,
        y_col="k_escolhido_mean",
        titulo="Tamanho medio da vizinhanca escolhida por k_max",
        ylabel="k escolhido medio",
        caminho_saida=caminhos[3],
        referencia_identidade=True,
    )
    return caminhos


def executar_analise_complexidade(parametros: ParametrosAnaliseComplexidade) -> Dict[str, object]:
    """Executa o pipeline completo e retorna os caminhos das saidas geradas."""
    validar_parametros(parametros)
    config = criar_configuracao_core(parametros)
    carregador = CarregadorDados(config)
    seletor_modelos = SeletorModelos(config)
    seletor_eletrodos = SeletorEletrodos(config)

    print("==== ANALISE DE COMPLEXIDADE ESTRUTURAL POR k_max ====")
    print(f"Metodo de selecao: {METODO_SELECAO}")
    print(f"Voluntarios: {', '.join(parametros.voluntarios)}")
    print(f"Variaveis: {', '.join(parametros.variaveis)}")
    print(f"c0_grid: {parametros.c0_grid}")
    print(f"k_max_grid: {parametros.k_max_grid}")
    print(
        "CV diagnostica: "
        f"n_splits={parametros.n_splits_cv}, gap={parametros.gap_cv}, "
        f"max_treino={parametros.max_treino_cv}"
    )

    resultados: List[Dict[str, object]] = []
    linhas_screening: List[Dict[str, object]] = []

    for vol_id in parametros.voluntarios:
        try:
            resultados_vol, screening_vol = analisar_voluntario(
                vol_id=vol_id,
                parametros=parametros,
                carregador=carregador,
                seletor_modelos=seletor_modelos,
                seletor_eletrodos=seletor_eletrodos,
                config=config,
            )
            resultados.extend(resultados_vol)
            linhas_screening.extend(screening_vol)
        except Exception as exc:
            print(f"[ERRO] Falha ao processar {vol_id}: {exc}")

    df_detalhado, df_resumo, caminho_detalhado, caminho_resumo, caminho_screening = salvar_resultados(
        resultados=resultados,
        linhas_screening=linhas_screening,
        caminho_saida=parametros.caminho_saida,
    )
    caminhos_graficos = gerar_graficos(parametros.caminho_saida, df_resumo)

    return {
        "df_detalhado": df_detalhado,
        "df_resumo": df_resumo,
        "caminho_detalhado": caminho_detalhado,
        "caminho_resumo": caminho_resumo,
        "caminho_screening": caminho_screening,
        "caminhos_graficos": caminhos_graficos,
    }


def construir_parser_argumentos() -> argparse.ArgumentParser:
    """Cria o parser de argumentos de linha de comando do script."""
    parser = argparse.ArgumentParser(
        description="Analisa complexidade estrutural do MRF variando k_max.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--voluntarios", nargs="+", default=None, help="IDs dos voluntarios. Use 'todos' para detectar.")
    parser.add_argument("--variaveis", nargs="+", default=list(ALVOS_BINARIOS), help="Alvos binarios analisados.")
    parser.add_argument("--c0-grid", nargs="+", type=float, default=[0.1,0.2], help="Grade de penalizacao c0.")
    parser.add_argument("--k-max-grid", nargs="+", type=int, default=list(range(1, 4)), help="Valores de k_max testados.")
    parser.add_argument("--k-min", type=int, default=1, help="Menor tamanho de vizinhanca permitido.")
    parser.add_argument("--pct-treino", type=float, default=0.7, help="Percentual inicial usado como treino temporal.")
    parser.add_argument("--n-splits-cv", type=int, default=6, help="Numero alvo de folds da CV temporal diagnostica.")
    parser.add_argument("--max-treino-cv", type=int, default=450, help="Tamanho maximo do treino em cada fold de CV.")
    parser.add_argument("--gap-cv", type=int, default=40, help="Gap temporal entre treino e validacao na CV.")
    parser.add_argument("--alpha-laplace", type=float, default=1.0, help="Suavizacao de Laplace nas probabilidades.")
    parser.add_argument("--jobs-combinacoes", type=int, default=8, help="Paralelismo na avaliacao de combinacoes.")
    parser.add_argument("--data-dir", default=Configuracao.CAMINHO_DADOS, help="Diretorio dos dados processados.")
    parser.add_argument("--cache-dir", default="./MODELOXcache", help="Diretorio de cache das combinacoes.")
    parser.add_argument("--saida", default="../../../results/Test/Complexity_Analysis", help="Diretorio raiz das saidas.")
    return parser


def parametros_a_partir_dos_argumentos(args: argparse.Namespace) -> ParametrosAnaliseComplexidade:
    """Converte argumentos da CLI para a dataclass de parametros."""
    if args.voluntarios is None:
        voluntarios = list(VOLUNTARIOS_EXPERIMENTO)
    elif len(args.voluntarios) == 1 and args.voluntarios[0].lower() == "todos":
        voluntarios = detectar_voluntarios_disponiveis(args.data_dir)
    else:
        voluntarios = list(args.voluntarios)

    return ParametrosAnaliseComplexidade(
        voluntarios=remover_duplicados_preservando_ordem(voluntarios),
        variaveis=remover_duplicados_preservando_ordem(args.variaveis),
        c0_grid=sorted(set(float(c0) for c0 in args.c0_grid)),
        k_max_grid=sorted(set(int(k) for k in args.k_max_grid)),
        k_min=int(args.k_min),
        pct_treino=float(args.pct_treino),
        n_splits_cv=int(args.n_splits_cv),
        max_treino_cv=int(args.max_treino_cv),
        gap_cv=int(args.gap_cv),
        alpha_laplace=float(args.alpha_laplace),
        n_jobs_combinacoes=int(args.jobs_combinacoes),
        caminho_dados=str(args.data_dir),
        caminho_cache=str(args.cache_dir),
        caminho_saida=str(args.saida),
    )


def main() -> None:
    """Ponto de entrada da execucao por linha de comando."""
    parser = construir_parser_argumentos()
    args = parser.parse_args()
    parametros = parametros_a_partir_dos_argumentos(args)
    saidas = executar_analise_complexidade(parametros)

    print("\n==== SAIDAS ====")
    print(f"CSV detalhado: {saidas['caminho_detalhado']}")
    print(f"CSV resumo: {saidas['caminho_resumo']}")
    if saidas["caminho_screening"] is not None:
        print(f"CSV screening: {saidas['caminho_screening']}")
    if saidas["caminhos_graficos"]:
        print("Graficos:")
        for caminho in saidas["caminhos_graficos"]:
            print(f" - {caminho}")


if __name__ == "__main__":
    main()
