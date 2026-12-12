"""
Análise de Suficiência de Vizinhança (MRF vs. Full Brain).

Este script avalia se a vizinhança selecionada pelo modelo MRF é
estatisticamente suficiente para explicar o alvo comportamental em comparação
ao uso de todos os eletrodos disponíveis.

Mantém correção de blocos para séries temporais autocorrelacionadas no
teste de Wilcoxon e aplica Informação Mútua contínua (MI) para os sinais de EEG.
"""

import os
from typing import List, Tuple, Union, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import wilcoxon

# Imports do núcleo atual. `Preds` pertence a uma etapa antiga e não está
# distribuído neste repositório; a dependência é verificada ao iniciar o runner.
if __package__:
    from ..mrf_core import Configuracao, CarregadorDados, autocorrelacao
else:
    from core.mrf_core import Configuracao, CarregadorDados, autocorrelacao

try:
    from Preds import (
        ExperimentConfig,
        carregar_tabela_vizinhos,
        construir_lookup_vizinhos,
        selecionar_vizinhos_para_target,
        preparar_base_dataframe,
        split_temporal,
    )
except ModuleNotFoundError as exc:
    if exc.name != "Preds":
        raise
    LEGACY_PREDS_AVAILABLE = False
else:
    LEGACY_PREDS_AVAILABLE = True

# =========================================================
# CONFIGURAÇÕES E CONSTANTES
# =========================================================

TARGETS = [
    "bin_esquerda",
    "bin_direita",
    "bin_meio",
]

OUTPUT_DIR_PREFIX = "MODELO11-suf"
EPS = 1e-9  # Estabilidade numérica para logaritmos (Log-loss, KL)
MIN_AMOSTRAS_WILCOXON = 10  # Mínimo de blocos para validade do teste
MAX_VIZINHOS_SUFICIENCIA = 6  # Limite de vizinhos avaliados


# =========================================================
# FUNÇÕES ESTATÍSTICAS E DE SÉRIES TEMPORAIS
# =========================================================

def estimar_periodo_dominante(acf: np.ndarray) -> int:
    """
    Estima o período dominante baseado no lag de maior autocorrelação.

    Args:
        acf: Array de autocorrelação.

    Returns:
        Período dominante estimado (int).
    """
    acf_vals = np.abs(acf[1:])
    return int(np.argmax(acf_vals) + 1)


def estimar_block_size(y: np.ndarray) -> Tuple[int, int, np.ndarray]:
    """
    Estima o tamanho de bloco ideal para mitigação de dependência temporal.
    O tamanho do bloco é fixado em 2x o período dominante.

    Args:
        y: Array contendo a série temporal do alvo.

    Returns:
        Tupla contendo (periodo, block_size, array_acf).
    """
    acf = autocorrelacao(y, max_lag=50)
    periodo = estimar_periodo_dominante(acf)
    block_size = max(2 * periodo, 2)
    return periodo, block_size, acf


def calcular_mi_continuo(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Calcula a Informação Mútua (MI) garantindo tratamento contínuo para o EEG.

    Args:
        X: Matriz de features (sinais de EEG).
        y: Vetor alvo.

    Returns:
        Array de scores de Informação Mútua por variável.
    """
    return mutual_info_classif(X, y, discrete_features=False)


# =========================================================
# MODELAGEM
# =========================================================

def treinar_e_prever_logistica(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """
    Treina um pipeline de Regressão Logística (Z-score + LR) e retorna
    probabilidades preditas para o conjunto de teste.

    Args:
        X_tr: Matriz de treino.
        y_tr: Alvo de treino.
        X_te: Matriz de teste.

    Returns:
        Array de probabilidades da classe positiva (1).
    """
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500))
    ])
    model.fit(X_tr, y_tr)
    return model.predict_proba(X_te)[:, 1]


# =========================================================
# VISUALIZAÇÃO
# =========================================================

def plotar_scatter_probs(prob_full: np.ndarray, prob_viz: np.ndarray, target: str, output_dir: str) -> None:
    """
    Gera um gráfico de dispersão comparando as probabilidades dos dois modelos.

    Args:
        prob_full: Probabilidades do modelo com todos os eletrodos.
        prob_viz: Probabilidades do modelo com vizinhos selecionados.
        target: Nome do alvo atual.
        output_dir: Diretório de salvamento.
    """
    plt.figure(figsize=(5, 5))
    plt.scatter(prob_full, prob_viz, alpha=0.5, color='#1f77b4')
    plt.plot([0, 1], [0, 1], color='red', linestyle='--', label='Identidade')

    plt.xlabel("Probabilidade FULL Brain")
    plt.ylabel(f"Probabilidade VIZINHOS (k≤{MAX_VIZINHOS_SUFICIENCIA})")
    plt.title(f"Suficiência - Dispersão de Probabilidades\n({target})")
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"{output_dir}/scatter_{target}.png", dpi=150)
    plt.close()


# =========================================================
# PIPELINE PRINCIPAL (EXPERIMENTO)
# =========================================================

def executar_experimento_suficiencia(vol_ids: Union[str, List[str]] = ()) -> None:
    """
    Executa a validação de suficiência para uma lista de voluntários.

    Args:
        vol_ids: String única ou lista de IDs dos voluntários.
    """
    if not LEGACY_PREDS_AVAILABLE:
        raise RuntimeError(
            "Este fluxo é legado e depende do módulo `Preds`, que não está "
            "incluído no repositório. Use os fluxos documentados de validação "
            "ou restaure `Preds.py` apenas no ambiente local autorizado."
        )
    print("\n=======================================================")
    print(" SUFICIÊNCIA FINAL (COM CORREÇÃO DE BLOCO EM SÉRIE TEMP) ")
    print("=======================================================")

    cfg = ExperimentConfig()
    df_viz = carregar_tabela_vizinhos(cfg.caminho_vizinhos_csv)
    lookup = construir_lookup_vizinhos(df_viz)

    chat_cfg = Configuracao()
    loader = CarregadorDados(chat_cfg)

    if isinstance(vol_ids, str):
        vol_ids = [vol_ids]

    resultados_todos: List[Dict[str, Any]] = []

    for vol_id in vol_ids:
        output_dir = f"{OUTPUT_DIR_PREFIX}-{vol_id}"
        os.makedirs(output_dir, exist_ok=True)
        resultados_globais: List[Dict[str, Any]] = []

        print(f"\n[VOLUNTÁRIO]: {vol_id}")
        dados = loader.carregar_voluntario(vol_id)
        df_base, eeg_cols = preparar_base_dataframe(dados)
        lookup_vol = lookup.get(vol_id, {})

        for target in TARGETS:
            print(f" -> Processando alvo: {target}")

            try:
                # 1. Preparação do Alvo
                y = loader._construir_alvo(
                    dados["comportamento"],
                    target,
                    np.arange(len(df_base))
                )

                df_base[target] = y
                df_model = df_base.dropna().reset_index(drop=True)

                treino, teste = split_temporal(df_model, test_size=0.3)

                y_tr = treino[target].values
                y_te = teste[target].values

                periodo, block_size, _ = estimar_block_size(y_tr)

                # 2. Seleção de Features
                vizinhos, _ = selecionar_vizinhos_para_target(lookup_vol, target, eeg_cols)
                vizinhos = vizinhos[:MAX_VIZINHOS_SUFICIENCIA]

                if len(vizinhos) == 0:
                    print(f"    [SKIP] Nenhum vizinho encontrado para {target}.")
                    continue

                # 3. Matrizes de Modelagem
                X_tr_full = treino[eeg_cols].values
                X_te_full = teste[eeg_cols].values

                X_tr_viz = treino[vizinhos].values
                X_te_viz = teste[vizinhos].values

                # 4. Ajuste dos Modelos e Previsões
                probs_full = treinar_e_prever_logistica(X_tr_full, y_tr, X_te_full)
                probs_viz = treinar_e_prever_logistica(X_tr_viz, y_tr, X_te_viz)

                # Clip Numérico (Estabilidade Logarítmica)
                probs_full = np.clip(probs_full, EPS, 1 - EPS)
                probs_viz = np.clip(probs_viz, EPS, 1 - EPS)

                # 5. Avaliação Global (Log-Loss)
                ll_full = log_loss(y_te, probs_full)
                ll_viz = log_loss(y_te, probs_viz)
                delta_ll = ll_viz - ll_full

                # 6. Avaliação Local e Teste de Wilcoxon (Correção de Bloco Temporal)
                ll_full_pw = -(y_te * np.log(probs_full) + (1 - y_te) * np.log(1 - probs_full))
                ll_viz_pw = -(y_te * np.log(probs_viz) + (1 - y_te) * np.log(1 - probs_viz))
                delta_pw = ll_viz_pw - ll_full_pw

                num_blocos = max(1, len(delta_pw) // block_size)
                blocos_delta = np.array_split(delta_pw, num_blocos)
                medias_blocos = [np.mean(b) for b in blocos_delta]

                try:
                    if len(medias_blocos) >= MIN_AMOSTRAS_WILCOXON:
                        stat, p_wilcoxon = wilcoxon(medias_blocos)
                    else:
                        p_wilcoxon = np.nan
                except Exception:
                    p_wilcoxon = np.nan

                # 7. Métricas Secundárias (KL Divergence, Brier, MI)
                kl = np.mean(
                    probs_full * np.log(probs_full / probs_viz) +
                    (1 - probs_full) * np.log((1 - probs_full) / (1 - probs_viz))
                )

                brier_full = brier_score_loss(y_te, probs_full)
                brier_viz = brier_score_loss(y_te, probs_viz)

                mi_viz = calcular_mi_continuo(X_tr_viz, y_tr)
                mi_full = calcular_mi_continuo(X_tr_full, y_tr)

                restante_cols = [c for c in eeg_cols if c not in vizinhos]
                if len(restante_cols) > 0:
                    X_rest = treino[restante_cols].values
                    mi_rest = np.sum(calcular_mi_continuo(X_rest, y_tr))
                else:
                    mi_rest = 0.0

                # 8. Exportação Gráfica e Dados Pontuais
                plotar_scatter_probs(probs_full, probs_viz, target, output_dir)

                pd.DataFrame({
                    "y_true": y_te,
                    "prob_viz": probs_viz,
                    "prob_full": probs_full,
                    "delta_ll_pointwise": delta_pw
                }).to_csv(f"{output_dir}/probs_{target}.csv", index=False)

                # 9. Coleta de Resultados
                resultados_globais.append({
                    "vol_id": vol_id,
                    "target": target,
                    "logloss_full": float(ll_full),
                    "logloss_viz": float(ll_viz),
                    "delta_ll": float(delta_ll),
                    "kl_divergence": float(kl),
                    "wilcoxon_p": float(p_wilcoxon),
                    "brier_full": float(brier_full),
                    "brier_viz": float(brier_viz),
                    "mi_viz_sum": float(np.sum(mi_viz)),
                    "mi_full_sum": float(np.sum(mi_full)),
                    "mi_rest_sum": float(mi_rest),
                    "block_size_usado": int(block_size),
                    "periodo_estimado": int(periodo)
                })

            except Exception as e:
                print(f"    [ERRO] Falha em {target}: {e}")

        # Salvamento parcial (por voluntário)
        if resultados_globais:
            df_resultados = pd.DataFrame(resultados_globais)
            df_resultados.to_csv(f"{output_dir}/resumo_resultados.csv", index=False)
            resultados_todos.extend(resultados_globais)

    # Salvamento final (todos os voluntários processados)
    if resultados_todos:
        output_dir_todos = f"{OUTPUT_DIR_PREFIX}-todos"
        os.makedirs(output_dir_todos, exist_ok=True)
        df_todos = pd.DataFrame(resultados_todos)
        df_todos.to_csv(f"{output_dir_todos}/resumo_resultados_todos.csv", index=False)
        print(f"\n[SUCESSO] Resumo global salvo em: {output_dir_todos}/resumo_resultados_todos.csv")


# =========================================================
# RUNNER
# =========================================================

if __name__ == "__main__":
    executar_experimento_suficiencia()
