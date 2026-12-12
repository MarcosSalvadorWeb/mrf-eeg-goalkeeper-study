"""Estimativa em lote de modelos MRF binarios usando o core do projeto.

Este script estima, para cada voluntario e alvo binario, uma vizinhanca MRF
com c0 fixo e intervalo de k definido pelo usuario. A estrutura final e
escolhida no treino completo pelo score penalizado:

    score = LL_treino - c0 * 2^k * log(n_treino)

Ou seja, este script nao escolhe a estrutura final por `Score_CV_Mean`.
Ele pode gerar tabelas compativeis com etapas posteriores do projeto, como
`metricas_finais_cv_calibrado.csv`.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

if __package__:
    from ..mrf_core import (
        ALVOS_BINARIOS,
        VOLUNTARIOS_EXPERIMENTO,
        Analisador,
        CarregadorDados,
        Configuracao,
        ModeloMRF,
        SeletorEletrodos,
        SeletorModelos,
    )
else:
    from core.mrf_core import (
        ALVOS_BINARIOS,
        VOLUNTARIOS_EXPERIMENTO,
        Analisador,
        CarregadorDados,
        Configuracao,
        ModeloMRF,
        SeletorEletrodos,
        SeletorModelos,
    )


@dataclass
class ParametrosEstimativa:
    """Agrupa os parametros de execucao da estimativa em lote."""

    voluntarios: List[str] = field(default_factory=lambda: list(VOLUNTARIOS_EXPERIMENTO))
    variaveis: List[str] = field(default_factory=lambda: list(ALVOS_BINARIOS))
    c0: float = 0.3
    k_min: int = 1
    k_max: int = 3
    n_jobs: int = 6
    caminho_saida: str = "../../../data/Test"


def remover_duplicados_preservando_ordem(valores: List[str]) -> List[str]:
    """Remove duplicatas mantendo a ordem original da lista."""
    return list(dict.fromkeys(valores))


def validar_parametros(parametros: ParametrosEstimativa) -> None:
    """Valida parametros antes de iniciar uma execucao em lote."""
    if parametros.c0 < 0:
        raise ValueError("c0 deve ser maior ou igual a zero.")
    if parametros.k_min < 0:
        raise ValueError("k_min deve ser maior ou igual a zero.")
    if parametros.k_max < parametros.k_min:
        raise ValueError("k_max deve ser maior ou igual a k_min.")
    if parametros.n_jobs < 1:
        raise ValueError("n_jobs deve ser maior ou igual a 1.")

    alvos_invalidos = [alvo for alvo in parametros.variaveis if alvo not in ALVOS_BINARIOS]
    if alvos_invalidos:
        raise ValueError(
            "Variaveis nao suportadas pelo core: "
            f"{alvos_invalidos}. Use apenas {list(ALVOS_BINARIOS)}."
        )


def criar_configuracao_core(parametros: ParametrosEstimativa) -> Configuracao:
    """Cria a configuracao do core a partir dos parametros do script."""
    config = Configuracao(CAMINHO_SAIDA=parametros.caminho_saida)
    config.K_MIN_VIZINHOS = parametros.k_min
    config.K_MAX_VIZINHOS = parametros.k_max
    config.VARS_BRUTAS = list(parametros.variaveis)
    config.VARS_FILTRADAS = []
    return config


def separar_treino_teste(matriz: np.ndarray, pct_treino: float) -> Tuple[np.ndarray, np.ndarray]:
    """Divide a matriz em treino e teste preservando a ordem temporal."""
    corte = int(len(matriz) * pct_treino)
    treino = matriz[:corte]
    teste = matriz[corte:]

    if len(treino) == 0 or len(teste) == 0:
        raise ValueError("Split treino/teste invalido para este voluntario.")

    return treino, teste


def construir_linhas_screening(
    df_rank: pd.DataFrame,
    vol_id: str,
    var_alvo: str,
) -> List[Dict[str, object]]:
    """Converte o ranking de eletrodos em linhas salvas na tabela de screening."""
    df_rank_local = df_rank.copy()
    df_rank_local["rank"] = df_rank_local["corr_abs"].rank(ascending=False, method="average")

    linhas: List[Dict[str, object]] = []
    for _, row in df_rank_local.iterrows():
        linhas.append(
            {
                "ID": vol_id,
                "Variavel": var_alvo,
                "indice": int(row["indice"]),
                "eletrodo": row["eletrodo"],
                "corr_abs": float(row["corr_abs"]),
                "rank": float(row["rank"]),
            }
        )
    return linhas


def calcular_auc_segura(y_true: np.ndarray, probabilidades: np.ndarray) -> float:
    """Calcula AUC e retorna NaN quando o alvo possui classe unica no teste."""
    try:
        return float(roc_auc_score(y_true, probabilidades))
    except Exception:
        return float("nan")


def calcular_metricas_teste(
    y_teste: np.ndarray,
    probabilidades: np.ndarray,
    predicoes: np.ndarray,
) -> Dict[str, float]:
    """Calcula metricas preditivas finais no conjunto de teste."""
    return {
        "AUC": calcular_auc_segura(y_teste, probabilidades),
        "Accuracy": float(accuracy_score(y_teste, predicoes)),
        "F1": float(f1_score(y_teste, predicoes, zero_division=0)),
    }


def construir_linhas_predicoes(
    vol_id: str,
    var_alvo: str,
    y_teste: np.ndarray,
    probabilidades: np.ndarray,
    predicoes: np.ndarray,
) -> List[Dict[str, object]]:
    """Cria uma tabela ponto a ponto com predicoes do conjunto de teste."""
    linhas: List[Dict[str, object]] = []
    for idx, (y_true, y_prob, y_pred) in enumerate(zip(y_teste, probabilidades, predicoes)):
        linhas.append(
            {
                "ID": vol_id,
                "Variavel": var_alvo,
                "t_teste": int(idx),
                "y_true": int(y_true),
                "y_prob": float(y_prob),
                "y_pred": int(y_pred),
            }
        )
    return linhas


def estimar_modelo_voluntario_variavel(
    vol_id: str,
    var_alvo: str,
    parametros: ParametrosEstimativa,
) -> Dict[str, object]:
    """Estima o melhor modelo para um par voluntario/variavel."""
    config = criar_configuracao_core(parametros)
    carregador = CarregadorDados(config)
    seletor_modelos = SeletorModelos(config)
    seletor_eletrodos = SeletorEletrodos(config)

    dados = carregador.carregar_voluntario(vol_id)
    matriz, nomes_eeg = carregador.integrar_eeg_comportamento(dados, var_alvo)
    treino, teste = separar_treino_teste(matriz, config.PCT_TREINO)
    alvo_idx = matriz.shape[1] - 1

    eletrodos, df_rank, _ = seletor_eletrodos.selecionar_candidatos(
        treino=treino,
        nomes_eeg=nomes_eeg,
        alvo_idx=alvo_idx,
        var_alvo=var_alvo,
        vol_id=vol_id,
    )

    if not eletrodos:
        raise ValueError("Nenhum eletrodo candidato encontrado.")
    if parametros.k_min > len(eletrodos):
        raise ValueError(
            f"k_min={parametros.k_min} maior que o numero de eletrodos disponiveis ({len(eletrodos)})."
        )

    k_max_real = min(parametros.k_max, len(eletrodos))
    melhor_modelo = seletor_modelos.escolher_melhor_modelo(
        treino=treino,
        alvo_idx=alvo_idx,
        eletrodos=eletrodos,
        c0=parametros.c0,
        k_min=parametros.k_min,
        k_max=k_max_real,
        cache_combinacoes={},
    )

    viz_idx = list(melhor_modelo["vizinhos"])
    viz_nomes = [nomes_eeg[idx] for idx in viz_idx]

    probabilidades, predicoes = ModeloMRF.prever_probabilidades(
        treino=treino,
        teste=teste,
        alvo_idx=alvo_idx,
        vizinhos=viz_idx,
        alpha=config.ALPHA_LAPLACE,
    )
    y_teste = teste[:, alvo_idx]

    ll_teste = seletor_modelos._log_verossimilhanca_condicional(treino, teste, alvo_idx, viz_idx)
    n_parametros = 2 ** len(viz_idx)
    aic = -2.0 * ll_teste + 2.0 * n_parametros
    bic = -2.0 * ll_teste + n_parametros * np.log(len(teste))
    metricas = calcular_metricas_teste(y_teste, probabilidades, predicoes)

    resultado = {
        "ID": vol_id,
        "Variavel": var_alvo,
        "c0": float(parametros.c0),
        "k_min": int(parametros.k_min),
        "k_max": int(parametros.k_max),
        "k_escolhido": int(melhor_modelo["k"]),
        "k": int(melhor_modelo["k"]),
        "vizinhos": viz_nomes,
        "MODEL_MODE": "TREINO_COMPLETO_SCORE_PENALIZADO",
        "LL_Treino": float(melhor_modelo["ll_treino"]),
        "LL_Teste": float(ll_teste),
        "Score_Penalizado": float(melhor_modelo["score_penalizado"]),
        "Penalizacao": float(melhor_modelo["penalizacao"]),
        "AIC": float(aic),
        "BIC": float(bic),
        **metricas,
        "y_true": y_teste,
        "y_prob": probabilidades,
    }

    linha_modelo = {
        "ID": vol_id,
        "Variavel": var_alvo,
        "c0": float(parametros.c0),
        "k_min": int(parametros.k_min),
        "k_max": int(parametros.k_max),
        "k_escolhido": int(melhor_modelo["k"]),
        "k": int(melhor_modelo["k"]),
        "vizinhos": viz_nomes,
        "LL_Treino": float(melhor_modelo["ll_treino"]),
        "Score_Penalizado": float(melhor_modelo["score_penalizado"]),
        "Penalizacao": float(melhor_modelo["penalizacao"]),
        "Criterio_Escolha": "max(LL_Treino - Penalizacao)",
    }

    return {
        "resultado": resultado,
        "linha_modelo": linha_modelo,
        "linhas_screening": construir_linhas_screening(df_rank, vol_id, var_alvo),
        "linhas_predicoes": construir_linhas_predicoes(vol_id, var_alvo, y_teste, probabilidades, predicoes),
    }


def executar_tarefa_segura(
    vol_id: str,
    var_alvo: str,
    parametros: ParametrosEstimativa,
) -> Dict[str, object]:
    """Executa uma tarefa isolada e captura erro sem interromper o lote."""
    try:
        payload = estimar_modelo_voluntario_variavel(vol_id, var_alvo, parametros)
        payload["erro"] = None
        return payload
    except Exception as exc:
        return {
            "resultado": None,
            "linha_modelo": None,
            "linhas_screening": [],
            "linhas_predicoes": [],
            "erro": f"{vol_id}/{var_alvo}: {exc}",
        }


def coletar_resultados_validos(resultados_brutos: List[Dict[str, object]]) -> Dict[str, List[Dict[str, object]]]:
    """Separa resultados validos, tabelas auxiliares e erros do processamento."""
    metricas: List[Dict[str, object]] = []
    modelos: List[Dict[str, object]] = []
    screening: List[Dict[str, object]] = []
    predicoes: List[Dict[str, object]] = []
    erros: List[Dict[str, object]] = []

    for item in resultados_brutos:
        if item["erro"] is not None:
            print(f"[ERRO] {item['erro']}")
            erros.append({"erro": item["erro"]})
            continue

        metricas.append(item["resultado"])
        modelos.append(item["linha_modelo"])
        screening.extend(item["linhas_screening"])
        predicoes.extend(item["linhas_predicoes"])

    metricas.sort(key=lambda row: (row["ID"], row["Variavel"]))
    modelos.sort(key=lambda row: (row["ID"], row["Variavel"]))
    screening.sort(key=lambda row: (row["ID"], row["Variavel"], row["rank"], row["indice"]))
    predicoes.sort(key=lambda row: (row["ID"], row["Variavel"], row["t_teste"]))

    return {
        "metricas": metricas,
        "modelos": modelos,
        "screening": screening,
        "predicoes": predicoes,
        "erros": erros,
    }


def salvar_tabelas(resultados: Dict[str, List[Dict[str, object]]], config: Configuracao) -> None:
    """Salva tabelas de modelos, metricas, screening, predicoes e erros."""
    pasta_tabelas = config.diretorios["tabelas"]

    if resultados["screening"]:
        pd.DataFrame(resultados["screening"]).to_csv(pasta_tabelas / "screening_eletrodos.csv", index=False)

    if resultados["modelos"]:
        df_modelos = pd.DataFrame(resultados["modelos"])
        df_modelos.to_csv(pasta_tabelas / "modelos_escolhidos.csv", index=False)
        df_modelos.to_csv(pasta_tabelas / "cv_resultados_maxtrain.csv", index=False)

    if resultados["predicoes"]:
        pd.DataFrame(resultados["predicoes"]).to_csv(pasta_tabelas / "predicoes_teste.csv", index=False)

    if resultados["erros"]:
        pd.DataFrame(resultados["erros"]).to_csv(pasta_tabelas / "erros_estimativa.csv", index=False)

    if resultados["metricas"]:
        metricas_df = pd.DataFrame(resultados["metricas"]).drop(columns=["y_true", "y_prob"], errors="ignore")
        metricas_df.to_csv(pasta_tabelas / "metricas_finais_maxtrain.csv", index=False)
        metricas_df.to_csv(pasta_tabelas / "metricas_finais_cv_calibrado.csv", index=False)


def salvar_graficos_roc(resultados_metricas: List[Dict[str, object]], config: Configuracao) -> None:
    """Gera curvas ROC para os resultados com classes suficientes no teste."""
    analisador = Analisador(config)
    for resultado in resultados_metricas:
        analisador.plotar_curva_roc(resultado, config.diretorios["roc"])


def imprimir_resumo(resultados_metricas: List[Dict[str, object]], config: Configuracao) -> None:
    """Imprime um resumo curto dos modelos estimados."""
    for resultado in resultados_metricas:
        print(
            f"\n[FINAL] {resultado['ID']} | {resultado['Variavel']} "
            f"-> c0={resultado['c0']:.4f} k={resultado['k_escolhido']}"
        )
        print(f"        Vizinhos = {resultado['vizinhos']}")
        print(
            f"        LL_treino={resultado['LL_Treino']:.4f} | "
            f"LL_teste={resultado['LL_Teste']:.4f} | "
            f"Score={resultado['Score_Penalizado']:.4f} | "
            f"AUC={resultado['AUC']:.4f} | "
            f"Accuracy={resultado['Accuracy']:.4f} | "
            f"F1={resultado['F1']:.4f}"
        )

    print(f"\nTabelas salvas em: {config.diretorios['tabelas']}")
    print(f"Graficos ROC salvos em: {config.diretorios['roc']}")


def executar_estimativa_em_lote(parametros: ParametrosEstimativa) -> List[Dict[str, object]]:
    """Executa a estimativa para todos os pares voluntario/variavel."""
    validar_parametros(parametros)
    parametros.voluntarios = remover_duplicados_preservando_ordem(parametros.voluntarios)
    parametros.variaveis = remover_duplicados_preservando_ordem(parametros.variaveis)

    config = criar_configuracao_core(parametros)
    config.criar_diretorios()

    tarefas = [(vol_id, var_alvo) for vol_id in parametros.voluntarios for var_alvo in parametros.variaveis]
    resultados_brutos = Parallel(n_jobs=parametros.n_jobs, prefer="processes")(
        delayed(executar_tarefa_segura)(vol_id, var_alvo, parametros)
        for vol_id, var_alvo in tarefas
    )

    resultados = coletar_resultados_validos(resultados_brutos)
    salvar_tabelas(resultados, config)
    salvar_graficos_roc(resultados["metricas"], config)
    imprimir_resumo(resultados["metricas"], config)
    return resultados["metricas"]


def construir_parser_argumentos() -> argparse.ArgumentParser:
    """Constroi o parser de argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description=(
            "Estima modelos MRF binarios em lote. "
            "A estrutura final e escolhida pelo score no treino completo."
        )
    )
    parser.add_argument(
        "--voluntarios",
        nargs="+",
        required=True,
        help="IDs configurados localmente para a análise (não são distribuídos com o repositório).",
    )
    parser.add_argument("--variaveis", nargs="+", default=list(ALVOS_BINARIOS))
    parser.add_argument("--c0", type=float, default=0.3)
    parser.add_argument("--k-min", type=int, default=1)
    parser.add_argument("--k-max", type=int, default=3)
    parser.add_argument(
        "--k",
        type=int,
        default=None,
        help="Atalho legado para definir k_max. Prefira --k-max.",
    )
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--saida", default="../../../data/Test")
    return parser


def parametros_a_partir_dos_argumentos(args: argparse.Namespace) -> ParametrosEstimativa:
    """Converte argumentos de CLI em `ParametrosEstimativa`."""
    k_max = args.k if args.k is not None else args.k_max
    return ParametrosEstimativa(
        voluntarios=remover_duplicados_preservando_ordem(args.voluntarios),
        variaveis=remover_duplicados_preservando_ordem(args.variaveis),
        c0=float(args.c0),
        k_min=int(args.k_min),
        k_max=int(k_max),
        n_jobs=int(args.jobs),
        caminho_saida=str(args.saida),
    )


def main() -> None:
    """Ponto de entrada do script pela linha de comando."""
    parser = construir_parser_argumentos()
    parametros = parametros_a_partir_dos_argumentos(parser.parse_args())

    print("[MODO] Estimativa MRF por score no treino completo")
    print(f"[INFO] Voluntarios: {parametros.voluntarios}")
    print(f"[INFO] Variaveis: {parametros.variaveis}")
    print(f"[INFO] c0: {parametros.c0}")
    print(f"[INFO] k_min: {parametros.k_min}")
    print(f"[INFO] k_max: {parametros.k_max}")
    print(f"[INFO] jobs: {parametros.n_jobs}")
    print(f"[INFO] saida: {Path(parametros.caminho_saida).resolve()}")

    executar_estimativa_em_lote(parametros)


if __name__ == "__main__":
    main()
