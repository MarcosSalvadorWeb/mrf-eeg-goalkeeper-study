"""Analise temporal e de estacionariedade para os alvos binarios do projeto.

Este modulo compara o comportamento temporal dos alvos binarios direcionais
com o EEG medio de cada voluntario. Para cada voluntario e para cada alvo,
ele produz:

- testes de estacionariedade
- ganho de informacao temporal por lag
- comparacao entre memoria temporal do alvo e do EEG medio
- estatisticas moveis
- ADF movel
- graficos de ACF e de medias moveis

O fluxo foi organizado para rodar em lote para todos os voluntarios
disponiveis, com saidas por voluntario e tabelas consolidadas na raiz.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import breaks_cusumolsresid
from statsmodels.tools.tools import add_constant
from statsmodels.tsa.stattools import adfuller, kpss

if __package__:
    from ..mrf_core import ALVOS_BINARIOS, Configuracao, CarregadorDados, VOLUNTARIOS_EXPERIMENTO, autocorrelacao
else:
    from core.mrf_core import ALVOS_BINARIOS, Configuracao, CarregadorDados, VOLUNTARIOS_EXPERIMENTO, autocorrelacao

EPS = 1e-12


@dataclass
class ConfiguracaoAnaliseTemporal:
    """Configura a execucao da analise temporal."""

    voluntarios: Optional[List[str]] = None
    alvos: Optional[List[str]] = None
    max_lag: int = 40
    janela_movel: int = 100
    max_estados: int = 4
    pasta_saida: str = "./Resultados_Analise_Temporal"

    def voluntarios_efetivos(self) -> List[str]:
        """Retorna a lista final de voluntarios da analise."""
        if self.voluntarios is None:
            return list(VOLUNTARIOS_EXPERIMENTO)
        return list(dict.fromkeys(self.voluntarios))

    def alvos_efetivos(self) -> List[str]:
        """Retorna a lista final de alvos analisados."""
        if self.alvos is None:
            return list(ALVOS_BINARIOS)
        return list(dict.fromkeys(self.alvos))


def discretizar_serie(x: np.ndarray, max_estados: int = 4) -> np.ndarray:
    """Discretiza uma serie numerica para calculos de entropia."""
    serie = pd.Series(np.asarray(x, dtype=float)).replace([np.inf, -np.inf], np.nan).dropna()
    if serie.empty:
        return np.array([], dtype=int)

    n_unicos = int(serie.nunique(dropna=True))
    if n_unicos <= max_estados:
        return pd.Categorical(serie).codes.astype(int)

    n_bins = min(max_estados, max(2, n_unicos))
    return pd.qcut(serie, q=n_bins, duplicates="drop").cat.codes.to_numpy(dtype=int)


def limpar_serie(x: np.ndarray) -> np.ndarray:
    """Remove infinitos e valores ausentes de uma serie numerica."""
    serie = pd.Series(np.asarray(x, dtype=float)).replace([np.inf, -np.inf], np.nan).dropna()
    return serie.to_numpy(dtype=float)


def entropia_shannon(x: np.ndarray) -> float:
    """Calcula a entropia de Shannon de uma serie discreta."""
    x = np.asarray(x)
    if x.size == 0:
        return 0.0
    _, counts = np.unique(x, return_counts=True)
    probabilidades = counts / counts.sum()
    return float(-np.sum(probabilidades * np.log2(probabilidades + EPS)))


def entropia_linhas(arr: np.ndarray) -> float:
    """Calcula a entropia de um vetor ou de linhas de uma matriz."""
    arr = np.asarray(arr)
    if arr.size == 0:
        return 0.0
    if arr.ndim == 1:
        return entropia_shannon(arr)

    arr = np.ascontiguousarray(arr)
    row_dtype = np.dtype((np.void, arr.dtype.itemsize * arr.shape[1]))
    view = arr.view(row_dtype).ravel()
    _, counts = np.unique(view, return_counts=True)
    probabilidades = counts / counts.sum()
    return float(-np.sum(probabilidades * np.log2(probabilidades + EPS)))


def entropia_condicional(y_t: np.ndarray, passado: np.ndarray) -> float:
    """Calcula a entropia condicional H(Y_t | passado)."""
    entropia_conjunta = entropia_linhas(np.column_stack([y_t, passado]))
    entropia_passado = entropia_linhas(passado)
    return float(max(0.0, entropia_conjunta - entropia_passado))


def informacao_mutua(x: np.ndarray, y: np.ndarray) -> float:
    """Calcula a informacao mutua entre duas series discretas."""
    h_x = entropia_shannon(x)
    h_y = entropia_shannon(y)
    h_xy = entropia_linhas(np.column_stack([x, y]))
    return float(max(0.0, h_x + h_y - h_xy))


def calcular_ganho_informacao_temporal(
    x: np.ndarray,
    max_lag: int,
    max_estados: int = 4,
) -> pd.DataFrame:
    """Calcula ganho de informacao temporal e MI por lag."""
    x_disc = discretizar_serie(x, max_estados=max_estados)
    n = len(x_disc)
    rows: List[Dict[str, float]] = []

    if n < 3:
        return pd.DataFrame(rows)

    for lag in range(1, min(max_lag, n - 1) + 1):
        y_t = x_disc[lag:]
        y_t_lag = x_disc[:-lag]
        passado = np.column_stack([x_disc[lag - i : n - i] for i in range(1, lag + 1)])

        h_y = entropia_shannon(y_t)
        h_cond = entropia_condicional(y_t, passado)
        ganho = max(0.0, h_y - h_cond)
        mi_lag = informacao_mutua(y_t, y_t_lag)

        rows.append(
            {
                "lag": int(lag),
                "entropia_shannon": float(h_y),
                "entropia_condicional": float(h_cond),
                "ganho_informacao_temporal": float(ganho),
                "informacao_mutua_lag": float(mi_lag),
            }
        )

    return pd.DataFrame(rows)


def testar_estacionariedade(y: np.ndarray) -> Dict[str, object]:
    """Aplica ADF, KPSS e CUSUM para avaliar estacionariedade e quebras."""
    serie = limpar_serie(y)
    out: Dict[str, object] = {
        "n_obs": int(len(serie)),
        "adf_stat": np.nan,
        "adf_pvalue": np.nan,
        "adf_crit_1pct": np.nan,
        "adf_crit_5pct": np.nan,
        "adf_crit_10pct": np.nan,
        "kpss_stat": np.nan,
        "kpss_pvalue": np.nan,
        "kpss_crit_10pct": np.nan,
        "kpss_crit_5pct": np.nan,
        "kpss_crit_2_5pct": np.nan,
        "kpss_crit_1pct": np.nan,
        "cusum_stat": np.nan,
        "cusum_pvalue": np.nan,
        "cusum_crit_1pct": np.nan,
        "cusum_crit_5pct": np.nan,
        "cusum_crit_10pct": np.nan,
    }

    if len(serie) < 20:
        return out

    try:
        adf_stat, adf_pvalue, _, _, adf_crit, _ = adfuller(serie, autolag="AIC")
        out.update(
            {
                "adf_stat": float(adf_stat),
                "adf_pvalue": float(adf_pvalue),
                "adf_crit_1pct": float(adf_crit.get("1%", np.nan)),
                "adf_crit_5pct": float(adf_crit.get("5%", np.nan)),
                "adf_crit_10pct": float(adf_crit.get("10%", np.nan)),
            }
        )
    except Exception:
        pass

    try:
        kpss_stat, kpss_pvalue, _, kpss_crit = kpss(serie, regression="c", nlags="auto")
        out.update(
            {
                "kpss_stat": float(kpss_stat),
                "kpss_pvalue": float(kpss_pvalue),
                "kpss_crit_10pct": float(kpss_crit.get("10%", np.nan)),
                "kpss_crit_5pct": float(kpss_crit.get("5%", np.nan)),
                "kpss_crit_2_5pct": float(kpss_crit.get("2.5%", np.nan)),
                "kpss_crit_1pct": float(kpss_crit.get("1%", np.nan)),
            }
        )
    except Exception:
        pass

    try:
        x = add_constant(np.arange(len(serie), dtype=float))
        ajuste = OLS(serie, x).fit()
        cusum_stat, cusum_pvalue, crit_vals = breaks_cusumolsresid(ajuste.resid, ddof=ajuste.df_model)
        out.update(
            {
                "cusum_stat": float(cusum_stat),
                "cusum_pvalue": float(cusum_pvalue),
                "cusum_crit_1pct": float(crit_vals[0]),
                "cusum_crit_5pct": float(crit_vals[1]),
                "cusum_crit_10pct": float(crit_vals[2]),
            }
        )
    except Exception:
        pass

    return out


def calcular_estatisticas_moveis(y: np.ndarray, janela: int) -> pd.DataFrame:
    """Calcula media, desvio e IC movel de uma serie temporal."""
    serie = pd.Series(y).astype(float)
    rolling_mean = serie.rolling(window=janela, min_periods=janela).mean()
    rolling_std = serie.rolling(window=janela, min_periods=janela).std()

    n_eff = max(janela, 1)
    ci_low = rolling_mean - 1.96 * (rolling_std / np.sqrt(n_eff))
    ci_high = rolling_mean + 1.96 * (rolling_std / np.sqrt(n_eff))

    return pd.DataFrame(
        {
            "t": np.arange(len(serie)),
            "valor": serie,
            "rolling_mean": rolling_mean,
            "rolling_std": rolling_std,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
        }
    )


def calcular_adf_movel(y: np.ndarray, janela: int) -> pd.DataFrame:
    """Calcula o teste ADF em janelas moveis ao longo da serie."""
    serie = pd.Series(y).astype(float)
    rows: List[Dict[str, float]] = []

    for end in range(janela, len(serie) + 1):
        sample = serie.iloc[end - janela : end].dropna().to_numpy(dtype=float)
        if len(sample) < janela:
            continue
        try:
            stat, pvalue, _, _, crit, _ = adfuller(sample, autolag="AIC")
            rows.append(
                {
                    "t": end - 1,
                    "adf_stat": float(stat),
                    "adf_pvalue": float(pvalue),
                    "adf_crit_1pct": float(crit.get("1%", np.nan)),
                    "adf_crit_5pct": float(crit.get("5%", np.nan)),
                    "adf_crit_10pct": float(crit.get("10%", np.nan)),
                }
            )
        except Exception:
            continue

    return pd.DataFrame(rows)


def plotar_acf_comparativa(
    y: np.ndarray,
    eeg_medio: np.ndarray,
    nome_variavel: str,
    pasta_saida: Path,
    max_lag: int,
) -> None:
    """Plota a ACF do alvo contra a ACF do EEG medio."""
    acf_y = autocorrelacao(limpar_serie(y), max_lag=max_lag)
    acf_eeg = autocorrelacao(limpar_serie(eeg_medio), max_lag=max_lag)

    fig, ax = plt.subplots(figsize=(10, 5))
    lags = np.arange(0, max_lag + 1)
    ax.plot(lags, acf_y, label=nome_variavel, linewidth=2)
    ax.plot(lags, acf_eeg, label="EEG medio", linewidth=2, linestyle="--")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title(f"ACF comparativa: {nome_variavel} vs EEG medio")
    ax.set_xlabel("Lag")
    ax.set_ylabel("ACF")
    ax.legend()
    fig.tight_layout()
    fig.savefig(pasta_saida / f"acf_comparativa_{nome_variavel}.png", dpi=220)
    plt.close(fig)


def plotar_media_movel_e_adf(
    df_estatisticas: pd.DataFrame,
    df_adf_movel: pd.DataFrame,
    nome_variavel: str,
    pasta_saida: Path,
) -> None:
    """Plota media movel, IC e estatisticas do ADF movel."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    axes[0].plot(df_estatisticas["t"], df_estatisticas["valor"], color="#9e9e9e", alpha=0.6, label="Serie")
    axes[0].plot(
        df_estatisticas["t"],
        df_estatisticas["rolling_mean"],
        color="#1f77b4",
        linewidth=2,
        label="Media movel",
    )
    axes[0].fill_between(
        df_estatisticas["t"],
        df_estatisticas["ci95_low"],
        df_estatisticas["ci95_high"],
        color="#1f77b4",
        alpha=0.2,
        label="IC 95%",
    )
    axes[0].set_title(f"Media movel e intervalo de confianca: {nome_variavel}")
    axes[0].set_ylabel("Valor")
    axes[0].legend(loc="best")

    if not df_adf_movel.empty:
        axes[1].plot(df_adf_movel["t"], df_adf_movel["adf_stat"], color="#d62728", label="ADF stat")
        axes[1].plot(df_adf_movel["t"], df_adf_movel["adf_crit_1pct"], linestyle="--", color="#2ca02c", label="ADF crit 1%")
        axes[1].plot(df_adf_movel["t"], df_adf_movel["adf_crit_5pct"], linestyle="--", color="#ff7f0e", label="ADF crit 5%")
        axes[1].plot(df_adf_movel["t"], df_adf_movel["adf_crit_10pct"], linestyle="--", color="#9467bd", label="ADF crit 10%")
        axes[1].set_title("ADF movel e limites criticos")
        axes[1].set_ylabel("ADF")
        axes[1].legend(loc="best")

    axes[1].set_xlabel("Tempo")
    fig.tight_layout()
    fig.savefig(pasta_saida / f"rolling_mean_adf_{nome_variavel}.png", dpi=220)
    plt.close(fig)


def plotar_heatmap_ganho(df_info: pd.DataFrame, pasta_saida: Path, nome_arquivo: str) -> None:
    """Gera um heatmap do ganho de informacao temporal por lag."""
    if df_info.empty:
        return

    pivot = df_info.pivot_table(index="variavel", columns="lag", values="ganho_informacao_temporal", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(pivot, cmap="viridis", ax=ax, cbar_kws={"label": "bits"})
    ax.set_title("Heatmap de ganho de informacao temporal")
    ax.set_xlabel("Lag")
    ax.set_ylabel("Variavel")
    fig.tight_layout()
    fig.savefig(pasta_saida / nome_arquivo, dpi=220)
    plt.close(fig)


def detectar_voluntarios_disponiveis(caminho_dados: str) -> List[str]:
    """Lista voluntarios disponiveis a partir dos arquivos de comportamento."""
    base = Path(caminho_dados)
    encontrados = sorted(
        path.name.replace("behavior.csv", "")
        for path in base.glob("*behavior.csv")
        if path.is_file()
    )
    return encontrados or list(VOLUNTARIOS_EXPERIMENTO)


def obter_series_alvo_e_eeg_medio(
    loader: CarregadorDados,
    vol_id: str,
    var_alvo: str,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Extrai a serie do alvo e a serie do EEG medio para um voluntario."""
    dados = loader.carregar_voluntario(vol_id)
    eeg_df = dados["eeg"].copy()
    comp_df = dados["comportamento"]

    n_amostras = min(len(eeg_df), len(comp_df))
    indices = np.arange(n_amostras)
    y = loader._construir_alvo(comp_df, var_alvo, indices).astype(float)

    eeg_np = eeg_df.iloc[:n_amostras, :].to_numpy(dtype=float)
    eeg_medio = eeg_np.mean(axis=1)
    return y, eeg_medio, list(eeg_df.columns)


def construir_pasta_saida_voluntario(pasta_raiz: Path, vol_id: str) -> Path:
    """Cria e retorna a pasta de saida dedicada a um voluntario."""
    pasta = pasta_raiz / vol_id
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


def analisar_variavel_temporal(
    loader: CarregadorDados,
    vol_id: str,
    var_alvo: str,
    eeg_info_referencia: Optional[pd.DataFrame],
    config: ConfiguracaoAnaliseTemporal,
    pasta_saida_voluntario: Path,
) -> Tuple[Dict[str, object], List[Dict[str, object]], Dict[str, object], pd.DataFrame]:
    """Analisa uma variavel temporal de um voluntario e salva os artefatos locais."""
    y, eeg_medio, _ = obter_series_alvo_e_eeg_medio(loader, vol_id, var_alvo)

    teste_est = testar_estacionariedade(y)
    linha_estacionariedade = {"voluntario": vol_id, "variavel": var_alvo, **teste_est}

    df_info_y = calcular_ganho_informacao_temporal(y, max_lag=config.max_lag, max_estados=config.max_estados)
    rows_info: List[Dict[str, object]] = []
    if not df_info_y.empty:
        df_info_y.insert(0, "voluntario", vol_id)
        df_info_y.insert(1, "variavel", var_alvo)
        rows_info = df_info_y.to_dict(orient="records")

    linha_memoria = {
        "voluntario": vol_id,
        "variavel": var_alvo,
        "ganho_temporal_medio_y": np.nan,
        "ganho_temporal_medio_eeg": np.nan,
        "delta_y_menos_eeg": np.nan,
    }
    if eeg_info_referencia is not None and not df_info_y.empty and not eeg_info_referencia.empty:
        ganho_y = float(df_info_y["ganho_informacao_temporal"].mean())
        ganho_eeg = float(eeg_info_referencia["ganho_informacao_temporal"].mean())
        linha_memoria.update(
            {
                "ganho_temporal_medio_y": ganho_y,
                "ganho_temporal_medio_eeg": ganho_eeg,
                "delta_y_menos_eeg": ganho_y - ganho_eeg,
            }
        )

    df_estatisticas = calcular_estatisticas_moveis(y, janela=config.janela_movel)
    df_adf_movel = calcular_adf_movel(y, janela=config.janela_movel)
    df_estatisticas.to_csv(pasta_saida_voluntario / f"rolling_stats_{var_alvo}.csv", index=False)
    df_adf_movel.to_csv(pasta_saida_voluntario / f"rolling_adf_{var_alvo}.csv", index=False)

    plotar_acf_comparativa(y, eeg_medio, var_alvo, pasta_saida_voluntario, max_lag=config.max_lag)
    plotar_media_movel_e_adf(df_estatisticas, df_adf_movel, var_alvo, pasta_saida_voluntario)

    resumo_variavel = {
        "voluntario": vol_id,
        "variavel": var_alvo,
        "n_obs": int(len(y)),
        "media_alvo": float(np.mean(y)) if len(y) else np.nan,
        "std_alvo": float(np.std(y)) if len(y) else np.nan,
        "acf_lag1_alvo": float(autocorrelacao(limpar_serie(y), max_lag=1)[1]) if len(y) > 1 else np.nan,
        "acf_lag1_eeg_medio": float(autocorrelacao(limpar_serie(eeg_medio), max_lag=1)[1]) if len(eeg_medio) > 1 else np.nan,
    }

    return linha_estacionariedade, rows_info, linha_memoria, pd.DataFrame([resumo_variavel])


def analisar_voluntario(
    loader: CarregadorDados,
    vol_id: str,
    config: ConfiguracaoAnaliseTemporal,
    pasta_raiz_saida: Path,
) -> Dict[str, pd.DataFrame]:
    """Executa a analise temporal completa de um unico voluntario."""
    pasta_saida_voluntario = construir_pasta_saida_voluntario(pasta_raiz_saida, vol_id)

    _, eeg_medio, _ = obter_series_alvo_e_eeg_medio(loader, vol_id, config.alvos_efetivos()[0])
    eeg_info_referencia = calcular_ganho_informacao_temporal(
        eeg_medio,
        max_lag=config.max_lag,
        max_estados=config.max_estados,
    )

    rows_estacionariedade: List[Dict[str, object]] = []
    rows_info: List[Dict[str, object]] = []
    rows_memoria: List[Dict[str, object]] = []
    resumos_variaveis: List[pd.DataFrame] = []

    for var_alvo in config.alvos_efetivos():
        linha_est, rows_info_var, linha_mem, resumo_var = analisar_variavel_temporal(
            loader=loader,
            vol_id=vol_id,
            var_alvo=var_alvo,
            eeg_info_referencia=eeg_info_referencia,
            config=config,
            pasta_saida_voluntario=pasta_saida_voluntario,
        )
        rows_estacionariedade.append(linha_est)
        rows_info.extend(rows_info_var)
        rows_memoria.append(linha_mem)
        resumos_variaveis.append(resumo_var)

    df_estacionariedade = pd.DataFrame(rows_estacionariedade)
    df_info = pd.DataFrame(rows_info)
    df_memoria = pd.DataFrame(rows_memoria)
    df_resumo = pd.concat(resumos_variaveis, ignore_index=True) if resumos_variaveis else pd.DataFrame()

    df_estacionariedade.to_csv(pasta_saida_voluntario / f"{vol_id}_testes_estacionariedade.csv", index=False)
    df_info.to_csv(pasta_saida_voluntario / f"{vol_id}_ganho_informacao_temporal.csv", index=False)
    df_memoria.to_csv(pasta_saida_voluntario / f"{vol_id}_comparacao_memoria_y_vs_eeg.csv", index=False)
    df_resumo.to_csv(pasta_saida_voluntario / f"{vol_id}_resumo_temporal.csv", index=False)

    plotar_heatmap_ganho(df_info, pasta_saida_voluntario, "heatmap_ganho_informacao_temporal.png")

    print(f"[OK] Analise temporal concluida para {vol_id}. Saida: {pasta_saida_voluntario.resolve()}")
    return {
        "estacionariedade": df_estacionariedade,
        "informacao": df_info,
        "comparacao_memoria": df_memoria,
        "resumo": df_resumo,
    }


def concatenar_dataframes_resultados(
    resultados_por_voluntario: Sequence[Dict[str, pd.DataFrame]],
    chave: str,
) -> pd.DataFrame:
    """Concatena a mesma tabela produzida para varios voluntarios."""
    frames = [resultado[chave] for resultado in resultados_por_voluntario if chave in resultado and not resultado[chave].empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def analisar_todos_os_voluntarios(
    config: Optional[ConfiguracaoAnaliseTemporal] = None,
) -> Dict[str, pd.DataFrame]:
    """Roda a analise temporal para todos os voluntarios configurados."""
    config = config or ConfiguracaoAnaliseTemporal()
    config_core = Configuracao()
    loader = CarregadorDados(config_core)

    if config.voluntarios is None:
        voluntarios = detectar_voluntarios_disponiveis(config_core.CAMINHO_DADOS)
    else:
        voluntarios = config.voluntarios_efetivos()

    pasta_raiz_saida = Path(config.pasta_saida)
    pasta_raiz_saida.mkdir(parents=True, exist_ok=True)

    resultados_por_voluntario: List[Dict[str, pd.DataFrame]] = []
    for vol_id in voluntarios:
        try:
            resultado = analisar_voluntario(loader, vol_id, config, pasta_raiz_saida)
            resultados_por_voluntario.append(resultado)
        except Exception as exc:
            print(f"[ERRO] Falha na analise temporal de {vol_id}: {exc}")

    df_estacionariedade = concatenar_dataframes_resultados(resultados_por_voluntario, "estacionariedade")
    df_info = concatenar_dataframes_resultados(resultados_por_voluntario, "informacao")
    df_memoria = concatenar_dataframes_resultados(resultados_por_voluntario, "comparacao_memoria")
    df_resumo = concatenar_dataframes_resultados(resultados_por_voluntario, "resumo")

    df_estacionariedade.to_csv(pasta_raiz_saida / "consolidado_testes_estacionariedade.csv", index=False)
    df_info.to_csv(pasta_raiz_saida / "consolidado_ganho_informacao_temporal.csv", index=False)
    df_memoria.to_csv(pasta_raiz_saida / "consolidado_comparacao_memoria.csv", index=False)
    df_resumo.to_csv(pasta_raiz_saida / "consolidado_resumo_temporal.csv", index=False)
    plotar_heatmap_ganho(df_info, pasta_raiz_saida, "consolidado_heatmap_ganho_informacao_temporal.png")

    print(f"[OK] Analise temporal consolidada salva em: {pasta_raiz_saida.resolve()}")
    return {
        "estacionariedade": df_estacionariedade,
        "informacao": df_info,
        "comparacao_memoria": df_memoria,
        "resumo": df_resumo,
    }


def main() -> None:
    """Executa a analise temporal completa para todos os voluntarios."""
    analisar_todos_os_voluntarios()


if __name__ == "__main__":
    main()
