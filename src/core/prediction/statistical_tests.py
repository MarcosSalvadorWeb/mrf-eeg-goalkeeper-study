"""
Módulo de Inferência Estatística e Testes de Hipótese.
Implementa rotinas rigorosas de avaliação pareada e testes de permutação.
Incorpora permutações em bloco para preservar a autocorrelação temporal do sinal EEG,
avaliando o ganho preditivo de modelos espaciais e temporais contra distribuições nulas.
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.stats import ttest_1samp, wilcoxon
except Exception:
    ttest_1samp = None
    wilcoxon = None

from config import (
    EPS,
    NAIVE_BAYES_MODELS,
    PERMUTATION_BATCH_SIZE,
    TEMPORAL_EEG_MODELS,
    PipelineConfig,
    TargetData,
)
from binary_models import clip_probs, predict_model_from_arrays
from metrics import (
    batch_binary_logloss_from_log_probs,
    binary_logloss_from_probs,
    per_observation_logloss_for_probs,
    per_observation_multiclass_logloss,
)


def stable_seed(base_seed: int, *parts: object) -> int:
    """
    Gera uma semente pseudoaleatória determinística e estável a partir de strings arbitrárias.
    Utiliza hash criptográfico (Blake2b) para derivar uma semente inteira única
    para cada combinação de voluntário, target, modelo e fase do teste.

    Parameters
    ----------
    base_seed : int
        Semente global inicial do pipeline.
    *parts : object
        Argumentos variáveis (strings, inteiros) que formam a assinatura do hash.

    Returns
    -------
    int
        Um valor inteiro 32-bit utilizável como semente em np.random.default_rng.

    Notes
    -----
    Fundamental para garantir que execuções paralelas no `ProcessPoolExecutor`
    não sofram de colisão de sementes e para manter a reprodutibilidade exata.
    """
    text = "|".join(str(part) for part in parts).encode("utf-8")
    digest = hashlib.blake2b(text, digest_size=8).digest()
    value = int.from_bytes(digest, "little") ^ int(base_seed)
    return int(value % (2**32 - 1))


def build_block_index_groups(n: int, block_size: int) -> Tuple[np.ndarray, ...]:
    """
    Cria a estrutura geométrica de partições (blocos) para a série temporal.
    Agrupa os índices adjacentes em tuplas de arrays de tamanho `block_size`.

    Parameters
    ----------
    n : int
        Tamanho total da matriz (número de instantes de tempo).
    block_size : int
        Dimensão do bloco contíguo a ser preservado.

    Returns
    -------
    Tuple[np.ndarray, ...]
        Tupla contendo as partições ordenadas de índices.

    Notes
    -----
    O agrupamento impede a quebra da estrutura de dependência temporal de curtíssimo
    prazo inerente aos dados neurofisiológicos.
    """
    if n <= 0:
        return tuple()
    block_size = max(1, min(int(block_size), n))
    return tuple(np.arange(start, min(start + block_size, n), dtype=int) for start in range(0, n, block_size))


def permute_indices_from_groups(
    blocks: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Embaralha de forma aleatória a ordem dos blocos temporais.
    Mantém o conteúdo e sequência interna de cada bloco intactos,
    permutando apenas a posição global dos blocos.

    Parameters
    ----------
    blocks : Sequence[np.ndarray]
        As partições de índices geradas por `build_block_index_groups`.
    rng : np.random.Generator
        Instância do gerador estocástico para controle algorítmico.

    Returns
    -------
    np.ndarray
        O novo vetor de índices globais embaralhados por blocos.

    Notes
    -----
    Técnica conhecida como 'Block Bootstrapping/Permutation', essencial
    para processos geradores autocorrelacionados.
    """
    if not blocks:
        return np.empty(0, dtype=int)
    order = rng.permutation(len(blocks))
    return np.concatenate([blocks[i] for i in order])


def block_permutation_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """
    Executa a partição e permutação de blocos em um único passo.

    Parameters
    ----------
    n : int
        Comprimento do vetor.
    block_size : int
        Extensão do bloco contíguo preservado.
    rng : np.random.Generator
        Gerador de números aleatórios.

    Returns
    -------
    np.ndarray
        Array de índices 1D permutados em bloco.

    Notes
    -----
    Utilizado quando a permutação deve ocorrer isoladamente, sem necessidade de caches.
    """
    if n <= 1:
        return np.arange(n)
    return permute_indices_from_groups(build_block_index_groups(n, block_size), rng)


def iter_block_permutation_index_batches(
    n: int,
    block_size: int,
    n_permutations: int,
    rng: np.random.Generator,
    batch_size: int = PERMUTATION_BATCH_SIZE,
):
    """
    Gerador que emite lotes (batches) de permutações em bloco vetorizadas.
    Minimiza a sobrecarga de alocação de memória do Python pré-alocando
    tensores 2D de permutações.

    Parameters
    ----------
    n : int
        Número de amostras do sinal.
    block_size : int
        Tamanho da janela preservada temporalmente.
    n_permutations : int
        Quantidade total de matrizes de permutação a gerar.
    rng : np.random.Generator
        Semente inicial do gerador pseudo-aleatório.
    batch_size : int, default=PERMUTATION_BATCH_SIZE
        Quantidade de permutações agrupadas e empilhadas em cada ciclo de yield.

    Yields
    ------
    np.ndarray
        Matriz de dimensão (batch_size, n) contendo múltiplos cenários nulos.

    Notes
    -----
    Permite rodar milhares de simulações de Monte Carlo no cálculo vetorial de métricas
    (como LogLoss) estourando o limite computacional regular de loops puros em Python.
    """
    blocks = build_block_index_groups(n, block_size)
    for batch_start in range(0, n_permutations, batch_size):
        current_size = min(batch_size, n_permutations - batch_start)
        indices = np.empty((current_size, n), dtype=int)
        for i in range(current_size):
            indices[i] = permute_indices_from_groups(blocks, rng)
        yield indices


def permutation_pvalues_binary(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_permutations: int,
    block_size: int,
    rng: np.random.Generator,
    prob_clip_eps: float = 1e-6,
) -> Dict[str, object]:
    """
    Teste secundário de significância preditiva por permutação da variável resposta (Y).
    Calcula a distribuição nula do custo (LogLoss) destruindo o alinhamento
    entre y_true e as predições geradas, preservando o agrupamento temporal.

    Parameters
    ----------
    y_true : np.ndarray
        Série temporal binária real.
    probs : np.ndarray
        Saída probabilística contínua observada do classificador.
    n_permutations : int
        Espaço de amostras para simulação de Monte Carlo.
    block_size : int
        Raio da dependência temporal conservada no embaralhamento.
    rng : np.random.Generator
        Iniciador determinístico.
    prob_clip_eps : float, default=1e-6
        Restrição limitante dos extremos probabilísticos.

    Returns
    -------
    Dict[str, object]
        Estatísticas inferenciais incluindo o P-valor empírico e dados da cauda nula.

    Notes
    -----
    Funciona como verificação complementar de associação preditiva, avaliando
    se as predições superam uma distribuição aleatória restrita ao balanço de classes local.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = clip_probs(probs, prob_clip_eps)
    observed_logloss = binary_logloss_from_probs(y_true, probs, prob_clip_eps)
    log_probs_1 = np.log(probs)
    log_probs_0 = np.log(1.0 - probs)

    null_logloss = np.empty(n_permutations, dtype=float)
    cursor = 0
    for idx_batch in iter_block_permutation_index_batches(
        n=len(y_true),
        block_size=block_size,
        n_permutations=n_permutations,
        rng=rng,
        batch_size=PERMUTATION_BATCH_SIZE,
    ):
        batch_y = y_true[idx_batch]
        batch_size = len(batch_y)
        null_logloss[cursor:cursor + batch_size] = batch_binary_logloss_from_log_probs(
            batch_y,
            log_probs_1,
            log_probs_0,
        )
        cursor += batch_size

    p_value = float((np.sum(null_logloss <= observed_logloss) + 1) / (len(null_logloss) + 1))
    return {
        "obs_ll": observed_logloss,
        "p_value": p_value,
        "null_ll": null_logloss,
        "null_mean": float(np.mean(null_logloss)),
        "null_std": float(np.std(null_logloss, ddof=1)) if len(null_logloss) > 1 else 0.0,
    }


def delta_logloss_permutation_test(
    y_true: np.ndarray,
    p_model: np.ndarray,
    p_reference: np.ndarray,
    n_permutations: int,
    block_size: int,
    rng: np.random.Generator,
    prob_clip_eps: float = 1e-6,
) -> Dict[str, float]:
    """
    Teste de permutação do Ganho Informacional (Delta LogLoss).
    Avalia estatisticamente se a melhoria (Delta) observada do modelo proposto
    frente ao baseline é superior à melhoria esperada meramente ao acaso.

    Parameters
    ----------
    y_true : np.ndarray
        Array real do target.
    p_model : np.ndarray
        Matriz predita pela arquitetura sofisticada.
    p_reference : np.ndarray
        Matriz do modelo ingênuo (baseline).
    n_permutations : int
        Volume de instâncias randômicas emuladas.
    block_size : int
        Estrutura limitante para manutenção temporal.
    rng : np.random.Generator
        Gerador instanciado via seed.
    prob_clip_eps : float, default=1e-6
        Segurança anti Log-overflow.

    Returns
    -------
    Dict[str, float]
        Reporte do ganho empírico e p-value.

    Notes
    -----
    O embaralhamento do Y preserva a co-ocorrência dos acertos de ambos os modelos
    permitindo uma estimação robusta não-paramétrica sobre o diferencial (Delta).
    """
    y_true = np.asarray(y_true, dtype=int)
    p_model = clip_probs(p_model, prob_clip_eps)
    p_reference = clip_probs(p_reference, prob_clip_eps)

    ll_model = binary_logloss_from_probs(y_true, p_model, prob_clip_eps)
    ll_reference = binary_logloss_from_probs(y_true, p_reference, prob_clip_eps)
    delta_observed = ll_reference - ll_model

    model_log_1 = np.log(p_model)
    model_log_0 = np.log(1.0 - p_model)
    ref_log_1 = np.log(p_reference)
    ref_log_0 = np.log(1.0 - p_reference)

    null_delta = np.empty(n_permutations, dtype=float)
    cursor = 0
    for idx_batch in iter_block_permutation_index_batches(
        n=len(y_true),
        block_size=block_size,
        n_permutations=n_permutations,
        rng=rng,
        batch_size=PERMUTATION_BATCH_SIZE,
    ):
        y_perm = y_true[idx_batch]
        ll_model_perm = batch_binary_logloss_from_log_probs(y_perm, model_log_1, model_log_0)
        ll_reference_perm = batch_binary_logloss_from_log_probs(y_perm, ref_log_1, ref_log_0)
        batch_size = len(y_perm)
        null_delta[cursor:cursor + batch_size] = ll_reference_perm - ll_model_perm
        cursor += batch_size

    p_value = float((np.sum(null_delta >= delta_observed) + 1) / (len(null_delta) + 1))
    return {
        "delta_obs": float(delta_observed),
        "p_value": p_value,
        "null_mean": float(np.mean(null_delta)),
        "null_std": float(np.std(null_delta, ddof=1)) if len(null_delta) > 1 else 0.0,
    }


def sign_permutation_pvalue(
    deltas: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> float:
    """
    Realiza o Teste Exato de Permutação de Sinais de Fisher para diferenças pareadas.
    Calcula a distribuição nula multiplicando cada diferencial de observação por -1
    ou +1 aleatoriamente para verificar a assimetria real da média.

    Parameters
    ----------
    deltas : np.ndarray
        Diferencial pontual de custos (ex: Custo Referência - Custo Modelo).
    n_permutations : int
        Número de vetores de sinais aleatórios gerados.
    rng : np.random.Generator
        Gerenciador do estado local.

    Returns
    -------
    float
        O P-Valor derivado do fracionamento de sinais que excederam o observado empírico.

    Notes
    -----
    Abordagem extremamente robusta contra valores atípicos (outliers) em processos
    estocásticos granulares (diferença individual em instante `t`).
    """
    deltas = np.asarray(deltas, dtype=float)
    if len(deltas) == 0:
        return np.nan
    observed = float(np.mean(deltas))
    exceed = 0
    total = 0
    for batch_start in range(0, n_permutations, PERMUTATION_BATCH_SIZE):
        batch_size = min(PERMUTATION_BATCH_SIZE, n_permutations - batch_start)
        signs = rng.choice([-1.0, 1.0], size=(batch_size, len(deltas)))
        permuted_means = np.mean(signs * deltas, axis=1)
        exceed += int(np.sum(permuted_means >= observed))
        total += batch_size
    return float((exceed + 1) / (total + 1))


def paired_gain_tests(
    y_true: np.ndarray,
    reference_probs: np.ndarray,
    model_probs: np.ndarray,
    config: PipelineConfig,
    rng: np.random.Generator,
) -> List[Dict[str, object]]:
    """
    Centraliza a execução da bateria de Testes Pareados (Wilcoxon, Sign-Permutation, T-Test).
    Compara a predição pontual e mapeia o resíduo individual para fornecer um diagnóstico
    com múltiplas óticas da significância do ganho informacional do modelo.

    Parameters
    ----------
    y_true : np.ndarray
        Array consolidado dos targets reais binários.
    reference_probs : np.ndarray
        O baseline contra quem a comparação é forjada.
    model_probs : np.ndarray
        O novo modelo espacial e temporal sob teste analítico.
    config : PipelineConfig
        Diretivas sistêmicas em execução, incluindo clip de probabilidade.
    rng : np.random.Generator
        Válido para as instâncias do Sub-Teste estocástico gerador (Sign).

    Returns
    -------
    List[Dict[str, object]]
        Lista de dicionários descrevendo as estáticas e os p-valores correspondentes.

    Notes
    -----
    Caso o módulo de estatística do Scipy falhe (não importado), Wilcoxon e T-Test
    retornam graciosamente com valores `np.nan`.
    """
    y_true = np.asarray(y_true, dtype=int)
    ref_losses = per_observation_logloss_for_probs(y_true, reference_probs, config.prob_clip_eps)
    model_losses = per_observation_logloss_for_probs(y_true, model_probs, config.prob_clip_eps)
    valid = np.isfinite(ref_losses) & np.isfinite(model_losses)
    deltas = ref_losses[valid] - model_losses[valid]

    summary = {
        "mean_delta_logloss": float(np.mean(deltas)) if len(deltas) > 0 else np.nan,
        "median_delta_logloss": float(np.median(deltas)) if len(deltas) > 0 else np.nan,
        "prop_obs_better": float(np.mean(deltas > 0)) if len(deltas) > 0 else np.nan,
        "n_obs": int(len(deltas)),
    }
    rows: List[Dict[str, object]] = []

    if len(deltas) == 0:
        return rows

    wilcoxon_stat = np.nan
    wilcoxon_p = np.nan
    if wilcoxon is not None and np.any(np.abs(deltas) > EPS):
        try:
            wilcoxon_result = wilcoxon(deltas, alternative="greater", zero_method="wilcox")
            wilcoxon_stat = float(wilcoxon_result.statistic)
            wilcoxon_p = float(wilcoxon_result.pvalue)
        except Exception:
            pass
    rows.append(
        {
            "TestType": "Paired_Wilcoxon_DeltaLogLoss",
            "StatisticName": "WilcoxonStatistic",
            "StatisticValue": wilcoxon_stat,
            "p_value": wilcoxon_p,
            **summary,
        }
    )

    sign_p = sign_permutation_pvalue(deltas, config.n_permutations, rng)
    rows.append(
        {
            "TestType": "Paired_SignPermutation_DeltaLogLoss",
            "StatisticName": "MeanDeltaLogLoss",
            "StatisticValue": summary["mean_delta_logloss"],
            "p_value": sign_p,
            **summary,
        }
    )

    t_stat = np.nan
    t_p = np.nan
    if ttest_1samp is not None and len(deltas) >= 2:
        try:
            ttest_result = ttest_1samp(deltas, 0.0, alternative="greater")
            t_stat = float(ttest_result.statistic)
            t_p = float(ttest_result.pvalue)
        except Exception:
            pass
    rows.append(
        {
            "TestType": "Paired_TTest_DeltaLogLoss",
            "StatisticName": "TStatistic",
            "StatisticValue": t_stat,
            "p_value": t_p,
            **summary,
        }
    )
    return rows


def extract_paired_gain_pvalues(rows: Sequence[Dict[str, object]]) -> Dict[str, float]:
    """
    Extrator de p-values dos dicionários consolidados pela bateria `paired_gain_tests`.

    Parameters
    ----------
    rows : Sequence[Dict[str, object]]
        Os logs retornados das instâncias de testes parametrizadas.

    Returns
    -------
    Dict[str, float]
        Valores de extração nomeados explicitamente ("Wilcoxon_p", etc).

    Notes
    -----
    Aplicado largamente nas planilhas e reportes finais em disco do voluntário.
    """
    pvalues = {
        "Wilcoxon_p": np.nan,
        "Permutation_p": np.nan,
        "Ttest_p": np.nan,
    }
    for row in rows:
        test_type = row.get("TestType")
        try:
            p_value = float(row.get("p_value", np.nan))
        except (TypeError, ValueError):
            p_value = np.nan
        if test_type == "Paired_Wilcoxon_DeltaLogLoss":
            pvalues["Wilcoxon_p"] = p_value if np.isfinite(p_value) else np.nan
        elif test_type == "Paired_SignPermutation_DeltaLogLoss":
            pvalues["Permutation_p"] = p_value if np.isfinite(p_value) else np.nan
        elif test_type == "Paired_TTest_DeltaLogLoss":
            pvalues["Ttest_p"] = p_value if np.isfinite(p_value) else np.nan
    return pvalues


def paired_logloss_comparison_stats(
    y_true: np.ndarray,
    reference_probs: np.ndarray,
    model_probs: np.ndarray,
    prob_clip_eps: float,
) -> Dict[str, object]:
    """
    Condensa em um único retorno agregado as propriedades paramétricas da inferência
    de Wilcoxon/T-Test para alvos multiclasse.

    Parameters
    ----------
    y_true : np.ndarray
        Posicionais discretas multiclasse (target).
    reference_probs : np.ndarray
        Comportamento empírico do modelo perdedor.
    model_probs : np.ndarray
        Saída concorrente alvo do estudo paramétrico.
    prob_clip_eps : float
        Saturação do domínio do campo de probabilidade extrema.

    Returns
    -------
    Dict[str, object]
        Múltiplos retornos pontuais combinados ("MedianDeltaLogLoss", "Wilcoxon_p", etc).

    Notes
    -----
    Essa abordagem consolidadora serve ao report multiclasse específico
    de cruzamento OvO e OvR `comparacoes_multiclasse.csv`.
    """
    y_true = np.asarray(y_true, dtype=int)
    ref_losses = per_observation_multiclass_logloss(y_true, reference_probs, prob_clip_eps)
    model_losses = per_observation_multiclass_logloss(y_true, model_probs, prob_clip_eps)
    valid = np.isfinite(ref_losses) & np.isfinite(model_losses)
    deltas = ref_losses[valid] - model_losses[valid]

    wilcoxon_p = np.nan
    wilcoxon_stat = np.nan
    if len(deltas) > 0 and wilcoxon is not None and np.any(np.abs(deltas) > EPS):
        try:
            wilcoxon_result = wilcoxon(deltas, alternative="greater", zero_method="wilcox")
            wilcoxon_stat = float(wilcoxon_result.statistic)
            wilcoxon_p = float(wilcoxon_result.pvalue)
        except Exception:
            pass

    ttest_p = np.nan
    ttest_stat = np.nan
    if len(deltas) >= 2 and ttest_1samp is not None:
        try:
            ttest_result = ttest_1samp(deltas, 0.0, alternative="greater")
            ttest_stat = float(ttest_result.statistic)
            ttest_p = float(ttest_result.pvalue)
        except Exception:
            pass

    return {
        "N": int(len(deltas)),
        "MeanDeltaLogLoss": float(np.mean(deltas)) if len(deltas) > 0 else np.nan,
        "MedianDeltaLogLoss": float(np.median(deltas)) if len(deltas) > 0 else np.nan,
        "PropObsBetter": float(np.mean(deltas > 0)) if len(deltas) > 0 else np.nan,
        "WilcoxonStatistic": wilcoxon_stat,
        "Wilcoxon_p": wilcoxon_p,
        "TtestStatistic": ttest_stat,
        "Ttest_p": ttest_p,
    }


def conclusion_from_pvalue(p_value: float) -> str:
    """
    Mapeia os limiares acadêmicos padrões do nível alfa do valor-P.

    Parameters
    ----------
    p_value : float
        P-valor oriundo dos testes estatísticos de distribuição estrita.

    Returns
    -------
    str
        Uma categorização legível por humanos ("Fortemente significativo", etc).

    Notes
    -----
    O patamar de 0.01 serve de proxy para forte evidência contra a H0.
    """
    if p_value < 0.01:
        return "Fortemente significativo"
    if p_value < 0.05:
        return "Significativo"
    return "Não significativo"


def temporal_gain_conclusion(mean_delta_logloss: float, wilcoxon_p: float) -> str:
    """
    Resume discursivamente a descoberta analítica temporal cruzando a magnitude
    e direcionalidade da melhoria com a significância matemática (p-value).

    Parameters
    ----------
    mean_delta_logloss : float
        Média das diferenças individuais do resíduo local da observação.
    wilcoxon_p : float
        Grau probante avalizado pelo teste do sinal do posto de Wilcoxon.

    Returns
    -------
    str
        Verdadeiro laudo inferencial em PT-BR para registro nos logs consolidados.

    Notes
    -----
    Retorna explicitamente se houve perda grave (piora significativa) ou ganho
    consistente.
    """
    if not np.isfinite(mean_delta_logloss) or not np.isfinite(wilcoxon_p):
        return "Não avaliado"
    if wilcoxon_p < 0.05 and mean_delta_logloss > 0:
        return "Ganho espacial significativo"
    if wilcoxon_p < 0.05 and mean_delta_logloss < 0:
        return "Piora significativa"
    return "Ganho espacial não significativo"


def multiclass_comparison_conclusion(mean_delta_logloss: float, wilcoxon_p: float) -> str:
    """
    Elabora conclusões dinâmicas comparativas em cenários multiclasse arbitrários.

    Parameters
    ----------
    mean_delta_logloss : float
        Margem diferencial direta alcançada entre dois concorrentes multiclasse.
    wilcoxon_p : float
        Certeza estatística suportando essa margem.

    Returns
    -------
    str
        A classificação textual da hipótese em avaliação ("Modelo melhor...", "Empate...", etc).

    Notes
    -----
    Adotado na tabela exaustiva cruzada de ranking multivariado do pipeline.
    """
    if not np.isfinite(mean_delta_logloss):
        return "Não avaliado"
    if mean_delta_logloss > 0 and np.isfinite(wilcoxon_p) and wilcoxon_p < 0.05:
        return "Modelo melhor que referência"
    if mean_delta_logloss > 0:
        return "Modelo melhor no LogLoss médio"
    if mean_delta_logloss < 0:
        return "Referência melhor no LogLoss médio"
    return "Empate no LogLoss médio"


def x_permutation_retrain_logloss_test(
    model_name: str,
    observed_probs: np.ndarray,
    target_data: TargetData,
    config: PipelineConfig,
    volunteer_id: str,
    target: str,
    reference_model: str,
    evaluation_mask: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Teste Principal de Associação Preditiva por Permutação dos Preditores EEG (X).
    Ao invés de testar saídas (como na permutação de Y), ataca a essência do campo:
    destrói o alinhamento temporal e espacial da janela de matrizes de teste/treino em blocos,
    efetuando um re-treinamento oneroso pontual para descobrir quão intrínseca é a dependência.

    - EEG puro: embaralha X em blocos, retreina e checa variância do custo observado.
    - Temporal+EEG: embaralha apenas a faixa física (EEG), congela o Lag(t-1), quantificando o grau de predição do sinal em si para além do histórico autorregressivo puro.

    Parameters
    ----------
    model_name : str
        Rotulação string associativa contida nas instâncias de configuração da Pipeline.
    observed_probs : np.ndarray
        A referência paramétrica da observação de estado (estado imaculado).
    target_data : TargetData
        Estruturas estáticas empacotadas contendo o treino, defasagens (lags), booleanos.
    config : PipelineConfig
        Constantes e blocos limitantes estocásticos sistêmicos.
    volunteer_id : str
        Registro isolado determinístico da Semente Principal do processo hash.
    target : str
        Coluna referenciada para registro nas instâncias.
    reference_model : str
        Chaveamento analítico em string indicando o que a distribuição nula simula.
    evaluation_mask : Optional[np.ndarray], default=None
        Mascaramento opcional sobre Y restritivo na contagem (Se ativado subavaliações).

    Returns
    -------
    Dict[str, object]
        O P-Valor real reportado pela destruição espacial/autocorrelacional iterativa reajustada.

    Notes
    -----
    Essa função re-chama diretamente o construtor global `predict_model_from_arrays` do
    módulo de arquiteturas primárias. Devido ao alto gargalo de treinamento computacional,
    rodar muitas vezes esse teste exato justifica inteiramente a execução em ProcessPoolExecutor
    com o qual o orquestrador lida.
    """
    observed_probs = clip_probs(observed_probs, config.prob_clip_eps)
    if evaluation_mask is None:
        evaluation_mask = np.ones(len(target_data.y_test), dtype=bool)
    evaluation_mask = np.asarray(evaluation_mask, dtype=bool)
    observed_logloss = binary_logloss_from_probs(
        target_data.y_test[evaluation_mask],
        observed_probs[evaluation_mask],
        config.prob_clip_eps,
    )

    rng = np.random.default_rng(
        stable_seed(config.random_state, volunteer_id, target, model_name, "XPermutation_LogLoss")
    )
    train_blocks = build_block_index_groups(len(target_data.X_train_eeg), config.block_size)
    test_blocks = build_block_index_groups(len(target_data.X_test_eeg), config.block_size)
    uses_nb = model_name in NAIVE_BAYES_MODELS
    uses_temporal = model_name in TEMPORAL_EEG_MODELS
    uses_temporal_nb = model_name == "NaiveBayes_TemporalEEG_Calibrated"
    uses_temporal_float = uses_temporal and not uses_temporal_nb

    lag_train_float = target_data.lag_train.astype(float, copy=False)
    lag_test_float = target_data.lag_test.astype(float, copy=False)
    train_temporal_float = None
    test_temporal_float = None
    train_temporal_nb = None
    test_temporal_nb = None
    if uses_temporal_float:
        train_temporal_float = np.empty_like(target_data.X_train_temporal_eeg)
        test_temporal_float = np.empty_like(target_data.X_test_temporal_eeg)
        train_temporal_float[:, :1] = lag_train_float
        test_temporal_float[:, :1] = lag_test_float
    if uses_temporal_nb:
        train_temporal_nb = np.empty_like(target_data.X_train_temporal_eeg_nb)
        test_temporal_nb = np.empty_like(target_data.X_test_temporal_eeg_nb)
        train_temporal_nb[:, :1] = target_data.lag_train
        test_temporal_nb[:, :1] = target_data.lag_test

    null_logloss = np.empty(config.n_permutations, dtype=float)
    for i in range(config.n_permutations):
        train_idx = permute_indices_from_groups(train_blocks, rng)
        test_idx = permute_indices_from_groups(test_blocks, rng)

        X_train_eeg_perm = target_data.X_train_eeg[train_idx]
        X_test_eeg_perm = target_data.X_test_eeg[test_idx]
        X_train_eeg_nb_perm = target_data.X_train_eeg_nb[train_idx] if uses_nb else target_data.X_train_eeg_nb
        X_test_eeg_nb_perm = target_data.X_test_eeg_nb[test_idx] if uses_nb else target_data.X_test_eeg_nb

        if uses_temporal_float and train_temporal_float is not None and test_temporal_float is not None:
            train_temporal_float[:, 1:] = X_train_eeg_perm
            test_temporal_float[:, 1:] = X_test_eeg_perm
        if uses_temporal_nb and train_temporal_nb is not None and test_temporal_nb is not None:
            train_temporal_nb[:, 1:] = X_train_eeg_nb_perm
            test_temporal_nb[:, 1:] = X_test_eeg_nb_perm

        permuted_probs = predict_model_from_arrays(
            model_name=model_name,
            y_train=target_data.y_train,
            y_test_len=len(target_data.y_test),
            lag_train=target_data.lag_train,
            lag_test=target_data.lag_test,
            X_train_eeg=X_train_eeg_perm,
            X_test_eeg=X_test_eeg_perm,
            X_train_eeg_nb=X_train_eeg_nb_perm,
            X_test_eeg_nb=X_test_eeg_nb_perm,
            X_train_temporal_eeg=train_temporal_float if train_temporal_float is not None else target_data.X_train_temporal_eeg,
            X_test_temporal_eeg=test_temporal_float if test_temporal_float is not None else target_data.X_test_temporal_eeg,
            X_train_temporal_eeg_nb=train_temporal_nb if train_temporal_nb is not None else target_data.X_train_temporal_eeg_nb,
            X_test_temporal_eeg_nb=test_temporal_nb if test_temporal_nb is not None else target_data.X_test_temporal_eeg_nb,
            config=config,
            random_state=stable_seed(config.random_state, volunteer_id, target, model_name, f"xperm_{i}"),
        )
        null_logloss[i] = binary_logloss_from_probs(
            target_data.y_test[evaluation_mask],
            permuted_probs[evaluation_mask],
            config.prob_clip_eps,
        )

    p_value = float((np.sum(null_logloss <= observed_logloss) + 1) / (len(null_logloss) + 1))
    return {
        "test_type": "XPermutation_LogLoss",
        "reference_model": reference_model,
        "statistic_name": "LogLoss",
        "statistic_value": observed_logloss,
        "p_value": p_value,
        "null_mean": float(np.mean(null_logloss)),
        "null_std": float(np.std(null_logloss, ddof=1)) if len(null_logloss) > 1 else 0.0,
    }