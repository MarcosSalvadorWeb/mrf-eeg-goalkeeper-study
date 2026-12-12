# Predição

Pipeline que transforma tabelas de vizinhanças estimadas em previsões probabilísticas e comparações estatísticas.

## Componentes

| Arquivo | Papel |
| --- | --- |
| `config.py` | Parâmetros, caminhos e configuração dos experimentos |
| `binary_models.py` | Modelos e rotinas para alvos binários |
| `multiclass_models.py` | Modelos para alvos multiclasse |
| `metrics.py` | Métricas probabilísticas e calibração |
| `statistical_tests.py` | Comparações pareadas e testes por permutação |
| `pipeline.py` | Coordena leitura, ajuste, avaliação e gravação das saídas |
| `pvalue_gk_ch*.R` | Análises complementares em R para o alvo multiclasse |

Guias de configuração e interpretação: [configuração](guia_configuracao.md), [modelos binários](guia_modelos_binarios.md), [modelos multiclasse](guia_modelos_multiclasse.md), [métricas](guia_metricas.md) e [testes estatísticos](guia_testes_estatisticos.md). Os arquivos auxiliares de p-valores em R estão descritos em [guia_pvalues_r.md](guia_pvalues_r.md).

## Como executar

Na raiz do repositório, consulte as opções do pipeline:

```bash
(cd src/core/prediction && python pipeline.py --help)
```

O pipeline lê resultados de seleção e dados configurados localmente. Verifique caminhos, nomes de colunas e alvos no `config.py` e no guia de configuração antes de executar uma análise. As saídas são gravadas nos diretórios especificados na configuração; não inclua resultados linha a linha no repositório público.
