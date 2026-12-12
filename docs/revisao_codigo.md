# Revisão da implementação

## Organização atual

| Área | Módulos canônicos | Uso |
| --- | --- | --- |
| Núcleo MRF | `src/core/mrf_core.py` | Carregamento, preparação, modelo binário e seleção compartilhada |
| Seleção estrutural | `src/core/structure_selection/estimate_neighborhoods.py`, `analyze_complexity.py` | Estima vizinhanças e compara limites de complexidade |
| Predição | `src/core/prediction/` | Modelos binários/multiclasse, métricas, testes e pipeline |
| Validação | `src/core/validation/autocorrelation.py`, `stability.py` | Diagnósticos temporais e comparação estrutural |
| Relatórios | `src/core/reporting/` | Relatórios e figuras de análise em R Markdown |

Os módulos Python de produção agora usam nomes `snake_case`. Imports relativos funcionam pela estrutura de pacotes; os comandos também funcionam como módulos com `PYTHONPATH=src`.

## Compatibilidade

Os caminhos antigos `Core.py`, `Estimation.py`, `Complexity.py`, `ACF.py`, `ESTABILIDADE.py` e `Suficiencia.py` foram mantidos como wrappers pequenos. Eles encaminham imports e comandos para os módulos com nomes novos; a implementação foi preservada nos arquivos canônicos.

## Módulos complementares e legados

- `validation/sufficiency.py` é um fluxo experimental antigo, não chamado pelo pipeline principal. Dependia de `Preds.py`, ausente da árvore pública. O módulo agora pode ser importado sem falhar e apresenta uma mensagem explícita se alguém tentar executar o fluxo sem essa dependência. Não foi removido para preservar o histórico metodológico.
- `prediction/pvalue_gk_ch.R` e `pvalue_gk_ch2.R` são análises estatísticas auxiliares, documentadas no guia de valores-p. Não são necessárias para executar a estimação das vizinhanças.
- `prediction/guia_pvalues_r.txt` é um índice curto para o guia Markdown mais completo; não é uma cópia integral nem um módulo executável.

## Auditoria de referências

Os principais arquivos de seleção, validação, predição e geração de relatórios têm referências nos imports, nos pontos de entrada ou nos guias do projeto. Não encontrei outro módulo de produção sem referências que justificasse removê-lo. A análise de suficiência acima é a única dependência incompleta identificada; ela está marcada como legada e separada do fluxo principal.

## Verificações realizadas

- Suíte `unittest` executada na raiz do projeto.
- Compilação dos arquivos Python com `compileall`.
- Opções `--help` verificadas para os pontos de entrada de seleção e complexidade, incluindo os caminhos canônicos e compatíveis.
- Resolução de imports testada para o núcleo canônico e para o alias `Core.py`.
- Links relativos da documentação verificados.

Esses checks confirmam importação, sintaxe e interface básica. As análises científicas completas dependem dos dados locais, que não estão no repositório público.
