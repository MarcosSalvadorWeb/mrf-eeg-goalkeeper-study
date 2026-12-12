# Guia de testes e verificações

## Situação atual

O repositório contém rotinas de validação científica e resultados de execuções, mas não possui uma suíte automatizada configurada (por exemplo, `pytest` ou `unittest`). As análises em `src/core/validation/` são experimentos metodológicos, não testes unitários de software.

## Verificações rápidas

Execute os comandos a partir da raiz do repositório:

```bash
python -m compileall -q src/core
```

Confira os argumentos disponíveis nos scripts. Os imports internos requerem o diretório de trabalho indicado:

```bash
cd src/core/structure_selection
python Estimation.py --help
python Complexity.py --help
cd ../prediction
python pipeline.py --help
```

## Verificação de uma execução analítica

Antes de rodar uma análise completa:

1. confirme que os CSVs do voluntário estão em `data/raw/processed_data/`;
2. selecione explicitamente voluntário(s), alvo(s) e diretório de saída;
3. execute uma amostra pequena antes de ampliar o lote;
4. confira os arquivos de erro, número de linhas, valores ausentes e rótulos nas tabelas produzidas;
5. registre os parâmetros junto aos resultados para permitir reprodução.

As saídas já versionadas em `data/Test/` e `results/` são artefatos de execuções anteriores. Elas não substituem a execução dos comandos no ambiente atual.

## Cobertura automatizada recomendada

Uma suíte futura deve cobrir ao menos construção dos alvos binários, alinhamento EEG/comportamento, divisão temporal sem embaralhamento, cálculo de probabilidades do MRF com suavização, seleção de vizinhança em um conjunto sintético pequeno e métricas nos casos com uma classe no teste. Testes devem usar dados sintéticos pequenos e não os dados reais do projeto.

## Suíte automatizada

A suíte mínima usa apenas `unittest` e cobre a codificação dos alvos direcionais e o erro quando `gk_ch` não existe:

```bash
MPLCONFIGDIR=/tmp/matplotlib python3 -m unittest discover -s tests -v
```
