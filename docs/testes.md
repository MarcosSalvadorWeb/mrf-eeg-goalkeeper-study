# Executar e interpretar as verificações

As análises de validação científica em `src/core/validation/` são diferentes dos testes automatizados de software em `tests/`. A suíte automatizada usa `unittest`; o workflow em `.github/workflows/tests.yml` executa também compilação dos módulos e verificações de entrada dos programas.

Na raiz do projeto, com as dependências instaladas:

```bash
MPLCONFIGDIR=/tmp/matplotlib python3 -m unittest discover -s tests -v
python3 -m compileall -q src/core tests
PYTHONPATH=src python3 -m core.structure_selection.estimate_neighborhoods --help
PYTHONPATH=src python3 -m core.structure_selection.analyze_complexity --help
PYTHONPATH=src python3 src/core/structure_selection/Estimation.py --help
PYTHONPATH=src python3 -c "import core.validation.autocorrelation; import core.validation.stability"
(cd src/core/prediction && python3 pipeline.py --help)
```

O primeiro comando testa a construção dos alvos direcionais, a validação de entrada e a compatibilidade dos imports antigos. Os demais confirmam compilação, argumentos dos pontos de entrada, imports das rotinas de validação e o carregamento do pipeline. Esses checks não executam as análises científicas completas, que dependem dos arquivos de pesquisa mantidos localmente.

Para a lógica metodológica, consulte os guias em `src/core/validation/` e o [relatório técnico de testes estatísticos](relatorio_testes_estatisticos.md).
