# Executar e interpretar as verificações

As análises de validação científica em `src/core/validation/` são diferentes dos testes automatizados de software em `tests/`. A suíte automatizada usa `unittest`; o workflow em `.github/workflows/tests.yml` executa também compilação dos módulos e verificações de entrada dos programas.

Na raiz do projeto, com as dependências instaladas:

```bash
MPLCONFIGDIR=/tmp/matplotlib python -m unittest discover -s tests -v
python -m compileall -q src/core tests
PYTHONPATH=src python src/core/structure_selection/Estimation.py --help
PYTHONPATH=src python src/core/structure_selection/Complexity.py --help
(cd src/core/prediction && python pipeline.py --help)
```

O primeiro comando testa a construção dos alvos direcionais e a validação de entrada. Os demais confirmam que módulos compilam e que os pontos de entrada conseguem carregar e exibir suas opções. Esses checks não executam as análises científicas completas, que dependem dos arquivos de pesquisa mantidos localmente.

Para a lógica metodológica, consulte os guias em `src/core/validation/` e o [relatório técnico de testes estatísticos](relatorio_testes_estatisticos.md).
