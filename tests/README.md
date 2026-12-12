# Testes automatizados

Os testes deste diretório verificam funções pequenas e contratos de entrada do código. Atualmente, `test_core_targets.py` cobre a criação/validação dos alvos direcionais sem usar dados reais.

Execute da raiz do repositório:

```bash
MPLCONFIGDIR=/tmp/matplotlib python -m unittest discover -s tests -v
```

As verificações adicionais de compilação e dos comandos dos scripts estão em [`docs/testes.md`](../docs/testes.md) e no workflow do GitHub Actions.
