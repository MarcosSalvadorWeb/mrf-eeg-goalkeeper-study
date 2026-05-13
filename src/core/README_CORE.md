# Core do Projeto

## Papel do Modulo

[`Core.py`](Core.py) e a biblioteca compartilhada que sustenta os scripts de selecao estrutural, validacao e parte das rotinas analiticas do projeto.

Ele centraliza:

- configuracao de caminhos e parametros globais;
- carga dos dados EEG e comportamento;
- construcao dos alvos binarios direcionais;
- screening inicial de eletrodos;
- modelo MRF binario empirico;
- selecao estrutural por score penalizado e validacao cruzada temporal;
- utilitarios de analise e graficos ROC.

## Escopo Ativo

O core atual trabalha apenas com os alvos:

- `bin_esquerda`
- `bin_meio`
- `bin_direita`

Nao faz parte do escopo deste modulo:

- alvos derivados adicionais;
- modos alternativos de selecao fora do MRF binario atual;
- pipeline multiclasse completo;
- `main()` embutido como runner principal.

## Componentes Publicos

- `Configuracao`
- `GerenciadorCache`
- `CarregadorDados`
- `SeletorEletrodos`
- `ModeloMRF`
- `SeletorModelos`
- `Analisador`
- `autocorrelacao`
- `gerar_grade_c0`

## Fluxo Resumido

1. Criar `Configuracao`.
2. Carregar os dados com `CarregadorDados`.
3. Integrar EEG e comportamento em uma matriz numerica.
4. Separar treino e teste temporalmente.
5. Fazer screening de eletrodos com `SeletorEletrodos`.
6. Selecionar a vizinhanca com `SeletorModelos`.
7. Prever probabilidades com `ModeloMRF`.
8. Salvar tabelas e graficos com `Analisador`.

## Convencoes Importantes

- `CAMINHO_DADOS` aponta por padrao para `data/raw/processed_data/`.
- `CAMINHO_SAIDA` aponta por padrao para `data/Test/`.
- a selecao estrutural usa score penalizado no treino:

```text
score = LL_treino - c0 * 2^k * log(n_treino)
```

## Pastas Relacionadas

- `structure_selection/`: runners que usam o core para estimacao e analise de complexidade.
- `validation/`: analises que reutilizam carga de dados e utilitarios temporais.
- `prediction/`: pipeline probabilistico mais amplo, separado do core MRF binario.
