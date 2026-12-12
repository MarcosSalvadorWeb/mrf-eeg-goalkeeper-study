# Integração contínua

O workflow [`tests.yml`](tests.yml) valida as alterações em pushes e pull requests. Ele instala as dependências do projeto, executa os testes `unittest`, compila os módulos Python e verifica os pontos de entrada pela opção `--help`.

O job recebe apenas a permissão de leitura do conteúdo do repositório. As ações externas são fixadas em versões imutáveis por SHA para reduzir mudanças inesperadas na cadeia de execução.
